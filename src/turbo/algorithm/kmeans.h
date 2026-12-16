// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <ailego/algorithm/lloyd_cluster.h>
#include <ailego/container/vector_array.h>
#include <ailego/utility/matrix_helper.h>
#include <turbo/distance/matrix.h>
#include <turbo/norm/norm2_matrix.h>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/container/heap.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/ailego/utility/type_helper.h>

namespace zvec {
namespace turbo {

/*! K-MC2 Centroids Generator
 */
template <typename T, typename TPool>
class Kmc2CentroidsGenerator {
 public:
  //! Type of values
  using OwnerType = typename std::decay<T>::type;
  using ContainerType = typename OwnerType::ContainerType;
  using ContextType = typename OwnerType::ContextType;
  using ValueType = typename OwnerType::ValueType;
  using StoreType = typename OwnerType::StoreType;
  using ThreadPoolType = TPool;
  using Scores = typename OwnerType::template Vector<float>;

  //! constexpr variables
  constexpr static size_t BatchCount = OwnerType::BatchCount;
  constexpr static bool NeedsSphericalWeight =
      ContextType::NeedsSphericalKmc2Weight;

  //! Generate centroids
  [[nodiscard]] ailego::LloydStatus operator()(OwnerType *owner,
                                               ThreadPoolType &pool) const {
    if (owner->feature_matrix_count() == 0 && owner->feature_cache().empty())
      return ailego::LloydStatus::kCentroidMismatch;
    // The final number of centers is known before selecting the first one.
    if constexpr (OwnerType::kBudgeted)
      owner->mutable_centroids()->reserve(owner->k_value());
    if (chain_length_ == 0) {
      return RandomSelectBenches(owner, owner->k_value(),
                                 owner->mutable_centroids())
                 ? ailego::LloydStatus::kOk
                 : ailego::LloydStatus::kStorageError;
    }
    return assumption_free_ ? init_centroids_afkmc2(owner, pool)
                            : init_centroids_kmc2(owner, pool);
  }

  //! Estimate peak budgeted scratch allocated during centroid initialization.
  size_t estimated_scratch_bytes(size_t count, size_t k, size_t row_bytes,
                                 size_t batch_bytes,
                                 bool spherical) const noexcept {
    if constexpr (!OwnerType::kBudgeted) return 0;
    if (count == 0 || k == 0) return 0;
    auto sat_add = [](size_t a, size_t b) {
      return a <= std::numeric_limits<size_t>::max() - b
                 ? a + b
                 : std::numeric_limits<size_t>::max();
    };
    auto sat_mul = [](size_t a, size_t b) {
      return b == 0 || a <= std::numeric_limits<size_t>::max() / b
                 ? a * b
                 : std::numeric_limits<size_t>::max();
    };
    const size_t batch_alloc =
        ailego::BudgetedStringAllocationBytes(batch_bytes);
    if (chain_length_ == 0) return batch_alloc;

    const size_t benches_count = std::min<size_t>(chain_length_, count);
    const size_t benches_alloc = ailego::BudgetedStringAllocationBytes(
        sat_mul(benches_count, row_bytes));
    const size_t scores_alloc =
        ailego::BudgetedAllocator<float>::allocation_bytes(benches_count);
    const size_t norms_alloc =
        (NeedsSphericalWeight && spherical && k > 1)
            ? ailego::BudgetedAllocator<float>::allocation_bytes(k - 1)
            : 0;

    const size_t scoring_scratch = sat_add(scores_alloc, norms_alloc);
    if (!assumption_free_) {
      if (k <= 1) return batch_alloc;
      // For k == 2, the single candidate loop frees `batch` when
      // RandomSelectBenches returns before allocating `scores` / `norms`.
      if (k == 2) {
        return sat_add(benches_alloc, std::max(batch_alloc, scoring_scratch));
      }
      return sat_add(sat_add(benches_alloc, batch_alloc), scoring_scratch);
    }

    const size_t probs_alloc =
        ailego::BudgetedAllocator<float>::allocation_bytes(count);
    // Phase 1: RandomSelectBenches(owner, 1, ...) allocates a batch buffer
    // while probs is live, even for k == 1 and non-spherical metrics.
    const size_t score_phase = sat_add(probs_alloc, batch_alloc);
    if (k <= 1) return score_phase;

    // Phase 2: RandomSelectBenches (sampling heap + batch + benches +
    // bench_probs) while probs is live. For k == 2, the single iteration
    // releases the sampling heap and batch before allocating scores / norms;
    // for k >= 3, scores and norms from earlier iterations remain allocated.
    using Item = std::pair<size_t, double>;
    const size_t heap_alloc = ailego::BudgetedAllocator<Item>::allocation_bytes(
        std::max<size_t>(benches_count, 1u));
    const size_t bench_probs_alloc =
        ailego::BudgetedAllocator<float>::allocation_bytes(benches_count);
    const size_t persistent_phase2 =
        sat_add(probs_alloc, sat_add(benches_alloc, bench_probs_alloc));
    const size_t sample_scratch = sat_add(heap_alloc, batch_alloc);
    const size_t sample_phase =
        k == 2 ? sat_add(persistent_phase2,
                         std::max(sample_scratch, scoring_scratch))
               : sat_add(persistent_phase2,
                         sat_add(sample_scratch, scoring_scratch));
    return std::max(score_phase, sample_phase);
  }

  //! Retrieve the markov chain length
  size_t chain_length() const {
    return chain_length_;
  }

  //! Set the mutable markov chain length
  void set_chain_length(size_t len) {
    chain_length_ = len;
  }

  //! Retrieve assumption free option
  bool assumption_free() const {
    return assumption_free_;
  }

  //! Set the assumption free option
  void set_assumption_free(bool val) {
    assumption_free_ = val;
  }

 protected:
  //! Initialize centroids with K-MC2
  ailego::LloydStatus init_centroids_kmc2(OwnerType *owner,
                                          ThreadPoolType &pool) const {
    const auto &cache = owner->feature_cache();
    auto *centroids = owner->mutable_centroids();

    std::mt19937 mt((std::random_device())());

    std::uniform_real_distribution<float> dist(0.0, 1.0);

    ContainerType benches(cache.dimension());
    Scores scores;
    Scores centroid_norms;

    // Sample first center uniformly
    if (!RandomSelectBenches(owner, 1, centroids))
      return ailego::LloydStatus::kStorageError;

    // Make a thread group
    ailego::LloydTasks tasks(pool);

    for (size_t i = 1, k = owner->k_value(); i < k; ++i) {
      if (!RandomSelectBenches(owner, chain_length_, &benches))
        return ailego::LloydStatus::kStorageError;
      UpdateCentroidNorms(owner, &centroid_norms);

      // Update bench scores
      if constexpr (OwnerType::kBudgeted) {
        if (scores.capacity() < benches.count())
          scores.reserve(benches.count());
      }
      scores.resize(benches.count());
      for (size_t j = 0; j != scores.size(); ++j) {
        tasks.submit(&Kmc2CentroidsGenerator::UpdateBenchScores, owner,
                     benches[j], centroid_norms.data(), &scores[j]);
      }
      if (auto status = tasks.wait(); status != ailego::LloydStatus::kOk)
        return status;

      //! Select the better centroid randomly
      float x = scores[0];
      size_t xj = 0;
      for (size_t j = 1; j != scores.size(); ++j) {
        float y = scores[j];

        if (x == 0.0f || x * dist(mt) < y) {
          x = y;
          xj = j;
        }
      }
      centroids->append(benches[xj], benches.dimension());
    }  // end of for
    return ailego::LloydStatus::kOk;
  }

  //! Initialize centroids with K-MC2
  ailego::LloydStatus init_centroids_afkmc2(OwnerType *owner,
                                            ThreadPoolType &pool) const {
    const auto &cache = owner->feature_cache();

    const size_t full = owner->feature_matrix_count();
    Scores probs(full + cache.count());
    if (!RandomSelectBenches(owner, 1, owner->mutable_centroids()))
      return ailego::LloydStatus::kStorageError;

    const auto result = owner->process_batches(
        pool, NeedsSphericalWeight && owner->spherical(),
        [&](size_t row, const StoreType *block, auto &batch) {
          UpdateMatrixScores(owner, block, batch.rows, probs.data() + row);
        },
        [&] { UpdateCacheScores(owner, probs.data() + full); });
    if (result != ailego::LloydStatus::kOk) return result;

    // Update probabilities
    NormalizeProbabilities(&probs);

    std::mt19937 mt((std::random_device())());
    std::uniform_real_distribution<float> dist(0.0, 1.0);
    ContainerType benches(cache.dimension());
    Scores scores;
    ailego::LloydTasks tasks(pool);
    Scores bench_probs;
    Scores centroid_norms;

    for (size_t i = 1; i < owner->k_value(); ++i) {
      if (!RandomSelectBenches(owner, chain_length_, probs, &benches,
                               &bench_probs))
        return ailego::LloydStatus::kStorageError;
      UpdateCentroidNorms(owner, &centroid_norms);

      // Update bench scores
      if constexpr (OwnerType::kBudgeted) {
        if (scores.capacity() < benches.count())
          scores.reserve(benches.count());
      }
      scores.resize(benches.count());
      for (size_t j = 0; j != scores.size(); ++j) {
        tasks.submit(&Kmc2CentroidsGenerator::UpdateBenchScores, owner,
                     benches[j], centroid_norms.data(), &scores[j]);
      }
      if (auto status = tasks.wait(); status != ailego::LloydStatus::kOk)
        return status;

      // Update scores with probabilities
      for (size_t j = 0; j != scores.size(); ++j) {
        scores[j] /= bench_probs[j];
      }

      //! Select the better centroid randomly
      float x = scores[0];
      size_t xj = 0;
      for (size_t j = 1; j != scores.size(); ++j) {
        float y = scores[j];

        if (x == 0.0f || x * dist(mt) < y) {
          x = y;
          xj = j;
        }
      }
      owner->mutable_centroids()->append(benches[xj], benches.dimension());
    }  // end of for
    return ailego::LloydStatus::kOk;
  }

  //! Update matrix score
  template <class Rows>
  static void UpdateMatrixScores(const OwnerType *owner, const StoreType *block,
                                 Rows &rows, float *out) {
    const auto *bench = owner->centroids().data();
    const size_t dim = owner->feature_cache().dimension();
    ContextType::template BatchDistance<1>(block, bench, dim, out);
    if constexpr (NeedsSphericalWeight) {
      if (owner->spherical()) {
        const float bench_norm = ContextType::Kmc2Norm(bench, dim);
        rows.resize(BatchCount);
        ContextType::MatrixReverseTranspose(block, dim, rows.data());
        for (size_t j = 0; j < BatchCount; ++j) {
          float norm = ContextType::Kmc2Norm(rows[j], dim);
          out[j] = ContextType::Kmc2Weight(out[j], bench_norm, norm);
        }
      }
    }
  }

  //! Update cache score
  static void UpdateCacheScores(const OwnerType *owner, float *out) {
    const auto &cache = owner->feature_cache();
    const auto *bench = owner->centroids().data();
    float bench_norm = 0.0f;

    if constexpr (NeedsSphericalWeight) {
      if (owner->spherical()) {
        bench_norm = ContextType::Kmc2Norm(bench, cache.dimension());
      }
    }

    for (size_t i = 0, n = cache.count(); i != n; ++i) {
      ContextType::Distance(bench, cache[i], cache.dimension(), &out[i]);
      if constexpr (NeedsSphericalWeight) {
        if (owner->spherical()) {
          float feature_norm =
              ContextType::Kmc2Norm(cache[i], cache.dimension());
          out[i] = ContextType::Kmc2Weight(out[i], bench_norm, feature_norm);
        }
      }
    }
  }

  //! Update centroid norms for spherical K-MC2 weights
  static void UpdateCentroidNorms(const OwnerType *owner, Scores *out) {
    out->clear();
    if constexpr (NeedsSphericalWeight) {
      if (owner->spherical()) {
        const auto &centroids = owner->centroids();
        if constexpr (OwnerType::kBudgeted) {
          const size_t max_norms =
              owner->k_value() > 1 ? owner->k_value() - 1 : centroids.count();
          if (out->capacity() < max_norms) out->reserve(max_norms);
        }
        out->resize(centroids.count());
        for (size_t i = 0; i < centroids.count(); ++i) {
          (*out)[i] =
              ContextType::Kmc2Norm(centroids[i], centroids.dimension());
        }
      }
    }
  }

  //! Update bench score
  static void UpdateBenchScores(const OwnerType *owner, const StoreType *feat,
                                const float *centroid_norms, float *out) {
    const auto &benches = owner->centroids();
    float min_score = std::numeric_limits<float>::max();
    float feature_norm = 0.0f;

    if constexpr (NeedsSphericalWeight) {
      if (owner->spherical()) {
        feature_norm = ContextType::Kmc2Norm(feat, benches.dimension());
      }
    }

    for (size_t i = 0, c = benches.count(); i != c; ++i) {
      float new_score;
      ContextType::Distance(benches.at(i), feat, benches.dimension(),
                            &new_score);
      if constexpr (NeedsSphericalWeight) {
        if (owner->spherical()) {
          new_score = ContextType::Kmc2Weight(new_score, centroid_norms[i],
                                              feature_norm);
        }
      }

      if (new_score < min_score) {
        min_score = new_score;
      }
    }
    *out = min_score;
  }

  //! Normalize AFK-MC2 sampling probabilities
  static void NormalizeProbabilities(Scores *probs) {
    double p_sum = 0.0;
    bool valid = true;
    for (float prob : *probs) {
      p_sum += prob;
      valid = valid && prob >= 0.0f && std::isfinite(prob);
    }

    const double uniform_prob = 1.0 / probs->size();
    if (valid && p_sum > 0.0 && std::isfinite(p_sum)) {
      for (auto &prob : *probs) {
        prob = static_cast<float>((prob / p_sum + uniform_prob) * 0.5);
      }
    } else {
      std::fill(probs->begin(), probs->end(), static_cast<float>(uniform_prob));
    }
  }

  //! Select k benches uniformly without replacement.
  static bool RandomSelectBenches(const OwnerType *owner, size_t k,
                                  ContainerType *benches) {
    const auto &cache = owner->feature_cache();
    typename OwnerType::Batch batch(cache.dimension());
    size_t n = owner->feature_matrix_count() + cache.count();
    std::mt19937 mt((std::random_device())());
    benches->reset(cache.dimension());
    benches->reserve(std::min(k, n));
    for (size_t i = 0; k > 0 && i < n; ++i) {
      if (mt() % (n - i) >= k) continue;
      if (!owner->append_sample(i, batch, benches)) return false;
      --k;
    }
    return true;
  }

  //! Sample by AF-KMC2 probability, retaining only the chosen indices.
  static bool RandomSelectBenches(const OwnerType *owner, size_t k,
                                  const Scores &probs, ContainerType *benches,
                                  Scores *bench_probs) {
    std::mt19937 mt((std::random_device())());
    std::uniform_real_distribution<float> dist(0.0, 1.0);
    using Item = std::pair<size_t, double>;
    using Compare =
        ailego::KeyValueHeapComparer<size_t, double, std::greater<double>>;
    k = std::min(k, probs.size());
    ailego::Heap<Item, Compare, typename OwnerType::template Vector<Item>>
        samples(k);
    for (size_t i = 0; i < probs.size(); ++i) {
      samples.emplace(i, std::pow(dist(mt), 1.0 / probs[i]));
    }
    const size_t dim = owner->feature_cache().dimension();
    typename OwnerType::Batch batch(dim);
    benches->reset(dim);
    benches->reserve(k);
    bench_probs->clear();
    bench_probs->reserve(k);
    for (const auto &it : samples) {
      if (!owner->append_sample(it.first, batch, benches)) return false;
      bench_probs->push_back(probs[it.first]);
    }
    return true;
  }

 private:
  size_t chain_length_{32};
  bool assumption_free_{false};
};

template <typename Cluster, bool Budgeted>
inline size_t EstimatedKmeansContextBytes(size_t k_value, size_t dim) noexcept {
  if constexpr (!Budgeted) return 0;
  if (k_value == 0) return 0;
  const size_t cluster_array =
      ailego::BudgetedAllocator<Cluster>::allocation_bytes(k_value);
  const size_t per_accum =
      ailego::BudgetedAllocator<double>::allocation_bytes(dim);
  if (cluster_array == std::numeric_limits<size_t>::max() ||
      (per_accum != 0 &&
       k_value > std::numeric_limits<size_t>::max() / per_accum)) {
    return std::numeric_limits<size_t>::max();
  }
  const size_t accum_total = k_value * per_accum;
  return cluster_array <= std::numeric_limits<size_t>::max() - accum_total
             ? cluster_array + accum_total
             : std::numeric_limits<size_t>::max();
}

/*! Numerical K-Means Context
 */
template <typename T, size_t BATCH_COUNT = 32u, bool Budgeted = false>
class NumericalKmeansContext {
 public:
  static constexpr bool kBudgeted = Budgeted;
  using BudgetedContext = NumericalKmeansContext<T, BATCH_COUNT, true>;
  //! constexpr variables
  constexpr static size_t BatchCount = BATCH_COUNT;
  constexpr static bool NeedsSphericalKmc2Weight = false;

  //! Type of values
  using ValueType = typename std::remove_cv<T>::type;
  using StoreType = typename std::remove_cv<T>::type;

  // Check supporting type
  static_assert(ailego::IsSignedArithmetic<ValueType>::value,
                "ValueType must be signed arithmetic");

  /*! K-Means Context Cluster
   */
  class Cluster {
   public:
    //! Constructor
    Cluster(size_t dim) : accum_(dim, 0.0) {}

    //! Constructor
    Cluster(const Cluster &rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(rhs.accum_) {}

    //! Constructor
    Cluster(Cluster &&rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(std::move(rhs.accum_)) {}

    //! Assignment
    Cluster &operator=(const Cluster &rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = rhs.accum_;
      return *this;
    }

    //! Assignment
    Cluster &operator=(Cluster &&rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = std::move(rhs.accum_);
      return *this;
    }

    //! Append a vector
    void append(const ValueType *vec, size_t dim, float dist) {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      mutex_.lock();
      cost_ += dist;
      count_ += 1;

      for (size_t i = 0; i != dim; ++i) {
        accum_[i] += vec[i];
      }
      mutex_.unlock();
    }

    //! Retrieve the centroid of vectors
    void centroid(ValueType *out, size_t dim) const {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      for (size_t i = 0; i != dim; ++i) {
        out[i] = count_ == 0 ? FloatCast<ValueType>(NAN)
                             : FloatCast<ValueType>(accum_[i] / count_);
      }
    }

    //! Retrieve squared error
    double cost() const {
      return cost_;
    }

    //! Retrieve feature count
    size_t count() const {
      return count_;
    }

   protected:
    //! Convert float type to another type
    template <typename U>
    static auto FloatCast(const double val) ->
        typename std::enable_if<!std::is_integral<U>::value, U>::type {
      return static_cast<U>(val);
    }

    //! Convert float type to another type
    template <typename U>
    static auto FloatCast(const double val) ->
        typename std::enable_if<std::is_integral<U>::value, U>::type {
      return static_cast<U>(std::round(val));
    }

   private:
    ailego::SpinMutex mutex_{};
    double cost_{0.0};
    size_t count_{0u};
    ailego::LloydVector<double, Budgeted> accum_{};
  };

  //! operator []
  const Cluster &operator[](size_t i) const {
    return clusters_[i];
  }

  //! operator []
  Cluster &operator[](size_t i) {
    return clusters_[i];
  }

  //! Clear the context
  void clear() {
    clusters_.clear();
  }

  //! Reset the context
  void reset(size_t k_value, size_t dim) {
    clusters_.clear();
    clusters_.reserve(k_value);
    for (size_t i = 0; i < k_value; ++i) clusters_.emplace_back(dim);
  }

  static size_t estimated_bytes(size_t k_value, size_t dim) noexcept {
    return EstimatedKmeansContextBytes<Cluster, Budgeted>(k_value, dim);
  }

  //! Retrieve context of clusters
  const ailego::LloydVector<Cluster, Budgeted> &clusters() const {
    return clusters_;
  }

  //! Compute the distance between matrix and query (batch)
  template <size_t N>
  static void BatchDistance(const ValueType *m, const ValueType *q, size_t dim,
                            float *out) {
    turbo::SquaredEuclideanDistanceMatrix<ValueType, BatchCount, N>::Compute(
        m, q, dim, out);
  }

  //! Compute the distance between matrix and query (single)
  static void Distance(const ValueType *m, const ValueType *q, size_t dim,
                       float *out) {
    turbo::SquaredEuclideanDistanceMatrix<ValueType, 1, 1>::Compute(m, q, dim,
                                                                    out);
  }

  //! Transpose a matrix
  template <typename U>
  static auto MatrixTranspose(const U *src, size_t dim, T *dst) ->
      typename std::enable_if<sizeof(U) >= 2>::type {
    ailego::MatrixHelper::Transpose<U, BatchCount>(src, dim, dst);
  }

  //! Transpose a matrix
  template <typename U>
  static auto MatrixTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) == 1>::type {
    ailego::MatrixHelper::Transpose<uint32_t, BatchCount>(src, dim >> 2, dst);
  }

  //! Reverse transpose a matrix
  template <typename U>
  static auto MatrixReverseTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) >= 2>::type {
    ailego::MatrixHelper::ReverseTranspose<U, BatchCount>(src, dim, dst);
  }

  //! Reverse transpose a matrix
  template <typename U>
  static auto MatrixReverseTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) == 1>::type {
    ailego::MatrixHelper::ReverseTranspose<uint32_t, BatchCount>(src, dim >> 2,
                                                                 dst);
  }

  //! Normalize with L2 norm for floating-point values, otherwise do nothing
  static void Norm2(ValueType *data, size_t dim, float *norm) {
    if constexpr (ailego::IsFloatingPoint<ValueType>::value) {
      zvec::turbo::Normalizer<ValueType>::L2(data, dim, norm);
    } else {
      (void)data;
      (void)dim;
      *norm = 0.0f;
    }
  }

 private:
  //! Members
  ailego::LloydVector<Cluster, Budgeted> clusters_{};
};

/*! Nibble K-Means Context (INT4)
 */
template <typename T, size_t BATCH_COUNT = 32u, bool Budgeted = false>
class NibbleKmeansContext {
 public:
  static constexpr bool kBudgeted = Budgeted;
  using BudgetedContext = NibbleKmeansContext<T, BATCH_COUNT, true>;
  //! constexpr variables
  constexpr static size_t BatchCount = BATCH_COUNT;
  constexpr static bool NeedsSphericalKmc2Weight = false;

  //! Type of values
  using ValueType = typename std::remove_cv<T>::type;
  using StoreType = typename std::make_unsigned<ValueType>::type;

  // Check supporting type
  static_assert(std::is_same<ValueType, int32_t>::value ||
                    std::is_same<ValueType, int64_t>::value,
                "ValueType must be int32_t or int64_t");

  /*! K-Means Context Cluster
   */
  class Cluster {
   public:
    //! Constructor
    Cluster(size_t dim) : accum_(dim, 0.0) {}

    //! Constructor
    Cluster(const Cluster &rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(rhs.accum_) {}

    //! Constructor
    Cluster(Cluster &&rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(std::move(rhs.accum_)) {}

    //! Assignment
    Cluster &operator=(const Cluster &rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = rhs.accum_;
      return *this;
    }

    //! Assignment
    Cluster &operator=(Cluster &&rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = std::move(rhs.accum_);
      return *this;
    }

    //! Append a vector
    void append(const StoreType *vec, size_t dim, float dist) {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      mutex_.lock();
      cost_ += dist;
      count_ += 1;

      const uint8_t *arr = reinterpret_cast<const uint8_t *>(vec);
      dim = (dim >> 1) << 1;
      for (size_t i = 0; i != dim; i += 2) {
        uint8_t val = arr[i >> 1];
        accum_[i] += ((int8_t)(val << 4) >> 4);
        accum_[i + 1] += ((int8_t)(val) >> 4);
      }
      mutex_.unlock();
    }

    //! Retrieve the centroid of vectors
    void centroid(StoreType *out, size_t dim) const {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      uint8_t *arr = reinterpret_cast<uint8_t *>(out);
      dim = (dim >> 1) << 1;
      for (size_t i = 0; i != dim; i += 2) {
        int lo =
            count_ == 0 ? 0 : static_cast<int>(std::round(accum_[i] / count_));
        int hi = count_ == 0
                     ? 0
                     : static_cast<int>(std::round(accum_[i + 1] / count_));
        arr[i >> 1] = (uint8_t)((hi << 4) & 0xf0) | (uint8_t)(lo & 0xf);
      }
    }

    //! Retrieve squared error
    double cost() const {
      return cost_;
    }

    //! Retrieve feature count
    size_t count() const {
      return count_;
    }

   private:
    ailego::SpinMutex mutex_{};
    double cost_{0.0};
    size_t count_{0u};
    ailego::LloydVector<double, Budgeted> accum_{};
  };

  //! operator []
  const Cluster &operator[](size_t i) const {
    return clusters_[i];
  }

  //! operator []
  Cluster &operator[](size_t i) {
    return clusters_[i];
  }

  //! Clear the context
  void clear() {
    clusters_.clear();
  }

  //! Reset the context
  void reset(size_t k_value, size_t dim) {
    clusters_.clear();
    clusters_.reserve(k_value);
    for (size_t i = 0; i < k_value; ++i) clusters_.emplace_back(dim);
  }

  static size_t estimated_bytes(size_t k_value, size_t dim) noexcept {
    return EstimatedKmeansContextBytes<Cluster, Budgeted>(k_value, dim);
  }

  //! Retrieve context of clusters
  const ailego::LloydVector<Cluster, Budgeted> &clusters() const {
    return clusters_;
  }

  //! Compute the distance between matrix and query (batch)
  template <size_t N>
  static void BatchDistance(const StoreType *m, const StoreType *q, size_t dim,
                            float *out) {
    turbo::SquaredEuclideanDistanceMatrix<uint8_t, BatchCount, N>::Compute(
        reinterpret_cast<const uint8_t *>(m),
        reinterpret_cast<const uint8_t *>(q), dim, out);
  }

  //! Compute the distance between matrix and query (single)
  static void Distance(const StoreType *m, const StoreType *q, size_t dim,
                       float *out) {
    turbo::SquaredEuclideanDistanceMatrix<uint8_t, 1, 1>::Compute(
        reinterpret_cast<const uint8_t *>(m),
        reinterpret_cast<const uint8_t *>(q), dim, out);
  }

  //! Transpose a matrix
  static void MatrixTranspose(const StoreType *src, size_t dim,
                              StoreType *dst) {
    ailego::MatrixHelper::Transpose<uint32_t, BatchCount>(src, dim >> 3, dst);
  }

  //! Reverse transpose a matrix
  static void MatrixReverseTranspose(const StoreType *src, size_t dim,
                                     StoreType *dst) {
    ailego::MatrixHelper::ReverseTranspose<uint32_t, BatchCount>(src, dim >> 3,
                                                                 dst);
  }

  //! Compute and do norm2
  static void Norm2(StoreType * /*data*/, size_t /*dim*/, float *norm) {
    *norm = 0;
  }

 private:
  //! Members
  ailego::LloydVector<Cluster, Budgeted> clusters_{};
};

/*! Numerical InnerProduct K-Means Context
 */
template <typename T, size_t BATCH_COUNT = 32u, bool Budgeted = false>
class NumericalInnerProductKmeansContext {
 public:
  static constexpr bool kBudgeted = Budgeted;
  using BudgetedContext =
      NumericalInnerProductKmeansContext<T, BATCH_COUNT, true>;
  //! constexpr variables
  constexpr static size_t BatchCount = BATCH_COUNT;
  constexpr static bool NeedsSphericalKmc2Weight =
      ailego::IsFloatingPoint<typename std::remove_cv<T>::type>::value;

  //! Type of values
  using ValueType = typename std::remove_cv<T>::type;
  using StoreType = typename std::remove_cv<T>::type;

  // Check supporting type
  static_assert(ailego::IsSignedArithmetic<ValueType>::value,
                "ValueType must be signed arithmetic");

  /*! K-Means Context Cluster
   */
  class Cluster {
   public:
    //! Constructor
    Cluster(size_t dim) : accum_(dim, 0.0) {}

    //! Constructor
    Cluster(const Cluster &rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(rhs.accum_) {}

    //! Constructor
    Cluster(Cluster &&rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(std::move(rhs.accum_)) {}

    //! Assignment
    Cluster &operator=(const Cluster &rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = rhs.accum_;
      return *this;
    }

    //! Assignment
    Cluster &operator=(Cluster &&rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = std::move(rhs.accum_);
      return *this;
    }

    //! Append a vector
    void append(const ValueType *vec, size_t dim, float dist) {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      mutex_.lock();
      cost_ += dist;
      count_ += 1;

      for (size_t i = 0; i != dim; ++i) {
        accum_[i] += vec[i];
      }
      mutex_.unlock();
    }

    //! Retrieve the centroid of vectors
    void centroid(ValueType *out, size_t dim) const {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      for (size_t i = 0; i != dim; ++i) {
        out[i] = count_ == 0 ? FloatCast<ValueType>(NAN)
                             : FloatCast<ValueType>(accum_[i] / count_);
      }
    }

    //! Retrieve squared error
    double cost() const {
      return cost_;
    }

    //! Retrieve feature count
    size_t count() const {
      return count_;
    }

   protected:
    //! Convert float type to another type
    template <typename U>
    static auto FloatCast(const double val) ->
        typename std::enable_if<!std::is_integral<U>::value, U>::type {
      return static_cast<U>(val);
    }

    //! Convert float type to another type
    template <typename U>
    static auto FloatCast(const double val) ->
        typename std::enable_if<std::is_integral<U>::value, U>::type {
      return static_cast<U>(std::round(val));
    }

   private:
    ailego::SpinMutex mutex_{};
    double cost_{0.0};
    size_t count_{0u};
    ailego::LloydVector<double, Budgeted> accum_{};
  };

  //! operator []
  const Cluster &operator[](size_t i) const {
    return clusters_[i];
  }

  //! operator []
  Cluster &operator[](size_t i) {
    return clusters_[i];
  }

  //! Clear the context
  void clear() {
    clusters_.clear();
  }

  //! Reset the context
  void reset(size_t k_value, size_t dim) {
    clusters_.clear();
    clusters_.reserve(k_value);
    for (size_t i = 0; i < k_value; ++i) clusters_.emplace_back(dim);
  }

  static size_t estimated_bytes(size_t k_value, size_t dim) noexcept {
    return EstimatedKmeansContextBytes<Cluster, Budgeted>(k_value, dim);
  }

  //! Retrieve context of clusters
  const ailego::LloydVector<Cluster, Budgeted> &clusters() const {
    return clusters_;
  }

  //! Compute the distance between matrix and query (batch)
  template <size_t N>
  static void BatchDistance(const ValueType *m, const ValueType *q, size_t dim,
                            float *out) {
    turbo::MinusInnerProductMatrix<ValueType, BatchCount, N>::Compute(m, q, dim,
                                                                      out);
  }

  //! Compute the distance between matrix and query (single)
  static void Distance(const ValueType *m, const ValueType *q, size_t dim,
                       float *out) {
    turbo::MinusInnerProductMatrix<ValueType, 1, 1>::Compute(m, q, dim, out);
  }

  //! Compute the L2 norm used by spherical K-MC2 initialization
  static float Kmc2Norm(const ValueType *vec, size_t dim) {
    float score;
    Distance(vec, vec, dim, &score);
    return std::sqrt(std::max(-score, 0.0f));
  }

  //! Convert -dot to a non-negative spherical K-MC2 sampling weight
  static float Kmc2Weight(float score, float centroid_norm,
                          float feature_norm) {
    // Spherical centroids are unit vectors during Lloyd iterations. K-MC2
    // benches are raw input vectors, so account for their norm here. This is
    // ||x|| - dot(x, c / ||c||), which reduces to cosine distance when both
    // vectors are normalized.
    if (centroid_norm == 0.0f) {
      return feature_norm;
    }
    return std::max(feature_norm + score / centroid_norm, 0.0f);
  }

  //! Transpose a matrix
  template <typename U>
  static auto MatrixTranspose(const U *src, size_t dim, T *dst) ->
      typename std::enable_if<sizeof(U) >= 2>::type {
    ailego::MatrixHelper::Transpose<U, BatchCount>(src, dim, dst);
  }

  //! Transpose a matrix
  template <typename U>
  static auto MatrixTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) == 1>::type {
    ailego::MatrixHelper::Transpose<uint32_t, BatchCount>(src, dim >> 2, dst);
  }

  //! Reverse transpose a matrix
  template <typename U>
  static auto MatrixReverseTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) >= 2>::type {
    ailego::MatrixHelper::ReverseTranspose<U, BatchCount>(src, dim, dst);
  }

  //! Reverse transpose a matrix
  template <typename U>
  static auto MatrixReverseTranspose(const U *src, size_t dim, U *dst) ->
      typename std::enable_if<sizeof(U) == 1>::type {
    ailego::MatrixHelper::ReverseTranspose<uint32_t, BatchCount>(src, dim >> 2,
                                                                 dst);
  }

  //! Normalize with L2 norm for floating-point values, otherwise do nothing
  static void Norm2(ValueType *data, size_t dim, float *norm) {
    if constexpr (ailego::IsFloatingPoint<ValueType>::value) {
      zvec::turbo::Normalizer<ValueType>::L2(data, dim, norm);
    } else {
      (void)data;
      (void)dim;
      *norm = 0.0f;
    }
  }

 private:
  //! Members
  ailego::LloydVector<Cluster, Budgeted> clusters_{};
};

/*! Nibble InnerProduct K-Means Context (INT4)
 */
template <typename T, size_t BATCH_COUNT = 32u, bool Budgeted = false>
class NibbleInnerProductKmeansContext {
 public:
  static constexpr bool kBudgeted = Budgeted;
  using BudgetedContext = NibbleInnerProductKmeansContext<T, BATCH_COUNT, true>;
  //! constexpr variables
  constexpr static size_t BatchCount = BATCH_COUNT;
  constexpr static bool NeedsSphericalKmc2Weight = false;

  //! Type of values
  using ValueType = typename std::remove_cv<T>::type;
  using StoreType = typename std::make_unsigned<ValueType>::type;

  // Check supporting type
  static_assert(std::is_same<ValueType, int32_t>::value ||
                    std::is_same<ValueType, int64_t>::value,
                "ValueType must be int32_t or int64_t");

  /*! K-Means Context Cluster
   */
  class Cluster {
   public:
    //! Constructor
    Cluster(size_t dim) : accum_(dim, 0.0) {}

    //! Constructor
    Cluster(const Cluster &rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(rhs.accum_) {}

    //! Constructor
    Cluster(Cluster &&rhs)
        : cost_(rhs.cost_), count_(rhs.count_), accum_(std::move(rhs.accum_)) {}

    //! Assignment
    Cluster &operator=(const Cluster &rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = rhs.accum_;
      return *this;
    }

    //! Assignment
    Cluster &operator=(Cluster &&rhs) {
      cost_ = rhs.cost_;
      count_ = rhs.count_;
      accum_ = std::move(rhs.accum_);
      return *this;
    }

    //! Append a vector
    void append(const StoreType *vec, size_t dim, float dist) {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      mutex_.lock();
      cost_ += dist;
      count_ += 1;

      const uint8_t *arr = reinterpret_cast<const uint8_t *>(vec);
      dim = (dim >> 1) << 1;
      for (size_t i = 0; i != dim; i += 2) {
        uint8_t val = arr[i >> 1];
        accum_[i] += ((int8_t)(val << 4) >> 4);
        accum_[i + 1] += ((int8_t)(val) >> 4);
      }
      mutex_.unlock();
    }

    //! Retrieve the centroid of vectors
    void centroid(StoreType *out, size_t dim) const {
      ailego_check_with(dim == accum_.size(), "Unmatched dimension");

      uint8_t *arr = reinterpret_cast<uint8_t *>(out);
      dim = (dim >> 1) << 1;
      for (size_t i = 0; i != dim; i += 2) {
        int lo =
            count_ == 0 ? 0 : static_cast<int>(std::round(accum_[i] / count_));
        int hi = count_ == 0
                     ? 0
                     : static_cast<int>(std::round(accum_[i + 1] / count_));
        arr[i >> 1] = (uint8_t)((hi << 4) & 0xf0) | (uint8_t)(lo & 0xf);
      }
    }

    //! Retrieve squared error
    double cost() const {
      return cost_;
    }

    //! Retrieve feature count
    size_t count() const {
      return count_;
    }

   private:
    ailego::SpinMutex mutex_{};
    double cost_{0.0};
    size_t count_{0u};
    ailego::LloydVector<double, Budgeted> accum_{};
  };

  //! operator []
  const Cluster &operator[](size_t i) const {
    return clusters_[i];
  }

  //! operator []
  Cluster &operator[](size_t i) {
    return clusters_[i];
  }

  //! Clear the context
  void clear() {
    clusters_.clear();
  }

  //! Reset the context
  void reset(size_t k_value, size_t dim) {
    clusters_.clear();
    clusters_.reserve(k_value);
    for (size_t i = 0; i < k_value; ++i) clusters_.emplace_back(dim);
  }

  static size_t estimated_bytes(size_t k_value, size_t dim) noexcept {
    return EstimatedKmeansContextBytes<Cluster, Budgeted>(k_value, dim);
  }

  //! Retrieve context of clusters
  const ailego::LloydVector<Cluster, Budgeted> &clusters() const {
    return clusters_;
  }

  //! Compute the distance between matrix and query (batch)
  template <size_t N>
  static void BatchDistance(const StoreType *m, const StoreType *q, size_t dim,
                            float *out) {
    turbo::MinusInnerProductMatrix<uint8_t, BatchCount, N>::Compute(
        reinterpret_cast<const uint8_t *>(m),
        reinterpret_cast<const uint8_t *>(q), dim, out);
  }

  //! Compute the distance between matrix and query (single)
  static void Distance(const StoreType *m, const StoreType *q, size_t dim,
                       float *out) {
    turbo::MinusInnerProductMatrix<uint8_t, 1, 1>::Compute(
        reinterpret_cast<const uint8_t *>(m),
        reinterpret_cast<const uint8_t *>(q), dim, out);
  }

  //! Transpose a matrix
  static void MatrixTranspose(const StoreType *src, size_t dim,
                              StoreType *dst) {
    ailego::MatrixHelper::Transpose<uint32_t, BatchCount>(src, dim >> 3, dst);
  }

  //! Reverse transpose a matrix
  static void MatrixReverseTranspose(const StoreType *src, size_t dim,
                                     StoreType *dst) {
    ailego::MatrixHelper::ReverseTranspose<uint32_t, BatchCount>(src, dim >> 3,
                                                                 dst);
  }

  //! Compute Norm2
  static void Norm2(StoreType * /*data*/, size_t /*dim*/, float *norm) {
    *norm = 0;
  }

 private:
  //! Members
  ailego::LloydVector<Cluster, Budgeted> clusters_{};
};

/*! Numerical K-Means cluster algorithm
 */
template <typename T, typename TPool,
          typename TContext = NumericalKmeansContext<T>>
using NumericalKmeans =
    ailego::LloydCluster<T, TPool, TContext, ailego::NumericalVectorArray<T>>;

/*! Nibble K-Means cluster algorithm
 */
template <typename T, typename TPool,
          typename TContext = NibbleKmeansContext<T>>
using NibbleKmeans =
    ailego::LloydCluster<T, TPool, TContext, ailego::NibbleVectorArray<T>>;

/*! Numerical K-Means cluster algorithm
 */
template <typename T, typename TPool,
          typename TContext = NumericalInnerProductKmeansContext<T>>
using NumericalInnerProductKmeans =
    ailego::LloydCluster<T, TPool, TContext, ailego::NumericalVectorArray<T>>;

/*! Nibble K-Means cluster algorithm
 */
template <typename T, typename TPool,
          typename TContext = NibbleInnerProductKmeansContext<T>>
using NibbleInnerProductKmeans =
    ailego::LloydCluster<T, TPool, TContext, ailego::NibbleVectorArray<T>>;

}  // namespace turbo
}  // namespace zvec
