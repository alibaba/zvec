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
#include <array>
#include <atomic>
#include <functional>
#include <new>
#include <random>
#include <type_traits>
#include <utility>
#include <ailego/parallel/lock.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/type_helper.h>

namespace zvec {
namespace ailego {

enum class LloydStatus { kOk, kCentroidMismatch, kNoMemory, kError };

template <class Fn>
[[nodiscard]] LloydStatus RunLloyd(Fn &&fn) noexcept {
  try {
    if constexpr (std::is_void_v<std::invoke_result_t<Fn>>) {
      fn();
      return LloydStatus::kOk;
    } else {
      return fn();
    }
  } catch (const std::bad_alloc &) {
    return LloydStatus::kNoMemory;
  } catch (...) {
    return LloydStatus::kError;
  }
}

// One group per Lloyd round or KMC2 initialization. Keep the first failure
// from either side of the queue and drain submitted work before consuming
// results or releasing the buffers referenced by the tasks.
template <class Pool>
class LloydTasks {
 public:
  explicit LloydTasks(Pool &pool) : group_(pool.make_group()) {
    if (!group_) status_ = LloydStatus::kError;
  }

  template <class Fn, class... Args>
  void submit(Fn fn, Args... args) {
    if (status_.load() != LloydStatus::kOk) return;
    record(RunLloyd([&] {
      group_->submit(Closure::New([this, fn, args...] {
        if (status_.load() == LloydStatus::kOk) {
          record(RunLloyd([&] { return std::invoke(fn, args...); }));
        }
      }));
    }));
  }

  [[nodiscard]] LloydStatus wait() {
    if (group_) group_->wait_finish();
    return status_.load();
  }

 private:
  void record(LloydStatus status) {
    if (status == LloydStatus::kOk) return;
    LloydStatus expected = LloydStatus::kOk;
    status_.compare_exchange_strong(expected, status);
  }

  decltype(std::declval<Pool &>().make_group()) group_;
  std::atomic<LloydStatus> status_{LloydStatus::kOk};
};

/*! Random Centroids Generator
 */
template <typename T, typename TPool>
struct RandomCentroidsGenerator {
  //! Type of values
  using OwnerType = typename std::decay<T>::type;
  using ContainerType = typename OwnerType::ContainerType;
  using ContextType = typename OwnerType::ContextType;
  using ThreadPoolType = TPool;

  //! constexpr variables
  constexpr static size_t BatchCount = OwnerType::BatchCount;

  //! Generate centroids
  void operator()(OwnerType *owner, ThreadPoolType &) const {
    const auto &matrix = owner->feature_matrix();
    const auto &cache = owner->feature_cache();
    auto *centroids = owner->mutable_centroids();

    ContainerType rows(cache.dimension());
    size_t m = matrix.count();
    size_t n = m + cache.count();
    size_t k = owner->k_value();
    std::mt19937 mt((std::random_device())());

    rows.resize(BatchCount);
    centroids->reset(cache.dimension());
    centroids->reserve(k);

    for (size_t i = 0; k > 0 && i < n; ++i) {
      if (mt() % (n - i) >= k) {
        continue;
      }
      // Selected a feature
      if (i < m) {
        ContextType::MatrixReverseTranspose(matrix[i / BatchCount * BatchCount],
                                            matrix.dimension(), rows.data());
        centroids->append(rows[i & (BatchCount - 1u)], matrix.dimension());
      } else {
        centroids->append(cache[i - m], cache.dimension());
      }
      --k;
    }
  }
};

/*! Lloyd's algorithm cluster
 */
template <typename T, typename TPool, typename TContext, typename TContainer>
class LloydCluster {
 public:
  //! constexpr variables
  constexpr static size_t BatchCount = TContext::BatchCount;

  //! Type of values
  using ThreadPoolType = TPool;
  using ContainerType = TContainer;
  using ContextType = TContext;
  using ValueType = typename TContext::ValueType;
  using StoreType = typename TContext::StoreType;

  //! Constructor
  LloydCluster(size_t k, size_t dim)
      : k_value_(k),
        feature_cache_(dim),
        feature_matrix_(dim),
        centroids_matrix_(dim),
        centroids_(dim) {}

  //! Constructor
  LloydCluster(size_t k, size_t dim, bool spherical)
      : k_value_(k),
        feature_cache_(dim),
        feature_matrix_(dim),
        centroids_matrix_(dim),
        centroids_(dim),
        spherical_{spherical} {}

  //! Constructor
  LloydCluster() = default;

  //! Destructor
  ~LloydCluster() = default;

  //! Append a feature
  void append(const StoreType *arr, size_t dim) {
    feature_cache_.append(arr, dim);

    if (feature_cache_.count() == BatchCount) {
      size_t pos = feature_matrix_.count();
      feature_matrix_.resize(pos + BatchCount);
      ContextType::MatrixTranspose(feature_cache_.data(), dim,
                                   feature_matrix_[pos]);
      feature_cache_.clear();
    }
  }

  //! Reset cluster
  void reset(size_t k, size_t dim) {
    k_value_ = k;
    feature_cache_.reset(dim);
    feature_matrix_.reset(dim);
    centroids_.reset(dim);
    centroids_matrix_.reset(dim);
    context_.clear();
  }

  //! Reset cluster
  void reset(size_t k, size_t dim, bool spherical) {
    k_value_ = k;
    feature_cache_.reset(dim);
    feature_matrix_.reset(dim);
    centroids_.reset(dim);
    centroids_matrix_.reset(dim);
    context_.clear();
    spherical_ = spherical;
  }

  //! Initialize centroids
  template <typename G = RandomCentroidsGenerator<LloydCluster, ThreadPoolType>>
  [[nodiscard]] LloydStatus init_centroids(ThreadPoolType &pool,
                                           const G &g = G()) {
    auto status = RunLloyd([&] { return g(this, pool); });
    if (status != LloydStatus::kOk) {
      centroids_.clear();
      return status;
    }
    return centroids_.count() == k_value_ ? LloydStatus::kOk
                                          : LloydStatus::kCentroidMismatch;
  }

  //! Cluster one time. Do not update the centroids or cost on worker failure.
  template <typename ThreadPoolType>
  [[nodiscard]] LloydStatus cluster_once(ThreadPoolType &pool, double *cost) {
    return RunLloyd([&] { return cluster_once_impl(pool, cost); });
  }

 private:
  template <typename ThreadPoolType>
  LloydStatus cluster_once_impl(ThreadPoolType &pool, double *cost) {
    if (centroids_.empty()) {
      auto status = init_centroids(pool);
      if (status != LloydStatus::kOk) return status;
    }
    if (centroids_.count() != k_value_) {
      return LloydStatus::kCentroidMismatch;
    }
    context_.reset(centroids_.count(), centroids_.dimension());

    size_t count = centroids_.count() / BatchCount * BatchCount;
    centroids_matrix_.resize(count);
    for (size_t i = 0; i != count; i += BatchCount) {
      ContextType::MatrixTranspose(centroids_[i], centroids_.dimension(),
                                   centroids_matrix_[i]);
    }
    size_t remain = static_cast<uint32_t>(centroids_.count() - count);
    if (remain > 0) {
      centroids_matrix_.append(centroids_[count], centroids_.dimension(),
                               remain);
    }

    // Using thread pool
    LloydTasks tasks(pool);
    if (!feature_matrix_.empty()) {
      size_t n = feature_matrix_.count() / BatchCount;
      size_t c = std::max<size_t>(n / pool.count() / 2u, 1u);
      size_t m = n / c * c;

      for (size_t i = 0; i != m; i += c) {
        tasks.submit(&LloydCluster::cluster_matrix_features, this, i, i + c);
      }
      for (size_t i = m; i != n; i += 1) {
        tasks.submit(&LloydCluster::cluster_matrix_features, this, i, i + 1);
      }
    }
    if (!feature_cache_.empty()) {
      tasks.submit(&LloydCluster::cluster_cache_features, this);
    }
    if (auto status = tasks.wait(); status != LloydStatus::kOk) return status;

    *cost = 0.0;
    for (size_t i = 0, n = centroids_.count(); i != n; ++i) {
      const auto &item = context_[i];
      item.centroid(centroids_[i], centroids_.dimension());
      *cost += item.cost();
    }

    if (spherical_) {
      for (size_t i = 0, n = centroids_.count(); i != n; ++i) {
        float norm = 0.0f;
        ContextType::Norm2(centroids_[i], centroids_.dimension(), &norm);
      }
    }

    return LloydStatus::kOk;
  }

 public:
  //! Retrieve the controids
  ContainerType *mutable_centroids() {
    return &centroids_;
  }

  //! Retrieve the controids
  const ContainerType &centroids() const {
    return centroids_;
  }

  //! Retrieve the K value
  size_t k_value() const {
    return k_value_;
  }

  //! Retrieve spherical option
  bool spherical() const {
    return spherical_;
  }

  //! Retrieve context
  const ContextType &context() const {
    return context_;
  }

  //! Retrieve the feature cache
  const ContainerType &feature_cache() const {
    return feature_cache_;
  }

  //! Retrieve the feature matrix
  const ContainerType &feature_matrix() const {
    return feature_matrix_;
  }

  //! Reserve the feature matrix
  void feature_matrix_reserve(size_t count) {
    feature_matrix_.reserve(count);
  }

 protected:
  //! Cluster the cache features
  void cluster_cache_features() {
    std::array<float, BatchCount> scores;

    for (size_t i = 0, n = feature_cache_.count(); i != n; ++i) {
      size_t count = centroids_matrix_.count() / BatchCount * BatchCount;
      const StoreType *feature = feature_cache_[i];
      float nearest_score = std::numeric_limits<float>::max();
      size_t nearest_index = 0;

      for (size_t j = 0; j != count; j += BatchCount) {
        ContextType::template BatchDistance<1>(centroids_matrix_[j], feature,
                                               centroids_matrix_.dimension(),
                                               scores.data());

        for (size_t k = 0; k < BatchCount; ++k) {
          if (scores[k] < nearest_score) {
            nearest_score = scores[k];
            nearest_index = j + k;
          }
        }
      }  // end of for

      for (size_t j = count, total = centroids_matrix_.count(); j != total;
           ++j) {
        ContextType::Distance(centroids_matrix_[j], feature,
                              centroids_matrix_.dimension(), scores.data());

        if (scores[0] < nearest_score) {
          nearest_score = scores[0];
          nearest_index = j;
        }
      }
      context_[nearest_index].append(feature, feature_cache_.dimension(),
                                     nearest_score);
    }  // end of for
  }

  //! Cluster the matrix features
  void cluster_matrix_features(size_t first, size_t last) {
    std::array<float, BatchCount * BatchCount> scores;
    ContainerType rows(centroids_matrix_.dimension());

    auto comp = [](float i, float j) {
      if (std::isnan(i)) return false;
      if (std::isnan(j)) return true;

      return i < j;
    };

    std::array<float, BatchCount> nearest_scores;
    std::array<size_t, BatchCount> nearest_indexes;

    rows.resize(BatchCount);
    for (size_t i = first * BatchCount; i != last * BatchCount;
         i += BatchCount) {
      size_t count = centroids_matrix_.count() / BatchCount * BatchCount;
      const StoreType *block = feature_matrix_[i];

      std::fill(nearest_indexes.data(), nearest_indexes.data() + BatchCount, 0);
      std::fill(nearest_scores.data(), nearest_scores.data() + BatchCount,
                std::numeric_limits<float>::max());

      for (size_t j = 0; j != count; j += BatchCount) {
        ContextType::template BatchDistance<BatchCount>(
            centroids_matrix_[j], block, centroids_matrix_.dimension(),
            scores.data());

        for (size_t k = 0; k < BatchCount; ++k) {
          const float *start = &scores[k * BatchCount];
          const float *result =
              std::min_element(start, start + BatchCount, comp);
          if (*result < nearest_scores[k]) {
            nearest_scores[k] = *result;
            nearest_indexes[k] = j + (result - start);
          }
        }
      }  // end of for

      for (size_t j = count, total = centroids_matrix_.count(); j != total;
           ++j) {
        ContextType::template BatchDistance<1>(block, centroids_matrix_[j],
                                               centroids_matrix_.dimension(),
                                               scores.data());

        for (size_t k = 0; k < BatchCount; ++k) {
          float score = scores[k];
          if (score < nearest_scores[k]) {
            nearest_scores[k] = score;
            nearest_indexes[k] = j;
          }
        }
      }  // end of for

      ContextType::MatrixReverseTranspose(block, feature_matrix_.dimension(),
                                          rows.data());
      for (size_t k = 0; k < BatchCount; ++k) {
        context_[nearest_indexes[k]].append(
            rows[k], feature_matrix_.dimension(), nearest_scores[k]);
      }
    }  // end of for
  }

 private:
  //! Members
  size_t k_value_{0u};
  ContainerType feature_cache_{};
  ContainerType feature_matrix_{};
  ContainerType centroids_matrix_{};
  ContainerType centroids_{};
  ContextType context_{};
  bool spherical_{false};
};

}  // namespace ailego
}  // namespace zvec
