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
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <ailego/parallel/lock.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/ailego/utility/type_helper.h>

namespace zvec {
namespace ailego {

enum class LloydStatus {
  kOk,
  kCentroidMismatch,
  kNoMemory,
  kStorageError,
  kError
};

// A complete transposed batch is the unit of storage. The owner keeps the
// original storage error so the caller can return it without a core dependency.
class LloydClusterMatrixStorage {
 public:
  virtual ~LloydClusterMatrixStorage() = default;
  virtual int read(size_t offset, void *out, size_t bytes) const = 0;
  virtual int write(size_t offset, const void *data, size_t bytes) = 0;
};

template <class T, bool Budgeted>
using LloydVector =
    std::conditional_t<Budgeted, BudgetedVector<T>, std::vector<T>>;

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

  bool ok() const {
    return status_.load() == LloydStatus::kOk;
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
    const auto &cache = owner->feature_cache();
    auto *centroids = owner->mutable_centroids();

    typename OwnerType::Batch batch(cache.dimension());
    size_t m = owner->feature_matrix_count();
    size_t n = m + cache.count();
    size_t k = owner->k_value();
    std::mt19937 mt((std::random_device())());

    centroids->reset(cache.dimension());
    centroids->reserve(k);

    for (size_t i = 0; k > 0 && i < n; ++i) {
      if (mt() % (n - i) >= k) {
        continue;
      }
      if (!owner->append_sample(i, batch, centroids)) return;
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
  using BudgetedCluster =
      LloydCluster<T, TPool, typename TContext::BudgetedContext,
                   typename TContainer::template WithBuffer<BudgetedString>>;
  static constexpr bool kBudgeted = TContext::kBudgeted;
  template <class U>
  using Vector = LloydVector<U, kBudgeted>;

  template <class Container>
  struct BatchStorage {
    explicit BatchStorage(size_t dim) : block(dim), rows(dim) {}
    Container block;
    Container rows;
    size_t sampled_batch{std::numeric_limits<size_t>::max()};
  };

  using Batch = BatchStorage<ContainerType>;
  using OptionalContainerType =
      typename ContainerType::template WithBuffer<OptionalBudgetedString>;
  using OptionalBatch = BatchStorage<OptionalContainerType>;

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

  static constexpr size_t full_batch_rows(size_t rows) {
    return rows - rows % BatchCount;
  }

  // A known input size fixes the boundary between transposed batches and
  // the resident tail, independently of where the batches are stored.
  void prepare_features(
      size_t rows, std::shared_ptr<LloydClusterMatrixStorage> storage = {}) {
    ailego_assert_with(!feature_matrix_count() && feature_cache_.empty(),
                       "Cannot replace a populated training matrix");
    input_rows_ = rows;
    storage_ = std::move(storage);
    if (storage_) {
      writer_.reset(feature_cache_.dimension());
    } else {
      feature_matrix_.reserve(full_batch_rows(rows));
    }
  }

  //! Append a feature
  void append(const StoreType *arr, size_t dim) {
    if (matrix_status()) return;
    // Allocate staging on the first input row. Reuse it for every full
    // batch without overlapping the old and new allocations during growth.
    if (input_rows_ && feature_cache_.empty() && !feature_matrix_count()) {
      feature_cache_.reserve(std::min(input_rows_, BatchCount));
    }
    feature_cache_.append(arr, dim);
    if (feature_cache_.count() != BatchCount) return;

    auto &output = storage_ ? writer_ : feature_matrix_;
    const size_t pos = storage_ ? 0 : output.count();
    output.resize(pos + BatchCount);
    ContextType::MatrixTranspose(feature_cache_.data(), dim, output[pos]);
    if (storage_) {
      const size_t bytes = writer_.bytes();
      if (int ret =
              storage_->write(stored_batches_ * bytes, writer_.data(), bytes)) {
        record_matrix_error(ret);
        return;
      }
      ++stored_batches_;
    }

    // Retire staging before allocating the tail, seeds or sampling scratch.
    if (input_rows_ && feature_matrix_count() == full_batch_rows(input_rows_)) {
      release_buffer(feature_cache_);
      if (storage_) release_buffer(writer_);
      feature_cache_.reserve(input_rows_ % BatchCount);
    } else {
      feature_cache_.clear();
    }
  }

  //! Reset cluster
  void reset(size_t k, size_t dim) {
    k_value_ = k;
    if constexpr (kBudgeted) {
      release_buffer(feature_cache_);
      release_buffer(feature_matrix_);
    }
    if (storage_) release_buffer(writer_);
    feature_cache_.reset(dim);
    feature_matrix_.reset(dim);
    storage_.reset();
    input_rows_ = 0;
    stored_batches_ = 0;
    matrix_error_ = 0;
    centroids_.reset(dim);
    centroids_matrix_.reset(dim);
    context_.clear();
  }

  //! Reset cluster
  void reset(size_t k, size_t dim, bool spherical) {
    reset(k, dim);
    spherical_ = spherical;
  }

  //! Initialize centroids
  template <typename G = RandomCentroidsGenerator<LloydCluster, ThreadPoolType>>
  [[nodiscard]] LloydStatus init_centroids(ThreadPoolType &pool,
                                           const G &g = G()) {
    if (matrix_status()) return LloydStatus::kStorageError;
    auto status = RunLloyd([&] { return g(this, pool); });
    if (status == LloydStatus::kOk && matrix_status())
      status = LloydStatus::kStorageError;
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
    if (matrix_status()) return LloydStatus::kStorageError;
    if (centroids_.empty()) {
      auto status = init_centroids(pool);
      if (status != LloydStatus::kOk) return status;
    }
    if (centroids_.count() != k_value_) {
      return LloydStatus::kCentroidMismatch;
    }
    context_.reset(centroids_.count(), centroids_.dimension());

    size_t count = centroids_.count() / BatchCount * BatchCount;
    if constexpr (kBudgeted) centroids_matrix_.reserve(centroids_.count());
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

    auto status = process_batches(
        pool, true,
        [&](size_t, const StoreType *block, auto &batch) {
          cluster_matrix_features(block, batch.rows);
        },
        [&] { cluster_cache_features(); });
    if (status != LloydStatus::kOk) return status;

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

  // After the last round only centroids and cluster statistics are needed.
  void release_training_matrices() {
    release_buffer(feature_cache_);
    release_buffer(feature_matrix_);
    release_buffer(centroids_matrix_);
    storage_.reset();
    input_rows_ = 0;
    stored_batches_ = 0;
  }

  //! Capacity hint for callers appending an unspecified number of rows.
  void feature_matrix_reserve(size_t count) {
    feature_matrix_.reserve(count);
  }

  size_t feature_matrix_count() const {
    return storage_ ? stored_batches_ * BatchCount : feature_matrix_.count();
  }

  int matrix_status() const {
    return matrix_error_.load();
  }

  bool append_sample(size_t row, Batch &batch, ContainerType *out) const {
    size_t full = feature_matrix_count();
    const size_t dim = feature_cache_.dimension();
    if (row >= full) {
      out->append(feature_cache_[row - full], dim);
    } else {
      // Uniform samples arrive in row order. Reuse both the page read and
      // the reverse transpose for consecutive samples from the same batch.
      const size_t index = row / BatchCount;
      if (batch.sampled_batch != index) {
        const auto *block = read_batch(index, batch);
        if (!block) return false;
        batch.rows.resize(BatchCount);
        ContextType::MatrixReverseTranspose(block, dim, batch.rows.data());
        batch.sampled_batch = index;
      }
      out->append(batch.rows[row % BatchCount], dim);
    }
    return true;
  }

  // Lloyd assignment and AF-KMC2 scoring share the same admission rule.
  // Acquire complete batches before submission. An optional lane can fail
  // without losing an already admitted lane or charging any storage twice.
  template <class Pool, class Matrix, class Tail>
  [[nodiscard]] LloydStatus process_batches(Pool &pool, bool reverse,
                                            Matrix matrix, Tail tail) const {
    const size_t n = feature_matrix_count() / BatchCount;
    const size_t dim = feature_cache_.dimension();
    if (n && !pool.count()) return LloydStatus::kError;
    LloydTasks tasks(pool);
    auto run = [&](auto &batch, size_t first, size_t end, size_t step) {
      for (size_t i = first; i < end && tasks.ok(); i += step) {
        const auto *block = read_batch(i, batch);
        if (!block) return LloydStatus::kStorageError;
        matrix(i * BatchCount, block, batch);
      }
      return LloydStatus::kOk;
    };
    if constexpr (kBudgeted) {
      if (!n) {
        if (!feature_cache_.empty()) tasks.submit(tail);
        return tasks.wait();
      }
      auto &budget = MemoryLimitPool::get_instance();
      const size_t limit = std::min<size_t>(n, pool.count());
      auto prepare = [&](auto &batch) {
        if (storage_) batch.block.resize(BatchCount);
        if (reverse) batch.rows.resize(BatchCount);
      };
      // Always attempt the first lane with normal reclamation.
      Batch primary(dim);
      try {
        prepare(primary);
      } catch (const std::bad_alloc &) {
        return LloydStatus::kNoMemory;
      }
      // Extra lanes allocate non-blockingly so they never wait behind the
      // not-yet-submitted primary lane or evict active pages. Keep container
      // construction inside the fallback guard because MSVC's std::list
      // allocates a sentinel node even when empty.
      std::optional<
          std::list<OptionalBatch, OptionalBudgetedAllocator<OptionalBatch>>>
          extra_lanes;
      for (size_t i = 1; i < limit; ++i) {
        if (storage_ && budget.capacity()) {
          const size_t room = budget.prefetch_available();
          const size_t bytes = primary.block.bytes() + primary.rows.bytes();
          if (bytes > room ||
              (room - bytes) / (i + 1) < MemoryLimitPool::page_buffer_size())
            break;
        }
        try {
          OptionalBatch batch(dim);
          prepare(batch);
          if (!extra_lanes) extra_lanes.emplace();
          extra_lanes->emplace_back(std::move(batch));
        } catch (const std::bad_alloc &) {
          if (extra_lanes && extra_lanes->empty()) extra_lanes.reset();
          break;
        }
      }
      const size_t lane_count = 1 + (extra_lanes ? extra_lanes->size() : 0);
      tasks.submit([&] { return run(primary, 0, n, lane_count); });
      if (extra_lanes) {
        size_t i = 1;
        for (auto &batch : *extra_lanes) {
          tasks.submit(
              [&, first = i++] { return run(batch, first, n, lane_count); });
        }
      }
      if (!feature_cache_.empty()) tasks.submit(tail);
      return tasks.wait();
    } else if (n) {
      // Preserve the existing task partition and worker-local allocations.
      const size_t c = std::max<size_t>(n / pool.count() / 2u, 1u);
      for (size_t i = 0; i < n;) {
        size_t end = i + (i + c <= n ? c : 1);
        tasks.submit([&, i, end] {
          Batch batch(dim);
          return run(batch, i, end, 1);
        });
        i = end;
      }
    }
    if (!feature_cache_.empty()) tasks.submit(tail);
    return tasks.wait();
  }

 private:
  void record_matrix_error(int ret) const {
    int expected = 0;
    matrix_error_.compare_exchange_strong(expected, ret);
  }

  template <class BatchType>
  const StoreType *read_batch(size_t i, BatchType &batch) const {
    if (!storage_) return feature_matrix_[i * BatchCount];
    if (matrix_status()) return nullptr;
    batch.block.resize(BatchCount);
    const size_t bytes = batch.block.bytes();
    if (int ret = storage_->read(i * bytes, batch.block.data(), bytes)) {
      record_matrix_error(ret);
      return nullptr;
    }
    return batch.block.data();
  }

  static void release_buffer(ContainerType &buffer) {
    // Move-assigning an empty string can retain the old allocation in
    // libstdc++. Swap it into a temporary so capacity is released here.
    ContainerType empty(buffer.dimension());
    std::swap(buffer, empty);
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
  template <class Rows>
  void cluster_matrix_features(const StoreType *block, Rows &rows) {
    std::array<float, BatchCount * BatchCount> scores;
    auto comp = [](float i, float j) {
      if (std::isnan(i)) return false;
      if (std::isnan(j)) return true;

      return i < j;
    };

    std::array<float, BatchCount> nearest_scores;
    std::array<size_t, BatchCount> nearest_indexes;

    rows.resize(BatchCount);
    size_t count = centroids_matrix_.count() / BatchCount * BatchCount;
    std::fill(nearest_indexes.data(), nearest_indexes.data() + BatchCount, 0);
    std::fill(nearest_scores.data(), nearest_scores.data() + BatchCount,
              std::numeric_limits<float>::max());

    for (size_t j = 0; j != count; j += BatchCount) {
      ContextType::template BatchDistance<BatchCount>(
          centroids_matrix_[j], block, centroids_matrix_.dimension(),
          scores.data());

      for (size_t k = 0; k < BatchCount; ++k) {
        const float *start = &scores[k * BatchCount];
        const float *result = std::min_element(start, start + BatchCount, comp);
        if (*result < nearest_scores[k]) {
          nearest_scores[k] = *result;
          nearest_indexes[k] = j + (result - start);
        }
      }
    }  // end of for

    for (size_t j = count, total = centroids_matrix_.count(); j != total; ++j) {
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
      context_[nearest_indexes[k]].append(rows[k], feature_matrix_.dimension(),
                                          nearest_scores[k]);
    }
  }

 private:
  std::shared_ptr<LloydClusterMatrixStorage> storage_;
  ContainerType writer_{};
  size_t input_rows_{0};
  size_t stored_batches_{0};
  mutable std::atomic<int> matrix_error_{0};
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
