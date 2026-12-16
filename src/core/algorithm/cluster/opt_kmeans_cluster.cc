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
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <type_traits>
#include <ailego/container/reservoir.h>
#include <turbo/algorithm/kmeans.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "metric/metric_params.h"
#include "quantizer/record_quantizer.h"
#include "utility/budgeted_input_policy.h"
#include "utility/lloyd_status.h"
#include "utility/ordinal_access_holder.h"
#include "utility/temporary_buffer_storage.h"
#include "cluster_params.h"
#include "holder_cluster.h"
#include "turbo_kmeans_context.h"
#include "workspace_cluster.h"

namespace zvec {
namespace core {

/*! Optimize K-Means cluster algorithm
 */
class OptKmeansAlgorithm : public WorkspaceCluster {
 public:
  //! Constructor
  OptKmeansAlgorithm() = default;

  //! Destructor
  ~OptKmeansAlgorithm() override = default;

  //! Initialize Cluster
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Mount features
  int mount(IndexFeatures::Pointer feats) override;

  //! Suggest dividing to K clusters
  void suggest(uint32_t k) override;

  //! Classify
  int classify(IndexThreads::Pointer threads,
               IndexCluster::CentroidList &cents) override;

  //! Label
  int label(IndexThreads::Pointer threads,
            const IndexCluster::CentroidList &cents,
            std::vector<uint32_t> *out) override;

  //! Cluster
  int cluster_with_workspace(IndexThreads::Pointer threads, CentroidList &cents,
                             ailego::MemoryReservation &memory) override {
    return cluster_impl(std::move(threads), nullptr, cents, memory);
  }

  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     IndexCluster::CentroidList &cents);

  //! Cleanup Cluster
  int cleanup() override;

  //! Reset Cluster
  int reset() override;

  //! Update Cluster
  int update(const ailego::Params &params) override;

 protected:
  virtual int cluster_impl(IndexThreads::Pointer threads,
                           IndexHolder::Pointer holder, CentroidList &cents,
                           ailego::MemoryReservation &memory) = 0;

  int check_dimension() const;

  size_t cluster_dimension() const {
    return record_dimension_ ? record_dimension_ : meta_.dimension();
  }

  template <typename T, typename Alloc>
  const T *training_feature(const void *data,
                            std::vector<T, Alloc> &scratch) const {
    if constexpr (std::is_same_v<T, float>) {
      if (record_dimension_) {
        scratch.resize(record_dimension_);
        RecordQuantizer::unquantize_record(data, record_dimension_,
                                           meta_.data_type(), scratch.data());
        return scratch.data();
      }
    }
    if (reinterpret_cast<uintptr_t>(data) % alignof(T) != 0) {
      const size_t bytes = meta_.element_size();
      scratch.resize(bytes / sizeof(T) + (bytes % sizeof(T) != 0));
      std::memcpy(scratch.data(), data, bytes);
      return scratch.data();
    }
    return static_cast<const T *>(data);
  }

  template <typename T, class Zero>
  void set_centroid_feature(const T *data, IndexCluster::Centroid &centroid,
                            size_t bytes, Zero &zero) {
    if constexpr (std::is_same_v<T, float>) {
      if (record_dimension_) {
        // Lloyd stores NaNs for empty clusters. Retained empty lists still
        // need a valid record for centroid search.
        if (centroid.follows() == 0) {
          zero.resize(record_dimension_);
          data = zero.data();
        }
        std::string &record = *centroid.mutable_buffer();
        record.resize(bytes);
        RecordQuantizer::quantize_record(data, record_dimension_,
                                         meta_.data_type(), record_euclidean_,
                                         record.data());
        if (record_cosine_) {
          const float norm = 1.0f;
          std::memcpy(record.data() + record.size() - sizeof(norm), &norm,
                      sizeof(norm));
        }
        return;
      }
    }
    centroid.mutable_buffer()->assign(reinterpret_cast<const char *>(data),
                                      bytes);
  }

  class TrainingMatrix final : public ailego::LloydClusterMatrixStorage {
   public:
    explicit TrainingMatrix(TemporaryBufferStorage::Pointer storage)
        : storage_(std::move(storage)) {}

    int read(size_t offset, void *out, size_t bytes) const override {
      return storage_->read(offset, out, bytes);
    }

    int write(size_t offset, const void *data, size_t bytes) override {
      return storage_->write(offset, data, bytes);
    }

   private:
    TemporaryBufferStorage::Pointer storage_;
  };

  // Consume each input before advancing its iterator. The optional backing
  // stores exactly the same transposed matrix without retaining it on the heap.
  template <typename Algorithm>
  int load_features(Algorithm &algorithm, const IndexHolder::Pointer &holder,
                    bool seeded) {
    using StoreType = typename Algorithm::StoreType;
    const size_t count = holder ? holder->count() : features_->count();
    const size_t dimensions = cluster_dimension();
    if (dimensions > std::numeric_limits<size_t>::max() / sizeof(double))
      return IndexError_Overflow;
    const size_t bytes = record_dimension_ ? dimensions * sizeof(float)
                                           : IndexMeta::ElementSizeof(
                                                 meta_.data_type(), dimensions);
    if (bytes == 0 || count > std::numeric_limits<size_t>::max() / bytes) {
      return IndexError_InvalidArgument;
    }
    TemporaryBufferStorage::Pointer storage;
    if constexpr (Algorithm::kBudgeted) {
      const size_t full_rows = Algorithm::full_batch_rows(count);
      const size_t matrix_bytes = full_rows * bytes;
      const auto &pool = ailego::MemoryLimitPool::get_instance();
      const bool pool_active = pool.capacity() != 0;
      bool page_matrix = !buffered_storage_path_.empty();
      if (!page_matrix && pool_active && matrix_bytes != 0) {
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
        const size_t batch_bytes = Algorithm::BatchCount * bytes;
        const size_t tail_bytes = (count - full_rows) * bytes;
        const size_t k = algorithm.k_value();
        const size_t matrix_alloc =
            ailego::BudgetedStringAllocationBytes(matrix_bytes);
        const size_t batch_alloc =
            ailego::BudgetedStringAllocationBytes(batch_bytes);
        const size_t tail_alloc =
            ailego::BudgetedStringAllocationBytes(tail_bytes);
        const size_t centroids_alloc =
            ailego::BudgetedStringAllocationBytes(sat_mul(k, bytes));
        const size_t context_alloc =
            Algorithm::ContextType::estimated_bytes(k, dimensions);
        const size_t holder_workspace =
            HolderIteratorWorkspaceBytes(holder.get());
        const size_t aligned_alloc =
            record_dimension_
                ? ailego::BudgetedAllocator<StoreType>::allocation_bytes(
                      dimensions)
                : 0;

        // Estimate resident minimum peak per lifetime phase using the actual
        // allocator, context, holder, and K-MC2 charge formulas.
        const size_t import_peak = sat_add(
            sat_add(sat_add(matrix_alloc, batch_alloc), holder_workspace),
            aligned_alloc);

        size_t init_peak =
            sat_add(sat_add(matrix_alloc, tail_alloc), centroids_alloc);
        if (!seeded) {
          turbo::Kmc2CentroidsGenerator<Algorithm, IndexThreads> generator;
          generator.set_chain_length(markov_chain_length_);
          generator.set_assumption_free(assumption_free_);
          init_peak = sat_add(init_peak, generator.estimated_scratch_bytes(
                                             count, k, bytes, batch_bytes,
                                             algorithm.spherical()));
        } else {
          init_peak = sat_add(init_peak, aligned_alloc);
        }

        const size_t lloyd_peak = sat_add(
            sat_add(sat_add(matrix_alloc, tail_alloc),
                    sat_add(sat_mul(centroids_alloc, 2), context_alloc)),
            batch_alloc);

        const size_t output_bytes =
            record_dimension_ ? meta_.element_size()
                              : IndexMeta::ElementSizeof(meta_.data_type(),
                                                         meta_.dimension());
        size_t output_string_peak = 0;
        if (k > 0 && output_bytes > std::string().capacity()) {
          // Match ReserveStringCapacity: each completed centroid retains
          // replacement.capacity() + 1 while the active slot transiently
          // reserves (output_bytes + 1) * 2.
          const size_t string_alloc =
              ailego::BudgetedStringAllocationBytes(output_bytes);
          const size_t alloc_header =
              ailego::BudgetedAllocator<char>::allocation_bytes(1) - 1;
          const size_t retained_output =
              string_alloc >= alloc_header ? string_alloc - alloc_header : 0;
          const size_t transient_output = sat_mul(sat_add(output_bytes, 1), 2);
          output_string_peak =
              sat_add(sat_mul(k - 1, retained_output), transient_output);
        }
        const size_t candidate_alloc = sat_add(
            sat_mul(k, sizeof(IndexCluster::Centroid)), output_string_peak);
        const size_t publish_peak =
            sat_add(sat_add(centroids_alloc, context_alloc), candidate_alloc);

        const size_t resident_peak =
            std::max({import_peak, init_peak, lloyd_peak, publish_peak});

        size_t reclaimable_room = pool.capacity();
        for (size_t fixed : {pool.metadata_used(), pool.external_used()}) {
          reclaimable_room =
              fixed >= reclaimable_room ? 0 : reclaimable_room - fixed;
        }
        if (resident_peak > reclaimable_room) {
          const size_t storage_overhead =
              TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes);
          const size_t paging_overhead = sat_add(storage_overhead, batch_alloc);
          page_matrix = matrix_alloc > paging_overhead;
        }
      }
      if (page_matrix && matrix_bytes != 0) {
        int ret = TemporaryBufferStorage::CreateWithDefault(
            buffered_storage_path_, "zvec-kmeans", matrix_bytes, &storage);
        if (ret != 0) return ret;
      }
      algorithm.prepare_features(
          count, storage ? std::make_shared<TrainingMatrix>(storage) : nullptr);
    } else {
      algorithm.feature_matrix_reserve(count);
    }
    // Lloyd's vector arrays charge the resident matrix and partial batch
    // directly. Paged full batches are owned by the temporary storage.
    typename Algorithm::template Vector<StoreType> aligned;
    auto append = [&](const void *data) -> int {
      if (!data) {
        return IndexError_InvalidArgument;
      }
      // Consume reusable iterator storage before advancing it.
      algorithm.append(training_feature(data, aligned), dimensions);
      return algorithm.matrix_status();
    };

    if (holder) {
      IndexHolder::Iterator::Pointer iter;
      if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
          iter_ret != 0) {
        return iter_ret;
      }
      size_t loaded = 0;
      for (; iter->is_valid(); iter->next()) {
        if (loaded == count) {
          return IndexError_InvalidArgument;
        }
        const void *data = iter->data();
        if (int status = iter->status(); status != 0) {
          return status;
        }
        if (!data) {
          return IndexError_ReadData;
        }
        int ret = append(data);
        if (ret != 0) {
          return ret;
        }
        ++loaded;
      }
      if (int status = iter->status(); status != 0) {
        return status;
      }
      if (loaded != count) return IndexError_InvalidArgument;
    } else {
      for (size_t i = 0; i < count; ++i) {
        int ret = append(features_->element(i));
        if (ret != 0) {
          return ret;
        }
      }
    }
    return storage ? storage->flush() : 0;
  }

  //! Update parameters
  void update_params(const ailego::Params &params);

  //! Init Kmeans Algorithm
  int init_algorithm();

  //! Init Distance function
  int init_distance_func();

  //! Check Centroids
  bool check_centroids(const IndexCluster::CentroidList &cents);

  //! Test if it is valid
  bool is_valid() const;

  //! Update Clusters
  int update_clusters(IndexThreads *threads,
                      const IndexCluster::CentroidList &cents);

  //! Update Cluster in Thread
  void update_cluster_thread(size_t index_begin, size_t index_end,
                             const IndexThreads *threads,
                             const IndexCluster::CentroidList &cents);

  //! Initialize Shard Features Containers
  void init_features_containers(size_t shard_count);

  //! Update Clusters' Features
  int update_features(IndexThreads *threads, IndexCluster::CentroidList &cents);

  //! Update Cluster's Features in Thread
  void update_features_thread(size_t column, IndexCluster::CentroidList *out);

  //! Update Labels
  void update_labels(IndexThreads *threads, std::vector<uint32_t> *labels,
                     const IndexCluster::CentroidList &cents);

  //! Update Labels in Thread
  void update_labels_thread(size_t index_begin, size_t index_end,
                            std::vector<uint32_t> *labels,
                            const IndexCluster::CentroidList &cents);

 protected:
  uint32_t cluster_count_{0u};
  uint32_t thread_count_{0u};
  uint32_t max_iterations_{20u};
  double epsilon_{std::numeric_limits<float>::epsilon()};
  float shard_factor_{16.0f};
  bool purge_empty_{false};
  bool assumption_free_{false};
  bool budget_workspace_{false};
  std::string buffered_storage_path_;
  uint32_t markov_chain_length_{32};
  IndexMeta meta_{};
  size_t record_dimension_{0u};
  bool record_euclidean_{false};
  bool record_cosine_{false};
  IndexFeatures::Pointer features_{};
  std::vector<std::vector<const void *>> shard_cluster_features_{};
  IndexMetric::MatrixDistance distance_func_{nullptr};
};

bool OptKmeansAlgorithm::is_valid() const {
  if (!features_ || !features_->count()) {
    return false;
  }
  return true;
}

bool OptKmeansAlgorithm::check_centroids(
    const IndexCluster::CentroidList &cents) {
  for (const auto &it : cents) {
    if (it.size() != meta_.element_size()) {
      return false;
    }
  }
  return true;
}

void OptKmeansAlgorithm::update_params(const ailego::Params &params) {
  params.get(CLUSTER_BUDGET_WORKSPACE, &budget_workspace_);
  params.get(CLUSTER_TRAINING_STORAGE_PATH, &buffered_storage_path_);
  params.get(GENERAL_THREAD_COUNT, &thread_count_);
  params.get(GENERAL_CLUSTER_COUNT, &cluster_count_);
  params.get(OPTKMEANS_CLUSTER_COUNT, &cluster_count_);
  params.get(OPTKMEANS_CLUSTER_SHARD_FACTOR, &shard_factor_);
  params.get(OPTKMEANS_CLUSTER_EPSILON, &epsilon_);
  params.get(OPTKMEANS_CLUSTER_MAX_ITERATIONS, &max_iterations_);
  params.get(OPTKMEANS_CLUSTER_PURGE_EMPTY, &purge_empty_);
  params.get(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, &markov_chain_length_);
  params.get(OPTKMEANS_CLUSTER_ASSUMPTION_FREE, &assumption_free_);
}

int OptKmeansAlgorithm::init_distance_func() {
  auto quantizer = CreateDistanceQuantizer(meta_);
  if (quantizer) {
    distance_func_ = [quantizer](const void *m, const void *q, size_t,
                                 float *out) {
      *out = quantizer->calc_distance_dp_dp(m, q);
    };
    return 0;
  }
  IndexMetric::Pointer metric{};
  metric = IndexFactory::CreateMetric(meta_.metric_name());
  if (!metric) {
    LOG_ERROR("Create Metric %s failed.", meta_.metric_name().c_str());
    return IndexError_Unsupported;
  }
  int ret = metric->init(meta_, meta_.metric_params());
  if (ret != 0) {
    LOG_ERROR("IndexMetric init failed wit ret %d.", ret);
    return ret;
  }
  distance_func_ = metric->distance_matrix(1, 1);
  if (!distance_func_) {
    LOG_ERROR("DistanceMatrix function is nullptr.");
    return IndexError_Unsupported;
  }
  return 0;
}

int OptKmeansAlgorithm::update_clusters(
    IndexThreads *threads, const IndexCluster::CentroidList &cents) {
  // Initilize containers
  this->init_features_containers(threads->count() * cents.size());
  ailego::LloydTasks tasks(*threads);

  size_t features_count = features_->count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }

    tasks.submit(&OptKmeansAlgorithm::update_cluster_thread, this, index,
                 next_index, threads, std::cref(cents));

    // Next index
    index = next_index;
  }
  return LloydIndexStatus(tasks.wait());
}

void OptKmeansAlgorithm::update_cluster_thread(
    size_t index_begin, size_t index_end, const IndexThreads *threads,
    const IndexCluster::CentroidList &cents) {
  size_t thread_offset = threads->indexof_this() * cents.size();

  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    uint32_t sel_index = 0;
    float sel_score = std::numeric_limits<float>::max();

    // todo: get min distance
    uint32_t total = static_cast<uint32_t>(cents.size());
    for (uint32_t j = 0; j < total; ++j) {
      float score = 0.0f;

      distance_func_(cents[j].feature(), feat, meta_.dimension(), &score);
      if (score < sel_score) {
        sel_score = score;
        sel_index = j;
      }
    }

    size_t sel_column = thread_offset + sel_index;
    shard_cluster_features_[sel_column].emplace_back(feat);
  }
}

void OptKmeansAlgorithm::init_features_containers(size_t shard_count) {
  shard_cluster_features_.resize(shard_count);
  for (auto &features : shard_cluster_features_) {
    features.clear();
  }
}

int OptKmeansAlgorithm::update_features(IndexThreads *threads,
                                        IndexCluster::CentroidList &cents) {
  ailego::LloydTasks tasks(*threads);
  for (size_t i = 0; i < cents.size(); ++i) {
    tasks.submit(&OptKmeansAlgorithm::update_features_thread, this, i, &cents);
  }
  return LloydIndexStatus(tasks.wait());
}

void OptKmeansAlgorithm::update_labels(
    IndexThreads *threads, std::vector<uint32_t> *labels,
    const IndexCluster::CentroidList &cents) {
  size_t features_count = features_->count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;
  auto task_group = threads->make_group();

  // Prepare buffer
  labels->resize(features_count);

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }

    // Process in work thread
    task_group->submit(
        ailego::Closure::New(this, &OptKmeansAlgorithm::update_labels_thread,
                             index, next_index, labels, cents));

    // Next index
    index = next_index;
  }
  task_group->wait_finish();
}

void OptKmeansAlgorithm::update_labels_thread(
    size_t index_begin, size_t index_end, std::vector<uint32_t> *labels,
    const IndexCluster::CentroidList &cents) {
  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);

    uint32_t sel_index = 0;
    float sel_score = std::numeric_limits<float>::max();

    // todo: get min distance
    uint32_t total = static_cast<uint32_t>(cents.size());
    for (uint32_t j = 0; j < total; ++j) {
      float score = 0.0f;

      distance_func_(cents[j].feature(), feat, meta_.dimension(), &score);
      if (score < sel_score) {
        sel_score = score;
        sel_index = j;
      }
    }

    (*labels)[i] = static_cast<uint32_t>(sel_index);
  }
}

void OptKmeansAlgorithm::update_features_thread(
    size_t column, IndexCluster::CentroidList *out) {
  size_t cluster_count = out->size();
  size_t cluster_follows = 0u;

  // Compute the follows of cluster
  for (size_t i = column; i < shard_cluster_features_.size();
       i += cluster_count) {
    cluster_follows += shard_cluster_features_[i].size();
  }

  // Merge all features in cluster
  std::vector<const void *> &cluster_features =
      *(out->at(column).mutable_similars());
  cluster_features.resize(cluster_follows);

  for (size_t i = column, j = 0; i < shard_cluster_features_.size();
       i += cluster_count) {
    const std::vector<const void *> &it = shard_cluster_features_[i];
    if (!it.empty()) {
      std::memcpy(&cluster_features[j], it.data(), it.size() * sizeof(void *));
      j += it.size();
    }
  }
}

static inline void PurgeCentroids(IndexCluster::CentroidList &cents,
                                  bool cutting) {
  size_t index = 0;
  size_t tamp = cents.size();

  while (index < tamp) {
    if (cents[index].follows() == 0) {
      size_t last_index = tamp - 1;

      if (index != last_index) {
        std::swap(cents[index], cents[last_index]);
      }
      tamp = last_index;
      continue;
    }
    ++index;
  }
  if (cutting) {
    cents.resize(tamp);
  }
}

int OptKmeansAlgorithm::init(const IndexMeta &meta,
                             const ailego::Params &params) {
  meta_ = meta;
  record_dimension_ = 0;
  if (meta.metric_name() == "QuantizedInteger") {
    const bool int8 = meta.data_type() == IndexMeta::DT_INT8;
    if (!int8 && meta.data_type() != IndexMeta::DT_INT4) {
      return IndexError_Unsupported;
    }
    const auto metric_name = meta.metric_params().get_as_string(
        QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_NAME);
    record_cosine_ = metric_name == "Cosine";
    // The encoded dimension includes affine parameters and code moments.
    const size_t float_bytes = (record_cosine_ ? 5 : 4) * sizeof(float);
    const size_t extra = int8 ? float_bytes + sizeof(int32_t) : 2 * float_bytes;
    if (meta.dimension() <= extra ||
        meta.unit_size() != IndexMeta::UnitSizeof(meta.data_type())) {
      return IndexError_Mismatch;
    }
    record_dimension_ = meta.dimension() - extra;
    record_euclidean_ = metric_name == "SquaredEuclidean" ||
                        metric_name == "MipsSquaredEuclidean";
  }
  this->update_params(params);

  return init_distance_func();
}

int OptKmeansAlgorithm::mount(IndexFeatures::Pointer feats) {
  if (!feats) {
    return IndexError_InvalidArgument;
  }
  if (!feats->is_matched(meta_)) {
    return IndexError_Mismatch;
  }

  int ret = check_dimension();
  if (ret != 0) {
    return ret;
  }
  features_ = std::move(feats);
  return 0;
}

int OptKmeansAlgorithm::check_dimension() const {
  auto type = meta_.data_type();
  switch (type) {
    case IndexMeta::DataType::DT_INT4:
      if (meta_.dimension() % 8 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of int4 "
            "must be an integer multiple of 8).",
            static_cast<size_t>(meta_.dimension()));
        return IndexError_Mismatch;
      }
      break;
    case IndexMeta::DataType::DT_INT8:
      if (meta_.dimension() % 4 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of int8 "
            "must be an integer multiple of 4).",
            static_cast<size_t>(meta_.dimension()));
        return IndexError_Mismatch;
      }
      break;
    default:
      break;
  }

  return 0;
}

int OptKmeansAlgorithm::cluster_holder(IndexThreads::Pointer threads,
                                       IndexHolder::Pointer holder,
                                       IndexCluster::CentroidList &cents) {
  if (!holder || !holder->count() || !meta_.dimension()) {
    return IndexError_InvalidArgument;
  }
  if (!holder->is_matched(meta_)) {
    return IndexError_Mismatch;
  }
  int ret = check_dimension();
  if (ret != 0) {
    return ret;
  }
  // Unknown-size or unrepresentable inputs must fall back before consumption.
  if (holder->count() == static_cast<size_t>(-1) ||
      holder->count() > std::numeric_limits<uint32_t>::max()) {
    return IndexError_NotImplemented;
  }
  if (holder->count() >
      std::numeric_limits<size_t>::max() / meta_.element_size()) {
    return IndexError_InvalidArgument;
  }
  ailego::MemoryReservation memory;
  return cluster_impl(std::move(threads), std::move(holder), cents, memory);
}

void OptKmeansAlgorithm::suggest(uint32_t k) {
  cluster_count_ = k;
}

int OptKmeansAlgorithm::classify(IndexThreads::Pointer threads,
                                 IndexCluster::CentroidList &cents) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  int result = this->update_clusters(threads.get(), cents);
  if (result != 0) return result;
  return this->update_features(threads.get(), cents);
}

int OptKmeansAlgorithm::label(IndexThreads::Pointer threads,
                              const IndexCluster::CentroidList &cents,
                              std::vector<uint32_t> *out) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  this->update_labels(threads.get(), out, cents);
  return 0;
}

int OptKmeansAlgorithm::update(const ailego::Params &params) {
  this->update_params(params);
  // algorithm_->reset(cluster_count_);
  return 0;
}

int OptKmeansAlgorithm::reset() {
  features_.reset();
  shard_cluster_features_.clear();

  return 0;
}

int OptKmeansAlgorithm::cleanup() {
  budget_workspace_ = false;
  buffered_storage_path_.clear();
  features_.reset();
  shard_cluster_features_.clear();

  return 0;
}


// All layouts use the same loading, initialization and publication sequence.
// Keep ordinary allocators on the default path, even for a buffered holder.
template <class InMemoryAlgorithm, bool Spherical = false>
class TypedOptKmeansAlgorithm final : public OptKmeansAlgorithm {
 private:
  int cluster_impl(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                   CentroidList &cents,
                   ailego::MemoryReservation &memory) override try {
    if (budget_workspace_ || !buffered_storage_path_.empty()) {
      return train<typename InMemoryAlgorithm::BudgetedCluster>(
          std::move(threads), std::move(holder), cents, memory);
    }
    return train<InMemoryAlgorithm>(std::move(threads), std::move(holder),
                                    cents, memory);
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_Runtime;
  }

  template <class Algorithm>
  int train(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
            CentroidList &cents, ailego::MemoryReservation &candidate_memory) {
    ailego::ElapsedTime stamp;

    if (!threads) {
      threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
      if (!threads) {
        return IndexError_NoMemory;
      }
    }
    if (!this->check_centroids(cents)) {
      LOG_ERROR("The input centroid's list includes some invalid centroids.");
      return IndexError_InvalidArgument;
    }

    if (!holder && !this->is_valid()) {
      LOG_ERROR("The cluster is not ready.");
      return IndexError_NoReady;
    }

    // get cluster algorithm
    const size_t features_count = holder ? holder->count() : features_->count();
    size_t centroid_count =
        cents.empty()
            ? std::min(cluster_count_, static_cast<uint32_t>(features_count))
            : cents.size();
    if (centroid_count == 0) {
      LOG_ERROR("The count of cluster is unknown.");
      return IndexError_NoReady;
    }
    Algorithm algorithm(centroid_count, cluster_dimension(), Spherical);

    // Mount directly into the algorithm's matrix.
    int ret = load_features(algorithm, holder, !cents.empty());
    if (ret != 0) {
      return ret;
    }
    holder.reset();

    if (!cents.empty()) {
      auto centroids = algorithm.mutable_centroids();
      centroids->reserve(cents.size());
      typename Algorithm::template Vector<typename Algorithm::StoreType>
          scratch;
      for (const auto &it : cents) {
        centroids->append(training_feature(it.feature(), scratch),
                          cluster_dimension());
      }
    } else {
      turbo::Kmc2CentroidsGenerator<Algorithm, IndexThreads> g;
      g.set_chain_length(markov_chain_length_);
      g.set_assumption_free(assumption_free_);
      const auto status = algorithm.init_centroids(*threads, g);
      ret = LloydIndexStatus(status, algorithm.matrix_status());
      if (ret != 0) return ret;
    }

    double cost = 0.0;

    for (uint32_t i = 0; i < max_iterations_; ++i) {
      double old_cost, new_epsilon;
      old_cost = cost;

      const auto status = algorithm.cluster_once(*threads, &cost);
      ret = LloydIndexStatus(status, algorithm.matrix_status());
      if (ret != 0) {
        LOG_ERROR("(%u) Failed to cluster, ret=%d", i + 1, ret);
        return ret;
      }

      new_epsilon = std::abs(cost - old_cost);
      LOG_DEBUG(
          "(%u) Updated %zu Clusters, %zu Features: %zu ms, %f -> %f = %f", i,
          algorithm.centroids().count(), features_count,
          (size_t)stamp.milli_seconds(), old_cost, cost, new_epsilon);
      stamp.reset();

      if (new_epsilon < epsilon_) {
        break;
      }
    }

    // A failed allocation or record conversion must leave the seeds reusable.
    IndexCluster::CentroidList candidate;
    if constexpr (Algorithm::kBudgeted) {
      algorithm.release_training_matrices();
      ailego::ReserveVectorCapacity(candidate, candidate_memory,
                                    algorithm.centroids().count());
    }
    candidate.resize(algorithm.centroids().count());
    const size_t bytes =
        record_dimension_
            ? meta_.element_size()
            : IndexMeta::ElementSizeof(meta_.data_type(), meta_.dimension());
    typename Algorithm::template Vector<float> zero;
    for (size_t i = 0; i < candidate.size(); ++i) {
      const auto &item = algorithm.context().clusters()[i];
      candidate[i].set_score(item.cost());
      candidate[i].set_follows(item.count());
      if (purge_empty_ && !item.count()) continue;
      if constexpr (Algorithm::kBudgeted) {
        ailego::MemoryReservation feature_memory;
        ailego::ReserveStringCapacity(*candidate[i].mutable_buffer(),
                                      feature_memory, bytes);
        candidate_memory.absorb(std::move(feature_memory));
      }
      set_centroid_feature(algorithm.centroids()[i], candidate[i], bytes, zero);
    }
    for (size_t i = 0; i < std::min(candidate.size(), cents.size()); ++i) {
      candidate[i].mutable_similars()->swap(*cents[i].mutable_similars());
      candidate[i].mutable_subitems()->swap(*cents[i].mutable_subitems());
    }
    PurgeCentroids(candidate, purge_empty_);
    cents.swap(candidate);
    return 0;
  }
};

template <typename T, typename Context = turbo::NumericalKmeansContext<T>>
using NumericalKmeansAlgorithm =
    TypedOptKmeansAlgorithm<turbo::NumericalKmeans<T, IndexThreads, Context>>;
template <typename T>
using NibbleKmeansAlgorithm =
    TypedOptKmeansAlgorithm<turbo::NibbleKmeans<T, IndexThreads>>;
template <typename T,
          typename Context = turbo::NumericalInnerProductKmeansContext<T>>
using NumericalInnerProductKmeansAlgorithm = TypedOptKmeansAlgorithm<
    turbo::NumericalInnerProductKmeans<T, IndexThreads, Context>, true>;
template <typename T>
using NibbleInnerProductKmeansAlgorithm =
    TypedOptKmeansAlgorithm<turbo::NibbleInnerProductKmeans<T, IndexThreads>>;

/*! Kmeans Cluster
 */
class OptKmeansCluster : public WorkspaceCluster, public HolderCluster {
 public:
  //! Constructor
  OptKmeansCluster() = default;

  //! Destructor
  ~OptKmeansCluster() override = default;

  //! Initialize Cluster
  int init(const IndexMeta &meta, const ailego::Params &params) override;

  //! Cleanup Cluster
  int cleanup() override;

  //! Reset Cluster
  int reset() override;

  //! Update Cluster
  int update(const ailego::Params &params) override;

  //! Suggest dividing to K clusters
  void suggest(uint32_t k) override;

  //! Mount features
  int mount(IndexFeatures::Pointer feats) override;

  //! Cluster
  int cluster_with_workspace(IndexThreads::Pointer threads, CentroidList &cents,
                             ailego::MemoryReservation &memory) override;

  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     IndexCluster::CentroidList &cents) override {
    return algorithm_->cluster_holder(std::move(threads), std::move(holder),
                                      cents);
  }

  //! Classify
  int classify(IndexThreads::Pointer threads,
               IndexCluster::CentroidList &cents) override;

  //! Label
  int label(IndexThreads::Pointer threads,
            const IndexCluster::CentroidList &cents,
            std::vector<uint32_t> *out) override;

 protected:
  //! Members
  std::shared_ptr<OptKmeansAlgorithm> algorithm_{};
};

//! Cluster
int OptKmeansCluster::cluster_with_workspace(
    IndexThreads::Pointer threads, CentroidList &cents,
    ailego::MemoryReservation &memory) {
  return algorithm_->cluster_with_workspace(std::move(threads), cents, memory);
}

//! Classify
int OptKmeansCluster::classify(IndexThreads::Pointer threads,
                               IndexCluster::CentroidList &cents) {
  return algorithm_->classify(std::move(threads), cents);
}

//! Label
int OptKmeansCluster::label(IndexThreads::Pointer threads,
                            const IndexCluster::CentroidList &cents,
                            std::vector<uint32_t> *out) {
  return algorithm_->label(std::move(threads), cents, out);
}

//! Update Cluster
int OptKmeansCluster::update(const ailego::Params &params) {
  return algorithm_->update(params);
}

//! Reset Cluster
int OptKmeansCluster::reset() {
  return algorithm_->reset();
}

//! Cleanup Cluster
int OptKmeansCluster::cleanup() {
  return algorithm_->cleanup();
}

//! Suggest dividing to K clusters
void OptKmeansCluster::suggest(uint32_t k) {
  algorithm_->suggest(k);
}

int OptKmeansCluster::mount(IndexFeatures::Pointer feats) {
  return algorithm_->mount(feats);
}

int OptKmeansCluster::init(const IndexMeta &meta,
                           const ailego::Params &params) {
  const bool record_quantized = meta.metric_name() == "QuantizedInteger";
  const auto type = record_quantized ? IndexMeta::DT_FP32 : meta.data_type();
  const std::string metric_name =
      record_quantized ? meta.metric_params().get_as_string(
                             QUANTIZED_INTEGER_METRIC_ORIGIN_METRIC_NAME)
                       : meta.metric_name();
  const bool inner_product =
      metric_name == "InnerProduct" ||
      (record_quantized &&
       (metric_name == "Cosine" || metric_name == "NormalizedCosine"));
  if ((inner_product || metric_name == "SquaredEuclidean" ||
       record_quantized) &&
      (type == IndexMeta::DT_FP32 || type == IndexMeta::DT_FP16)) {
    if (type == IndexMeta::DataType::DT_FP32) {
      if (inner_product) {
        algorithm_ = std::make_shared<NumericalInnerProductKmeansAlgorithm<
            float, TurboKmeansContext<float, true>>>();
      } else {
        algorithm_ = std::make_shared<
            NumericalKmeansAlgorithm<float, TurboKmeansContext<float>>>();
      }
    } else {
      if (inner_product) {
        algorithm_ = std::make_shared<NumericalInnerProductKmeansAlgorithm<
            ailego::Float16, TurboKmeansContext<ailego::Float16, true>>>();
      } else {
        algorithm_ = std::make_shared<NumericalKmeansAlgorithm<
            ailego::Float16, TurboKmeansContext<ailego::Float16>>>();
      }
    }
    return algorithm_->init(meta, params);
  }

  if (meta.metric_name() == "InnerProduct") {
    switch (type) {
      case IndexMeta::DataType::DT_FP16: {
        algorithm_.reset(
            new (std::nothrow)
                NumericalInnerProductKmeansAlgorithm<ailego::Float16>);
        break;
      }
      case IndexMeta::DataType::DT_FP32: {
        algorithm_.reset(new (std::nothrow)
                             NumericalInnerProductKmeansAlgorithm<float>);
        break;
      }
      case IndexMeta::DataType::DT_FP64: {
        algorithm_.reset(new (std::nothrow)
                             NumericalInnerProductKmeansAlgorithm<double>);
        break;
      }
      case IndexMeta::DataType::DT_INT8: {
        algorithm_.reset(new (std::nothrow)
                             NumericalInnerProductKmeansAlgorithm<int8_t>);
        break;
      }
      case IndexMeta::DataType::DT_INT16: {
        algorithm_.reset(new (std::nothrow)
                             NumericalInnerProductKmeansAlgorithm<int16_t>);
        break;
      }
      case IndexMeta::DataType::DT_INT4: {
        algorithm_.reset(new (std::nothrow)
                             NibbleInnerProductKmeansAlgorithm<int32_t>);
        break;
      }
      default: {
        LOG_ERROR("Unsupported feature types %d.", type);
        return IndexError_Mismatch;
      }
    }
  } else {
    switch (type) {
      case IndexMeta::DataType::DT_FP16: {
        algorithm_.reset(new (std::nothrow)
                             NumericalKmeansAlgorithm<ailego::Float16>);
        break;
      }
      case IndexMeta::DataType::DT_FP32: {
        algorithm_.reset(new (std::nothrow) NumericalKmeansAlgorithm<float>);
        break;
      }
      case IndexMeta::DataType::DT_FP64: {
        algorithm_.reset(new (std::nothrow) NumericalKmeansAlgorithm<double>);
        break;
      }
      case IndexMeta::DataType::DT_INT8: {
        algorithm_.reset(new (std::nothrow) NumericalKmeansAlgorithm<int8_t>);
        break;
      }
      case IndexMeta::DataType::DT_INT16: {
        algorithm_.reset(new (std::nothrow) NumericalKmeansAlgorithm<int16_t>);
        break;
      }
      case IndexMeta::DataType::DT_INT4: {
        algorithm_.reset(new (std::nothrow) NibbleKmeansAlgorithm<int32_t>);
        break;
      }
      default: {
        LOG_ERROR("Unsupported feature types %d.", type);
        return IndexError_Mismatch;
      }
    }
  }

  algorithm_->init(meta, params);

  return 0;
}

INDEX_FACTORY_REGISTER_CLUSTER(OptKmeansCluster);

}  // namespace core
}  // namespace zvec
