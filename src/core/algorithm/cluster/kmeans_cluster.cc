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
#include <atomic>
#include <optional>
#include <ailego/container/reservoir.h>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "utility/lloyd_status.h"
#include "cluster_params.h"
#include "holder_cluster.h"
#include "linear_seeker.h"
#include "paged_kmeans_workspace.h"
#include "vector_mean.h"
#include "workspace_cluster.h"

namespace zvec {
namespace core {

/*! Kmeans Cluster
 */
class KmeansCluster : public WorkspaceCluster, public HolderCluster {
 public:
  //! Constructor
  KmeansCluster() = default;

  //! Constructor
  KmeansCluster(size_t iters, bool batch)
      : max_iterations_(iters), batch_(batch) {}

  //! Constructor
  KmeansCluster(bool batch) : batch_(batch) {}

  //! Destructor
  ~KmeansCluster() override = default;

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
                     CentroidList &cents,
                     ailego::MemoryReservation &memory) override;

  //! Classify
  int classify(IndexThreads::Pointer threads,
               IndexCluster::CentroidList &cents) override;

  //! Label
  int label(IndexThreads::Pointer threads,
            const IndexCluster::CentroidList &cents,
            std::vector<uint32_t> *out) override;

 protected:
  int check_dimension(size_t dimension) const;

  bool budgeted() const {
    return !training_path_.empty() ||
           (budget_workspace_ &&
            ailego::MemoryLimitPool::get_instance().capacity() != 0);
  }

  int train_budgeted(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     CentroidList &cents, ailego::MemoryReservation &memory);

  //! Test if it is valid
  bool is_valid() const;

  //! Cluster once
  int clustering(IndexThreads *threads, IndexCluster::CentroidList &cents,
                 double *cost);

  //! Update parameters
  void update_params(const ailego::Params &params);

  //! Init seeker
  int init_seeker();

  //! Build seeker
  int build_seeker(const IndexCluster::CentroidList &cents);

  //! Check Centroids
  bool check_centroids(const IndexCluster::CentroidList &cents);

  //! Initialize Centroids
  void init_centroids(size_t count, IndexCluster::CentroidList *out);

  //! Initialize Shard Containers
  void init_containers(size_t shard_count);

  //! Initialize Shard Features Containers
  void init_features_containers(size_t shard_count);

  //! Split Clusters
  int split_clusters(IndexThreads *threads,
                     const IndexCluster::CentroidList &cents);

  //! Update Centroids
  int update_centroids(IndexThreads *threads,
                       IndexCluster::CentroidList &cents);

  //! Update Clusters
  int update_clusters(IndexThreads *threads,
                      const IndexCluster::CentroidList &cents);

  //! Update Clusters' Features
  int update_features(IndexThreads *threads, IndexCluster::CentroidList &cents);

  //! Update Labels
  int update_labels(IndexThreads *threads, std::vector<uint32_t> *labels);

  //! Split Clusters in Thread
  void split_clusters_thread(size_t index_begin, size_t index_end,
                             const IndexThreads *threads);

  //! Update Centroid in Thread
  void update_centroid_thread(size_t column, IndexCluster::CentroidList *out);

  //! Update Cluster in Thread
  void update_cluster_thread(size_t index_begin, size_t index_end,
                             const IndexThreads *threads);

  //! Update Cluster's Features in Thread
  void update_features_thread(size_t column, IndexCluster::CentroidList *out);

  //! Update Labels in Thread
  void update_labels_thread(size_t index_begin, size_t index_end,
                            std::vector<uint32_t> *labels);

 protected:
  //! Members
  IndexMeta meta_{};
  IndexFeatures::Pointer features_{};
  LinearSeeker::Pointer seeker_{};
  std::vector<double> shard_cluster_scores_{};
  std::vector<std::vector<const void *>> shard_cluster_features_{};
  std::shared_ptr<VectorMeanArray> shard_cluster_means_{};
  std::shared_ptr<VectorMeanArray> batch_means_{};
  std::vector<double> batch_scores_{};
  double epsilon_{std::numeric_limits<float>::epsilon()};
  float shard_factor_{16.0f};
  uint32_t max_iterations_{20u};
  uint32_t cluster_count_{0u};
  uint32_t thread_count_{0u};
  bool budget_workspace_{false};
  std::string training_path_;
  std::string default_path_;
  bool batch_{false};
  bool purge_empty_{false};
};

/*! Centroid Features
 */
class KmeansCentroidFeatures : public IndexFeatures {
 public:
  //! Constructor
  KmeansCentroidFeatures(const IndexMeta &meta,
                         const IndexCluster::CentroidList &cents)
      : centroids_(cents),
        feature_size_(meta.element_size()),
        feature_dimension_(meta.dimension()),
        data_type_(meta.data_type()) {}

  size_t count() const override {
    return centroids_.size();
  }

  size_t dimension() const override {
    return feature_dimension_;
  }

  const void *element(size_t i) const override {
    return centroids_[i].feature();
  }

  IndexMeta::DataType data_type() const override {
    return data_type_;
  }

  size_t element_size() const override {
    return feature_size_;
  }

 private:
  const IndexCluster::CentroidList &centroids_;
  size_t feature_size_;
  size_t feature_dimension_;
  IndexMeta::DataType data_type_;
};

static inline std::shared_ptr<VectorMean> NewVectorMean(const IndexMeta &meta) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16:
      return std::make_shared<NumericalVectorMean<ailego::Float16>>(
          meta.dimension());

    case IndexMeta::DataType::DT_FP32:
      return std::make_shared<NumericalVectorMean<float>>(meta.dimension());

    case IndexMeta::DataType::DT_FP64:
      return std::make_shared<NumericalVectorMean<double>>(meta.dimension());

    case IndexMeta::DataType::DT_INT8:
      return std::make_shared<NumericalVectorMean<int8_t>>(meta.dimension());

    case IndexMeta::DataType::DT_INT4:
      return std::make_shared<NibbleVectorMean<uint8_t>>(meta.dimension());

    case IndexMeta::DataType::DT_INT16:
      return std::make_shared<NumericalVectorMean<int16_t>>(meta.dimension());

    default:
      break;
  }
  // As binary default
  return std::make_shared<BinaryVectorMean>(meta.dimension());
}

static inline std::shared_ptr<VectorMeanArray> NewVectorMeanArray(
    const IndexMeta &meta) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<ailego::Float16>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_FP32:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<float>>>(meta.dimension());

    case IndexMeta::DataType::DT_FP64:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<double>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_INT8:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int8_t>>>(
          meta.dimension());

    case IndexMeta::DataType::DT_INT4:
      return std::make_shared<
          GeneralVectorMeanArray<NibbleVectorMean<uint8_t>>>(meta.dimension());

    case IndexMeta::DataType::DT_INT16:
      return std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int16_t>>>(
          meta.dimension());

    default:
      break;
  }
  // As binary default
  return std::make_shared<GeneralVectorMeanArray<BinaryVectorMean>>(
      meta.dimension());
}

static inline std::shared_ptr<VectorMeanArray> NewVectorMeanArray(
    const IndexMeta &meta, const IndexCluster::CentroidList &cents) {
  switch (meta.data_type()) {
    case IndexMeta::DataType::DT_FP16: {
      auto ptr = std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<ailego::Float16>>>(
          meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const ailego::Float16 *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_FP32: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<float>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const float *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_FP64: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<double>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const double *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT8: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NumericalVectorMean<int8_t>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const int8_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT4: {
      auto ptr =
          std::make_shared<GeneralVectorMeanArray<NibbleVectorMean<uint8_t>>>(
              meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const uint8_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    case IndexMeta::DataType::DT_INT16: {
      auto ptr = std::make_shared<
          GeneralVectorMeanArray<NumericalVectorMean<int16_t>>>(
          meta.dimension());

      for (const auto &it : cents) {
        ptr->emplace(reinterpret_cast<const int16_t *>(it.feature()),
                     meta.dimension(), it.follows());
      }
      return ptr;
    }

    default:
      break;
  }

  // As binary default
  auto ptr = std::make_shared<GeneralVectorMeanArray<BinaryVectorMean>>(
      meta.dimension());

  for (const auto &it : cents) {
    ptr->emplace(it.feature(), meta.dimension(), it.follows());
  }
  return ptr;
}

static inline double CalculateSSE(const IndexCluster::CentroidList &cents) {
  double accum = 0.0;
  for (const auto &it : cents) {
    accum += it.score();
  }
  return accum;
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

int KmeansCluster::init(const IndexMeta &meta, const ailego::Params &params) {
  meta_ = meta;
  budget_workspace_ = false;
  training_path_.clear();
  default_path_.clear();
  this->update_params(params);

  return this->init_seeker();
}

int KmeansCluster::cleanup() {
  features_.reset();
  shard_cluster_scores_.clear();
  shard_cluster_features_.clear();
  shard_cluster_means_.reset();
  batch_means_.reset();
  batch_scores_.clear();
  seeker_->cleanup();
  return 0;
}

int KmeansCluster::reset() {
  features_.reset();
  shard_cluster_scores_.clear();
  shard_cluster_features_.clear();
  if (shard_cluster_means_) shard_cluster_means_->clear();
  if (batch_means_) batch_means_->clear();
  batch_scores_.clear();
  seeker_->reset();
  return 0;
}

int KmeansCluster::update(const ailego::Params &params) {
  this->update_params(params);
  return 0;
}

void KmeansCluster::suggest(uint32_t k) {
  cluster_count_ = k;
}

int KmeansCluster::mount(IndexFeatures::Pointer feats) {
  if (!feats) {
    return IndexError_InvalidArgument;
  }
  if (!feats->is_matched(meta_)) {
    return IndexError_Mismatch;
  }

  int ret = check_dimension(feats->dimension());
  if (ret == 0) features_ = std::move(feats);
  return ret;
}

int KmeansCluster::check_dimension(size_t dimension) const {
  auto data_type = meta_.data_type();
  switch (data_type) {
    case IndexMeta::DataType::DT_INT4:
      if (dimension % 2 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of int4 "
            "must be an integer multiple of 2).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    case IndexMeta::DataType::DT_BINARY32:
      if (dimension % 32 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of binary32 "
            "must be an integer multiple of 32).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    case IndexMeta::DataType::DT_BINARY64:
      if (dimension % 64 != 0) {
        LOG_ERROR(
            "Unsupported feature dimension %zu (dimension of binary64 "
            "must be an integer multiple of 64).",
            dimension);
        return IndexError_Mismatch;
      }
      break;
    default:
      break;
  }

  return 0;
}

int KmeansCluster::cluster_holder(IndexThreads::Pointer threads,
                                  IndexHolder::Pointer holder,
                                  CentroidList &cents,
                                  ailego::MemoryReservation &memory) {
  if (!holder || !holder->count()) return IndexError_InvalidArgument;
  if (!budgeted() || holder->count() == SIZE_MAX)
    return IndexError_NotImplemented;
  if (!holder->is_matched(meta_) || check_dimension(holder->dimension()) != 0)
    return IndexError_Mismatch;
  // Only a capability rejection above can request materialization. The
  // training attempt may already have consumed a one-pass holder.
  const int ret =
      train_budgeted(std::move(threads), std::move(holder), cents, memory);
  return ret == IndexError_NotImplemented ? IndexError_ReadData : ret;
}

int KmeansCluster::train_budgeted(IndexThreads::Pointer threads,
                                  IndexHolder::Pointer holder,
                                  CentroidList &cents,
                                  ailego::MemoryReservation &memory) try {
  if (!holder && !is_valid()) return IndexError_NoReady;
  if (!check_centroids(cents)) return IndexError_InvalidArgument;
  const size_t count = holder ? holder->count() : features_->count();
  const size_t width = meta_.element_size();
  const size_t k =
      cents.empty() ? std::min<size_t>(cluster_count_, count) : cents.size();
  if (!k || !width || !seeker_) return IndexError_NoReady;
  if (!threads)
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
  size_t workers = std::min(threads->count(), count);
  if (!workers || k > UINT32_MAX || k > SIZE_MAX / sizeof(double) ||
      k > SIZE_MAX / workers)
    return IndexError_Overflow;

  const bool binary = meta_.data_type() == IndexMeta::DT_BINARY32 ||
                      meta_.data_type() == IndexMeta::DT_BINARY64;
  const size_t unit = binary ? sizeof(size_t) : sizeof(double);
  if (meta_.dimension() > SIZE_MAX / unit) return IndexError_Overflow;
  const size_t sums = meta_.dimension() * unit;

  // Query capabilities before consuming any sequential input.
  auto *ordinal = dynamic_cast<OrdinalAccessHolder *>(holder.get());
  OrdinalAccessHolder::Reader::Pointer first;
  if (ordinal) {
    int ret = ordinal->create_ordinal_reader(&first);
    if (ret == IndexError_NotImplemented)
      ordinal = nullptr;
    else if (ret)
      return ret;
    else if (!first)
      return IndexError_Runtime;
  }
  const size_t staged = holder && !ordinal ? count : 0;
  if (staged > SIZE_MAX / width || sums > SIZE_MAX - sizeof(size_t))
    return IndexError_Overflow;
  const size_t stride = sums + sizeof(size_t);
  const bool has_holder = holder != nullptr;

  struct Lane {
    ailego::MemoryReservation memory;
    OrdinalAccessHolder::Reader::Pointer reader;
    ailego::BudgetedAlignedBuffer row;
    PagedKmeansWorkspace::Scratch scratch;
    ailego::OptionalBudgetedVector<uint8_t> opt_scratch;
    std::shared_ptr<VectorMean> mean, total;
    std::vector<double> scores;
  };
  auto make_lane = [&](bool optional) {
    Lane lane;
    if (sums > (SIZE_MAX - k * sizeof(double)) / 2) throw std::bad_alloc();
    auto allocate = [&] {
      lane.mean = NewVectorMean(meta_);
      if (!optional) lane.total = NewVectorMean(meta_);
      lane.scores.resize(k);
    };
    const size_t bytes = (optional ? sums : 2 * sums) + k * sizeof(double);
    if (optional) {
      lane.memory.add_for_allocation<false>(bytes, allocate);
      lane.opt_scratch.resize(stride);
    } else {
      lane.memory.add_for_allocation(bytes, allocate);
      lane.scratch.resize(stride);
    }
    if (has_holder) {
      if (optional)
        lane.row.resize_optional(width, 64);
      else
        lane.row.resize(width, 64);
    }
    return lane;
  };

  // 1. Reserve the minimum single-worker layout (first lane, candidate
  // centers, priors, reservoir, and 1-worker workspace) before provisioning
  // any optional parallelism or consuming one-pass input.
  Lane first_lane = make_lane(false);
  first_lane.reader = std::move(first);

  // Retain the caller's original centers (and any child trees) until success.
  ailego::MemoryReservation pending;
  CentroidList candidate;
  ailego::ReserveVectorCapacity(candidate, pending, k);
  candidate.resize(k);
  for (size_t i = 0; i < k; ++i) {
    auto &center = candidate[i];
    ailego::MemoryReservation feature;
    ailego::ReserveStringCapacity(*center.mutable_buffer(), feature, width);
    pending.absorb(std::move(feature));
    if (!cents.empty()) {
      center.set_follows(cents[i].follows());
      center.set_score(cents[i].score());
      center.mutable_buffer()->assign(
          static_cast<const char *>(cents[i].feature()), width);
    }
  }
  ailego::BudgetedVector<double> prior_scores;
  ailego::MemoryReservation batch_prior;
  if (batch_) {
    prior_scores.reserve(k);
    batch_prior.add(sums);
    batch_prior.add(width);
  }
  std::optional<ailego::Reservoir<size_t, ailego::BudgetedAllocator<size_t>>>
      sampler;
  if (cents.empty()) {
    sampler.emplace(k);
    for (size_t i = 0; i < count; ++i) sampler->fill(i);
  }

  PagedKmeansWorkspace pages;
  int ret = pages.init(training_path_, staged, width, batch_ ? k : 0, k, sums,
                       default_path_);
  if (ret) return ret;

  // 2. Materialize real input access on the single mandatory worker before
  // sizing optional workers:
  // - For sequential input, stage() completes on 1 worker and releases the
  //   input holder/converter/reader before any optional workers are created.
  // - For ordinal input, a real probe read triggers lazy reader buffers and
  //   measures actual per-reader memory so optional workers never starve them.
  auto &pool = ailego::MemoryLimitPool::get_instance();
  size_t observed_reader_bytes = 0;
  size_t observed_read_pages = 0;
  if (ordinal) {
    ret = pages.bind_ordinal_input(holder, ordinal, count);
    if (ret) return ret;
    const size_t ext_before = pool.external_used();
    const size_t avail_before = pool.prefetch_available();
    const void *probe_row = nullptr;
    ret = pages.read_feature(0, first_lane.reader.get(), &first_lane.row,
                             &probe_row);
    if (ret) return ret;
    const size_t ext_after = pool.external_used();
    const size_t avail_after = pool.prefetch_available();
    if (ext_after > ext_before) observed_reader_bytes = ext_after - ext_before;
    const size_t total_delta =
        avail_before > avail_after ? avail_before - avail_after : 0;
    if (total_delta > observed_reader_bytes) {
      observed_read_pages = total_delta - observed_reader_bytes;
    }
  } else if (holder) {
    ret = pages.stage(holder.get());
    if (ret) return ret;
    holder.reset();
  }

  auto read = [&](Lane &lane, size_t i, const void **row) -> int {
    if (pages.feature_count())
      return pages.read_feature(i, lane.reader.get(), &lane.row, row);
    *row = features_->element(i);
    return *row ? 0 : IndexError_ReadData;
  };
  auto read_mean = [&](Lane &lane, size_t slot, VectorMean &mean) -> int {
    return lane.opt_scratch.empty() ? pages.read(slot, mean, lane.scratch)
                                    : pages.read(slot, mean, lane.opt_scratch);
  };
  auto write_mean = [&](Lane &lane, size_t slot, VectorMean &mean) -> int {
    return lane.opt_scratch.empty() ? pages.write(slot, mean, lane.scratch)
                                    : pages.write(slot, mean, lane.opt_scratch);
  };

  // 3. Populate initial centers and batch priors using the mandatory lane,
  // releasing temporary seeding state before sizing optional workers.
  for (size_t i = 0; i < k; ++i) {
    auto &center = candidate[i];
    if (cents.empty()) {
      const void *row = nullptr;
      ret = read(first_lane, sampler->pool()[i], &row);
      if (ret) return ret;
      center.mutable_buffer()->assign(static_cast<const char *>(row), width);
    }
    if (batch_) {
      // Preserve the type-specific conversion of prior means and counts.
      CentroidList prior_center;
      prior_center.push_back(center);
      auto seed = NewVectorMeanArray(meta_, prior_center);
      ret = pages.write(i, seed->at(0), first_lane.scratch);
      if (ret) return ret;
    }
  }
  sampler.reset();
  batch_prior = {};
  if (batch_) {
    for (const auto &seed : candidate) prior_scores.push_back(seed.score());
  }

  // 4. Admit optional workers strictly from remaining headroom without
  // waiting for reclaim or jeopardizing the already-viable single worker.
  ailego::OptionalBudgetedVector<Lane> extra_lanes;
  auto drop_optional_lanes = [&] {
    ailego::OptionalBudgetedVector<Lane>().swap(extra_lanes);
    pages.drop_optional_shards();
  };
  if (workers > 1) {
    const size_t page_size = ailego::MemoryLimitPool::page_buffer_size();
    const size_t mapped_row = ailego::BudgetedMappedBuffer::mapping_size(width);
    const size_t shard_bytes = k * stride;
    const size_t per_lane_shard_cost =
        pages.is_resident()
            ? shard_bytes
            : ailego::VecBufferPool::metadata_bytes_for_page_count(
                  (shard_bytes + ailego::kVectorPageSize - 1) /
                      ailego::kVectorPageSize,
                  /*writable=*/true, /*discard_on_close=*/true);
    const size_t reader_row_cost =
        ordinal ? std::max(observed_reader_bytes, mapped_row) : 0;
    size_t per_worker_pages = 0;
    if (ordinal) {
      per_worker_pages = std::max(observed_read_pages, mapped_row + page_size);
    } else if (!pages.is_resident()) {
      per_worker_pages = 2 * page_size;
    }

    auto sat_add = [](size_t a, size_t b) {
      return a <= SIZE_MAX - b ? a + b : SIZE_MAX;
    };
    auto sat_mul = [](size_t a, size_t b) {
      return (b == 0 || a <= SIZE_MAX / b) ? a * b : SIZE_MAX;
    };

    const size_t base_lane_cost =
        sat_add(sat_add(sums, k * sizeof(double)),
                sat_add(stride, sat_add(has_holder ? width : 0, sizeof(Lane))));
    const size_t per_lane_cost = sat_add(base_lane_cost, reader_row_cost);

    for (size_t i = 1; i < workers; ++i) {
      if (pool.capacity()) {
        const size_t next_extra = extra_lanes.size() + 1;
        const size_t total_lanes = next_extra + 1;
        const size_t pending_shards = sat_mul(next_extra, per_lane_shard_cost);
        const size_t concurrent_pages = sat_mul(total_lanes, per_worker_pages);
        const size_t required =
            sat_add(per_lane_cost, sat_add(pending_shards, concurrent_pages));
        if (pool.prefetch_available() < required) break;
      }
      try {
        Lane lane = make_lane(true);
        if (ordinal) {
          ret = ordinal->create_ordinal_reader(&lane.reader);
          if (ret == IndexError_NoMemory) break;
          if (ret) return ret;
          if (!lane.reader) return IndexError_Runtime;
          const void *probe_row = nullptr;
          ret = pages.read_feature(0, lane.reader.get(), &lane.row, &probe_row);
          if (ret == IndexError_NoMemory) break;
          if (ret) return ret;
        }
        extra_lanes.emplace_back(std::move(lane));
      } catch (const std::bad_alloc &) {
        break;
      }
    }

    while (!extra_lanes.empty()) {
      ret = pages.add_optional_shards(extra_lanes.size() * k);
      if (ret == 0) break;
      if (ret != IndexError_NoMemory) return ret;
      extra_lanes.resize(extra_lanes.size() / 2);
      if (extra_lanes.empty()) drop_optional_lanes();
    }
  }

  // Use the admitted lanes in place. Allocating a combined vector here
  // could wait for capacity held by the optional workers themselves.
  auto lane_count = [&] { return 1 + extra_lanes.size(); };
  auto lane_at = [&](size_t id) -> Lane & {
    return id == 0 ? first_lane : extra_lanes[id - 1];
  };

  auto assign = [&](size_t id) -> int {
    Lane &lane = lane_at(id);
    const size_t chunk = count / lane_count();
    const size_t begin = id * chunk;
    const size_t end = id + 1 == lane_count() ? count : begin + chunk;
    std::fill(lane.scores.begin(), lane.scores.end(), 0);
    size_t current = SIZE_MAX;
    auto flush = [&] {
      return current == SIZE_MAX ? 0 : write_mean(lane, current, *lane.mean);
    };
    for (size_t i = begin; i < end; ++i) {
      const void *row = nullptr;
      int status = read(lane, i, &row);
      if (status) return status;
      LinearSeeker::Document match(0, std::numeric_limits<float>::max());
      status = seeker_->seek(row, width, &match);
      if (status) return status;
      const size_t slot = pages.shard(id * k + match.index);
      if (slot != current) {
        status = flush();
        if (status) return status;
        status = read_mean(lane, slot, *lane.mean);
        if (status) return status;
        current = slot;
      }
      lane.scores[match.index] += match.score;
      if (!lane.mean->plus(row, width)) return IndexError_Mismatch;
    }
    return flush();
  };

  AILEGO_DEFER([&] { seeker_->reset(); });
  double cost = 0;
  uint32_t iter = 0;
  while (iter < max_iterations_) {
    ret = build_seeker(candidate);
    if (ret) return ret;
    ret = pages.clear_shards();
    if (ret == IndexError_NoMemory && !extra_lanes.empty()) {
      drop_optional_lanes();
      continue;
    }
    if (ret) return ret;
    std::atomic<int> error{0};
    ailego::LloydTasks tasks(*threads);
    for (size_t id = 0; id < lane_count(); ++id) {
      tasks.submit([&, id] {
        if (int status = assign(id)) {
          int expected = 0;
          error.compare_exchange_strong(expected, status);
        }
      });
    }
    ret = LloydIndexStatus(tasks.wait());
    const int iter_err = ret ? ret : error.load();
    if (iter_err == IndexError_NoMemory && !extra_lanes.empty()) {
      // Input is repeatable at this point (ordinal, staged, or mounted) and
      // candidate has not been mutated. Drop optional workers and retry.
      drop_optional_lanes();
      continue;
    }
    if (iter_err) return iter_err;

    auto &reduce = first_lane;
    for (size_t i = 0; i < k; ++i) {
      double score = 0;
      reduce.total->reset();
      if (batch_) {
        ret = pages.read(i, *reduce.total, reduce.scratch);
        if (ret) return ret;
        score = prior_scores[i];
      }
      for (size_t j = 0; j < lane_count(); ++j) {
        ret = pages.read(pages.shard(j * k + i), *reduce.mean, reduce.scratch);
        if (ret) return ret;
        reduce.total->merge(*reduce.mean);
        score += lane_at(j).scores[i];
      }
      candidate[i].set_score(score);
      candidate[i].set_follows(reduce.total->count());
      if (reduce.total->count() > 0) {
        reduce.total->mean(candidate[i].mutable_buffer());
      }
    }
    const double next = CalculateSSE(candidate);
    if (std::abs(next - cost) < epsilon_) break;
    cost = next;
    ++iter;
  }
  for (size_t i = 0; i < cents.size(); ++i) {
    candidate[i].mutable_similars()->swap(*cents[i].mutable_similars());
    candidate[i].mutable_subitems()->swap(*cents[i].mutable_subitems());
  }
  PurgeCentroids(candidate, purge_empty_);
  size_t retained = candidate.capacity() * sizeof(Centroid);
  for (const auto &item : candidate) {
    if (item.buffer().capacity() > std::string().capacity())
      retained += item.buffer().capacity() + 1;
  }
  pending.retain_at_most(retained);
  cents.swap(candidate);
  memory.swap(pending);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

int KmeansCluster::cluster_with_workspace(IndexThreads::Pointer threads,
                                          CentroidList &cents,
                                          ailego::MemoryReservation &memory) {
  if (budgeted())
    return train_budgeted(std::move(threads), nullptr, cents, memory);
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

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  if (cents.empty()) {
    if (cluster_count_ == 0) {
      LOG_ERROR("The count of cluster is unknown.");
      return IndexError_NoReady;
    }
    this->init_centroids(cluster_count_, &cents);
  }

  if (batch_) {
    batch_means_ = NewVectorMeanArray(meta_, cents);
    batch_scores_.clear();
    for (const auto &it : cents) {
      batch_scores_.push_back(it.score());
    }
  }

  double cost = 0.0;

  // we need to do clustering and update the centroids' follows, even if
  // cents.size() == 1. Otherwise, the centroid with empty follows will be
  // removed if purge_empty enabled
  for (uint32_t i = 0; (i < max_iterations_) && (cents.size() > 0); ++i) {
    double new_cost, new_epsilon;

    int result = this->clustering(threads.get(), cents, &new_cost);
    if (result != 0) {
      LOG_ERROR("(%u) Failed to cluster.", i + 1);
      return result;
    }

    new_epsilon = new_cost - cost;
    LOG_DEBUG("(%u) Updated %zu Clusters, %zu Features: %zu ms, %f -> %f = %f",
              i, cents.size(), features_->count(),
              (size_t)stamp.milli_seconds(), cost, new_cost, new_epsilon);
    stamp.reset();

    new_epsilon = std::abs(new_epsilon);
    if (new_epsilon < epsilon_) {
      break;
    }
    cost = new_cost;
  }

  // Purge the empty centroids
  PurgeCentroids(cents, purge_empty_);
  return 0;
}

int KmeansCluster::classify(IndexThreads::Pointer threads,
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

  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  result = this->update_clusters(threads.get(), cents);
  if (result != 0) return result;
  return this->update_features(threads.get(), cents);
}

int KmeansCluster::label(IndexThreads::Pointer threads,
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

  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  return this->update_labels(threads.get(), out);
}

bool KmeansCluster::is_valid() const {
  if (!seeker_ || !features_ || !features_->count()) {
    return false;
  }
  return true;
}

int KmeansCluster::clustering(IndexThreads *threads,
                              IndexCluster::CentroidList &cents, double *cost) {
  int result = this->build_seeker(cents);
  if (result != 0) {
    LOG_ERROR("Failed to build the seeker.");
    return result;
  }

  result = this->split_clusters(threads, cents);
  if (result != 0) return result;
  result = this->update_centroids(threads, cents);
  if (result != 0) return result;
  *cost = CalculateSSE(cents);
  return 0;
}

void KmeansCluster::update_params(const ailego::Params &params) {
  params.get(GENERAL_THREAD_COUNT, &thread_count_);
  params.get(GENERAL_CLUSTER_COUNT, &cluster_count_);
  params.get(KMEANS_CLUSTER_COUNT, &cluster_count_);
  params.get(KMEANS_CLUSTER_SHARD_FACTOR, &shard_factor_);
  params.get(KMEANS_CLUSTER_EPSILON, &epsilon_);
  params.get(KMEANS_CLUSTER_MAX_ITERATIONS, &max_iterations_);
  params.get(CLUSTER_BUDGET_WORKSPACE, &budget_workspace_);
  params.get(CLUSTER_TRAINING_STORAGE_PATH, &training_path_);
  params.get(CLUSTER_DEFAULT_STORAGE_PATH, &default_path_);
  params.get(KMEANS_CLUSTER_BATCH, &batch_);
  params.get(KMEANS_CLUSTER_PURGE_EMPTY, &purge_empty_);
}

int KmeansCluster::init_seeker() {
  seeker_.reset(new (std::nothrow) LinearSeeker);
  if (!seeker_) {
    LOG_ERROR("Failed to create linear seeker.");
    return IndexError_NoMemory;
  }

  int result = seeker_->init(meta_);
  if (result != 0) {
    LOG_ERROR("Failed to initialize linear seeker.");
    return result;
  }

  return 0;
}

int KmeansCluster::build_seeker(const IndexCluster::CentroidList &cents) {
  int result =
      seeker_->mount(std::make_shared<KmeansCentroidFeatures>(meta_, cents));
  if (result != 0) {
    LOG_ERROR("Failed to mount features for linear seeker.");
    return result;
  }

  return 0;
}

bool KmeansCluster::check_centroids(const IndexCluster::CentroidList &cents) {
  for (const auto &it : cents) {
    if (it.size() != meta_.element_size()) {
      return false;
    }
  }
  return true;
}

void KmeansCluster::init_centroids(size_t count,
                                   IndexCluster::CentroidList *out) {
  size_t feature_size = features_->element_size();
  size_t features_count = features_->count();
  size_t sample_count = std::min<size_t>(count, features_count);

  ailego::Reservoir<size_t> sampler(sample_count);
  for (size_t i = 0; i < features_count; ++i) {
    sampler.fill(i);
  }

  // Save centroids
  out->reserve(sampler.pool().size());
  for (auto i : sampler.pool()) {
    out->emplace_back(features_->element(i), feature_size);
  }
}

void KmeansCluster::init_containers(size_t shard_count) {
  if (!shard_cluster_means_) {
    shard_cluster_means_ = NewVectorMeanArray(meta_);
  }
  shard_cluster_means_->clear();
  shard_cluster_means_->resize(shard_count);
  shard_cluster_scores_.clear();
  shard_cluster_scores_.resize(shard_count);
}

void KmeansCluster::init_features_containers(size_t shard_count) {
  shard_cluster_features_.resize(shard_count);
  for (auto &features : shard_cluster_features_) {
    features.clear();
  }
}

int KmeansCluster::split_clusters(IndexThreads *threads,
                                  const IndexCluster::CentroidList &cents) {
  // Initilize containers
  this->init_containers(threads->count() * cents.size());
  // The seeker borrows the caller's centroids until all shards finish.
  ailego::LloydTasks tasks(*threads);

  // Initilize base information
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

    // Process in work thread
    tasks.submit(&KmeansCluster::split_clusters_thread, this, index, next_index,
                 threads);

    // Next index
    index = next_index;
  }
  return LloydIndexStatus(tasks.wait());
}

int KmeansCluster::update_centroids(IndexThreads *threads,
                                    IndexCluster::CentroidList &cents) {
  ailego::LloydTasks tasks(*threads);
  for (size_t i = 0; i < cents.size(); ++i) {
    tasks.submit(&KmeansCluster::update_centroid_thread, this, i, &cents);
  }
  return LloydIndexStatus(tasks.wait());
}

int KmeansCluster::update_clusters(IndexThreads *threads,
                                   const IndexCluster::CentroidList &cents) {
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
    // Process in work thread
    tasks.submit(&KmeansCluster::update_cluster_thread, this, index, next_index,
                 threads);

    // Next index
    index = next_index;
  }
  return LloydIndexStatus(tasks.wait());
}

int KmeansCluster::update_features(IndexThreads *threads,
                                   IndexCluster::CentroidList &cents) {
  ailego::LloydTasks tasks(*threads);
  for (size_t i = 0; i < cents.size(); ++i) {
    tasks.submit(&KmeansCluster::update_features_thread, this, i, &cents);
  }
  return LloydIndexStatus(tasks.wait());
}

int KmeansCluster::update_labels(IndexThreads *threads,
                                 std::vector<uint32_t> *labels) {
  size_t features_count = features_->count();
  size_t shard_count = std::max<size_t>(
      static_cast<size_t>(std::ceil(threads->count() * shard_factor_)), 1u);
  size_t fregment_count = (features_count + shard_count - 1) / shard_count;
  ailego::LloydTasks tasks(*threads);

  // Prepare buffer
  labels->resize(features_count);

  for (size_t i = 0, index = 0; (i != shard_count) && (index < features_count);
       ++i) {
    size_t next_index = index + fregment_count;
    if (next_index > features_count) {
      next_index = features_count;
    }

    // Process in work thread
    tasks.submit(&KmeansCluster::update_labels_thread, this, index, next_index,
                 labels);

    // Next index
    index = next_index;
  }
  return LloydIndexStatus(tasks.wait());
}

void KmeansCluster::split_clusters_thread(size_t index_begin, size_t index_end,
                                          const IndexThreads *threads) {
  size_t feature_size = features_->element_size();
  size_t thread_offset = threads->indexof_this() * seeker_->original()->count();

  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    // ignore error
    seeker_->seek(feat, meta_.element_size(), &result);

    size_t sel_column = thread_offset + result.index;
    shard_cluster_scores_[sel_column] += result.score;
    shard_cluster_means_->at(sel_column).plus(feat, feature_size);
  }
}

void KmeansCluster::update_centroid_thread(size_t column,
                                           IndexCluster::CentroidList *out) {
  size_t cluster_count = out->size();
  double cluster_score = 0.0;

  // Create Accumulator
  std::shared_ptr<VectorMean> accum = NewVectorMean(meta_);
  if (batch_) {
    cluster_score += batch_scores_[column];
    accum->merge(batch_means_->at(column));
  }

  // Compute the score of centroid
  for (size_t i = column; i < shard_cluster_scores_.size();
       i += cluster_count) {
    cluster_score += shard_cluster_scores_[i];
    accum->merge(shard_cluster_means_->at(i));
  }

  // Update centroid
  IndexCluster::Centroid *centroid = &(out->at(column));
  centroid->set_score(cluster_score);
  centroid->set_follows(accum->count());
  accum->mean(centroid->mutable_buffer());
}

void KmeansCluster::update_cluster_thread(size_t index_begin, size_t index_end,
                                          const IndexThreads *threads) {
  size_t thread_offset = threads->indexof_this() * seeker_->original()->count();

  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    // ignore error
    seeker_->seek(feat, meta_.element_size(), &result);

    size_t sel_column = thread_offset + result.index;
    shard_cluster_features_[sel_column].emplace_back(feat);
  }
}

void KmeansCluster::update_features_thread(size_t column,
                                           IndexCluster::CentroidList *out) {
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

void KmeansCluster::update_labels_thread(size_t index_begin, size_t index_end,
                                         std::vector<uint32_t> *labels) {
  for (size_t i = index_begin; i != index_end; ++i) {
    const void *feat = features_->element(i);
    LinearSeeker::Document result(0, std::numeric_limits<float>::max());

    // ignore error
    seeker_->seek(feat, meta_.element_size(), &result);
    (*labels)[i] = static_cast<uint32_t>(result.index);
  }
}

INDEX_FACTORY_REGISTER_CLUSTER_ALIAS(KmeansCluster, KmeansCluster, false);
INDEX_FACTORY_REGISTER_CLUSTER_ALIAS(BatchKmeansCluster, KmeansCluster, true);

}  // namespace core
}  // namespace zvec
