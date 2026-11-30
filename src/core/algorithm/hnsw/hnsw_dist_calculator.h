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
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_metric.h>
#include <zvec/core/framework/index_provider.h>
#include "hnsw_entity.h"

namespace zvec {
namespace core {

class HnswDistCalculator {
 public:
  typedef std::shared_ptr<HnswDistCalculator> Pointer;

 public:
  enum DistType {
    DIST_NONE = 0,
    DIST_DENSE = 1,
    DIST_HYBRID = 2,
    DIST_SPARSE = 3
  };

  enum class Status { kOk, kError, kMissingVector };

 public:
  //! Constructor
  HnswDistCalculator(const HnswEntity *entity,
                     const IndexMetric::Pointer &metric, uint32_t dim)
      : entity_(entity),
        distance_(metric ? metric->distance() : IndexMetric::MatrixDistance{}),
        batch_distance_(metric ? metric->batch_distance()
                               : IndexMetric::MatrixBatchDistance{}),
        query_(nullptr),
        dim_(dim),
        compare_cnt_(0) {}

  //! Constructor
  HnswDistCalculator(const HnswEntity *entity,
                     const IndexMetric::Pointer &metric, uint32_t dim,
                     const void *query)
      : entity_(entity),
        distance_(metric ? metric->distance() : IndexMetric::MatrixDistance{}),
        batch_distance_(metric ? metric->batch_distance()
                               : IndexMetric::MatrixBatchDistance{}),
        query_(query),
        dim_(dim),
        compare_cnt_(0) {}

  //! Constructor
  HnswDistCalculator(const HnswEntity *entity,
                     const IndexMetric::Pointer &metric)
      : entity_(entity),
        distance_(metric ? metric->distance() : IndexMetric::MatrixDistance{}),
        batch_distance_(metric ? metric->batch_distance()
                               : IndexMetric::MatrixBatchDistance{}),
        query_(nullptr),
        dim_(0),
        compare_cnt_(0) {}

  void update(const HnswEntity *entity, const IndexMetric::Pointer &metric) {
    entity_ = entity;
    distance_ = metric ? metric->distance() : IndexMetric::MatrixDistance{};
    batch_distance_ =
        metric ? metric->batch_distance() : IndexMetric::MatrixBatchDistance{};
  }

  void update(const HnswEntity *entity, const IndexMetric::Pointer &metric,
              uint32_t dim) {
    entity_ = entity;
    distance_ = metric ? metric->distance() : IndexMetric::MatrixDistance{};
    batch_distance_ =
        metric ? metric->batch_distance() : IndexMetric::MatrixBatchDistance{};
    dim_ = dim;
  }

  inline void update_distance(
      const IndexMetric::MatrixDistance &distance,
      const IndexMetric::MatrixBatchDistance &batch_distance) {
    distance_ = distance;
    batch_distance_ = batch_distance;
  }

  using EstimateDistance =
      std::function<void(const void *, const void *, float *, float *)>;

  void set_estimate_distance(EstimateDistance estimate) {
    estimate_distance_ = std::move(estimate);
  }
  bool has_refinement() const {
    return static_cast<bool>(estimate_distance_);
  }
  float estimate(const void *vector, float *lower_bound) {
    ++compare_cnt_;
    ++estimate_cnt_;
    if (!query_ || !estimate_distance_) {
      status_ = Status::kError;
      *lower_bound = 0;
      return 0;
    }
    if (!vector) {
      status_ = Status::kMissingVector;
      *lower_bound = 0;
      return 0;
    }
    float score;
    estimate_distance_(vector, query_, &score, lower_bound);
    return score;
  }
  float estimate(node_id_t id) {
    IndexStorage::MemoryBlock block;
    if (get_vector(id, block) != 0) {
      status_ = Status::kError;
      return 0;
    }
    float lower;
    return estimate(block.data(), &lower);
  }
  float refine(const void *vector) {
    // A refinement belongs to an already-counted coarse comparison.
    ++refinement_cnt_;
    return dist(vector, query_);
  }
  uint32_t estimate_count() const {
    return estimate_cnt_;
  }
  uint32_t refinement_count() const {
    return refinement_cnt_;
  }
  void note_bound_pruned() {
    ++bound_pruned_cnt_;
  }
  uint32_t bound_pruned_count() const {
    return bound_pruned_cnt_;
  }

  //! Update the dimension used by distance computation
  inline void set_dim(uint32_t dim) {
    dim_ = dim;
  }

  //! Reset query vector data
  inline void reset_query(const void *query) {
    status_ = Status::kOk;
    query_ = query;
  }

  //! Returns distance
  inline dist_t dist(const void *vec_lhs, const void *vec_rhs) {
    if (ailego_unlikely(vec_lhs == nullptr || vec_rhs == nullptr)) {
      LOG_ERROR("Nullptr of dense vector");
      status_ = Status::kError;
      return 0.0f;
    }

    float score{0.0f};

    if (ailego_unlikely(!distance_)) {
      LOG_ERROR("Distance function is not initialized");
      status_ = Status::kError;
      return 0.0f;
    }
    distance_(vec_lhs, vec_rhs, dim_, &score);

    return score;
  }

  //! Returns distance between query and vec.
  inline dist_t dist(const void *vec) {
    compare_cnt_++;

    return dist(vec, query_);
  }

  //! Return distance between query and node id.
  inline dist_t dist(node_id_t id) {
    compare_cnt_++;
    IndexStorage::MemoryBlock vec_block;
    int ret = get_vector(id, vec_block);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Get nullptr vector, id=%u", id);
      status_ = Status::kError;
      return 0.0f;
    }
    const void *feat = vec_block.data();
    if (ailego_unlikely(feat == nullptr)) {
      LOG_ERROR("Get nullptr vector, id=%u", id);
      status_ = Status::kMissingVector;
      return 0.0f;
    }

    return dist(feat, query_);
  }

  //! Return dist node lhs between node rhs
  inline dist_t dist(node_id_t lhs, node_id_t rhs) {
    compare_cnt_++;


    IndexStorage::MemoryBlock vec_block_feat;
    int ret = get_vector(lhs, vec_block_feat);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Get nullptr vector, id=%u", lhs);
      status_ = Status::kError;
      return 0.0f;
    }
    const void *feat = vec_block_feat.data();

    IndexStorage::MemoryBlock vec_block_query;
    ret = get_vector(rhs, vec_block_query);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Get nullptr vector, id=%u", rhs);
      status_ = Status::kError;
      return 0.0f;
    }
    const void *query = vec_block_query.data();
    if (ailego_unlikely(feat == nullptr || query == nullptr)) {
      LOG_ERROR("Get nullptr vector");
      status_ = Status::kError;
      return 0.0f;
    }

    return dist(feat, query);
  }

  dist_t operator()(const void *vec) {
    return dist(vec);
  }

  dist_t operator()(node_id_t i) {
    return dist(i);
  }

  dist_t operator()(node_id_t lhs, node_id_t rhs) {
    return dist(lhs, rhs);
  }

  void batch_dist(const void **vecs, size_t num, dist_t *distances,
                  const void **extra_values) {
    compare_cnt_++;

    if (num == 0) return;
    if (ailego_unlikely(vecs == nullptr || query_ == nullptr)) {
      LOG_ERROR("Nullptr of dense vector batch or query");
      status_ = Status::kError;
      std::fill(distances, distances + num, 0.0f);
      return;
    }
    for (size_t i = 0; i < num; ++i) {
      if (ailego_unlikely(vecs[i] == nullptr)) {
        LOG_ERROR("Get nullptr vector in batch, offset=%zu", i);
        status_ = Status::kMissingVector;
        std::fill(distances, distances + num, 0.0f);
        return;
      }
    }

    if (ailego_unlikely(!batch_distance_)) {
      LOG_ERROR("Batch distance function is not initialized");
      status_ = Status::kError;
      std::fill(distances, distances + num, 0.0f);
      return;
    }
    batch_distance_(vecs, query_, num, dim_, distances, extra_values);
  }

  inline dist_t batch_dist(const void *feat, const void *extra_values) {
    compare_cnt_++;

    if (ailego_unlikely(feat == nullptr || query_ == nullptr)) {
      LOG_ERROR("Get nullptr vector");
      status_ = Status::kError;
      return 0.0f;
    }
    dist_t score = 0;
    if (ailego_unlikely(!batch_distance_)) {
      LOG_ERROR("Batch distance function is not initialized");
      status_ = Status::kError;
      return 0.0f;
    }
    if (extra_values != nullptr) {
      batch_distance_(&feat, query_, 1, dim_, &score, &extra_values);
    } else {
      batch_distance_(&feat, query_, 1, dim_, &score, nullptr);
    }

    return score;
  }

  inline void clear() {
    compare_cnt_ = 0;
    estimate_cnt_ = refinement_cnt_ = bound_pruned_cnt_ = 0;
    status_ = Status::kOk;
  }

  inline void clear_compare_cnt() {
    compare_cnt_ = 0;
    estimate_cnt_ = refinement_cnt_ = bound_pruned_cnt_ = 0;
  }

  //! Both failure states stop graph traversal. External-vector queries may
  //! retry kMissingVector with a linear scan.
  inline bool error() const {
    return status_ != Status::kOk;
  }

  inline Status status() const {
    return status_;
  }

  inline void set_error() {
    status_ = Status::kError;
  }

  //! Get distances compute times
  inline uint32_t compare_cnt() const {
    return compare_cnt_;
  }

  inline uint32_t dimension() const {
    return dim_;
  }

  //! Bind a provider which supplies the original vectors, so vector
  //! fetches by node id go through it instead of the entity
  void set_provider(IndexProvider::Pointer provider) {
    provider_ = std::move(provider);
  }

  inline bool has_provider() const {
    return provider_ != nullptr;
  }

  //! Get a vector by node id, from the provider when set
  int get_vector(node_id_t id, IndexStorage::MemoryBlock &block) const {
    if (provider_) {
      key_t key = entity_->key_of_existing_node(id);
      if (ailego_unlikely(key == kInvalidKey)) {
        return IndexError_NoExist;
      }
      return provider_->get_vector(key, block);
    }
    return entity_->get_vector_borrowed(id, block);
  }

  //! Batch get vectors by node ids
  int get_vector(const node_id_t *ids, uint32_t count,
                 std::vector<IndexStorage::MemoryBlock> &vec_blocks) const {
    vec_blocks.reserve(vec_blocks.size() + count);
    for (uint32_t i = 0; i < count; ++i) {
      IndexStorage::MemoryBlock block;
      int ret = get_vector(ids[i], block);
      if (ailego_unlikely(ret != 0)) {
        return ret;
      }
      vec_blocks.push_back(std::move(block));
    }
    return 0;
  }

  HnswDistCalculator(const HnswDistCalculator &) = delete;
  HnswDistCalculator &operator=(const HnswDistCalculator &) = delete;

 private:
  const HnswEntity *entity_;

  IndexMetric::MatrixDistance distance_;
  IndexMetric::MatrixBatchDistance batch_distance_;

  const void *query_;
  uint32_t dim_;

  EstimateDistance estimate_distance_;
  uint32_t estimate_cnt_{0};
  uint32_t refinement_cnt_{0};
  uint32_t bound_pruned_cnt_{0};
  uint32_t compare_cnt_;  // record distance compute times
  // uint32_t compare_cnt_batch_;  // record batch distance compute time
  Status status_{Status::kOk};

  // get original vector, used to build graph
  IndexProvider::Pointer provider_{};
};

}  // namespace core
}  // namespace zvec
