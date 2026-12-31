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

#include <stdint.h>
#include <ailego/parallel/lock.h>
#include "hnsw_rabitq_context.h"
#include "hnsw_rabitq_dist_calculator.h"
#include "hnsw_rabitq_entity.h"
#include "rabitq_params.h"

namespace zvec {
namespace core {

struct HnswRabitqQueryEntity;

//! hnsw graph algorithm implement
class HnswRabitqQueryAlgorithm {
 public:
  typedef std::unique_ptr<HnswRabitqQueryAlgorithm> UPointer;

 public:
  //! Constructor
  explicit HnswRabitqQueryAlgorithm(HnswRabitqEntity &entity,
                                    size_t num_clusters,
                                    RabitqMetricType metric_type);

  //! Destructor
  ~HnswRabitqQueryAlgorithm() = default;

  //! Cleanup HnswRabitqQueryAlgorithm
  int cleanup();

  //! do knn search in graph
  //! return 0 on success, or errCode in failure. results saved in ctx
  int search(HnswRabitqQueryEntity *entity, HnswRabitqContext *ctx) const;

  //! Initiate HnswRabitqQueryAlgorithm
  int init() {
    level_probas_.clear();
    double level_mult =
        1 / std::log(static_cast<double>(entity_.scaling_factor()));
    for (int level = 0;; level++) {
      // refers faiss get_random_level alg
      double proba =
          std::exp(-level / level_mult) * (1 - std::exp(-1 / level_mult));
      if (proba < 1e-9) {
        break;
      }
      level_probas_.push_back(proba);
    }

    return 0;
  }

  //! Generate a random level
  //! return graph level
  uint32_t get_random_level() const {
    // gen rand float (0, 1)
    double f = mt_() / static_cast<float>(mt_.max());
    for (size_t level = 0; level < level_probas_.size(); level++) {
      if (f < level_probas_[level]) {
        return level;
      }
      f -= level_probas_[level];
    }
    return level_probas_.size() - 1;
  }
  void get_full_est(node_id_t id, EstimateRecord &res,
                    HnswRabitqQueryEntity &entity) const {
    return get_full_est(entity_.get_vector(id), res, entity);
  }

 private:
  //! Select in upper layer to get entry point for next layer search
  void select_entry_point(level_t level, node_id_t *entry_point,
                          EstimateRecord *dist, HnswRabitqContext *ctx,
                          HnswRabitqQueryEntity *entity) const;


  //! Given a node id and level, search the nearest neighbors in graph
  //! Note: the nearest neighbors result keeps in topk, and entry_point and
  //! dist will be updated to current level nearest node id and distance
  void search_neighbors(level_t level, node_id_t *entry_point,
                        EstimateRecord *dist, TopkHeap &topk,
                        HnswRabitqContext *ctx,
                        HnswRabitqQueryEntity *entity) const;


  //! expand neighbors until group nums are reached
  void expand_neighbors_by_group(TopkHeap &topk, HnswRabitqContext *ctx,
                                 HnswRabitqQueryEntity *query_entity) const;

  void get_full_est(const void *vector, EstimateRecord &res,
                    HnswRabitqQueryEntity &entity) const {
    // One-bit vectors have no extra codes or refinement factors.
    if (ex_bits_ == 0) {
      return get_bin_est(vector, res, entity);
    }
    get_multibit_est(vector, res, entity);
  }

  void get_bin_est(const void *vector, EstimateRecord &res,
                   HnswRabitqQueryEntity &entity) const;
  void get_multibit_est(const void *vector, EstimateRecord &res,
                        HnswRabitqQueryEntity &entity) const;

 public:
  HnswRabitqQueryAlgorithm(const HnswRabitqQueryAlgorithm &) = delete;
  HnswRabitqQueryAlgorithm &operator=(const HnswRabitqQueryAlgorithm &) =
      delete;


 private:
  static constexpr uint32_t kLockCnt{1U << 8};
  static constexpr uint32_t kLockMask{kLockCnt - 1U};

  HnswRabitqEntity &entity_;
  mutable std::mt19937 mt_{};
  std::vector<double> level_probas_{};

  mutable ailego::SpinMutex spin_lock_{};  // global spin lock
  std::mutex mutex_{};                     // global mutex
  // TODO: spin lock?
  std::vector<std::mutex> lock_pool_{};
  size_t num_clusters_{0};
  RabitqMetricType metric_type_{RabitqMetricType::kL2};
  size_t padded_dim_{0};
  size_t ex_bits_{0};
  float (*ip_func_)(const float *, const uint8_t *, size_t);
};

}  // namespace core
}  // namespace zvec
