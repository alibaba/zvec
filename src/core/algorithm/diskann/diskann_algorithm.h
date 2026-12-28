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

#include <mutex>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_meta.h>
#include "diskann_context.h"

namespace zvec {
namespace core {

class DiskAnnAlgorithm {
 public:
  typedef std::unique_ptr<DiskAnnAlgorithm> UPointer;

 public:
  DiskAnnAlgorithm(DiskAnnEntity &entity, uint32_t max_degree,
                   size_t thread_count = 1);

  size_t lock_count() const {
    return lock_pool_.size();
  }

 public:
  int add_node(diskann_id_t id, DiskAnnContext *ctx);
  int prune_node(diskann_id_t id, DiskAnnContext *ctx);

 private:
  int search_neighbor_and_prune(diskann_id_t id, DiskAnnBuildIds &pruned_list,
                                DiskAnnContext *ctx);
  template <bool Buffered, class Visit>
  int iterate_to_fixed_point(const DiskAnnBuildIds &init_ids,
                             diskann_id_t excluded, DiskAnnContext *ctx,
                             Visit &visit);
  int prune_neighbors(diskann_id_t id, PruneCandidates &pool,
                      DiskAnnBuildIds &pruned_list, DiskAnnContext *ctx);
  int collect_prune_candidates(diskann_id_t center,
                               DiskAnnNeighborView neighbors,
                               PruneCandidates &pool, DiskAnnContext *ctx);
  int inter_insert(diskann_id_t id, DiskAnnBuildIds &pruned_list,
                   DiskAnnContext *ctx);
  int occlude_list(diskann_id_t id, PruneCandidates &pool,
                   DiskAnnBuildIds &result, DiskAnnContext *ctx);

  DiskAnnBuildIds get_init_ids(DiskAnnContext *ctx);

 private:
  static constexpr uint32_t kLockCnt{1U << 16};

  DiskAnnEntity &entity_;
  const DiskAnnBuildIds::allocator_type build_allocator_;

  uint32_t max_degree_{DiskAnnEntity::kDefaultMaxDegree};
  uint32_t max_candidate_size_{DiskAnnEntity::kDefaultMaxOcclusionSize};

  ailego::ConditionalBudgetedVector<std::mutex> lock_pool_;

  //! Acquire the striped lock guarding the given id (RAII).
  [[nodiscard]] std::unique_lock<std::mutex> lock_for(diskann_id_t id) {
    return std::unique_lock<std::mutex>(
        lock_pool_[id & (lock_pool_.size() - 1)]);
  }

  float alpha_{DiskAnnEntity::kDefaultAlpha};
  bool saturate_graph_{true};
};

}  // namespace core
}  // namespace zvec
