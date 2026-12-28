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

#include "diskann_algorithm.h"
#include <algorithm>
#include <cstring>
#include <set>
#include <ailego/pattern/defer.h>
#include <zvec/core/framework/index_holder.h>
#include "diskann_util.h"

namespace zvec {
namespace core {

DiskAnnAlgorithm::DiskAnnAlgorithm(DiskAnnEntity &entity, uint32_t max_degree,
                                   size_t thread_count)
    : entity_(entity),
      build_allocator_(entity.build_allocator()),
      max_degree_(max_degree) {
  if (!entity_.buffered_build()) {
    decltype(lock_pool_)(kLockCnt, build_allocator_).swap(lock_pool_);
    return;
  }
  const size_t concurrency = std::max<size_t>(1, thread_count);
  const size_t target = std::max<size_t>(
      1, std::min<size_t>(entity.doc_cnt(), concurrency >= kLockCnt / 64
                                                ? kLockCnt
                                                : concurrency * 64));
  size_t count = 1;
  while (count * 2 <= target) count *= 2;
  decltype(lock_pool_)(count, build_allocator_).swap(lock_pool_);
}

DiskAnnBuildIds DiskAnnAlgorithm::get_init_ids(DiskAnnContext *ctx) {
  const auto &entity = ctx->get_entity();

  DiskAnnBuildIds init_ids(build_allocator_);

  init_ids.emplace_back(entity.medoid());

  return init_ids;
}

int DiskAnnAlgorithm::add_node(diskann_id_t id, DiskAnnContext *ctx) try {
  if (!entity_.buffered_build()) {
    const auto *vector = entity_.get_vector(id);
    if (!vector) return IndexError_ReadData;
    ctx->reset_query(vector);
  } else {
    // reset_query copies the row. Release the page before traversal.
    IndexStorage::MemoryBlock block;
    const int ret = entity_.read_vector(id, block);
    if (ret != 0) {
      return ret;
    }
    if (block.data() == nullptr) {
      return IndexError_ReadData;
    }
    ctx->reset_query(block.data());
  }

  DiskAnnBuildIds pruned_list(build_allocator_);

  int ret = search_neighbor_and_prune(id, pruned_list, ctx);
  if (ret != 0) {
    return ret;
  }

  {
    auto lock = lock_for(id);
    ret = entity_.set_neighbors(id, pruned_list);
    if (ret != 0) {
      return ret;
    }
  }

  return inter_insert(id, pruned_list, ctx);
} catch (const std::bad_alloc &) {
  ctx->best_list_nodes().release();
  ctx->clear();
  return IndexError_NoMemory;
}

int DiskAnnAlgorithm::prune_node(diskann_id_t id, DiskAnnContext *ctx) try {
  DistCalculator &dc = ctx->dist_calculator();
  dc.clear();

  DiskAnnBuildIds scratch(build_allocator_);
  DiskAnnNeighborView neighbors;
  {
    // Final-prune workers own disjoint rows. Only paged rows need a snapshot.
    std::unique_lock<std::mutex> lock;
    if (entity_.buffered_build()) lock = lock_for(id);
    const int ret = entity_.neighbor_view(id, scratch, neighbors);
    if (ret != 0) return ret;
  }

  if (neighbors.size() > max_degree_) {
    PruneCandidates dummy_pool(build_allocator_);
    DiskAnnBuildIds new_out_neighbors(build_allocator_);
    int ret = collect_prune_candidates(id, neighbors, dummy_pool, ctx);
    if (ret != 0) return ret;

    ret = prune_neighbors(id, dummy_pool, new_out_neighbors, ctx);
    if (ret != 0) {
      return ret;
    }

    {
      auto lock = lock_for(id);
      ret = entity_.set_neighbors(id, new_out_neighbors);
      if (ret != 0) {
        return ret;
      }
    }
  }

  return 0;
} catch (const std::bad_alloc &) {
  ctx->clear();
  return IndexError_NoMemory;
}

int DiskAnnAlgorithm::inter_insert(diskann_id_t id,
                                   DiskAnnBuildIds &pruned_list,
                                   DiskAnnContext *ctx) {
  for (auto &des : pruned_list) {
    DiskAnnBuildIds new_neighbors(build_allocator_);
    bool need_prune = false;

    {
      auto lock = lock_for(des);

      DiskAnnNeighborView neighbors;
      const int ret = entity_.neighbor_view(des, new_neighbors, neighbors);
      if (ret != 0) {
        return ret;
      }

      bool found = false;
      for (diskann_id_t neighbor : neighbors) {
        if (neighbor == id) {
          found = true;
          break;
        }
      }

      if (!found) {
        if (neighbors.size() <
            static_cast<uint64_t>(DiskAnnEntity::kDefaultGraphSlackFactor *
                                  max_degree_)) {
          const int add_ret = entity_.add_neighbor(des, id);
          if (add_ret != 0) {
            return add_ret;
          }
          need_prune = false;
        } else {
          // Only the prune path consumes this row after the lock is released.
          if (!entity_.buffered_build()) {
            new_neighbors.reserve(neighbors.size() + 1);
            new_neighbors.assign(neighbors.begin(), neighbors.end());
          }
          new_neighbors.push_back(id);

          need_prune = true;
        }
      }
    }

    if (need_prune) {
      PruneCandidates new_pool(build_allocator_);

      size_t reserve_size = static_cast<size_t>(std::ceil(
          1.05 * DiskAnnEntity::kDefaultGraphSlackFactor * max_degree_));

      new_pool.reserve(std::min<size_t>(reserve_size, max_candidate_size_));

      int ret = collect_prune_candidates(
          des, {new_neighbors.data(), new_neighbors.size()}, new_pool, ctx);
      if (ret != 0) return ret;

      DiskAnnBuildIds new_pruned_neighbors(build_allocator_);
      ret = prune_neighbors(des, new_pool, new_pruned_neighbors, ctx);
      if (ret != 0) {
        return ret;
      }

      {
        auto lock = lock_for(des);
        ret = entity_.set_neighbors(des, new_pruned_neighbors);
        if (ret != 0) {
          return ret;
        }
      }
    }
  }

  return 0;
}

template <bool Buffered, class Visit>
int DiskAnnAlgorithm::iterate_to_fixed_point(const DiskAnnBuildIds &init_ids,
                                             diskann_id_t excluded,
                                             DiskAnnContext *ctx,
                                             Visit &visit) {
  DistCalculator &dc = ctx->dist_calculator();
  auto &expanded_nodes = ctx->expanded_nodes();
  expanded_nodes.clear();
  NeighborPriorityQueue &best_list_nodes = ctx->best_list_nodes();

  best_list_nodes.reserve(ctx->list_size());

  for (auto id : init_ids) {
    float distance;
    if (!Buffered) {
      distance = dc.dist(id);
    } else {
      IndexStorage::MemoryBlock block;
      const int ret = entity_.read_vector(id, block);
      if (ret != 0) return ret;
      distance = dc.dist(block.data());
    }
    if (dc.error()) {
      return dc.error_code();
    }

    Neighbor nn = Neighbor(id, distance);
    best_list_nodes.insert(nn);
  }

  while (best_list_nodes.has_unexpanded_node()) {
    auto neighbor = best_list_nodes.closest_unexpanded();
    auto node_id = neighbor.id;

    if (!Buffered) {
      expanded_nodes.emplace_back(neighbor);
    } else {
      CollectPruneCandidate(expanded_nodes, neighbor, excluded,
                            max_candidate_size_);
    }

    DiskAnnBuildIds id_scratch(build_allocator_);
    {
      auto lock = lock_for(node_id);
      DiskAnnBuildIds scratch(build_allocator_);
      DiskAnnNeighborView neighbors;
      const int ret = entity_.neighbor_view(node_id, scratch, neighbors);
      if (ret != 0) {
        return ret;
      }

      for (diskann_id_t neighbor_id : neighbors) {
        if (visit.visited(neighbor_id)) continue;
        id_scratch.push_back(neighbor_id);
        visit.set_visited(neighbor_id);
      }
    }

    if (!entity_.prefer_vector_batch()) {
      // Keep the in-memory builder's scalar fast path unchanged.
      for (diskann_id_t id : id_scratch) {
        const float distance = dc.dist(id);
        if (dc.error()) return dc.error_code();
        best_list_nodes.insert(Neighbor(id, distance));
      }
      continue;
    }
    const int ret = dc.visit_vector_batches(
        id_scratch.data(), id_scratch.size(),
        [&](const diskann_id_t *ids, IndexStorage::MemoryBlock *blocks,
            size_t count) {
          for (size_t i = 0; i < count; ++i) {
            const float distance = dc.dist(blocks[i].data());
            if (dc.error()) return dc.error_code();
            best_list_nodes.insert(Neighbor(ids[i], distance));
          }
          return 0;
        });
    if (ret) return ret;
  }

  return 0;
}

int DiskAnnAlgorithm::collect_prune_candidates(diskann_id_t center,
                                               DiskAnnNeighborView neighbors,
                                               PruneCandidates &pool,
                                               DiskAnnContext *ctx) {
  auto &dc = ctx->dist_calculator();
  if (std::none_of(neighbors.begin(), neighbors.end(),
                   [center](diskann_id_t id) { return id != center; }))
    return 0;

  // Allocate the bounded candidate workspace before optional vector retention.
  // Incremental growth temporarily charges both old and new allocations and
  // can reject a working set that fits, depending on the STL growth policy.
  // Duplicates may make the actual candidate set smaller than this bound, so
  // retain incremental growth when the upper bound cannot be reserved.
  try {
    pool.reserve(std::min(neighbors.size(), size_t(max_candidate_size_)));
  } catch (const std::bad_alloc &) {
  }
  const bool batch_reads = entity_.prefer_vector_batch();
  if (!batch_reads) {
    std::set<diskann_id_t> visited;
    for (const auto id : neighbors) {
      if (id == center || !visited.insert(id).second) continue;
      const float distance = dc.dist(center, id);
      if (dc.error()) return dc.error_code();
      pool.emplace_back(id, distance);
    }
    return 0;
  }

  IndexStorage::MemoryBlock center_block;
  const int center_ret = entity_.read_vector(center, center_block);
  if (center_ret != 0) return center_ret;
  if (!center_block.data()) return IndexError_ReadData;

  // The center stays pinned while each batch is compared.
  std::array<diskann_id_t, DiskAnnEntity::kVectorReadBatchSize - 1> ids;
  size_t count = 0;
  const auto collect = [&]() {
    return dc.visit_vector_batches(
        ids.data(), count,
        [&](const diskann_id_t *batch, IndexStorage::MemoryBlock *blocks,
            size_t n) {
          for (size_t i = 0; i < n; ++i) {
            const auto distance = dc.dist(center_block, blocks[i]);
            if (dc.error()) return dc.error_code();
            CollectPruneCandidate(pool, Neighbor(batch[i], distance), center,
                                  max_candidate_size_);
          }
          return 0;
        });
  };
  std::set<diskann_id_t, std::less<diskann_id_t>,
           DiskAnnBuildIds::allocator_type>
      visited(build_allocator_);
  for (const auto id : neighbors) {
    if (id == center || !visited.insert(id).second) continue;
    ids[count++] = id;
    if (count == ids.size()) {
      const int ret = collect();
      if (ret != 0) return ret;
      count = 0;
    }
  }
  return count ? collect() : 0;
}

int DiskAnnAlgorithm::occlude_list(diskann_id_t id, PruneCandidates &pool,
                                   DiskAnnBuildIds &result,
                                   DiskAnnContext *ctx) {
  if (pool.size() == 0) return 0;

  DistCalculator &dc = ctx->dist_calculator();

  ailego_assert(std::is_sorted(pool.begin(), pool.end()));
  ailego_assert(result.size() == 0);

  if (pool.size() > max_candidate_size_) {
    pool.resize(max_candidate_size_);
  }

  auto &occlude_factor = ctx->occlude_factor();

  occlude_factor.clear();
  occlude_factor.insert(occlude_factor.end(), pool.size(), 0.0f);

  // Cache row bytes, never page pins across batches. If the copy leaves too
  // little space for a read, discard it before streaming the comparisons.
  const bool buffered = entity_.prefer_vector_batch();
  const size_t bytes = ctx->element_size();
  constexpr size_t batch = DiskAnnEntity::kVectorReadBatchSize;
  std::array<diskann_id_t, batch> ids;
  ailego::BudgetedAlignedBuffer vectors;
  if (buffered && pool.size() <= std::numeric_limits<size_t>::max() / bytes) {
    try {
      vectors.resize_optional(pool.size() * bytes, 32);
      auto *out = static_cast<uint8_t *>(vectors.data());
      for (size_t begin = 0; begin < pool.size(); begin += batch) {
        const size_t count = std::min(batch, pool.size() - begin);
        for (size_t i = 0; i < count; ++i) ids[i] = pool[begin + i].id;
        std::array<IndexStorage::MemoryBlock, batch> rows;
        const int ret = entity_.read_vectors(ids.data(), rows.data(), count);
        if (ret == IndexError_NoMemory) {
          vectors = {};
          break;
        }
        if (ret != 0) return ret;
        for (size_t i = 0; i < count; ++i) {
          if (!rows[i].data()) return IndexError_ReadData;
          std::memcpy(out, rows[i].data(), bytes);
          out += bytes;
        }
      }
    } catch (const std::bad_alloc &) {
      vectors = {};
    }
  }
  const auto *data = static_cast<const uint8_t *>(vectors.data());
  const auto update = [&](size_t t, float djk) {
    occlude_factor[t] =
        (djk == 0) ? std::numeric_limits<float>::max()
                   : std::max(occlude_factor[t], pool[t].distance / djk);
  };

  float cur_alpha = 1;
  while (cur_alpha <= alpha_ && result.size() < max_degree_) {
    for (auto iter = pool.begin();
         result.size() < max_degree_ && iter != pool.end(); ++iter) {
      if (occlude_factor[iter - pool.begin()] > cur_alpha) {
        continue;
      }

      occlude_factor[iter - pool.begin()] = std::numeric_limits<float>::max();

      if (iter->id != id) {
        result.push_back(iter->id);
      }

      const size_t pivot = iter - pool.begin();
      if (!buffered || data) {
        for (size_t t = pivot + 1; t < pool.size(); ++t) {
          if (occlude_factor[t] > alpha_) continue;
          const float djk =
              data ? dc.compare_rows(data + t * bytes, data + pivot * bytes)
                   : dc.dist(pool[t].id, iter->id);
          if (dc.error()) return dc.error_code();
          update(t, djk);
        }
        continue;
      }

      // Count the pivot against the same pin limit on the low-memory path.
      IndexStorage::MemoryBlock row;
      std::array<size_t, batch - 1> positions;
      for (size_t t = pivot + 1; t < pool.size();) {
        size_t count = 0;
        for (; t < pool.size() && count < positions.size(); ++t) {
          if (occlude_factor[t] > alpha_) continue;
          positions[count] = t;
          ids[count++] = pool[t].id;
        }
        if (!count) break;
        if (!row.data()) {
          const int ret = entity_.read_vector(iter->id, row);
          if (ret != 0) return ret;
        }
        const int ret = dc.visit_vector_batches(
            ids.data(), count,
            [&](const diskann_id_t *first, IndexStorage::MemoryBlock *rows,
                size_t n) {
              for (size_t i = 0; i < n; ++i)
                update(positions[first - ids.data() + i],
                       dc.dist(rows[i], row));
              return dc.error_code();
            });
        if (ret != 0) return ret;
      }
    }
    cur_alpha *= 1.2f;
  }

  return 0;
}

int DiskAnnAlgorithm::prune_neighbors(diskann_id_t id, PruneCandidates &pool,
                                      DiskAnnBuildIds &pruned_list,
                                      DiskAnnContext *ctx) {
  if (pool.size() == 0) {
    pruned_list.clear();
    return 0;
  }

  std::sort(pool.begin(), pool.end());

  pruned_list.clear();
  pruned_list.reserve(max_degree_);
  const int ret = occlude_list(id, pool, pruned_list, ctx);
  if (ret != 0) {
    return ret;
  }

  ailego_assert(pruned_list.size() <= max_degree_);

  if (saturate_graph_ && alpha_ > 1) {
    for (const auto &node : pool) {
      if (pruned_list.size() >= max_degree_) {
        break;
      }

      if ((std::find(pruned_list.begin(), pruned_list.end(), node.id) ==
           pruned_list.end()) &&
          node.id != id) {
        pruned_list.push_back(node.id);
      }
    }
  }

  return 0;
}

int DiskAnnAlgorithm::search_neighbor_and_prune(diskann_id_t id,
                                                DiskAnnBuildIds &pruned_list,
                                                DiskAnnContext *ctx) {
  const DiskAnnBuildIds init_ids = get_init_ids(ctx);

  int ret = build_allocator_.enabled()
                ? iterate_to_fixed_point<true>(init_ids, id, ctx,
                                               ctx->search_visit_filter())
                : iterate_to_fixed_point<false>(init_ids, id, ctx,
                                                ctx->mmap_visit_filter());
  if (ret != 0) {
    return ret;
  }

  auto &pool = ctx->expanded_nodes();
  pool.erase(std::remove_if(pool.begin(), pool.end(),
                            [id](const auto &node) { return node.id == id; }),
             pool.end());

  ret = prune_neighbors(id, pool, pruned_list, ctx);
  if (ret != 0) {
    return ret;
  }

  return 0;
}

}  // namespace core
}  // namespace zvec
