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
#include "hnsw_algorithm.h"

namespace zvec {
namespace core {

template <typename EntityType>
int HnswAlgorithm<EntityType>::add_node(node_id_t id, level_t level,
                                        HnswContext *ctx) {
  spin_lock_.lock();

  auto cur_max_level = entity_.cur_max_level();
  auto entry_point = entity_.entry_point();
  if (ailego_unlikely(entry_point == kInvalidNodeId)) {
    entity_.update_ep_and_level(id, level);
    spin_lock_.unlock();
    return 0;
  }
  spin_lock_.unlock();

  // Search and pruning may allocate while a new top level is being built.
  // Release the promotion lock on exceptions as well as on normal returns.
  std::unique_lock<std::mutex> level_lock(mutex_, std::defer_lock);
  if (ailego_unlikely(level > cur_max_level)) {
    level_lock.lock();
    // re-check max level
    cur_max_level = entity_.cur_max_level();
    entry_point = entity_.entry_point();
    if (level <= cur_max_level) {
      level_lock.unlock();
    }
  }

  level_t cur_level = cur_max_level;
  dist_t dist = ctx->batch_dist(entry_point);
  for (; cur_level > level; --cur_level) {
    select_entry_point(cur_level, &entry_point, &dist, ctx);
  }

  for (; cur_level >= 0; --cur_level) {
    search_neighbors(cur_level, &entry_point, &dist, ctx->level_topk(cur_level),
                     ctx);
  }

  // Keep the selected candidates until every reverse link is handled. The
  // queue node is reserved before the vector/key becomes visible.
  auto &slot = ctx->insertion_slot();
  if (slot.empty()) {
    const int ready = ctx->prepare_insertion(level, true);
    if (ready != 0) return ready;
  } else {
    ctx->level_topk(level);
  }
  auto &insertion = slot.front();
  insertion.id = id;
  insertion.level = 0;
  insertion.max_level = level;
  insertion.may_promote = level > cur_max_level;
  insertion.forward_done = false;
  insertion.reverse_index = 0;
  ctx->swap_build_candidates(insertion.candidates);
  AILEGO_DEFER([&] {
    if (!slot.empty()) {
      for (auto &heap : insertion.candidates) heap.clear();
      ctx->swap_build_candidates(insertion.candidates);
    }
  });
  const int ret =
      ctx->error() ? IndexError_Runtime : finish_insertion(insertion, ctx);
  if (insertion.replayable &&
      (ret == IndexError_NoMemory || ret == IndexError_ReadData)) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_insertions_.splice(pending_insertions_.end(), slot);
    pending_neighbors_.store(true, std::memory_order_release);
    return 0;
  }
  return ret;
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::search(HnswContext *ctx) const {
  spin_lock_.lock();
  auto max_level = entity_.cur_max_level();
  auto entry_point = entity_.entry_point();
  spin_lock_.unlock();

  if (ailego_unlikely(entry_point == kInvalidNodeId)) {
    return 0;
  }

  auto &dc = ctx->dist_calculator();
  dist_t dist =
      dc.has_refinement() ? dc.estimate(entry_point) : dc.dist(entry_point);
  if (ailego_unlikely(ctx->error())) return IndexError_Runtime;
  for (level_t cur_level = max_level; cur_level >= 1; --cur_level) {
    select_entry_point(cur_level, &entry_point, &dist, ctx);
    if (ailego_unlikely(ctx->error())) return IndexError_Runtime;
  }

  // Upper levels navigate with the cheap estimate. At level zero every heap
  // score, including the entry point, must use the complete estimate.
  if (dc.has_refinement()) {
    dist = dc.dist(entry_point);
    if (ailego_unlikely(ctx->error())) return IndexError_Runtime;
  }
  const uint32_t capacity = std::max(ctx->topk(), ctx->ef());
  if (!ctx->filter().is_valid() && !dc.has_refinement()) {
    ctx->search_heap().reset_pool(capacity, entity_.max_degree(0));
    const int ret = dispatch_search_neighbors(entry_point, dist, ctx);
    if (ailego_unlikely(ret != 0)) return ret;
  } else {
    auto &topk = ctx->search_heap().reset<TopkHeap>(capacity);
    search_neighbors(0, &entry_point, &dist, topk, ctx);
  }

  if (ailego_unlikely(ctx->error())) return IndexError_Runtime;
  if (ctx->group_by_search()) {
    expand_neighbors_by_group(ctx);
  } else {
    return ctx->pad_search_results();
  }

  return ctx->error() ? IndexError_Runtime : 0;
}

template <typename EntityType>
void HnswAlgorithm<EntityType>::select_entry_point(level_t level,
                                                   node_id_t *entry_point,
                                                   dist_t *dist,
                                                   HnswContext *ctx) const {
  const auto &entity = static_cast<const EntityType &>(ctx->get_entity());
  HnswDistCalculator &dc = ctx->dist_calculator();
  const bool use_provider = dc.has_provider();
  const bool has_extra_values = ctx->has_extra_values();
  std::vector<node_id_t> neighbor_ids;
  while (true) {
    {
      // Construction can update this list while another worker traverses it.
      // Snapshot IDs under the same lock used by the writer, then compute
      // distances without holding a node lock.
      std::lock_guard<std::mutex> node_lock(
          lock_pool_[*entry_point & kLockMask]);
      const auto neighbors = entity.get_neighbors_typed(level, *entry_point);
      neighbor_ids.clear();
      if (neighbors.size() != 0) {
        neighbor_ids.assign(neighbors.data, neighbors.data + neighbors.size());
      }
    }
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_neighbors())++;
    }
    uint32_t size = neighbor_ids.size();
    if (size == 0) {
      break;
    }

    std::vector<MemBlockType> neighbor_vec_blocks;
    std::vector<IndexStorage::MemoryBlock> provider_vec_blocks;
    int ret;
    if (ailego_unlikely(use_provider)) {
      ret = dc.get_vector(neighbor_ids.data(), size, provider_vec_blocks);
    } else {
      ret = entity.get_vector_typed(neighbor_ids.data(), size,
                                    neighbor_vec_blocks);
    }
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) {
      break;
    }

    bool find_closer = false;

    std::vector<float> dists(size);
    std::vector<const void *> neighbor_vecs(size);
    std::vector<const void *> neighbor_extra_values(has_extra_values ? size
                                                                     : 0);
    if (ailego_unlikely(use_provider)) {
      for (uint32_t i = 0; i < size; ++i) {
        neighbor_vecs[i] = provider_vec_blocks[i].data();
        if (has_extra_values) {
          neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
        }
      }
    } else {
      for (uint32_t i = 0; i < size; ++i) {
        neighbor_vecs[i] = neighbor_vec_blocks[i].data();
        if (has_extra_values) {
          neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
        }
      }
    }

    if (dc.has_refinement()) {
      for (uint32_t i = 0; i < size; ++i) {
        float lower;
        dists[i] = dc.estimate(neighbor_vecs[i], &lower);
      }
    } else {
      dc.batch_dist(neighbor_vecs.data(), size, dists.data(),
                    has_extra_values ? neighbor_extra_values.data() : nullptr);
    }
    if (ailego_unlikely(dc.error())) return;

    for (uint32_t i = 0; i < size; ++i) {
      dist_t cur_dist = dists[i];

      if (cur_dist < *dist) {
        *entry_point = neighbor_ids[i];
        *dist = cur_dist;
        find_closer = true;
      }
    }

    if (!find_closer) {
      break;
    }
  }

  return;
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::finish_insertion(
    HnswContext::PendingInsertion &insertion, HnswContext *ctx) {
  auto &dc = ctx->dist_calculator();
  const auto id = insertion.id;
  // Publish each lower level before working on the level above it.
  for (; insertion.level <= insertion.max_level; ++insertion.level) {
    const auto level = insertion.level;
    auto &heap = insertion.candidates[level];
    if (heap.empty()) continue;
    if (!insertion.forward_done) {
      std::lock_guard<std::mutex> node_lock(lock_pool_[id & kLockMask]);
      try {
        const int ret = update_neighbors(dc, id, level, heap, ctx);
        if (ret != 0) return ret;
      } catch (const std::bad_alloc &) {
        return IndexError_NoMemory;
      }
      insertion.forward_done = true;
    }
    while (insertion.reverse_index < heap.size()) {
      const auto &edge = heap[insertion.reverse_index];
      ctx->update_heap().clear();
      int ret;
      try {
        ret = reverse_update_neighbors(dc, edge.first, level, id, edge.second,
                                       ctx->update_heap(), ctx);
      } catch (const std::bad_alloc &) {
        // The candidate pair is still owned by this insertion.
        return IndexError_NoMemory;
      }
      if (ret != 0) return ret;
      ++insertion.reverse_index;
    }
    insertion.forward_done = false;
    insertion.reverse_index = 0;
  }

  if (insertion.may_promote) {
    std::lock_guard<ailego::SpinMutex> lock(spin_lock_);
    if (insertion.max_level > entity_.cur_max_level()) {
      entity_.update_ep_and_level(id, insertion.max_level);
    }
  }
  return 0;
}

// ============================================================================
// Search helper templates
//
// The query boundary selects a specialized inner loop:
//
//   fast_search_neighbors:       mmap/contiguous with direct vector pointers.
//   fast_search_neighbors_buffer: BufferStorage with page-backed MemoryBlocks.
//                                Both use BlockHeap (AVX2) or LinearPool
//                                (scalar) plus a concrete VisitFilterView.
//   dual_heap_search_neighbors:  CandidateHeap + TopkHeap + VisitFilter.
//                                Used for add_node, filtered
//                                search and upper levels for every backend.
// ============================================================================

// mmap/contiguous variant: resolve vectors via get_vector_ptr and use
// LinearPool or BlockHeap for top-k maintenance, with a concrete visit view.
// HeapType must expose push_block/has_next/pop; callers reset it before search.
template <typename EntityType, typename HeapType, typename Visit>
void fast_search_neighbors(const EntityType &entity, HeapType &pool,
                           Visit visit, HnswDistCalculator &dc,
                           HnswContext *ctx, node_id_t entry_point,
                           dist_t entry_dist, uint32_t prefetch_lines,
                           uint32_t prefetch_offset, std::mutex *node_locks,
                           uint32_t lock_mask) {
  const uint32_t max_deg = entity.max_degree(0);  // level 0 only

  visit.set_visited(entry_point);
  pool.push_block(&entry_dist, &entry_point, 1);

  uint32_t buf_capacity = max_deg;
  std::vector<node_id_t> neighbor_ids(buf_capacity);
  std::vector<float> dists(buf_capacity);
  std::vector<const void *> neighbor_vecs(buf_capacity);
  const bool has_extra_values = ctx->has_extra_values();
  std::vector<const void *> neighbor_extra_values(
      has_extra_values ? buf_capacity : 0);

  while (pool.has_next()) {
    auto current_node = pool.pop();

    std::unique_lock<std::mutex> node_lock;
    if (node_locks) {
      node_lock =
          std::unique_lock<std::mutex>(node_locks[current_node & lock_mask]);
    }
    const auto neighbors = entity.get_neighbors_typed(0, current_node);
    const uint32_t neighbor_count = neighbors.size();
    if (neighbor_count == 0) continue;

    if (neighbor_count > buf_capacity) {
      buf_capacity = neighbor_count;
      neighbor_ids.resize(buf_capacity);
      dists.resize(buf_capacity);
      neighbor_vecs.resize(buf_capacity);
      if (has_extra_values) {
        neighbor_extra_values.resize(buf_capacity);
      }
    }

    const node_id_t *ids = neighbors.data;
    if (node_lock.owns_lock()) {
      // Both growing and replacing a list can overwrite mapped neighbor IDs.
      // Snapshot the list under the writer's lock, then release it before
      // visiting neighbors and resolving vectors.
      std::copy_n(ids, neighbor_count, neighbor_ids.data());
      ids = neighbor_ids.data();
      node_lock.unlock();
    }
    ailego_prefetch(ids);

    const uint32_t po = std::min(neighbor_count, prefetch_offset);
    uint32_t unvisited_count = 0;
    uint32_t i = 0;

    // Phase 1: scan first `po` neighbors with prefetch.
    for (; i < po; ++i) {
      node_id_t node = ids[i];
      if (visit.visited(node)) continue;
      visit.set_visited(node);
      const void *vec_ptr = entity.get_vector_ptr(node);
      if (ailego_likely(vec_ptr != nullptr)) {
        ailego_prefetch_lines(vec_ptr, prefetch_lines);
      }
      neighbor_ids[unvisited_count] = node;
      neighbor_vecs[unvisited_count] = vec_ptr;
      if (has_extra_values) {
        neighbor_extra_values[unvisited_count] = ctx->get_extra_values(vec_ptr);
      }
      unvisited_count++;
    }

    // Phase 2: scan remaining neighbors.
    for (; i < neighbor_count; ++i) {
      node_id_t node = ids[i];
      if (visit.visited(node)) continue;
      visit.set_visited(node);
      neighbor_ids[unvisited_count] = node;
      neighbor_vecs[unvisited_count] = entity.get_vector_ptr(node);
      if (has_extra_values) {
        neighbor_extra_values[unvisited_count] =
            ctx->get_extra_values(neighbor_vecs[unvisited_count]);
      }
      unvisited_count++;
    }

    if (unvisited_count == 0) continue;
    dc.batch_dist(neighbor_vecs.data(), unvisited_count, dists.data(),
                  has_extra_values ? neighbor_extra_values.data() : nullptr);
    if (ailego_unlikely(dc.error())) return;

    pool.push_block(dists.data(), neighbor_ids.data(),
                    static_cast<int32_t>(unvisited_count));
  }
}

// BufferStorage variant of the level-0 fast path.  It intentionally keeps the
// MemoryBlocks alive through batch_dist(): a buffer-pool page may be evicted as
// soon as its last block is released.  Apart from vector resolution, this is
// the same graph traversal used by mmap, so selecting BufferStorage does not
// silently switch HNSW to the slower dual-heap algorithm.
template <typename EntityType, typename HeapType, typename Visit>
void fast_search_neighbors_buffer(const EntityType &entity, HeapType &pool,
                                  Visit visit, HnswDistCalculator &dc,
                                  HnswContext *ctx, node_id_t entry_point,
                                  dist_t entry_dist, uint32_t prefetch_lines,
                                  uint32_t prefetch_offset) {
  using MemBlockType = typename EntityType::MemoryBlock;

  const uint32_t max_deg = entity.max_degree(0);
  visit.set_visited(entry_point);
  pool.push_block(&entry_dist, &entry_point, 1);

  uint32_t buf_capacity = max_deg;
  std::vector<node_id_t> neighbor_ids(buf_capacity);
  std::vector<float> dists(buf_capacity);
  std::vector<const void *> neighbor_vecs(buf_capacity);
  std::vector<MemBlockType> neighbor_vec_blocks;
  neighbor_vec_blocks.reserve(buf_capacity);
  const bool has_extra_values = ctx->has_extra_values();
  std::vector<const void *> neighbor_extra_values(
      has_extra_values ? buf_capacity : 0);

  while (pool.has_next()) {
    const auto current_node = pool.pop();
    const auto neighbors = entity.get_neighbors_typed(0, current_node);
    ailego_prefetch(neighbors.data);

    if (neighbors.size() > buf_capacity) {
      buf_capacity = neighbors.size();
      neighbor_ids.resize(buf_capacity);
      dists.resize(buf_capacity);
      neighbor_vecs.resize(buf_capacity);
      neighbor_vec_blocks.reserve(buf_capacity);
      if (has_extra_values) {
        neighbor_extra_values.resize(buf_capacity);
      }
    }

    uint32_t unvisited_count = 0;
    for (uint32_t i = 0; i < neighbors.size(); ++i) {
      const node_id_t node = neighbors[i];
      if (visit.visited(node)) continue;
      visit.set_visited(node);
      neighbor_ids[unvisited_count++] = node;
    }
    if (unvisited_count == 0) continue;

    neighbor_vec_blocks.clear();
    if (ailego_unlikely(entity.get_vector_typed(neighbor_ids.data(),
                                                unvisited_count,
                                                neighbor_vec_blocks) != 0)) {
      break;
    }
    for (uint32_t i = 0; i < unvisited_count; ++i) {
      neighbor_vecs[i] = neighbor_vec_blocks[i].data();
      if (has_extra_values) {
        neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
      }
    }
    const uint32_t po = std::min(prefetch_offset, unvisited_count);
    for (uint32_t i = 0; i < po; ++i) {
      if (ailego_likely(neighbor_vecs[i] != nullptr)) {
        ailego_prefetch_lines(neighbor_vecs[i], prefetch_lines);
      }
    }

    dc.batch_dist(neighbor_vecs.data(), unvisited_count, dists.data(),
                  has_extra_values ? neighbor_extra_values.data() : nullptr);
    if (ailego_unlikely(dc.error())) return;
    pool.push_block(dists.data(), neighbor_ids.data(),
                    static_cast<int32_t>(unvisited_count));
  }
}

// ============================================================================
// dual_heap_search_neighbors: shared core for the fallback dual-heap path.
//
// Maintains a candidate min-heap + topk heap + VisitFilter.  Supports
// arbitrary levels, filters, and MemoryBlock types (BufferPool/Mmap).
// Also updates entry_point/dist for next-level continuation.
// ============================================================================
template <typename EntityType, typename MemBlockType, typename FilterFn>
void dual_heap_search_neighbors(const EntityType &entity, level_t level,
                                node_id_t *entry_point, dist_t *dist,
                                TopkHeap &topk, HnswContext *ctx,
                                HnswDistCalculator &dc, FilterFn &&filter,
                                std::mutex *node_locks, uint32_t lock_mask) {
  const uint32_t prefetch_offset = ctx->po();
  const size_t vector_lines = ailego_cache_line_count(entity.vector_size());
  const uint32_t prefetch_lines =
      ctx->pl() > 0 ? std::min<size_t>(ctx->pl(), vector_lines) : vector_lines;

  uint32_t buf_capacity = entity.max_degree(level);
  std::vector<node_id_t> neighbor_ids(buf_capacity);
  std::vector<MemBlockType> neighbor_vec_blocks;
  neighbor_vec_blocks.reserve(buf_capacity);
  std::vector<IndexStorage::MemoryBlock> provider_vec_blocks;
  std::vector<float> dists(buf_capacity);
  std::vector<const void *> neighbor_vecs(buf_capacity);
  const bool has_extra_values = ctx->has_extra_values();
  std::vector<const void *> neighbor_extra_values(
      has_extra_values ? buf_capacity : 0);

  const bool use_provider = dc.has_provider();
  if (ailego_unlikely(use_provider)) {
    provider_vec_blocks.reserve(buf_capacity);
  }

  VisitFilter &visit = ctx->visit_filter();
  CandidateHeap &candidates = ctx->candidates();

  candidates.clear();
  visit.clear();
  visit.set_visited(*entry_point);
  if (!filter(*entry_point)) {
    topk.emplace(*entry_point, *dist);
  }

  candidates.emplace(*entry_point, *dist);
  while (!candidates.empty() && !ctx->reach_scan_limit()) {
    auto top = candidates.begin();
    node_id_t main_node = top->first;
    dist_t main_dist = top->second;

    if (topk.full() && main_dist > topk[0].second) {
      break;
    }

    candidates.pop();
    uint32_t size = 0;
    {
      std::lock_guard<std::mutex> node_lock(node_locks[main_node & lock_mask]);
      const auto neighbors = entity.get_neighbors_typed(level, main_node);
      ailego_prefetch(neighbors.data);
      if (ailego_unlikely(ctx->debugging())) {
        (*ctx->mutable_stats_get_neighbors())++;
      }

      if (neighbors.size() > buf_capacity) {
        buf_capacity = neighbors.size();
        neighbor_ids.resize(buf_capacity);
        neighbor_vec_blocks.resize(buf_capacity);
        dists.resize(buf_capacity);
        neighbor_vecs.resize(buf_capacity);
        if (has_extra_values) {
          neighbor_extra_values.resize(buf_capacity);
        }
      }

      for (uint32_t i = 0; i < neighbors.size(); ++i) {
        node_id_t node = neighbors[i];
        if (visit.visited(node)) {
          if (ailego_unlikely(ctx->debugging())) {
            (*ctx->mutable_stats_visit_dup_cnt())++;
          }
          continue;
        }
        visit.set_visited(node);
        neighbor_ids[size++] = node;
      }
    }
    if (size == 0) {
      continue;
    }

    neighbor_vec_blocks.clear();
    provider_vec_blocks.clear();
    int ret;
    if (ailego_unlikely(use_provider)) {
      ret = dc.get_vector(neighbor_ids.data(), size, provider_vec_blocks);
    } else {
      ret = entity.get_vector_typed(neighbor_ids.data(), size,
                                    neighbor_vec_blocks);
    }
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) {
      break;
    }

    if (ailego_unlikely(use_provider)) {
      for (uint32_t i = 0; i < size; ++i) {
        neighbor_vecs[i] = provider_vec_blocks[i].data();
        if (has_extra_values) {
          neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
        }
      }
    } else {
      for (uint32_t i = 0; i < size; ++i) {
        neighbor_vecs[i] = neighbor_vec_blocks[i].data();
        if (has_extra_values) {
          neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
        }
      }
    }

    // do prefetch
    for (uint32_t i = 0; i < std::min(prefetch_offset, size); ++i) {
      if (ailego_likely(neighbor_vecs[i] != nullptr)) {
        ailego_prefetch_lines(neighbor_vecs[i], prefetch_lines);
      }
    }

    if (!dc.has_refinement()) {
      dc.batch_dist(neighbor_vecs.data(), size, dists.data(),
                    has_extra_values ? neighbor_extra_values.data() : nullptr);
    }
    if (ailego_unlikely(dc.error())) return;

    for (uint32_t i = 0; i < size; ++i) {
      node_id_t node = neighbor_ids[i];
      dist_t cur_dist;
      if (dc.has_refinement()) {
        float lower;
        dc.estimate(neighbor_vecs[i], &lower);
        if (ailego_unlikely(dc.error())) return;
        if (topk.full() && lower >= topk[0].second) {
          dc.note_bound_pruned();
          continue;
        }
        cur_dist = dc.refine(neighbor_vecs[i]);
        if (ailego_unlikely(dc.error())) return;
      } else {
        cur_dist = dists[i];
      }

      // Match HNSW-RaBitQ: a candidate passing the bound may still extend the
      // traversal even when its full estimate cannot improve the result heap.
      if (dc.has_refinement() || (!topk.full()) || cur_dist < topk[0].second) {
        candidates.emplace(node, cur_dist);
        // update entry_point for next level scan
        if (cur_dist < *dist) {
          *entry_point = node;
          *dist = cur_dist;
        }
        if (!filter(node)) {
          topk.emplace(node, cur_dist);
        }
      }
    }
  }
}

// ============================================================================
// search_neighbors: fallback dual-heap path used for construction, filtered
// queries, and upper levels for every backend.
// ============================================================================
template <typename EntityType>
void HnswAlgorithm<EntityType>::search_neighbors(level_t level,
                                                 node_id_t *entry_point,
                                                 dist_t *dist, TopkHeap &topk,
                                                 HnswContext *ctx) const {
  const auto &entity = static_cast<const EntityType &>(ctx->get_entity());
  HnswDistCalculator &dc = ctx->dist_calculator();

  auto run_with_filter = [&](auto &&filter) {
    dual_heap_search_neighbors<EntityType, MemBlockType>(
        entity, level, entry_point, dist, topk, ctx, dc,
        std::forward<decltype(filter)>(filter), lock_pool_.data(), kLockMask);
  };

  if (ctx->filter().is_valid()) {
    auto filter = [&](node_id_t id) {
      return ctx->filter()(entity.key_of_existing_node_typed(id));
    };
    run_with_filter(filter);
  } else {
    run_with_filter([](node_id_t) { return false; });
  }
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::dispatch_search_neighbors(
    node_id_t entry_point, dist_t entry_dist, HnswContext *ctx) const {
  const auto &entity = static_cast<const EntityType &>(ctx->get_entity());
  const size_t vector_lines = ailego_cache_line_count(entity.vector_size());
  const uint32_t prefetch_lines =
      ctx->pl() > 0 ? std::min<size_t>(ctx->pl(), vector_lines) : vector_lines;
  const bool dispatched =
      dispatch_visit_filter(ctx->visit_filter(), [&](auto visit) {
        visit.clear();
        ctx->search_heap().dispatch([&](auto &pool) {
          using Heap = std::decay_t<decltype(pool)>;
          if constexpr (!std::is_same_v<Heap, TopkHeap>) {
            if constexpr (std::is_same_v<MemBlockType, MmapMemoryBlock>) {
              fast_search_neighbors(
                  entity, pool, visit, ctx->dist_calculator(), ctx, entry_point,
                  entry_dist, prefetch_lines, ctx->po(),
                  read_only_ ? nullptr : lock_pool_.data(), kLockMask);
            } else {
              fast_search_neighbors_buffer(
                  entity, pool, visit, ctx->dist_calculator(), ctx, entry_point,
                  entry_dist, prefetch_lines, ctx->po());
            }
          }
        });
      });
  if (ailego_unlikely(!dispatched)) {
    LOG_ERROR("Failed to dispatch HNSW visit filter, mode %d",
              ctx->visit_filter().get_mode());
    return IndexError_Runtime;
  }
  return 0;
}

template <typename EntityType>
void HnswAlgorithm<EntityType>::expand_neighbors_by_group(
    HnswContext *ctx) const {
  if (!ctx->group_by().is_valid()) {
    return;
  }

  const auto &entity = static_cast<const EntityType &>(ctx->get_entity());
  std::function<std::string(node_id_t)> group_by = [&](node_id_t id) {
    return ctx->group_by()(entity.key_of_existing_node_typed(id));
  };

  // devide into groups
  std::map<std::string, TopkHeap> &group_topk_heaps = ctx->group_topk_heaps();
  ctx->search_heap().for_each([&](node_id_t id, dist_t score) {
    std::string group_id = group_by(id);

    auto &topk_heap = group_topk_heaps[group_id];
    if (topk_heap.empty()) {
      topk_heap.limit(ctx->group_topk());
    }
    topk_heap.emplace(id, score);
    return true;
  });

  // stage 2, expand to reach group num as possible
  if (group_topk_heaps.size() < ctx->group_num()) {
    VisitFilter &visit = ctx->visit_filter();
    CandidateHeap &candidates = ctx->candidates();
    HnswDistCalculator &dc = ctx->dist_calculator();

    std::function<bool(node_id_t)> filter = [](node_id_t) { return false; };
    if (ctx->filter().is_valid()) {
      filter = [&](node_id_t id) {
        return ctx->filter()(entity.key_of_existing_node_typed(id));
      };
    }

    // refill to get enough groups
    candidates.clear();
    visit.clear();
    ctx->search_heap().for_each([&](node_id_t id, dist_t score) {
      visit.set_visited(id);
      candidates.emplace(id, score);
      return true;
    });

    std::vector<node_id_t> neighbor_ids;
    // do expand
    while (!candidates.empty() && !ctx->reach_scan_limit()) {
      auto top = candidates.begin();
      node_id_t main_node = top->first;

      candidates.pop();
      uint32_t size = 0;
      {
        std::unique_lock<std::mutex> node_lock;
        if (!read_only_) {
          node_lock =
              std::unique_lock<std::mutex>(lock_pool_[main_node & kLockMask]);
        }
        const auto neighbors = entity.get_neighbors_typed(0, main_node);
        if (ailego_unlikely(ctx->debugging())) {
          (*ctx->mutable_stats_get_neighbors())++;
        }

        neighbor_ids.resize(neighbors.size());
        for (uint32_t i = 0; i < neighbors.size(); ++i) {
          node_id_t node = neighbors[i];
          if (visit.visited(node)) {
            if (ailego_unlikely(ctx->debugging())) {
              (*ctx->mutable_stats_visit_dup_cnt())++;
            }
            continue;
          }
          visit.set_visited(node);
          neighbor_ids[size++] = node;
        }
      }
      if (size == 0) {
        continue;
      }

      std::vector<MemBlockType> neighbor_vec_blocks;
      int ret = entity.get_vector_typed(neighbor_ids.data(), size,
                                        neighbor_vec_blocks);
      if (ailego_unlikely(ctx->debugging())) {
        (*ctx->mutable_stats_get_vector())++;
      }
      if (ailego_unlikely(ret != 0)) {
        break;
      }

      std::vector<float> dists(size);
      std::vector<const void *> neighbor_vecs(size);
      const bool has_extra_values = ctx->has_extra_values();
      std::vector<const void *> neighbor_extra_values(has_extra_values ? size
                                                                       : 0);
      for (uint32_t i = 0; i < size; ++i) {
        neighbor_vecs[i] = neighbor_vec_blocks[i].data();
        if (has_extra_values) {
          neighbor_extra_values[i] = ctx->get_extra_values(neighbor_vecs[i]);
        }
      }
      dc.batch_dist(neighbor_vecs.data(), size, dists.data(),
                    has_extra_values ? neighbor_extra_values.data() : nullptr);
      if (ailego_unlikely(dc.error())) return;

      for (uint32_t i = 0; i < size; ++i) {
        node_id_t node = neighbor_ids[i];
        dist_t cur_dist = dists[i];

        if (!filter(node)) {
          std::string group_id = group_by(node);

          auto &topk_heap = group_topk_heaps[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit(ctx->group_topk());
          }
          topk_heap.emplace(node, cur_dist);

          if (group_topk_heaps.size() >= ctx->group_num()) {
            break;
          }
        }

        candidates.emplace(node, cur_dist);
      }
    }
  }
}

template <typename EntityType>
void HnswAlgorithm<EntityType>::retain_neighbors(NeighborKey key,
                                                 HnswContext *ctx) {
  auto &slot = ctx->neighbor_write_slot();
  slot.key() = key;
  std::lock_guard<std::mutex> lock(pending_mutex_);
  auto previous = pending_lists_.extract(key);
  pending_lists_.insert(std::move(slot));
  slot = std::move(previous);
  pending_neighbors_.store(true, std::memory_order_release);
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::write_neighbors(level_t level, node_id_t id,
                                               const NeighborList &list,
                                               HnswContext *ctx) {
  int ret = ctx->prepare_neighbor_write();
  if (ret != 0) return ret;
  try {
    ret = entity_.update_neighbors(level, id, list);
  } catch (const std::bad_alloc &) {
    ret = IndexError_NoMemory;
  }
  if (ret != 0) {
    auto &saved = ctx->neighbor_write_slot().mapped();
    if (&list != &saved) saved.assign(list.begin(), list.end());
    retain_neighbors({level, id}, ctx);
  } else if (ailego_unlikely(has_pending_neighbors())) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_lists_.erase({level, id});
    pending_neighbors_.store(
        !pending_lists_.empty() || !pending_insertions_.empty(),
        std::memory_order_release);
  }
  return 0;
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::flush_neighbors(
    const MakeBuildContext &make_context) try {
  IndexContext::Pointer context;
  while (has_pending_neighbors()) {
    NeighborKey key;
    HnswContext::PendingInsertion *insertion = nullptr;
    {
      std::lock_guard<std::mutex> lock(pending_mutex_);
      if (!pending_lists_.empty()) {
        key = pending_lists_.begin()->first;
      } else if (!pending_insertions_.empty()) {
        insertion = &pending_insertions_.front();
      } else {
        pending_neighbors_.store(false, std::memory_order_release);
        break;
      }
    }
    if (insertion) {
      // The streamer excludes writers and other flushes. A new context binds
      // the original build metric without retaining the insertion caller.
      if (!context) context = make_context();
      if (!context) return IndexError_NoMemory;
      auto *ctx = static_cast<HnswContext *>(context.get());
      const int ret = finish_insertion(*insertion, ctx);
      if (ret != 0) return ret;
      std::lock_guard<std::mutex> lock(pending_mutex_);
      pending_insertions_.pop_front();
      continue;
    }
    // Concurrent inserts can replace this list. Take its node stripe first,
    // as the insert path does, then replay the most recent version.
    const auto [level, id] = key;
    std::lock_guard<std::mutex> node_lock(lock_pool_[id & kLockMask]);
    const NeighborList *list;
    {
      std::lock_guard<std::mutex> lock(pending_mutex_);
      auto it = pending_lists_.find(key);
      if (it == pending_lists_.end()) continue;
      list = &it->second;
    }
    // The node stripe keeps this map element alive during storage I/O.
    const int ret = entity_.update_neighbors(level, id, *list);
    if (ret != 0) return ret;
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_lists_.erase(key);
  }
  return 0;
} catch (const std::bad_alloc &) {
  // Replaying a full list needs a temporary write buffer. Keep the list for
  // the next flush if that allocation fails.
  return IndexError_NoMemory;
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::update_neighbors(HnswDistCalculator &dc,
                                                node_id_t id, level_t level,
                                                TopkHeap &topk_heap,
                                                HnswContext *ctx) {
  const int ready = ctx->prepare_neighbor_write();
  if (ready != 0) return ready;
  topk_heap.sort();

  uint32_t max_neighbor_cnt = entity_.neighbor_cnt(level);
  if (topk_heap.size() <= static_cast<size_t>(entity_.prune_cnt())) {
    if (topk_heap.size() <= static_cast<size_t>(max_neighbor_cnt)) {
      return write_neighbors(level, id, topk_heap.container(), ctx);
    }
  }

  // Keep the input intact until every vector read and comparison succeeds.
  // A deferred insertion retries the same candidate set after an allocation
  // failure.
  auto &selected_indices = ctx->prune_selected_indices();
  selected_indices.clear();
  selected_indices.reserve(max_neighbor_cnt);
  if constexpr (std::is_same_v<EntityType, HnswBufferPoolStreamerEntity>) {
    const auto &read_entity =
        static_cast<const EntityType &>(ctx->get_entity());
    auto &prune_ids = ctx->prune_ids();
    auto &prune_blocks = ctx->prune_blocks();

    prune_ids.clear();
    prune_ids.reserve(topk_heap.size());
    for (const auto &candidate : topk_heap) {
      prune_ids.emplace_back(candidate.first);
    }
    prune_blocks.clear();
    // The active build metric may describe the provider's original vectors,
    // not the representation stored in the BufferPool entity.
    const int ret =
        dc.has_provider()
            ? dc.get_vector(prune_ids.data(), prune_ids.size(), prune_blocks)
            : read_entity.get_vector_for_prune(prune_ids.data(),
                                               prune_ids.size(), prune_blocks);
    if (ailego_unlikely(ret != 0)) {
      dc.set_error();
      return IndexError_Runtime;
    }

    for (size_t i = 0; i < topk_heap.size(); ++i) {
      dist_t cur_node_dist = topk_heap[i].second;
      bool good = true;
      for (const size_t selected : selected_indices) {
        const dist_t pair_distance =
            dc.dist(prune_blocks[i].data(), prune_blocks[selected].data());
        if (pair_distance <= cur_node_dist) {
          good = false;
          break;
        }
      }

      if (good) {
        selected_indices.emplace_back(i);
        if (selected_indices.size() >= max_neighbor_cnt) {
          break;
        }
      }
    }
    prune_blocks.clear();
  } else {
    for (size_t i = 0; i < topk_heap.size(); ++i) {
      node_id_t cur_node = topk_heap[i].first;
      dist_t cur_node_dist = topk_heap[i].second;
      bool good = true;
      for (const size_t selected : selected_indices) {
        dist_t tmp_dist = dc.dist(cur_node, topk_heap[selected].first);
        if (tmp_dist <= cur_node_dist) {
          good = false;
          break;
        }
      }

      if (good) {
        selected_indices.emplace_back(i);
        if (selected_indices.size() >= max_neighbor_cnt) {
          break;
        }
      }
    }
  }

  if (dc.error()) return IndexError_Runtime;
  uint32_t cur_size = 0;
  for (const size_t selected : selected_indices) {
    topk_heap.mutable_at(cur_size++) = topk_heap[selected];
  }

  // when after-prune neighbor count is too seldom,
  // we use this strategy to make-up enough edges
  // not only just make-up out-degrees
  // we also make-up enough in-degrees
  uint32_t min_neighbors = entity_.min_neighbor_cnt();
  for (size_t k = cur_size; cur_size < min_neighbors && k < topk_heap.size();
       ++k) {
    bool exist = false;
    for (size_t j = 0; j < cur_size; ++j) {
      if (topk_heap[j].first == topk_heap[k].first) {
        exist = true;
        break;
      }
    }
    if (!exist) {
      topk_heap.mutable_at(cur_size).first = topk_heap[k].first;
      topk_heap.mutable_at(cur_size).second = topk_heap[k].second;
      cur_size++;
    }
  }

  topk_heap.truncate(cur_size);
  return dc.error() ? IndexError_Runtime
                    : write_neighbors(level, id, topk_heap.container(), ctx);
}

template <typename EntityType>
int HnswAlgorithm<EntityType>::reverse_update_neighbors(
    HnswDistCalculator &dc, node_id_t id, level_t level, node_id_t link_id,
    dist_t dist, TopkHeap &update_heap, HnswContext *ctx) {
  const size_t max_neighbor_cnt = entity_.neighbor_cnt(level);

  const uint32_t lock_idx = id & kLockMask;
  std::unique_lock<std::mutex> node_lock(lock_pool_[lock_idx]);
  // The node stripe makes this snapshot and the following update one mutation.
  std::vector<node_id_t> pending_ids;
  bool pending = false;
  if (ailego_unlikely(has_pending_neighbors())) {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    auto it = pending_lists_.find({level, id});
    if (it != pending_lists_.end()) {
      pending = true;
      pending_ids.reserve(it->second.size());
      for (const auto &entry : it->second) pending_ids.push_back(entry.first);
    }
  }
  Neighbors neighbors;
  if (pending) {
    neighbors = Neighbors(pending_ids.size(), pending_ids.data());
  } else {
    const int ret = entity_.read_neighbors(level, id, &neighbors);
    if (ret != 0) return ret;
  }
  const size_t size = neighbors.size();
  ailego_assert_with(size <= max_neighbor_cnt, "invalid neighbor size");
  if (size < max_neighbor_cnt) {
    int ret = ctx->prepare_neighbor_write();
    if (ret != 0) return ret;
    if (!pending) {
      try {
        ret = entity_.add_neighbor(level, id, size, link_id);
      } catch (const std::bad_alloc &) {
        ret = IndexError_NoMemory;
      }
      if (ret == 0) return 0;
    }
    auto &list = ctx->neighbor_write_slot().mapped();
    list.clear();
    for (size_t i = 0; i < size; ++i) list.emplace_back(neighbors[i], 0);
    list.emplace_back(link_id, dist);
    if (pending) return write_neighbors(level, id, list, ctx);
    retain_neighbors({level, id}, ctx);
    return 0;
  }

  if constexpr (std::is_same_v<EntityType, HnswBufferPoolStreamerEntity>) {
    const auto &read_entity =
        static_cast<const EntityType &>(ctx->get_entity());
    // A wide level-0 list can require O(M^2) pairwise comparisons.  Resolving
    // each pair through HnswDistCalculator::dist(node_id, node_id) repeatedly
    // pins and releases the same BufferStorage pages and dominates high-M
    // construction.  Resolve the center and every candidate once, keep those
    // blocks alive for the prune, and preserve the existing scalar pruning
    // order exactly.
    auto &candidate_ids = ctx->prune_ids();
    auto &candidate_blocks = ctx->prune_blocks();

    candidate_ids.clear();
    candidate_ids.reserve(size + 2);
    candidate_ids.emplace_back(id);
    candidate_ids.emplace_back(link_id);
    for (size_t i = 0; i < size; ++i) {
      candidate_ids.emplace_back(neighbors[i]);
    }

    candidate_blocks.clear();
    const int ret =
        dc.has_provider()
            ? dc.get_vector(candidate_ids.data(), candidate_ids.size(),
                            candidate_blocks)
            : read_entity.get_vector_for_prune(
                  candidate_ids.data(), candidate_ids.size(), candidate_blocks);
    if (ailego_unlikely(ret != 0)) {
      dc.set_error();
      return IndexError_Runtime;
    }

    update_heap.clear();
    // Use block indices until pruning is complete.  This keeps sorted heap
    // entries directly associated with their pinned vectors without a hash
    // map.
    update_heap.emplace(1, dist);
    for (size_t i = 0; i < size; ++i) {
      const dist_t candidate_distance =
          dc.dist(candidate_blocks[0].data(), candidate_blocks[i + 2].data());
      update_heap.emplace(static_cast<node_id_t>(i + 2), candidate_distance);
    }
    update_heap.sort();

    size_t selected_count = 0;
    for (size_t i = 0; i < update_heap.size(); ++i) {
      const node_id_t candidate_block_index = update_heap[i].first;
      const dist_t candidate_distance = update_heap[i].second;
      bool good = true;
      if (selected_count != 0) {
        for (size_t j = 0; j < selected_count; ++j) {
          const dist_t pair_distance =
              dc.dist(candidate_blocks[candidate_block_index].data(),
                      candidate_blocks[update_heap[j].first].data());
          if (pair_distance <= candidate_distance) {
            good = false;
            break;
          }
        }
      }

      if (good) {
        update_heap.mutable_at(selected_count) = {candidate_block_index,
                                                  candidate_distance};
        ++selected_count;
        if (selected_count >= max_neighbor_cnt) {
          break;
        }
      }
    }

    update_heap.truncate(selected_count);
    for (auto &selected : update_heap.mutable_container()) {
      selected.first = candidate_ids[selected.first];
    }
    // Release the pruning pins so the adjacency write can recycle pages.
    candidate_blocks.clear();
  } else {
    update_heap.emplace(link_id, dist);
    for (size_t i = 0; i < size; ++i) {
      node_id_t node = neighbors[i];
      dist_t cur_dist = dc.dist(id, node);
      update_heap.emplace(node, cur_dist);
    }

    update_heap.sort();
    size_t cur_size = 0;
    for (size_t i = 0; i < update_heap.size(); ++i) {
      node_id_t cur_node = update_heap[i].first;
      dist_t cur_node_dist = update_heap[i].second;
      bool good = true;
      for (size_t j = 0; j < cur_size; ++j) {
        dist_t tmp_dist = dc.dist(cur_node, update_heap[j].first);
        if (tmp_dist <= cur_node_dist) {
          good = false;
          break;
        }
      }

      if (good) {
        update_heap.mutable_at(cur_size).first = cur_node;
        update_heap.mutable_at(cur_size).second = cur_node_dist;
        cur_size++;
        if (cur_size >= max_neighbor_cnt) {
          break;
        }
      }
    }

    update_heap.truncate(cur_size);
  }

  const int write_status =
      dc.error() ? IndexError_Runtime
                 : write_neighbors(level, id, update_heap.container(), ctx);
  node_lock.unlock();
  update_heap.clear();
  return write_status;
}

// Explicit template instantiation
template class HnswAlgorithm<HnswMmapStreamerEntity>;
template class HnswAlgorithm<HnswBufferPoolStreamerEntity>;
template class HnswAlgorithm<HnswContiguousStreamerEntity>;
template class HnswAlgorithm<HnswExternalStreamerEntity>;

}  // namespace core
}  // namespace zvec
