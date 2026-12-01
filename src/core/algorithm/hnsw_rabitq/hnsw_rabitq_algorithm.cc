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
#include "hnsw_rabitq_algorithm.h"
#include <chrono>
#include "hnsw_rabitq_entity.h"

namespace zvec {
namespace core {

HnswRabitqAlgorithm::HnswRabitqAlgorithm(HnswRabitqStreamerEntity &entity)
    : entity_(entity),
      mt_(std::chrono::system_clock::now().time_since_epoch().count()),
      lock_pool_(kLockCnt) {}

int HnswRabitqAlgorithm::cleanup() {
  return 0;
}

int HnswRabitqAlgorithm::add_node(key_t key, bool with_id, level_t level,
                                  const void *encoded, HnswRabitqContext *ctx) {
  if (entity_.is_duplicate_key(key)) return IndexError_Duplicate;

  node_id_t id = static_cast<node_id_t>(key);
  auto store_vector = [&] {
    return with_id ? entity_.add_vector_with_id(level, id, encoded)
                   : entity_.add_vector(level, key, encoded, &id);
  };
  std::unique_lock<ailego::SpinMutex> entry_lock(spin_lock_);
  auto cur_max_level = entity_.cur_max_level();
  auto entry_point = entity_.entry_point();
  entry_lock.unlock();
  std::unique_lock<std::mutex> level_lock(mutex_, std::defer_lock);
  if (entry_point == kInvalidNodeId || level > cur_max_level) {
    level_lock.lock();
    // Only a writer holding level_lock can replace the entry point.
    cur_max_level = entity_.cur_max_level();
    entry_point = entity_.entry_point();
    if (entry_point == kInvalidNodeId) {
      int ret = store_vector();
      if (ret != 0) return ret;
      entry_lock.lock();
      entity_.update_ep_and_level(id, level);
      return 0;
    }
    if (level <= cur_max_level) level_lock.unlock();
  }

  level_t cur_level = cur_max_level;
  ResultRecord dist = ctx->dist_calculator()(entry_point);
  for (; cur_level > level; --cur_level) {
    int ret = select_entry_point(cur_level, &entry_point, &dist, ctx);
    if (ret != 0) return ret;
  }

  for (; cur_level >= 0; --cur_level) {
    int ret = search_neighbors(cur_level, &entry_point, &dist,
                               ctx->level_topk(cur_level), ctx);
    if (ret != 0) return ret;
  }

  // Discovery only reads existing nodes. Publish the new row after those
  // reads succeed so a failed batch cannot leave a key or ordinal behind.
  if (ctx->error()) return IndexError_ReadData;
  int ret = store_vector();
  if (ret != 0) return ret;

  // add neighbors from down level to top level, to avoid upper level visible
  // to knn_search but the under layer level not ready
  for (cur_level = 0; cur_level <= level; ++cur_level) {
    add_neighbors(id, cur_level, ctx->level_topk(cur_level), ctx);
    ctx->level_topk(cur_level).clear();
  }

  if (ailego_unlikely(level > cur_max_level)) {
    entry_lock.lock();
    entity_.update_ep_and_level(id, level);
  }

  return 0;
}

//! select_entry_point on hnsw level, ef = 1
int HnswRabitqAlgorithm::select_entry_point(level_t level,
                                            node_id_t *entry_point,
                                            ResultRecord *dist,
                                            HnswRabitqContext *ctx) const {
  auto &entity = ctx->get_entity();
  HnswRabitqAddDistCalculator &dc = ctx->dist_calculator();
  while (true) {
    const Neighbors neighbors = entity.get_neighbors(level, *entry_point);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_neighbors())++;
    }
    uint32_t size = neighbors.size();
    if (size == 0) {
      break;
    }

    IndexProvider::VectorBlocks neighbor_vec_blocks;
    int ret = dc.get_vectors(&neighbors[0], size, neighbor_vec_blocks);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) return ret;

    bool find_closer = false;

    std::vector<float> dists(size);
    std::vector<const void *> neighbor_vecs(size);
    for (uint32_t i = 0; i < size; ++i) {
      neighbor_vecs[i] = neighbor_vec_blocks[i].data();
    }

    dc.batch_dist(neighbor_vecs.data(), size, dists.data());

    for (uint32_t i = 0; i < size; ++i) {
      ResultRecord cur_dist = dists[i];

      if (cur_dist < *dist) {
        *entry_point = neighbors[i];
        *dist = cur_dist;
        find_closer = true;
      }
    }

    if (!find_closer) {
      break;
    }
  }

  return 0;
}

void HnswRabitqAlgorithm::add_neighbors(node_id_t id, level_t level,
                                        TopkHeap &topk_heap,
                                        HnswRabitqContext *ctx) {
  if (ailego_unlikely(topk_heap.size() == 0)) {
    return;
  }

  HnswRabitqAddDistCalculator &dc = ctx->dist_calculator();

  update_neighbors(dc, id, level, topk_heap);

  // reverse update neighbors
  for (size_t i = 0; i < topk_heap.size(); ++i) {
    reverse_update_neighbors(dc, topk_heap[i].first, level, id,
                             topk_heap[i].second, ctx->update_heap());
  }

  return;
}

int HnswRabitqAlgorithm::search_neighbors(level_t level, node_id_t *entry_point,
                                          ResultRecord *dist, TopkHeap &topk,
                                          HnswRabitqContext *ctx) const {
  const auto &entity = ctx->get_entity();
  HnswRabitqAddDistCalculator &dc = ctx->dist_calculator();
  VisitFilter &visit = ctx->visit_filter();
  CandidateHeap &candidates = ctx->candidates();
  std::function<bool(node_id_t)> filter = [](node_id_t) { return false; };
  if (ctx->filter().is_valid()) {
    filter = [&](node_id_t id) { return ctx->filter()(entity.get_key(id)); };
  }

  topk.clear();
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
    ResultRecord main_dist = top->second;

    if (topk.full() && main_dist > topk[0].second) {
      break;
    }

    candidates.pop();
    const Neighbors neighbors = entity.get_neighbors(level, main_node);
    ailego_prefetch(neighbors.data);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_neighbors())++;
    }

    std::vector<node_id_t> neighbor_ids(neighbors.size());
    uint32_t size = 0;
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
    if (size == 0) {
      continue;
    }

    IndexProvider::VectorBlocks neighbor_vec_blocks;
    int ret = dc.get_vectors(neighbor_ids.data(), size, neighbor_vec_blocks);
    if (ailego_unlikely(ctx->debugging())) {
      (*ctx->mutable_stats_get_vector())++;
    }
    if (ailego_unlikely(ret != 0)) return ret;

    // do prefetch
    static constexpr node_id_t BATCH_SIZE = 12;
    static constexpr node_id_t PREFETCH_STEP = 2;
    for (uint32_t i = 0; i < std::min(BATCH_SIZE * PREFETCH_STEP, size); ++i) {
      ailego_prefetch(neighbor_vec_blocks[i].data());
    }
    // done

    std::vector<float> dists(size);
    std::vector<const void *> neighbor_vecs(size);

    for (uint32_t i = 0; i < size; ++i) {
      neighbor_vecs[i] = neighbor_vec_blocks[i].data();
    }

    dc.batch_dist(neighbor_vecs.data(), size, dists.data());

    for (uint32_t i = 0; i < size; ++i) {
      node_id_t node = neighbor_ids[i];
      ResultRecord cur_dist = dists[i];

      if ((!topk.full()) || cur_dist < topk[0].second) {
        candidates.emplace(node, cur_dist);
        // update entry_point for next level scan
        if (cur_dist < *dist) {
          *entry_point = node;
          *dist = cur_dist;
        }
        if (!filter(node)) {
          topk.emplace(node, cur_dist);
        }
      }  // end if
    }  // end for
  }  // while

  return 0;
}

void HnswRabitqAlgorithm::update_neighbors(HnswRabitqAddDistCalculator &dc,
                                           node_id_t id, level_t level,
                                           TopkHeap &topk_heap) {
  topk_heap.sort();

  uint32_t max_neighbor_cnt = entity_.neighbor_cnt(level);
  if (topk_heap.size() <= static_cast<size_t>(entity_.prune_cnt())) {
    if (topk_heap.size() <= static_cast<size_t>(max_neighbor_cnt)) {
      entity_.update_neighbors(level, id, topk_heap.container());
      return;
    }
  }

  uint32_t cur_size = prune_neighbors(dc, topk_heap, max_neighbor_cnt);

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
  entity_.update_neighbors(level, id, topk_heap.container());

  return;
}

size_t HnswRabitqAlgorithm::prune_neighbors(HnswRabitqAddDistCalculator &dc,
                                            TopkHeap &topk_heap,
                                            size_t max_neighbor_cnt) {
  std::vector<node_id_t> candidate_ids(topk_heap.size());
  for (size_t i = 0; i < topk_heap.size(); ++i) {
    candidate_ids[i] = topk_heap[i].first;
  }

  IndexProvider::VectorBlocks candidate_blocks;
  int ret = dc.get_vectors(candidate_ids.data(),
                           static_cast<uint32_t>(candidate_ids.size()),
                           candidate_blocks);

  size_t cur_size = 0;
  if (ailego_likely(ret == 0)) {
    std::vector<const void *> candidate_vectors(candidate_blocks.size());
    for (size_t i = 0; i < candidate_blocks.size(); ++i) {
      candidate_vectors[i] = candidate_blocks[i].data();
    }

    for (size_t i = 0; i < topk_heap.size(); ++i) {
      node_id_t cur_node = topk_heap[i].first;
      ResultRecord cur_node_dist = topk_heap[i].second;
      const void *cur_vector = candidate_vectors[i];
      bool good = true;
      for (size_t j = 0; j < cur_size; ++j) {
        ResultRecord tmp_dist =
            dc.dist_cached(cur_vector, candidate_vectors[j]);
        if (tmp_dist <= cur_node_dist) {
          good = false;
          break;
        }
      }

      if (good) {
        topk_heap.mutable_at(cur_size).first = cur_node;
        topk_heap.mutable_at(cur_size).second = cur_node_dist;
        candidate_vectors[cur_size] = cur_vector;
        cur_size++;
        if (cur_size >= max_neighbor_cnt) {
          break;
        }
      }
    }
    return cur_size;
  }

  // Preserve the previous error behavior for malformed providers.
  for (size_t i = 0; i < topk_heap.size(); ++i) {
    node_id_t cur_node = topk_heap[i].first;
    ResultRecord cur_node_dist = topk_heap[i].second;
    bool good = true;
    for (size_t j = 0; j < cur_size; ++j) {
      ResultRecord tmp_dist = dc.dist(cur_node, topk_heap[j].first);
      if (tmp_dist <= cur_node_dist) {
        good = false;
        break;
      }
    }

    if (good) {
      topk_heap.mutable_at(cur_size).first = cur_node;
      topk_heap.mutable_at(cur_size).second = cur_node_dist;
      cur_size++;
      if (cur_size >= max_neighbor_cnt) {
        break;
      }
    }
  }
  return cur_size;
}

void HnswRabitqAlgorithm::reverse_update_neighbors(
    HnswRabitqAddDistCalculator &dc, node_id_t id, level_t level,
    node_id_t link_id, ResultRecord dist, TopkHeap &update_heap) {
  const size_t max_neighbor_cnt = entity_.neighbor_cnt(level);

  uint32_t lock_idx = id & kLockMask;
  lock_pool_[lock_idx].lock();
  const Neighbors neighbors = entity_.get_neighbors(level, id);
  size_t size = neighbors.size();
  ailego_assert_with(size <= max_neighbor_cnt, "invalid neighbor size");
  if (size < max_neighbor_cnt) {
    entity_.add_neighbor(level, id, size, link_id);
    lock_pool_[lock_idx].unlock();
    return;
  }

  update_heap.emplace(link_id, dist);

  std::vector<node_id_t> neighbor_ids(size);
  for (size_t i = 0; i < size; ++i) {
    neighbor_ids[i] = neighbors[i];
  }
  IndexStorage::MemoryBlock center_block;
  IndexProvider::VectorBlocks neighbor_blocks;
  int ret = dc.get_vector(id, center_block);
  if (ailego_likely(ret == 0)) {
    ret = dc.get_vectors(neighbor_ids.data(),
                         static_cast<uint32_t>(neighbor_ids.size()),
                         neighbor_blocks);
  }

  if (ailego_likely(ret == 0)) {
    for (size_t i = 0; i < size; ++i) {
      ResultRecord cur_dist =
          dc.dist_cached(center_block.data(), neighbor_blocks[i].data());
      update_heap.emplace(neighbor_ids[i], cur_dist);
    }
  } else {
    for (size_t i = 0; i < size; ++i) {
      ResultRecord cur_dist = dc.dist(id, neighbor_ids[i]);
      update_heap.emplace(neighbor_ids[i], cur_dist);
    }
  }

  //! prune edges
  update_heap.sort();
  size_t cur_size = prune_neighbors(dc, update_heap, max_neighbor_cnt);

  update_heap.truncate(cur_size);
  entity_.update_neighbors(level, id, update_heap.container());

  lock_pool_[lock_idx].unlock();

  update_heap.clear();

  return;
}

}  // namespace core
}  // namespace zvec
