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
#include "vamana_context.h"
#include <algorithm>
#include <random>
#include "vamana_params.h"

namespace zvec {
namespace core {

namespace {

// Vamana resolves the shared query defaults against the loaded graph layout.
// Keep this policy local to Vamana rather than exposing algorithm-tuning
// constants through the public interface.
constexpr uint32_t kPrefetchBudgetBytes = 6 * 1024;
constexpr uint32_t kPrefetchTargetLines = 2;
constexpr uint32_t kPrefetchMaxValue = 256;

}  // namespace

VamanaContext::VamanaContext(size_t dimension,
                             const IndexMetric::Pointer &metric,
                             const VamanaEntity::Pointer &entity)
    : IndexContext(metric),
      entity_(entity),
      dc_(entity.get(), metric, dimension),
      metric_(metric) {
  if (metric) {
    build_distance_offset_ = metric->build_distance_offset();
  }
}

VamanaContext::VamanaContext(const IndexMetric::Pointer &metric,
                             const VamanaEntity::Pointer &entity)
    : IndexContext(metric),
      entity_(entity),
      dc_(entity.get(), metric),
      metric_(metric) {
  if (metric) {
    build_distance_offset_ = metric->build_distance_offset();
  }
}

VamanaContext::~VamanaContext() {
  visit_filter_.destroy();
}

int VamanaContext::init(ContextType type) {
  int ret;
  uint32_t doc_cnt;

  type_ = type;
  results_.resize(1);
  search_heap_.limit(std::max(topk_, ef_));
  update_heap_.limit(entity_->max_degree());

  switch (type) {
    case kBuilderContext:
      ret = visit_filter_.init(filter_mode_, entity_->doc_cnt(), max_scan_num_,
                               filter_negative_prob_);
      if (ret != 0) {
        LOG_ERROR("Create visit filter failed, mode %d", filter_mode_);
        return ret;
      }
      candidates_.limit(max_scan_num_);
      break;

    case kSearcherContext:
      ret = visit_filter_.init(filter_mode_, entity_->doc_cnt(), max_scan_num_,
                               filter_negative_prob_);
      if (ret != 0) {
        LOG_ERROR("Create visit filter failed, mode %d", filter_mode_);
        return ret;
      }
      candidates_.limit(max_scan_num_);
      prepare_query_prefetch();
      break;

    case kStreamerContext:
      doc_cnt = entity_->doc_cnt();
      max_scan_num_ = compute_max_scan_num(doc_cnt);
      reserve_max_doc_cnt_ = doc_cnt + compute_reserve_cnt(doc_cnt);
      ret = visit_filter_.init(filter_mode_, reserve_max_doc_cnt_,
                               max_scan_num_, filter_negative_prob_);
      if (ret != 0) {
        LOG_ERROR("Create visit filter failed, mode %d", filter_mode_);
        return ret;
      }
      candidates_.limit(max_scan_num_);
      check_need_adjuct_ctx();
      break;

    default:
      break;
  }

  return 0;
}

int VamanaContext::update_context(ContextType type, const IndexMeta &meta,
                                  const IndexMetric::Pointer &metric,
                                  const VamanaEntity::Pointer &entity,
                                  uint32_t magic_num) {
  if (magic_ == magic_num) {
    return 0;
  }
  type_ = type;
  entity_ = entity;
  metric_ = metric;
  update_index_metric(metric);
  magic_ = magic_num;
  if (metric) {
    build_distance_offset_ = metric->build_distance_offset();
  }
  dc_.update(entity.get(), metric, meta.dimension());
  if (query_prefetch_ready_) {
    update_query_prefetch();
  }
  return 0;
}

int VamanaContext::update(const ailego::Params &params) {
  uint32_t ef = ef_;
  params.get(PARAM_VAMANA_STREAMER_EF, &ef);
  uint32_t requested_po = requested_po_;
  uint32_t requested_pl = requested_pl_;
  params.get(PARAM_VAMANA_STREAMER_PO, &requested_po);
  params.get(PARAM_VAMANA_STREAMER_PL, &requested_pl);
  update_query_params(ef, requested_po, requested_pl);
  return 0;
}

void VamanaContext::update_query_params(uint32_t ef, uint32_t requested_po,
                                        uint32_t requested_pl) {
  ef_ = ef;
  search_heap_.limit(std::max(topk_, ef_));
  // Compare requests, not effective values: an automatic PO may have resolved
  // to the same number as a new manual PO but must retain different semantics.
  if (!query_prefetch_ready_ || requested_po != requested_po_ ||
      requested_pl != requested_pl_) {
    requested_po_ = requested_po;
    requested_pl_ = requested_pl;
    update_query_prefetch();
  }
}

void VamanaContext::update_query_prefetch() {
  const auto resolved = resolve_query_prefetch(
      entity_->vector_data_size(), static_cast<uint32_t>(entity_->max_degree()),
      requested_po_, requested_pl_);
  po_ = resolved.first;
  pl_ = resolved.second;
  query_prefetch_ready_ = true;
}

std::pair<uint32_t, uint32_t> VamanaContext::resolve_query_prefetch(
    size_t vector_data_size, uint32_t max_degree, uint32_t requested_offset,
    uint32_t requested_lines) {
  using namespace core_interface;

  if (vector_data_size == 0 || max_degree == 0) {
    return {0U, 0U};
  }

  const uint32_t body_lines =
      static_cast<uint32_t>(ailego_cache_line_count(vector_data_size));

  uint32_t resolved_lines;
  if (requested_lines == kDefaultVamanaPrefetchLines) {
    resolved_lines = std::min(kPrefetchTargetLines, body_lines);
  } else {
    resolved_lines = std::min({requested_lines, body_lines, kPrefetchMaxValue});
  }

  uint32_t resolved_offset;
  if (requested_offset == kDefaultVamanaPrefetchOffset) {
    const uint64_t bytes_per_neighbor =
        static_cast<uint64_t>(AILEGO_CACHE_LINE_SIZE) * resolved_lines;
    const uint32_t budget_offset = static_cast<uint32_t>(
        std::max<uint64_t>(1, kPrefetchBudgetBytes / bytes_per_neighbor));
    resolved_offset = std::min({budget_offset, max_degree, kPrefetchMaxValue});
  } else {
    resolved_offset =
        std::min({requested_offset, max_degree, kPrefetchMaxValue});
  }

  return {resolved_offset, resolved_lines};
}

void VamanaContext::topk_to_result(uint32_t idx) {
  ailego_assert_with(idx < results_.size(), "invalid idx");
  results_[idx].clear();
  collect_search_result([&](node_id_t id, dist_t score) {
    if (fetch_vector_) {
      IndexStorage::MemoryBlock block;
      entity_->get_vector(id, block);
      results_[idx].emplace_back(entity_->key_of_existing_node(id), score, id,
                                 std::move(block));
    } else {
      results_[idx].emplace_back(entity_->key_of_existing_node(id), score, id);
    }
  });
}

void VamanaContext::topk_to_keys(std::vector<uint64_t> &keys,
                                 std::vector<float> *scores) {
  keys.clear();
  keys.reserve((std::min)(static_cast<size_t>(topk_), search_heap_.size()));
  if (scores) {
    scores->clear();
    scores->reserve(keys.capacity());
    collect_search_result([&](node_id_t id, dist_t score) {
      keys.push_back(entity_->key_of_existing_node(id));
      scores->push_back(score);
    });
  } else {
    collect_search_result([&](node_id_t id, dist_t) {
      keys.push_back(entity_->key_of_existing_node(id));
    });
  }
}

int VamanaContext::pad_search_results() {
  if (!force_padding_topk_) return 0;
  int status = 0;
  search_heap_.dispatch([&](auto &heap) {
    const size_t capacity = SearchHeap::capacity(heap);
    if (static_cast<size_t>(heap.size()) >= capacity ||
        static_cast<size_t>(heap.size()) >= entity_->doc_cnt()) {
      return;
    }
    std::mt19937 rng(42);
    uint32_t doc_cnt = entity_->doc_cnt();
    uint64_t max_attempts = uint64_t{doc_cnt} * 2;
    uint64_t attempts = 0;
    while (static_cast<size_t>(heap.size()) < capacity && doc_cnt > 0 &&
           attempts < max_attempts) {
      node_id_t random_id = rng() % doc_cnt;
      ++attempts;
      if (visit_filter_.visited(random_id)) continue;
      visit_filter_.set_visited(random_id);
      key_t key;
      status = entity_->read_key(random_id, &key);
      if (status != 0) return;
      if (key == kInvalidKey || (filter().is_valid() && filter()(key)))
        continue;
      const dist_t random_dist = dc_.batch_dist(random_id);
      if (dc_.error()) {
        status = IndexError_Runtime;
        return;
      }
      SearchHeap::emplace(heap, random_id, random_dist);
    }
  });
  return status;
}

}  // namespace core
}  // namespace zvec
