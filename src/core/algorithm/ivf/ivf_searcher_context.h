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

#include <cstring>
#include <limits>
#include <optional>
#include <zvec/ailego/container/heap.h>
#include "ivf_entity.h"
#include "ivf_utility.h"

namespace zvec {
namespace core {

/*! IVF Searcher Context
 */
class IVFSearcherContext : public IndexSearcher::Context {
 public:
  IVFSearcherContext(const IVFEntity::Pointer &ivf_entity,
                     IndexSearcher::Context::Pointer &centroid_ctx)
      : entity_(ivf_entity), centroid_searcher_ctx_(std::move(centroid_ctx)) {}

 public:
  //! Set topk of search result
  void set_topk(uint32_t k) override {
    // Defer heap allocation until search binds the destination reader.
    topk_ = k;
  }

  //! Retrieve search result
  const IndexDocumentList &result() const override {
    return results_[0];
  }

  //! Retrieve search result with index
  const IndexDocumentList &result(size_t idx) const override {
    ailego_assert_with(results_.size() > idx, "invalid index");
    return results_[idx];
  }

  //! Retrieve mutable result with index
  IndexDocumentList *mutable_result(size_t idx) override {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    return &results_[idx];
  }

  inline IndexDocumentHeap *result_heap() {
    return &result_heap_;
  }

  //! Update the parameters of context
  int update(const ailego::Params &params) override {
    return apply_params(params, ParamUpdate::Query);
  }

 private:
  enum class ParamUpdate { Reader, Query };

  int apply_params(const ailego::Params &params, ParamUpdate update) {
    float scan_ratio = kDefaultScanRatio;
    uint32_t threshold = kDefaultBfThreshold;
    const bool has_ratio =
        params.get(PARAM_IVF_SEARCHER_SCAN_RATIO, &scan_ratio);
    const bool has_threshold =
        params.get(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, &threshold);
    uint32_t nprobe = 0;
    params.get(PARAM_IVF_SEARCHER_NPROBE, &nprobe);
    if (scan_ratio <= 0.0f) {
      LOG_ERROR("Invalid params %s=%f", PARAM_IVF_SEARCHER_SCAN_RATIO.c_str(),
                scan_ratio);
      return IndexError_InvalidArgument;
    }

    if (update == ParamUpdate::Query) {
      if (has_ratio) query_scan_ratio_ = scan_ratio;
      if (has_threshold) query_bruteforce_threshold_ = threshold;
      // An omitted nprobe selects scan-ratio mode, including after a rebind.
      query_nprobe_ = nprobe;
    } else {
      default_scan_ratio_ = scan_ratio;
      default_bruteforce_threshold_ = threshold;
      default_nprobe_ = nprobe;
    }
    // Apply only the effective limits, including during an in-flight rebind.
    set_search_limits();
    return 0;
  }

  void set_search_limits() {
    uint32_t nprobe = query_nprobe_.value_or(default_nprobe_);
    size_t topk_val =
        std::max(static_cast<uint32_t>(
                     std::round(entity_->inverted_list_count() * scan_ratio())),
                 1u);

    if (nprobe > 0) {
      nprobe = std::min(nprobe,
                        static_cast<uint32_t>(entity_->inverted_list_count()));
      topk_val = nprobe;
    }

    centroid_searcher_ctx_->set_topk(topk_val);

    // When nprobe is explicitly set, lift max_scan_count to the total vector
    // count to ensure all selected clusters can be fully scanned.
    if (nprobe > 0 && entity_->inverted_list_count() > 0) {
      max_scan_count_ = static_cast<uint32_t>(entity_->vector_count());
    } else {
      max_scan_count_ = static_cast<uint32_t>(
          std::ceil(entity_->vector_count() * scan_ratio()));
    }
    max_scan_count_ = std::max(bruteforce_threshold(), max_scan_count_);
  }

 public:
  //! Retrieve magic number
  uint32_t magic() const override {
    return magic_;
  }

 public:
  //! Initialize the context
  int init(const ailego::Params &params) {
    return apply_params(params, ParamUpdate::Reader);
  }

  //! Update the magic number
  void set_magic(uint32_t mag) {
    magic_ = mag;
  }

  //! Get Topk Value
  uint32_t topk() const override {
    return topk_;
  }

  //! Retrieve scan ratio
  float scan_ratio() const {
    return query_scan_ratio_.value_or(default_scan_ratio_);
  }

  //! Retrieve max scan count
  uint32_t max_scan_count() const {
    return max_scan_count_;
  }

  uint32_t bruteforce_threshold() const {
    return query_bruteforce_threshold_.value_or(default_bruteforce_threshold_);
  }

  //! Retrieve magic number
  const IVFEntity::Pointer &entity() const {
    return entity_;
  }

  //! Retrieve Mutable Query Result By Query Index
  IndexDocumentHeap &mutable_result_heap() {
    if (entity_->uses_buffer_pool() && !result_heap_.container().capacity()) {
      reserve_heap(result_heap_, result_memory_);
    }
    return result_heap_;
  }

  void reserve_heap(IndexDocumentHeap &heap,
                    ailego::MemoryReservation &memory) const {
    if (!entity_->uses_buffer_pool()) {
      heap.limit_on_demand(topk_);
      return;
    }
    if (topk_ > heap.container().max_size()) throw std::bad_alloc();
    memory.add_for_allocation<false>(size_t{topk_} * sizeof(IndexDocument),
                                     [&] { heap.limit(topk_); });
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  //! Reset all the query results
  void reset_results(size_t qnum) {
    // A caller can start another query after reset() without an update().
    // Defer any centroid heap allocation until that query actually runs.
    clear_results();
    if (max_scan_count_ == 0) set_search_limits();
    const bool budget = entity_->uses_buffer_pool();
    if (results_.get_allocator().enabled() != budget) {
      results_ = decltype(results_)(decltype(results_)::allocator_type{budget});
      stats_vec_ =
          decltype(stats_vec_)(decltype(stats_vec_)::allocator_type{budget});
    }
    results_.resize(qnum);
    stats_vec_.resize(qnum);
    if (!budget) result_heap_.limit(topk_);
  }

  // Drop per-query state and pinned documents, keeping the reader and buffers.
  void reset() override {
    entity_->reset_query();
    reset_filter();
    reset_group_by();
    reset_threshold();
    fetch_vector_ = false;
    topk_ = 0;
    max_scan_count_ = 0;
    query_scan_ratio_.reset();
    query_bruteforce_threshold_.reset();
    query_nprobe_.reset();
    clear_results();
  }

  //! Update context, the context may be shared by different searcher
  int update_context(IVFEntity::Pointer &new_entity,
                     IndexSearcher::Context::Pointer &centroid_ctx,
                     const ailego::Params &params, uint32_t magic_num) {
    entity_ = new_entity;
    centroid_searcher_ctx_ = std::move(centroid_ctx);
    int ret = init(params);
    ivf_check_error_code(ret);
    magic_ = magic_num;

    return 0;
  }

  //! Retrieve the centroid index context
  IndexSearcher::Context::Pointer &centroid_searcher_ctx() {
    return centroid_searcher_ctx_;
  }

  const Stats &stats(size_t idx = 0) const {
    ailego_assert_with(stats_vec_.size() > idx, "invalid index");
    return stats_vec_[idx];
  }

  Stats &mutable_stats(size_t idx = 0) {
    ailego_assert_with(stats_vec_.size() > idx, "invalid index");
    return stats_vec_[idx];
  }

  int topk_to_result(uint32_t idx) {
    return topk_to_result(idx, result_heap_);
  }

  int topk_to_result(uint32_t idx, IndexDocumentHeap &heap) {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    auto &docs = results_[idx];
    docs.clear();
    if (ailego_unlikely(heap.size() == 0)) return 0;

    heap.sort();
    size_t size = std::min<size_t>(topk_, heap.size());
    while (size && heap[size - 1].score() > threshold()) --size;
    if (!size) return 0;

    // A result may outlive this query. Keep its bytes independently so a
    // large top-k never holds one reader workspace or cache pin per hit.
    using Block = IndexStorage::MemoryBlock;
    std::shared_ptr<ailego::BudgetedAlignedBuffer> payload;
    size_t bytes = 0;
    if (fetch_vector_ && entity_->uses_buffer_pool()) {
      bytes = entity_->result_row_size();
      if (!bytes || size > std::numeric_limits<size_t>::max() / bytes) {
        return IndexError_InvalidFormat;
      }
      payload =
          std::make_shared<ailego::BudgetedAlignedBuffer>(size * bytes, 64);
    }
    if (entity_->uses_buffer_pool()) {
      result_memory_.add_for_allocation<false>(size * sizeof(IndexDocument),
                                               [&] { docs.reserve(size); });
    } else {
      docs.reserve(size);
    }
    for (size_t i = 0; i < size; ++i) {
      const auto key = heap[i].key();
      const auto score = heap[i].score();
      if (!fetch_vector_) {
        docs.emplace_back(key, score);
        continue;
      }
      Block block;
      const int ret = entity_->get_vector_by_key(key, block);
      if (ret != 0) {
        for (auto &result : results_) result.clear();
        return ret;
      }
      if (payload) {
        auto *row = static_cast<uint8_t *>(payload->data()) + i * bytes;
        std::memcpy(row, block.data(), bytes);
        block = Block::MakeSharedView(row, payload);
      }
      docs.emplace_back(key, score, key, std::move(block));
    }
    return 0;
  }

  void clear_results() {
    if (entity_->uses_buffer_pool() || results_.get_allocator().enabled()) {
      // The public result list and heap have fixed std::vector types. Drop
      // their backing before returning the corresponding reservations.
      for (auto &docs : results_) IndexDocumentList().swap(docs);
      IndexDocumentHeap().swap(result_heap_);
      result_memory_ = {};
    } else {
      for (auto &docs : results_) docs.clear();
      result_heap_.clear();
    }
    for (auto &stats : stats_vec_) stats.clear();
    result_heap_.set_threshold(threshold());
  }

 private:
  //! Constants
  static constexpr float kDefaultScanRatio = 0.1f;
  static constexpr uint32_t kDefaultBfThreshold = 1000u;

  //! Members
  IVFEntity::Pointer entity_{};
  std::optional<float> query_scan_ratio_;
  std::optional<uint32_t> query_bruteforce_threshold_;
  std::optional<uint32_t> query_nprobe_;
  IndexSearcher::Context::Pointer centroid_searcher_ctx_{};
  ailego::MemoryReservation result_memory_;
  IndexDocumentHeap result_heap_;
  ailego::ConditionalBudgetedVector<IndexDocumentList> results_{
      ailego::ConditionalBudgetedAllocator<IndexDocumentList>(false)};
  ailego::ConditionalBudgetedVector<Stats> stats_vec_{
      ailego::ConditionalBudgetedAllocator<Stats>(false)};

  bool fetch_vector_{false};
  uint32_t topk_{0};
  uint32_t magic_{0};
  float default_scan_ratio_{kDefaultScanRatio};
  uint32_t default_nprobe_{0};
  uint32_t max_scan_count_{0};
  uint32_t default_bruteforce_threshold_{kDefaultBfThreshold};
};

}  // namespace core
}  // namespace zvec
