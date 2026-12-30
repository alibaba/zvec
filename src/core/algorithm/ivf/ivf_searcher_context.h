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

#include <optional>
#include <zvec/ailego/container/heap.h>
#include <zvec/ailego/internal/platform.h>
#include "deferred_candidate_order.h"
#include "ivf_entity.h"
#include "ivf_utility.h"

namespace zvec {
namespace core {

/*! IVF Searcher Context
 */
class IVFSearcherContext : public IndexSearcher::Context,
                           public DeferredCandidateOrder {
 public:
  IVFSearcherContext(const IVFEntity::Pointer &ivf_entity,
                     IndexSearcher::Context::Pointer &centroid_ctx)
      : entity_(ivf_entity), centroid_searcher_ctx_(std::move(centroid_ctx)) {}

 public:
  //! Set topk of search result
  void set_topk(uint32_t k) override {
    topk_ = k;
    result_heap_.limit(topk_);
    result_heap_.set_threshold(this->threshold());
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
  enum class ParamUpdate { Init, Query, Rebind };

  int apply_params(const ailego::Params &params, ParamUpdate update) {
    float scan_ratio = scan_ratio_;
    uint32_t threshold = bruteforce_threshold_;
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

    if (update == ParamUpdate::Rebind) {
      // A nested IVF centroid searcher reserves its heap when topk is set.
      // Resolve the query overrides before applying the destination's limits.
      scan_ratio = query_scan_ratio_.value_or(scan_ratio);
      threshold = query_bruteforce_threshold_.value_or(threshold);
      nprobe = query_nprobe_.value_or(nprobe);
    }
    scan_ratio_ = scan_ratio;
    bruteforce_threshold_ = threshold;
    set_search_limits(nprobe);
    if (update == ParamUpdate::Query) {
      if (has_ratio) query_scan_ratio_ = scan_ratio;
      if (has_threshold) query_bruteforce_threshold_ = threshold;
      // An omitted nprobe selects scan-ratio mode, including after a rebind.
      query_nprobe_ = nprobe;
    }
    return 0;
  }

  void set_search_limits(uint32_t nprobe) {
    size_t topk_val =
        std::max(static_cast<uint32_t>(
                     std::round(entity_->inverted_list_count() * scan_ratio_)),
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
          std::ceil(entity_->vector_count() * scan_ratio_));
    }
    max_scan_count_ = std::max(bruteforce_threshold_, max_scan_count_);
  }

 public:
  //! Retrieve magic number
  uint32_t magic() const override {
    return magic_;
  }

 public:
  //! Initialize the context
  int init(const ailego::Params &params) {
    return apply_params(params, ParamUpdate::Init);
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
    return scan_ratio_;
  }

  //! Retrieve max scan count
  uint32_t max_scan_count() const {
    return max_scan_count_;
  }

  uint32_t bruteforce_threshold() const {
    return bruteforce_threshold_;
  }

  //! Retrieve magic number
  const IVFEntity::Pointer &entity() const {
    return entity_;
  }

  //! Retrieve Mutable Query Result By Query Index
  IndexDocumentHeap &mutable_result_heap() {
    return result_heap_;
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  void reset() override {
    const auto &quantizer = entity_->quantizer();
    if (!quantizer ||
        quantizer->memory_policy() != ailego::AllocationBudget::kWorkspace)
      return;
    entity_->reset_query();
    reset_filter();
    reset_group_by();
    for (auto &result : results_) result.clear();
  }

  //! Reset all the query results
  void reset_results(size_t qnum) {
    results_.resize(qnum);
    stats_vec_.resize(qnum);
    for (size_t i = 0; i < qnum; ++i) {
      results_[i].clear();
      stats_vec_[i].clear();
    }
    result_heap_.clear();
    result_heap_.limit(topk_);
    result_heap_.set_threshold(this->threshold());
  }

  //! Update context, the context may be shared by different searcher
  int update_context(IVFEntity::Pointer &new_entity,
                     IndexSearcher::Context::Pointer &centroid_ctx,
                     const ailego::Params &params, uint32_t magic_num) {
    entity_ = new_entity;
    centroid_searcher_ctx_ = std::move(centroid_ctx);
    scan_ratio_ = kDefaultScanRatio;
    bruteforce_threshold_ = kDefaultBfThreshold;
    int ret = apply_params(params, ParamUpdate::Rebind);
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

  static bool use_pq_heap(const turbo::Quantizer::Pointer &quantizer) {
#if defined(AILEGO_ARM64_NEON)
    return quantizer && (quantizer->type() == turbo::QuantizeType::kPQ ||
                         quantizer->type() == turbo::QuantizeType::kPQFast);
#else
    (void)quantizer;
    return false;
#endif
  }

  // The compact refiner can consume heap order when the winning exact
  // scores are distinct. Restore the normal candidate order on a tie.
  void restore_pq_order(std::vector<uint64_t> &keys) override {
    if (!order_pending_) return;
    pq_heap_.sort();
    pq_heap_.sort();
    keys.clear();
    for (const auto &hit : pq_heap_) keys.push_back(hit.key());
    order_pending_ = false;
  }

  // Both the streamer and the read-only searcher scan lists in centroid order.
  int scan_lists(uint32_t q, const void *query,
                 std::vector<uint64_t> *keys = nullptr,
                 std::vector<float> *scores = nullptr) {
    auto &heap = result_heap_;
    heap.clear();
    IVFPqHeap *pq = nullptr;
    if (!filter().is_valid() && use_pq_heap(entity_->quantizer())) {
      pq = &pq_heap_;
      pq->reset(heap.limit(), heap.threshold());
    }
    size_t scanned = 0;
    for (const auto &centroid : centroid_searcher_ctx_->result(q)) {
      if (scanned >= max_scan_count()) break;
      uint32_t count = 0;
      int ret;
      if (filter().is_valid()) {
        ret = entity_->search(centroid.key(), query, filter(), &count, &heap,
                              &mutable_stats(q));
      } else {
        ret = entity_->search(centroid.key(), query, &count, &heap,
                              &mutable_stats(q), pq);
      }
      ivf_check_with_msg(ret, "Failed to search in entity for %s",
                         IndexError::What(ret));
      scanned += count;
    }
    // PQ reads final keys from the posting block and uses unit scaling.
    if (pq) {
      // Keep both ordering steps of the generic path. Sorting only at the
      // output boundary changes the order of tied PQ distances.
      if (defer_order_ && keys && !scores && pq->size() <= topk_) {
        keys->reserve(pq->size());
        for (const auto &hit : *pq) keys->push_back(hit.key());
        order_pending_ = true;
        return 0;
      }
      pq->sort();
      return topk_to_result(q, *pq, keys, scores);
    }
    heap.sort();
    if (!filter().is_valid()) {
      int ret = entity_->retrieve_keys(&heap);
      ivf_check_error_code(ret);
    }
    entity_->normalize(q, &heap);
    return topk_to_result(q);
  }

  template <typename Heap>
  int topk_to_result(uint32_t idx, Heap &heap,
                     std::vector<uint64_t> *keys = nullptr,
                     std::vector<float> *scores = nullptr) {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    results_[idx].clear();
    if (ailego_unlikely(heap.size() == 0)) return 0;
    int size = std::min(topk_, static_cast<uint32_t>(heap.size()));
    heap.sort();
    if (keys) {
      // Refinement consumes the retained keys directly, without documents.
      keys->reserve(size);
      if (scores) scores->reserve(size);
    }
    for (int i = 0; i < size; ++i) {
      auto score = heap[i].score();
      if (score > this->threshold()) {
        break;
      }

      key_t key = heap[i].key();
      if (keys) {
        keys->push_back(key);
        if (scores) scores->push_back(score);
      } else if (fetch_vector_) {
        IndexStorage::MemoryBlock block;
        // Reuse the resolved posting ID for residual reconstruction.
        uint32_t local_id;
        const int ret = entity_->get_vector_by_key(key, block, &local_id);
        if (ret != 0) {
          for (auto &result : results_) result.clear();
          return ret;
        }
        results_[idx].emplace_back(
            key, score,
            entity_->uses_residual_pq() ? local_id : static_cast<uint32_t>(key),
            std::move(block));
      } else {
        results_[idx].emplace_back(key, score);
      }
    }
    return 0;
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
  IndexDocumentHeap result_heap_;
  IVFPqHeap pq_heap_;
  std::vector<IndexDocumentList> results_{};
  std::vector<Stats> stats_vec_{};

  bool fetch_vector_{false};
  uint32_t topk_{0};
  uint32_t magic_{0};
  float scan_ratio_{kDefaultScanRatio};
  uint32_t max_scan_count_{0};
  uint32_t bruteforce_threshold_{kDefaultBfThreshold};
};

}  // namespace core
}  // namespace zvec
