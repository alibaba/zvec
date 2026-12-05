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

#include <zvec/ailego/logger/logger.h>
#include "utility/visit_filter.h"
#include "zvec/core/framework/index_context.h"
#include "zvec/core/framework/index_provider.h"
#include "hnsw_rabitq_dist_calculator.h"
#include "hnsw_rabitq_entity.h"

namespace zvec {
namespace core {

class HnswRabitqContext : public IndexContext {
 public:
  //! Index Context Pointer
  typedef std::unique_ptr<HnswRabitqContext> Pointer;

  enum ContextType {
    kUnknownContext = 0,
    kSearcherContext = 1,
    kBuilderContext = 2,
    kStreamerContext = 3
  };

  //! Construct
  HnswRabitqContext(size_t dimension, const IndexMetric::Pointer &metric,
                    const HnswRabitqEntity::Pointer &entity);

  //! Construct
  HnswRabitqContext(const IndexMetric::Pointer &metric,
                    const HnswRabitqEntity::Pointer &entity);

  //! Destructor
  ~HnswRabitqContext() override;

 public:
  //! Set topk of search result
  void set_topk(uint32_t val) override {
    topk_ = group_by_search() ? group_topk_ * group_num_ : val;
    topk_heap_.limit(std::max(topk_, ef_));
  }

  //! Retrieve search result
  const IndexDocumentList &result() const override {
    return results_[0];
  }

  //! Retrieve search result
  const IndexDocumentList &result(size_t idx) const override {
    return results_[idx];
  }

  //! Retrieve result object for output
  IndexDocumentList *mutable_result(size_t idx) override {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    return &results_[idx];
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result() const override {
    return group_results_[0];
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result(size_t idx) const override {
    return group_results_[idx];
  }

  IndexGroupDocumentList *mutable_group_result() override {
    return &group_results_[0];
  }

  IndexGroupDocumentList *mutable_group_result(size_t idx) override {
    return &group_results_[idx];
  }

  uint32_t magic() const override {
    return magic_;
  }

  //! Set mode of debug
  void set_debug_mode(bool enable) override {
    debug_mode_ = enable;
  }

  //! Retrieve mode of debug
  bool debug_mode() const override {
    return this->debugging();
  }

  //! Retrieve string of debug
  std::string debug_string() const override {
    char buf[4096];
    size_t size = snprintf(
        buf, sizeof(buf),
        "scan_cnt=%zu,get_vector_cnt=%u,get_neighbors_cnt=%u,dup_node=%u",
        get_scan_num(), stats_get_vector_cnt_, stats_get_neighbors_cnt_,
        stats_visit_dup_cnt_);
    return std::string(buf, size);
  }

  //! Update the parameters of context
  int update(const ailego::Params &params) override;

 public:
  //! Init context
  int init(ContextType type);

  //! Update context, the context may be shared by different searcher/streamer
  int update_context(ContextType type, const IndexMeta &meta,
                     const IndexMetric::Pointer &metric,
                     const HnswRabitqEntity::Pointer &entity,
                     uint32_t magic_num);

  inline const HnswRabitqEntity &get_entity() const {
    return *entity_;
  }

  inline void resize_results(size_t size) {
    if (group_by_search()) {
      group_results_.resize(size);
    } else {
      results_.resize(size);
    }
  }

  inline void topk_to_result() {
    return topk_to_result(0);
  }

  //! Construct result from topk heap, result will be normalized
  inline void topk_to_result(uint32_t idx) {
    if (group_by_search()) {
      topk_to_group_result(idx);
    } else {
      topk_to_single_result(idx);
    }
  }

  inline void topk_to_single_result(uint32_t idx) {
    if (force_padding_topk_ && !topk_heap_.full() &&
        topk_heap_.size() < entity_->doc_cnt()) {
      this->fill_random_to_topk_full();
    }
    if (ailego_unlikely(topk_heap_.size() == 0)) {
      return;
    }

    ailego_assert_with(idx < results_.size(), "invalid idx");
    int size = std::min(topk_, static_cast<uint32_t>(topk_heap_.size()));
    topk_heap_.sort();
    results_[idx].clear();

    for (int i = 0; i < size; ++i) {
      auto score = topk_heap_[i].second;
      if (score.est_dist > this->threshold()) {
        break;
      }

      node_id_t id = topk_heap_[i].first;
      if (fetch_vector_) {
        IndexStorage::MemoryBlock block;
        entity_->get_vector(id, block);
        results_[idx].emplace_back(entity_->get_key(id), score.est_dist, id,
                                   std::move(block));
      } else {
        results_[idx].emplace_back(entity_->get_key(id), score.est_dist, id);
      }
    }

    return;
  }

  //! Construct result from topk heap, result will be normalized
  inline void topk_to_group_result(uint32_t idx) {
    ailego_assert_with(idx < group_results_.size(), "invalid idx");

    group_results_[idx].clear();

    std::vector<std::pair<std::string, TopkHeap>> group_topk_list;
    std::vector<std::pair<std::string, ResultRecord>> best_score_in_groups;
    for (auto itr = group_topk_heaps_.begin(); itr != group_topk_heaps_.end();
         itr++) {
      const std::string &group_id = (*itr).first;
      auto &heap = (*itr).second;
      heap.sort();

      if (heap.size() > 0) {
        ResultRecord best_score = heap[0].second;
        best_score_in_groups.push_back(std::make_pair(group_id, best_score));
      }
    }

    std::sort(best_score_in_groups.begin(), best_score_in_groups.end(),
              [](const std::pair<std::string, ResultRecord> &a,
                 const std::pair<std::string, ResultRecord> &b) -> int {
                return a.second < b.second;
              });

    // truncate to group num
    for (uint32_t i = 0; i < group_num() && i < best_score_in_groups.size();
         ++i) {
      const std::string &group_id = best_score_in_groups[i].first;

      group_topk_list.emplace_back(
          std::make_pair(group_id, group_topk_heaps_[group_id]));
    }

    group_results_[idx].resize(group_topk_list.size());

    for (uint32_t i = 0; i < group_topk_list.size(); ++i) {
      const std::string &group_id = group_topk_list[i].first;
      group_results_[idx][i].set_group_id(group_id);

      uint32_t size = std::min(
          group_topk_, static_cast<uint32_t>(group_topk_list[i].second.size()));

      for (uint32_t j = 0; j < size; ++j) {
        auto score = group_topk_list[i].second[j].second;
        if (score > this->threshold()) {
          break;
        }

        node_id_t id = group_topk_list[i].second[j].first;

        if (fetch_vector_) {
          IndexStorage::MemoryBlock block;

          entity_->get_vector(id, block);
          group_results_[idx][i].mutable_docs()->emplace_back(
              entity_->get_key(id), score.est_dist, id, std::move(block));
        } else {
          group_results_[idx][i].mutable_docs()->emplace_back(
              entity_->get_key(id), score.est_dist, id);
        }
      }
    }
  }

  inline void reset_query(const void *query) {
    if (auto query_preprocess_func = index_metric_->get_query_preprocess_func();
        query_preprocess_func != nullptr) {
      size_t dim = dc().dimension();
      preprocess_buffer_.resize(dim);
      memcpy(preprocess_buffer_.data(), query, dim);
      query_preprocess_func(preprocess_buffer_.data(), dim);
      query = preprocess_buffer_.data();
    }

    dc().reset_query(query);
    dc().clear_compare_cnt();
    query_ = query;
  }

  inline HnswRabitqAddDistCalculator &dist_calculator() {
    return dc();
  }

  inline TopkHeap &topk_heap() {
    return topk_heap_;
  }

  inline TopkHeap &update_heap() {
    return update_heap_;
  }

  inline VisitFilter &visit_filter() {
    return visit_filter_;
  }

  inline CandidateHeap &candidates() {
    return candidates_;
  }

  inline void set_max_scan_num(uint32_t max_scan_num) {
    max_scan_num_ = max_scan_num;
  }

  inline void set_max_scan_limit(uint32_t max_scan_limit) {
    max_scan_limit_ = max_scan_limit;
  }

  inline void set_min_scan_limit(uint32_t min_scan_limit) {
    min_scan_limit_ = min_scan_limit;
  }

  inline void set_ef(uint32_t v) {
    ef_ = v;
  }

  inline void set_filter_mode(uint32_t v) {
    filter_mode_ = v;
  }

  inline void set_filter_negative_probability(float v) {
    negative_probability_ = v;
  }

  inline void set_max_scan_ratio(float v) {
    max_scan_ratio_ = v;
  }

  virtual void set_magic(uint32_t v) {
    magic_ = v;
  }

  virtual void set_force_padding_topk(bool v) {
    force_padding_topk_ = v;
  }

  void set_bruteforce_threshold(uint32_t v) override {
    bruteforce_threshold_ = v;
  }

  inline uint32_t get_bruteforce_threshold() const {
    return bruteforce_threshold_;
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  //! Reset context
  void reset() override {
    set_filter(nullptr);
    reset_threshold();
    set_fetch_vector(false);
    set_group_params(0, 0);
    reset_group_by();
  }

  inline std::map<std::string, TopkHeap> &group_topk_heaps() {
    return group_topk_heaps_;
  }

  inline TopkHeap &level_topk(int level) {
    if (ailego_unlikely(level_topks_.size() <= static_cast<size_t>(level))) {
      int cur_level = level_topks_.size();
      level_topks_.resize(level + 1);
      const size_t previous_size = cur_level;
      try {
        for (; cur_level <= level; ++cur_level) {
          size_t heap_size = std::max(entity_->neighbor_cnt(cur_level),
                                      entity_->ef_construction());
          level_topks_[cur_level].clear();
          level_topks_[cur_level].limit(heap_size);
        }
      } catch (...) {
        // Retry must initialize every new heap, including those not reached
        // when an earlier reserve failed.
        level_topks_.resize(previous_size);
        throw;
      }
    }

    return level_topks_[level];
  }

  inline void check_need_adjuct_ctx() {
    check_need_adjuct_ctx(entity_->doc_cnt());
  }

  inline size_t compute_reserve_cnt(uint32_t cur_doc) const {
    if (cur_doc > kMaxReserveDocCnt) {
      return kMaxReserveDocCnt;
    } else if (cur_doc < kMinReserveDocCnt) {
      return kMinReserveDocCnt;
    }
    return cur_doc;
  }

  //! candidates heap and visitfilter need to resize as doc cnt growing up
  inline void check_need_adjuct_ctx(uint32_t doc_cnt) {
    if (ailego_unlikely(doc_cnt + kTriggerReserveCnt > reserve_max_doc_cnt_)) {
      while (doc_cnt + kTriggerReserveCnt > reserve_max_doc_cnt_) {
        reserve_max_doc_cnt_ =
            reserve_max_doc_cnt_ + compute_reserve_cnt(reserve_max_doc_cnt_);
      }
      uint32_t max_scan_cnt = compute_max_scan_num(reserve_max_doc_cnt_);
      max_scan_num_ = max_scan_cnt;
      visit_filter_.reset(reserve_max_doc_cnt_, max_scan_cnt);
      candidates_.clear();
      candidates_.limit(max_scan_num_);
    }
  }

  inline uint32_t compute_max_scan_num(uint32_t max_doc_cnt) const {
    uint32_t max_scan = max_doc_cnt * max_scan_ratio_;
    if (max_scan < min_scan_limit_) {
      max_scan = min_scan_limit_;
    } else if (max_scan > max_scan_limit_) {
      max_scan = max_scan_limit_;
    }
    return max_scan;
  }

  inline size_t get_scan_num() const {
    return dc().compare_cnt();
  }

  inline uint64_t reach_scan_limit() const {
    return dc().compare_cnt() >= max_scan_num_;
  }

  inline bool error() const {
    return dc().error();
  }

  int error_code() const {
    return dc().error_code();
  }

  void clear_add_heaps() {
    for (auto &heap : level_topks_) heap.clear();
    update_heap_.clear();
  }

  inline void clear() {
    add_dc_.clear();
    if (ailego_unlikely(this->debugging())) {
      stats_get_neighbors_cnt_ = 0u;
      stats_get_vector_cnt_ = 0u;
      stats_visit_dup_cnt_ = 0u;
    }
    // do not clear results_ for the next query will need it
    for (auto &it : results_) {
      it.clear();
    }
  }

  uint32_t *mutable_stats_get_neighbors() {
    return &stats_get_neighbors_cnt_;
  }

  uint32_t *mutable_stats_get_vector() {
    return &stats_get_vector_cnt_;
  }

  uint32_t *mutable_stats_visit_dup_cnt() {
    return &stats_visit_dup_cnt_;
  }

  inline bool debugging() const {
    return debug_mode_;
  }

  inline void update_dist_caculator_distance(
      const IndexMetric::MatrixDistance &distance,
      const IndexMetric::MatrixBatchDistance &batch_distance) {
    dc().update_distance(distance, batch_distance);
  }

  //! Get topk
  inline uint32_t topk() const override {
    return topk_;
  }

  //! Get group topk
  inline uint32_t group_topk() const {
    return group_topk_;
  }

  //! Get group num
  inline uint32_t group_num() const {
    return group_num_;
  }

  //! Get if group by search
  inline bool group_by_search() {
    return group_num_ > 0;
  }

  //! Set group params
  void set_group_params(uint32_t group_num, uint32_t group_topk) override {
    group_num_ = group_num;
    group_topk_ = group_topk;
    group_topk_heaps_.clear();

    set_topk(group_topk_ * group_num_);
  }

  void set_provider(IndexProvider::Pointer provider) {
    add_dc_.set_provider(std::move(provider));
  }

  const void *query() const {
    return query_;
  }

 private:
  inline HnswRabitqAddDistCalculator &dc() {
    return add_dc_;
  }

  inline const HnswRabitqAddDistCalculator &dc() const {
    return add_dc_;
  }

 private:
  // Filling random nodes if topk not full
  void fill_random_to_topk_full();

  constexpr static uint32_t kTriggerReserveCnt = 4096UL;
  constexpr static uint32_t kMinReserveDocCnt = 4096UL;
  constexpr static uint32_t kMaxReserveDocCnt = 128 * 1024UL;
  constexpr static uint32_t kInvalidMgic = -1U;

 private:
  HnswRabitqEntity::Pointer entity_;
  HnswRabitqAddDistCalculator add_dc_;
  IndexMetric::Pointer metric_;

  bool debug_mode_{false};
  bool force_padding_topk_{false};
  uint32_t max_scan_num_{0};
  uint32_t max_scan_limit_{0};
  uint32_t min_scan_limit_{0};
  uint32_t reserve_max_doc_cnt_{kMinReserveDocCnt};
  uint32_t topk_{0};
  uint32_t group_topk_{0};
  uint32_t filter_mode_{VisitFilter::ByteMap};
  float negative_probability_{HnswRabitqEntity::kDefaultBFNegativeProbability};
  uint32_t ef_{HnswRabitqEntity::kDefaultEf};
  float max_scan_ratio_{HnswRabitqEntity::kDefaultScanRatio};
  uint32_t magic_{0U};
  std::vector<IndexDocumentList> results_{};
  std::vector<IndexGroupDocumentList> group_results_{};
  TopkHeap topk_heap_{};
  TopkHeap update_heap_{};
  std::vector<TopkHeap> level_topks_{};
  CandidateHeap candidates_{};
  VisitFilter visit_filter_{};
  uint32_t bruteforce_threshold_{};
  bool fetch_vector_{false};

  uint32_t group_num_{0};
  std::map<std::string, TopkHeap> group_topk_heaps_{};

  uint32_t type_{kUnknownContext};
  //! debug stats info
  uint32_t stats_get_neighbors_cnt_{0u};
  uint32_t stats_get_vector_cnt_{0u};
  uint32_t stats_visit_dup_cnt_{0u};
  std::string preprocess_buffer_;
  const void *query_{nullptr};
};

}  // namespace core
}  // namespace zvec
