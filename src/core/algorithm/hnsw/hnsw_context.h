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

#include <list>
#include <map>
#include <zvec/core/framework/index_context.h>
#include "utility/search_heap.h"
#include "utility/sparse_utility.h"
#include "utility/visit_filter.h"
#include "hnsw_dist_calculator.h"
#include "hnsw_entity.h"

namespace zvec {
namespace core {

class HnswContext : public IndexContext {
 public:
  //! Index Context Pointer
  typedef std::unique_ptr<HnswContext> Pointer;

  enum ContextType {
    kUnknownContext = 0,
    kSearcherContext = 1,
    kBuilderContext = 2,
    kStreamerContext = 3
  };

  //! Construct
  HnswContext(size_t dimension, const IndexMetric::Pointer &metric,
              const HnswEntity::Pointer &entity);

  //! Construct
  HnswContext(const IndexMetric::Pointer &metric,
              const HnswEntity::Pointer &entity);

  //! Destructor
  ~HnswContext() override;

 public:
  //! Set topk of search result
  void set_topk(uint32_t val) override {
    topk_ = group_by_search() ? group_topk_ * group_num_ : val;
    search_heap_.limit(std::max(topk_, ef_));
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
                     const HnswEntity::Pointer &entity, uint32_t magic_num);

  inline const HnswEntity &get_entity() const {
    return *entity_;
  }

  //! Bind an external vector source to this context. It is stored so that it
  //! can be re-applied after the entity is re-cloned inside update_context,
  //! and immediately forwarded to the current entity clone.
  inline void set_vector_source(const VectorSource *src) {
    vector_source_ = src;
    if (entity_) {
      entity_->set_vector_source(src);
    }
  }

  inline const VectorSource *vector_source() const {
    return vector_source_;
  }

  //! Keep the unquantized input vector for external-vector graph
  //! construction. The streamer receives a quantized datapoint from the
  //! interface, but build-time node-to-node comparisons must stay in the
  //! external source's input layout.
  inline void set_external_build_query(const void *query) {
    external_build_query_ = query;
  }

  inline const void *external_build_query() const {
    return external_build_query_;
  }

  inline void reset_query_raw(const void *query, const IndexMeta &meta) {
    dc_.set_dim(meta.dimension());
    dc_.reset_query(query);
    dc_.clear_compare_cnt();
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

  inline void topk_to_keys(std::vector<uint64_t> &keys,
                           std::vector<float> *scores = nullptr) {
    keys.clear();
    keys.reserve((std::min)(static_cast<size_t>(topk_), search_heap_.size()));
    if (scores) {
      scores->clear();
      scores->reserve(keys.capacity());
      collect_search_result([&](node_id_t id, dist_t score) {
        keys.push_back(entity_->get_key(id));
        scores->push_back(score);
      });
    } else {
      collect_search_result(
          [&](node_id_t id, dist_t) { keys.push_back(entity_->get_key(id)); });
    }
  }

  inline void recal_topk_dist() {
    std::vector<std::pair<node_id_t, dist_t>> recalculated;
    recalculated.reserve(search_heap_.size());
    search_heap_.for_each([&](node_id_t id, dist_t) {
      recalculated.emplace_back(id, dc_.dist(id));
      return true;
    });
    auto &topk = search_heap_.reset<TopkHeap>(std::max(topk_, ef_));
    for (const auto &[id, distance] : recalculated) {
      SearchHeap::emplace(topk, id, distance);
    }
  }

  inline void topk_to_single_result(uint32_t idx) {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    results_[idx].clear();
    collect_search_result([&](node_id_t id, dist_t score) {
      if (fetch_vector_) {
        IndexStorage::MemoryBlock block;
        entity_->get_vector(id, block);
        results_[idx].emplace_back(entity_->get_key(id), score, id, block);
      } else {
        results_[idx].emplace_back(entity_->get_key(id), score, id);
      }
    });
  }

 private:
  template <typename Fn>
  void collect_search_result(Fn &&fn) {
    if (force_padding_topk_) {
      fill_random_to_topk_full();
    }
    search_heap_.for_each_result(topk_, this->threshold(), fn);
  }

 public:
  //! Construct result from topk heap, result will be normalized
  inline void topk_to_group_result(uint32_t idx) {
    ailego_assert_with(idx < group_results_.size(), "invalid idx");

    group_results_[idx].clear();

    std::vector<std::pair<std::string, TopkHeap>> group_topk_list;
    std::vector<std::pair<std::string, float>> best_score_in_groups;
    for (auto itr = group_topk_heaps_.begin(); itr != group_topk_heaps_.end();
         itr++) {
      const std::string &group_id = (*itr).first;
      auto &heap = (*itr).second;
      heap.sort();

      if (heap.size() > 0) {
        float best_score = heap[0].second;
        best_score_in_groups.push_back(std::make_pair(group_id, best_score));
      }
    }

    std::sort(best_score_in_groups.begin(), best_score_in_groups.end(),
              [](const std::pair<std::string, float> &a,
                 const std::pair<std::string, float> &b) -> int {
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
              entity_->get_key(id), score, id, block);
        } else {
          group_results_[idx][i].mutable_docs()->emplace_back(
              entity_->get_key(id), score, id);
        }
      }
    }
  }

  //! Reset the query and apply the index metric query preprocess. The meta
  //! describes the space the query lives in, so its dimension drives the
  //! distance computation
  inline void reset_query(const void *query, const IndexMeta &meta) {
    dc_.set_dim(meta.dimension());
    auto query_preprocess_func =
        index_metric_ ? index_metric_->get_query_preprocess_func() : nullptr;
    if (query_preprocess_func != nullptr) {
      size_t dim = meta.dimension();
      preprocess_buffer_.resize(dim);
      memcpy(preprocess_buffer_.data(), query, dim);
      query_preprocess_func(preprocess_buffer_.data(), dim);
      query = preprocess_buffer_.data();
    }

    dc_.reset_query(query);
    dc_.clear_compare_cnt();
  }

  inline HnswDistCalculator &dist_calculator() {
    return dc_;
  }

  // Upper-layer descent compares the seed before any pool is populated.
  inline dist_t entry_distance(node_id_t id) {
    return SearchHeap::traversal_distance(dc_.dist(id));
  }

  inline dist_t build_entry_distance(node_id_t id) {
    return SearchHeap::traversal_distance(batch_dist(id));
  }

  //! Retrieve framework-managed extra values from an inline HNSW record.
  //! The active layout is bound together with the distance functions because
  //! graph construction may use records supplied by an external provider.
  inline const void *get_extra_values(const void *vector) const {
    return extra_values_size_ == 0 || vector == nullptr
               ? nullptr
               : static_cast<const char *>(vector) + vector_data_size_;
  }

  inline bool has_extra_values() const {
    return extra_values_size_ != 0;
  }

  //! Fetch a single record at the access layer, then pass both of its fields
  //! to the distance calculator. Batch paths assemble the same pair in the
  //! HNSW algorithm while they already own the vector MemoryBlocks.
  inline dist_t batch_dist(node_id_t id) {
    IndexStorage::MemoryBlock vector_block;
    if (ailego_unlikely(dc_.get_vector(id, vector_block) != 0)) {
      return dc_.batch_dist(nullptr, nullptr);
    }
    const void *vector = vector_block.data();
    return dc_.batch_dist(
        vector, vector == nullptr ? nullptr : get_extra_values(vector));
  }

  //! Query-only distance: an unavailable external record is skipped, while
  //! storage errors and missing internal records still fail the query.
  inline bool try_batch_dist(node_id_t id, dist_t &distance,
                             bool skip_missing_vectors = false) {
    IndexStorage::MemoryBlock block;
    if (ailego_unlikely(dc_.get_vector(id, block) != 0)) {
      LOG_ERROR("Failed to get vector, id=%u", id);
      dc_.set_error();
      return false;
    }
    const void *vector = block.data();
    if (ailego_unlikely(vector == nullptr && skip_missing_vectors)) {
      LOG_ERROR("Skip nullptr external vector, id=%u", id);
      return false;
    }
    distance = dc_.batch_dist(vector, get_extra_values(vector));
    return !dc_.error();
  }

  using NeighborList = std::vector<std::pair<node_id_t, dist_t>>;
  using NeighborKey = std::pair<level_t, node_id_t>;
  using PendingNeighbors = std::map<NeighborKey, NeighborList>;

  struct PendingInsertion {
    node_id_t id{};
    level_t level{};
    level_t max_level{};
    bool may_promote{};
    bool replayable{};
    bool forward_done{};
    size_t reverse_index{};
    std::vector<TopkHeap> candidates;
  };

  int prepare_insertion(level_t level, bool replayable);

  std::list<PendingInsertion> &insertion_slot() {
    return insertion_slot_;
  }

  void swap_build_candidates(std::vector<TopkHeap> &candidates) {
    level_topks_.swap(candidates);
  }

  // Reserve before publishing a node or touching its adjacency. A failed write
  // can then transfer both its list and its map node without allocating.
  int prepare_neighbor_write();

  PendingNeighbors::node_type &neighbor_write_slot() {
    return neighbor_write_slot_;
  }

  inline TopkHeap &update_heap() {
    return update_heap_;
  }

  //! Reusable construction scratch.  Keeping this on the per-worker context
  //! avoids function-local thread_local ownership and lets the algorithm pin
  //! all candidates once for a full-neighbor diversity prune.
  inline std::vector<node_id_t> &prune_ids() {
    return prune_ids_;
  }

  inline std::vector<IndexStorage::MemoryBlock> &prune_blocks() {
    return prune_blocks_;
  }

  inline std::vector<size_t> &prune_selected_indices() {
    return prune_selected_indices_;
  }

  inline SearchHeap &search_heap() {
    return search_heap_;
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

  inline uint32_t ef() const {
    return ef_;
  }

  inline void set_po(uint32_t v) {
    po_ = v;
  }

  inline uint32_t po() const {
    return po_;
  }

  inline void set_pl(uint32_t v) {
    pl_ = v;
  }

  inline uint32_t pl() const {
    return pl_;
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
    this->clear();
    set_filter(nullptr);
    reset_threshold();
    set_fetch_vector(false);
    set_group_params(0, 0);
    reset_group_by();
    set_vector_source(nullptr);
    set_external_build_query(nullptr);
    dc_.set_provider(nullptr);
  }

  inline std::map<std::string, TopkHeap> &group_topk_heaps() {
    return group_topk_heaps_;
  }

  // Initial results have already been filtered. During group expansion,
  // apply the filter only to eligible hits and reuse the key for grouping.
  template <typename GetKey>
  bool add_to_group(node_id_t id, dist_t distance, GetKey &&get_key,
                    const IndexFilter *filter = nullptr) {
    if (!SearchHeap::is_result(distance)) return false;
    const auto key = get_key(id);
    if (filter && (*filter)(key)) return false;
    auto &heap = group_topk_heaps_[group_by()(key)];
    if (heap.empty()) heap.limit(group_topk_);
    heap.emplace(id, distance);
    return true;
  }

  inline TopkHeap &level_topk(int level) {
    if (ailego_unlikely(level_topks_.size() <= static_cast<size_t>(level))) {
      const size_t previous_levels = level_topks_.size();
      std::vector<TopkHeap> heaps;
      heaps.reserve(static_cast<size_t>(level) + 1);
      heaps.resize(previous_levels);
      for (size_t i = previous_levels; i <= static_cast<size_t>(level); ++i) {
        heaps.emplace_back(
            std::max(entity_->neighbor_cnt(i), entity_->ef_construction()));
      }
      // An empty heap's copy would lose its reserved element capacity.
      for (size_t i = 0; i < previous_levels; ++i) {
        heaps[i].swap(level_topks_[i]);
      }
      heaps.swap(level_topks_);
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
    return dc_.compare_cnt();
  }

  inline uint64_t reach_scan_limit() const {
    return dc_.compare_cnt() >= max_scan_num_;
  }

  inline bool error() const {
    return dc_.error();
  }

  inline void clear() {
    search_heap_.clear();
    dc_.clear();
    if (ailego_unlikely(this->debugging())) {
      stats_get_neighbors_cnt_ = 0u;
      stats_get_vector_cnt_ = 0u;
      stats_visit_dup_cnt_ = 0u;
    }
    // do not clear results_ for the next query will need it
    for (auto &it : results_) {
      it.clear();
    }
    for (auto &it : group_results_) {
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

  //! Bind the space distances are computed in: the metric functions and
  //! the provider that supplies vectors by node id. A null provider makes
  //! distances use the vectors stored in the entity. Callers must pass
  //! both plus the record layout, so a build space cannot leak into a search
  //! by omission
  inline void bind_dist_space(
      const IndexMetric::MatrixDistance &distance,
      const IndexMetric::MatrixBatchDistance &batch_distance,
      IndexProvider::Pointer provider, size_t vector_size,
      size_t extra_values_size) {
    if (ailego_unlikely(extra_values_size != 0 &&
                        extra_values_size >= vector_size)) {
      LOG_ERROR("Invalid HNSW vector layout, vector_size=%zu extra_size=%zu",
                vector_size, extra_values_size);
      vector_data_size_ = vector_size;
      extra_values_size_ = 0;
    } else {
      vector_data_size_ = vector_size - extra_values_size;
      extra_values_size_ = extra_values_size;
    }
    dc_.update_distance(distance, batch_distance);
    dc_.set_provider(std::move(provider));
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

 private:
  // Filling random nodes if topk not full
  void fill_random_to_topk_full();

  constexpr static uint32_t kTriggerReserveCnt = 4096UL;
  constexpr static uint32_t kMinReserveDocCnt = 4096UL;
  constexpr static uint32_t kMaxReserveDocCnt = 128 * 1024UL;
  constexpr static uint32_t kInvalidMgic = -1U;

 private:
  HnswEntity::Pointer entity_;
  HnswDistCalculator dc_;
  IndexMetric::Pointer metric_;
  const VectorSource *vector_source_{nullptr};
  const void *external_build_query_{nullptr};
  size_t vector_data_size_{0};
  size_t extra_values_size_{0};

  bool debug_mode_{false};
  bool force_padding_topk_{false};
  uint32_t max_scan_num_{0};
  uint32_t max_scan_limit_{0};
  uint32_t min_scan_limit_{0};
  uint32_t reserve_max_doc_cnt_{kMinReserveDocCnt};
  uint32_t topk_{0};
  uint32_t group_topk_{0};
  uint32_t filter_mode_{VisitFilter::ByteMap};
  float negative_probability_{HnswEntity::kDefaultBFNegativeProbability};
  uint32_t ef_{HnswEntity::kDefaultEf};
  uint32_t po_{8};
  uint32_t pl_{0};
  float max_scan_ratio_{HnswEntity::kDefaultScanRatio};
  uint32_t magic_{0U};
  std::vector<IndexDocumentList> results_{};
  std::vector<IndexGroupDocumentList> group_results_{};
  SearchHeap search_heap_{};
  TopkHeap update_heap_{};
  PendingNeighbors::node_type neighbor_write_slot_{};
  std::list<PendingInsertion> insertion_slot_;
  std::vector<node_id_t> prune_ids_{};
  std::vector<IndexStorage::MemoryBlock> prune_blocks_{};
  std::vector<size_t> prune_selected_indices_{};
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
};

}  // namespace core
}  // namespace zvec
