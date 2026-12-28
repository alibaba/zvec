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

#include <string_view>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_context.h>
#include "utility/topk_result_builder.h"
#include "utility/visit_filter.h"
#include "diskann_dist_calculator.h"
#include "diskann_entity.h"
#include "diskann_file_reader.h"
#include "diskann_visit_filter.h"

namespace zvec {
namespace core {

struct SearchStats {
 public:
  float total_us = 0;
  float io_us = 0;
  float cpu_us = 0;
  uint64_t disk_page_reads = 0;
  uint64_t io_num = 0;
  uint64_t dist_num = 0;
  uint64_t cache_hits = 0;
  uint64_t hop_num = 0;
};

class DiskAnnContext : public IndexContext,
                       public TopkResultBuilder<DiskAnnContext, TopkHeap> {
  friend class TopkResultBuilder<DiskAnnContext, TopkHeap>;

 public:
  //! Index Context Pointer
  using Pointer = std::unique_ptr<DiskAnnContext>;

  enum ContextType {
    kUnknownContext = 0,
    kSearcherContext = 1,
    kBuilderContext = 2,
    kReducerContext = 3,
    kFetchContext = 4,
    kPruneContext = 5
  };

  //! Construct
  DiskAnnContext(const IndexMeta &meta, const IndexMetric::Pointer &measure,
                 const DiskAnnEntity::Pointer &entity,
                 const turbo::Quantizer::Pointer &data_quantizer = nullptr);

  //! Destructor
  ~DiskAnnContext() override;

  //! Create a lightweight context for reading vectors by id.
  static Pointer create_fetch_context(const IndexMeta &meta,
                                      const IndexMetric::Pointer &measure,
                                      const DiskAnnEntity::Pointer &entity,
                                      int *status = nullptr);

 public:
  //! Init
  int init(ContextType type, uint32_t graph_degree, uint32_t pq_chunk_num,
           uint32_t element_size, bool setup_io_context = true);

  //! Update context, the context may be shared by different searcher/streamer
  int update_context(ContextType type, const IndexMeta &meta,
                     const IndexMetric::Pointer &measure,
                     const DiskAnnEntity::Pointer &entity, uint32_t magic_num,
                     const turbo::Quantizer::Pointer &data_quantizer = nullptr);

  class SearchResults {
   public:
    explicit SearchResults(DiskAnnContext &context);
    ~SearchResults();
    SearchResults(const SearchResults &) = delete;
    SearchResults &operator=(const SearchResults &) = delete;

    void commit();

   private:
    friend class DiskAnnContext;
    DiskAnnContext &context_;
    std::vector<IndexDocumentList> results_;
    std::vector<IndexGroupDocumentList> group_results_;
    bool committed_{false};
  };

  void swap_results(DiskAnnContext &other) noexcept {
    results_.swap(other.results_);
    group_results_.swap(other.group_results_);
  }

  //! Retrieve search result
  const IndexDocumentList &result() const override {
    return result(0);
  }

  //! Retrieve search result
  const IndexDocumentList &result(size_t idx) const override {
    static const IndexDocumentList empty;
    return idx < results_.size() ? results_[idx] : empty;
  }

  //! Retrieve result object for output
  IndexDocumentList *mutable_result(size_t idx) override {
    ailego_assert_with(idx < results_.size(), "invalid idx");
    return &results_[idx];
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result() const override {
    return group_result(0);
  }

  //! Retrieve search group result with index
  const IndexGroupDocumentList &group_result(size_t idx) const override {
    static const IndexGroupDocumentList empty;
    return idx < group_results_.size() ? group_results_[idx] : empty;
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

  void set_magic(uint32_t magic) {
    magic_ = magic;
  }

  //! Set mode of debug
  void set_debug_mode(bool enable) override {
    debug_mode_ = enable;
  }

  //! Retrieve mode of debug
  bool debug_mode() const override {
    return debug_mode_;
  }

  //! Retrieve string of debug
  std::string debug_string() const override {
    return std::string("");
  }

  //! Update the parameters of context
  int update(const ailego::Params &params) override;

  inline DistCalculator &dist_calculator() {
    return dc_;
  }

 public:
  //! Set topk of search result
  void set_topk(uint32_t val) override {
    topk_ = val;
    topk_heap_.clear();
    topk_heap_.limit_on_demand(val);
  }

  void set_list_size(uint32_t list_size) {
    list_size_ = list_size;
  }

  void set_fetch_vector(bool v) override {
    fetch_vector_ = v;
  }

  bool fetch_vector() const override {
    return fetch_vector_;
  }

  //! Get topk
  inline uint32_t topk() const override {
    return topk_;
  }

  inline uint32_t list_size() const {
    return list_size_;
  }

  inline void reset_query(const void *query) {
    memcpy(query_, query, element_size_);
    memcpy(query_rotated_, query, element_size_);

    // Staged build rows may be unpinned immediately after reset_query.
    dc_.reset_query(entity_->buffered_build() ? query_ : query);
  }

  inline TopkHeap &topk_heap() {
    return topk_heap_;
  }

  inline void *query() {
    return query_;
  }

  inline void *query_rotated() {
    return query_rotated_;
  }

  inline void *coord_buffer() {
    return coord_buffer_;
  }

  int ensure_sector_buffer(size_t sectors, bool optional = false);
  size_t graph_read_capacity() const;

  void release_buffered_sectors() {
    if (entity_->uses_buffer_pool()) sector_buffer_ = {};
  }

  inline void *sector_buffer() {
    return sector_buffer_.data();
  }

  inline size_t sector_buffer_size() const {
    return sector_buffer_.size();
  }

  inline IOContext &io_ctx() {
    return io_ctx_;
  }

  ContextType context_type() const {
    return static_cast<ContextType>(type_);
  }

  inline void resize_results(size_t size) {
    if (group_by_search()) {
      mutable_group_results().resize(size);
    } else {
      mutable_results().resize(size);
    }
  }

  inline bool error() const {
    return error_code_ != 0;
  }

  inline void set_error(bool err) {
    error_code_ = err ? IndexError_Runtime : 0;
  }

  int error_code() const {
    return error_code_;
  }

  void set_error_code(int status) {
    error_code_ = status;
  }

  inline void clear() {
    clear_scratch();
    for (auto &it : results_) it.clear();
    for (auto &it : group_results_) it.clear();
  }

  //! Preserve query-time options when replacing an incompatible pooled
  //! context. Search scratch space is always owned by the original context.
  void copy_query_options_from(const DiskAnnContext &rhs) {
    copy_common_query_options_from(rhs);
    set_topk(rhs.topk_);
    group_num_ = rhs.group_num_;
    group_topk_ = rhs.group_topk_;
    group_topk_heaps_.clear();
    list_size_ = rhs.list_size_;
    fetch_vector_ = rhs.fetch_vector_;
    debug_mode_ = rhs.debug_mode_;
  }

  SearchStats &query_stats() {
    return query_stats_;
  }

  const DiskAnnEntity &get_entity() const {
    return *entity_;
  }

  NeighborPriorityQueue &best_list_nodes() {
    return best_list_nodes_;
  }

  PruneCandidates &expanded_nodes() {
    return expanded_nodes_;
  }

  ailego::ConditionalBudgetedVector<float> &occlude_factor() {
    return occlude_factor_;
  }

  VisitFilter &mmap_visit_filter() {
    return mmap_visit_filter_;
  }

  DiskAnnSearchVisitFilter &search_visit_filter() {
    return search_visit_filter_;
  }

  //! Reset context
  void reset() override {
    set_filter(nullptr);
    reset_threshold();
    set_fetch_vector(false);
    set_group_params(0, 0);
    reset_group_by();
  }

  inline auto &group_topk_heaps() {
    return group_topk_heaps_;
  }

  TopkHeap &group_heap(std::string_view id) {
    auto it = group_topk_heaps_.find(id);
    if (it == group_topk_heaps_.end()) {
      GroupKey key(id.data(), id.size(), group_topk_heaps_.get_allocator());
      it = group_topk_heaps_
               .try_emplace(std::move(key),
                            TopkEntries(candidate_vectors_.get_allocator()))
               .first;
    }
    auto &heap = it->second;
    if (heap.empty()) heap.limit_on_demand(group_topk());
    return heap;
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
  inline bool group_by_search() const {
    return group_num_ > 0;
  }

  //! Set group params
  void set_group_params(uint32_t group_num, uint32_t group_topk) override {
    group_num_ = group_num;
    group_topk_ = group_topk;

    set_topk(group_topk_ * group_num_);
    group_topk_heaps_.clear();
  }

  bool use_vector_candidates() const {
    return fetch_vector_ && !group_by_search();
  }

  void topk_to_result(uint32_t idx);
  // Return false if an optional scoring batch should yield before growing.
  bool prepare_result_capacity(size_t eligible, size_t beam_bytes,
                               bool can_release_batch = false);
  void ensure_vector_slots(size_t count);
  void emplace_vector_candidate(diskann_id_t id, float score, const void *src);
  void release_candidates() {
    if (candidate_vectors_.empty()) return;
    topk_heap_.clear();
    candidate_vectors_.clear();
    candidate_slots_used_ = 0;
  }

  void set_to_result(uint32_t idx, const std::vector<diskann_id_t> &result_ids,
                     const std::vector<float> &result_dists) {
    if (result_ids.size() != result_dists.size()) {
      return;
    }

    uint32_t size = result_ids.size();

    for (uint32_t i = 0; i < size; ++i) {
      mutable_results()[idx].emplace_back(result_ids[i], result_dists[i], 0);
    }
  }

 private:
  void clear_scratch(bool discard_slots = false);
  void release_result_scratch(bool discard_slots = false,
                              size_t prepared_topk = 0);
  void prepare_vector_candidates();

  //! Hooks required by TopkResultBuilder.
  std::vector<IndexDocumentList> &mutable_results() {
    return staged_results_ ? staged_results_->results_ : results_;
  }

  std::vector<IndexGroupDocumentList> &mutable_group_results() {
    return staged_results_ ? staged_results_->group_results_ : group_results_;
  }

  float result_score(const VectorInfo &info) const {
    return info.dist_;
  }

  void emplace_result_doc(IndexDocumentList &docs, diskann_id_t id, float score,
                          const VectorInfo &info) {
    diskann_key_t key;
    const int status = entity_->read_key(id, &key);
    if (status != 0) {
      set_error_code(status);
      return;
    }
    if (fetch_vector_) {
      docs.emplace_back(key, score, id,
                        std::string(info.vec_.data(), info.vec_.size()));
    } else {
      docs.emplace_back(key, score, id);
    }
  }

  int resize_fetch_sector_buffer(const DiskAnnEntity::Pointer &entity);

 private:
  constexpr static uint32_t kInvalidMgic = -1U;

  uint32_t type_{kUnknownContext};

  DistCalculator dc_;
  DiskAnnEntity::Pointer entity_;

  uint32_t topk_{0};
  uint32_t magic_{0U};
  bool debug_mode_{false};
  uint32_t pq_chunk_num_{0};
  uint32_t element_size_{0};
  uint32_t element_rotated_size_{0};
  uint32_t list_size_{0};

  struct VectorCandidate {
    explicit VectorCandidate(bool buffered = false) : memory(buffered) {}
    DiskAnnReadReservation memory;
    std::string bytes;
  };
  DiskAnnReadVector<VectorCandidate> candidate_vectors_;
  diskann_id_t candidate_slots_used_{0};
  TopkHeap topk_heap_{};

  uint32_t group_topk_{0};
  uint32_t group_num_{0};
  using GroupKey = ailego::ConditionalBudgetedString;
  using GroupAllocator =
      ailego::ConditionalBudgetedAllocator<std::pair<const GroupKey, TopkHeap>>;
  std::map<GroupKey, TopkHeap, std::less<>, GroupAllocator>
      group_topk_heaps_;

  IOContext io_ctx_{};
  SearchStats query_stats_;

  void *query_{nullptr};
  void *query_rotated_{nullptr};
  void *coord_buffer_{nullptr};
  ailego::BudgetedAlignedBuffer query_workspace_;
  ailego::BudgetedAlignedBuffer sector_buffer_;

  std::vector<IndexDocumentList> results_{};
  std::vector<IndexGroupDocumentList> group_results_{};
  SearchResults *staged_results_{nullptr};

  bool fetch_vector_{false};
  int error_code_{0};

  NeighborPriorityQueue best_list_nodes_;
  PruneCandidates expanded_nodes_;
  ailego::ConditionalBudgetedVector<float> occlude_factor_;

  VisitFilter mmap_visit_filter_{};
  DiskAnnSearchVisitFilter search_visit_filter_;
};

}  // namespace core
}  // namespace zvec
