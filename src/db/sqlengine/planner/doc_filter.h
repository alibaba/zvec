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

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>
#include <arrow/compute/expression.h>
#include <roaring/roaring.h>
#include <zvec/db/status.h>
#include "db/index/column/inverted_column/inverted_search_result.h"
#include "db/index/common/index_filter.h"
#include "db/index/segment/segment.h"
#include "db/sqlengine/analyzer/query_info.h"
#include "db/sqlengine/analyzer/query_node.h"
#include "db/sqlengine/executor/flat_bitset.h"
#include "db/sqlengine/row_interpreter/predicate.h"

namespace zvec::sqlengine {

enum class ForwardFilterMode {
  kNone,
  kPerCandidate,
  kPrecomputed,
};

class DocFilter : public IndexFilter {
 public:
  using Ptr = std::shared_ptr<DocFilter>;

  DocFilter(Segment::Ptr segment, QueryInfo::Ptr query_info,
            std::unique_ptr<arrow::compute::Expression> forward_filter,
            ForwardFilterMode forward_mode)
      : segment_(std::move(segment)),
        query_info_(std::move(query_info)),
        invert_cond_(query_info_->invert_cond()),
        forward_mode_(forward_filter ? forward_mode : ForwardFilterMode::kNone),
        forward_filter_expr_(std::move(forward_filter)) {}

  // Prepares inverted and forward filters. When `bf_ratio >= 0`, checks the
  // original inverted-cardinality brute-force threshold BEFORE evaluating the
  // full-segment precomputed forward bitmap so sparse BF queries only evaluate
  // the forward predicate on the H candidate IDs instead of all N rows.
  Status compute_filter(float bf_ratio = -1.0f);

  bool is_filtered(uint64_t id) const override;

  bool has_fast_batch_filter() const override {
    return can_batch(deletion_filter_ != nullptr);
  }

  void is_filtered_batch(const uint64_t *ids, size_t count,
                         uint8_t *out_filtered) const override;

  // Returns brute-force candidate local row IDs for the caller:
  //   - std::nullopt: run normal index search
  //   - empty vector: no surviving candidates; caller skips underlying index
  //     search (e.g. zero-hit forward, inverted, or hybrid filter)
  //   - non-empty vector: run brute-force search on the returned row IDs
  // When invert cardinality <= `ratio * doc_count`, extracts the IDs and
  // clears invert_filter_ so the caller drives evaluation by IDs instead of
  // bitmap-checking. Ratio is per-caller (vector vs FTS use different
  // GlobalConfig knobs) because per-candidate cost differs.
  std::optional<std::vector<uint64_t>> get_bf_by_keys_and_update(float ratio);

  bool empty() const;

  // Inspect after extracting brute-force keys: they can satisfy predicates.
  bool has_predicate() const;
  const Segment::DeletionFilter::Ptr &deletion_filter() const {
    return deletion_filter_;
  }

  // Borrowed callback for synchronous searches without live row checks.
  class PredicateOnly final : public IndexFilter {
   public:
    explicit PredicateOnly(const DocFilter &filter) : filter_(filter) {}

    bool is_filtered(uint64_t id) const override;
    bool has_fast_batch_filter() const override {
      return filter_.can_batch(false);
    }
    void is_filtered_batch(const uint64_t *ids, size_t count,
                           uint8_t *out_filtered) const override;

   private:
    const DocFilter &filter_;
  };

  // Returns the first storage/evaluation error recorded inside is_filtered()
  // callbacks during search, or Status::OK() if none occurred.
  Status callback_error() const {
    if (!has_callback_error_.load(std::memory_order_acquire)) {
      return Status::OK();
    }
    std::lock_guard<std::mutex> lock(callback_error_mtx_);
    return callback_error_;
  }

  static arrow::Result<std::unique_ptr<row_interpreter::CompiledPredicate>>
  TryCompileRowPredicate(const arrow::compute::Expression &bound,
                         const ForwardReadView &view);

 private:
  friend class zvec::test::ForwardFilterReadTest;

  void reset_state();
  void attach_invert_lookup();
  std::optional<std::vector<uint32_t>> try_extract_bf_ids(uint64_t doc_count,
                                                          float ratio);
  Status filter_bf_candidates(const std::vector<uint32_t> &ids,
                              bool with_deletion, size_t validated_doc_count,
                              std::vector<uint64_t> *surviving);
  Status prepare_per_candidate_forward(bool with_deletion);
  Status prepare_precomputed_forward(bool with_deletion,
                                     size_t validated_doc_count);
  Status evaluate_precomputed_via_arrow();
  Status prepare_predicates(float bf_ratio);
  void record_callback_error(const Status &status) const;
  template <bool CheckDeletion>
  bool is_filtered_impl(uint64_t id) const;
  template <bool CheckDeletion>
  void is_filtered_batch_impl(const uint64_t *ids, size_t count,
                              uint8_t *out_filtered) const;
  bool can_batch(bool with_deletion) const {
    if (per_candidate_active_ && !interpreted_predicate_) {
      return false;
    }
    return interpreted_predicate_ || with_deletion || has_static_mask_ ||
           invert_roaring_;
  }
  bool is_deleted(uint64_t id) const;
  bool is_statically_excluded(uint64_t id) const;
  bool is_excluded_by_invert(uint64_t id) const;
  bool handle_out_of_bitmap_row(uint64_t id) const;
  Result<bool> is_matched_by_forward_filter(uint64_t id) const;

 private:
  Segment::Ptr segment_;
  QueryInfo::Ptr query_info_;
  Segment::DeletionFilter::Ptr deletion_filter_;
  QueryNode::Ptr invert_cond_;
  ForwardFilterMode forward_mode_{ForwardFilterMode::kNone};
  bool per_candidate_active_{false};
  std::unique_ptr<arrow::compute::Expression> forward_filter_expr_;
  std::optional<arrow::compute::Expression> bound_forward_filter_;

  InvertedSearchResult::Ptr invert_result_;
  // Non-owning pointer into invert_result_->roaring_bitmap() for direct
  // non-virtual lookup without O(|inv|) bitset expansion. Always cleared
  // before or alongside invert_result_.reset().
  const roaring_bitmap_t *invert_roaring_{nullptr};
  IndexFilter::Ptr invert_filter_{nullptr};

  bool has_static_mask_{false};
  bool invert_bounded_by_static_mask_{false};
  FlatBitset static_mask_;
  bool all_filtered_{false};
  // Pre-extracted BF keys when bf_ratio was supplied to compute_filter().
  std::optional<std::vector<uint64_t>> precomputed_bf_keys_;
  bool forward_satisfied_in_bf_{false};

  bool forward_prepared_{false};
  // Rows captured at preparation. The access decision stays fixed even if the
  // segment is sealed later; an owning view rejects candidates beyond it.
  uint64_t forward_rows_{0};
  ForwardReadView::Ptr forward_view_;
  std::unique_ptr<row_interpreter::CompiledPredicate> interpreted_predicate_;

  mutable std::atomic<bool> has_callback_error_{false};
  mutable std::mutex callback_error_mtx_;
  mutable Status callback_error_;
};

}  // namespace zvec::sqlengine
