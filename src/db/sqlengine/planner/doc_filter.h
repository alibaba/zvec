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
        delete_filter_(segment_->get_filter()),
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
    if (per_candidate_active_ && !interpreted_predicate_) {
      return false;
    }
    return interpreted_predicate_ || delete_filter_ || has_static_mask_ ||
           invert_roaring_;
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

  // A synchronous vector search can omit deletion checks on a clean sealed
  // segment. Keep the original filter intact for retries and other callers.
  // Holds a reference to `filter`: use it only within one recall call, never
  // beyond the lifetime of the DocFilter.
  class VectorFilter final : public IndexFilter {
   public:
    explicit VectorFilter(const DocFilter &filter);
    // Filter to pass to the vector search:
    // - the DocFilter itself when deletion must be checked (unchanged path);
    // - this object when the range is clean but other predicates remain;
    // - nullptr when no callback is needed.
    const IndexFilter *get() const;
    bool is_filtered(uint64_t id) const override;
    // True when deletion checks were skipped and the range has since gained a
    // deletion. The caller must discard the result and search again with the
    // DocFilter.
    bool needs_retry() const;

   private:
    const DocFilter &filter_;
    const bool skip_deletion_;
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
  bool has_live_deletions();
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
  void refresh_live_deletion();
  void record_callback_error(const Status &status) const;
  bool has_predicate() const;
  bool is_filtered_impl(uint64_t id, bool check_deletion) const;
  bool is_deleted(uint64_t id) const;
  bool is_statically_excluded(uint64_t id) const;
  bool is_excluded_by_invert(uint64_t id) const;
  bool handle_out_of_bitmap_row(uint64_t id) const;
  Result<bool> is_matched_by_forward_filter(uint64_t id) const;

 private:
  Segment::Ptr segment_;
  QueryInfo::Ptr query_info_;
  IndexFilter::Ptr delete_filter_;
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
  // Sealed IPC replacement for delete_filter_: same results without a
  // per-candidate segment lock. Null keeps delete_filter_.
  Segment::DeletionFilter::Ptr sealed_deletion_;

  mutable std::atomic<bool> has_callback_error_{false};
  mutable std::mutex callback_error_mtx_;
  mutable Status callback_error_;
};

}  // namespace zvec::sqlengine
