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

#include "db/sqlengine/planner/doc_filter.h"
#include <algorithm>
#include <limits>
#include <new>
#include <vector>
#include <arrow/array/array_primitive.h>
#include <arrow/compute/api.h>
#include <arrow/scalar.h>
#include <zvec/ailego/logger/logger.h>
#include "db/sqlengine/executor/filter_expr_builder.h"
#include "db/sqlengine/executor/forward_candidate_filter.h"
#include "db/sqlengine/planner/invert_search.h"

namespace zvec::sqlengine {
namespace {

arrow::Result<row_interpreter::ColumnBinding::Ptr> BindForwardColumn(
    const ForwardColumn::Ptr &column) {
  if (column->layout() == ForwardColumn::Layout::kRowId) {
    return row_interpreter::ColumnBinding::MakeRowNumberChecked(
        column->field(), column->length());
  }
  row_interpreter::ColumnBinding::BorrowedLayout layout;
  layout.owner = column;
  layout.arrays = &column->arrays();
  layout.ends = &column->chunk_ends();
  layout.stride = column->stride();
  layout.buckets = &column->chunk_buckets();
  layout.bucket_shift = column->bucket_shift();
  layout.spans = &column->spans();
  return row_interpreter::ColumnBinding::Bind(column->field(), column->data(),
                                              std::move(layout));
}

// Evaluates `pred` in 64-row batches over every row ID emitted by `for_each_id`
// and invokes `on_match(row_id)` for matching rows.
template <typename VisitFn, typename MatchFn>
void match_ids_with_compiled_predicate(
    const row_interpreter::CompiledPredicate &pred, VisitFn &&for_each_id,
    MatchFn &&on_match) {
  int64_t batch_rows[64];
  bool batch_matches[64];
  size_t batch_len = 0;
  auto flush = [&]() {
    if (batch_len == 0) {
      return;
    }
    if (pred.match_many(batch_rows, batch_len, batch_matches) > 0) {
      for (size_t i = 0; i < batch_len; ++i) {
        if (batch_matches[i]) {
          on_match(static_cast<uint64_t>(batch_rows[i]));
        }
      }
    }
    batch_len = 0;
  };
  for_each_id([&](uint64_t id) {
    batch_rows[batch_len++] = static_cast<int64_t>(id);
    if (batch_len == 64) {
      flush();
    }
  });
  flush();
}

}  // namespace

arrow::Result<std::unique_ptr<row_interpreter::CompiledPredicate>>
DocFilter::TryCompileRowPredicate(const arrow::compute::Expression &bound,
                                  const ForwardReadView &view) try {
  std::vector<row_interpreter::ColumnBinding::Ptr> columns;
  columns.reserve(view.num_columns());
  for (int i = 0; i < view.num_columns(); ++i) {
    const auto &column = view.column(i);
    if (!column->supports_typed_cpu_reads()) return nullptr;
    ARROW_ASSIGN_OR_RAISE(auto binding, BindForwardColumn(column));
    columns.push_back(std::move(binding));
  }
  ARROW_ASSIGN_OR_RAISE(
      auto table, row_interpreter::TableBinding::Make(
                      view.schema(), view.num_rows(), std::move(columns)));
  auto predicate =
      row_interpreter::CompiledPredicate::Compile(bound, std::move(table));
  // The row interpreter has a fixed compilation budget. Larger queries
  // can still be evaluated by the existing Arrow path.
  if (predicate.status().IsNotImplemented() ||
      predicate.status().IsCapacityError()) {
    return nullptr;
  }
  return predicate;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Preparing the interpreted row predicate");
}

void DocFilter::reset_state() {
  forward_prepared_ = false;
  per_candidate_active_ = false;
  bound_forward_filter_.reset();
  interpreted_predicate_.reset();
  forward_view_.reset();
  forward_rows_ = 0;
  sealed_deletion_.reset();
  has_static_mask_ = false;
  invert_bounded_by_static_mask_ = false;
  static_mask_.clear_all();
  all_filtered_ = false;
  precomputed_bf_keys_.reset();
  forward_satisfied_in_bf_ = false;
  invert_roaring_ = nullptr;
  invert_result_.reset();
  invert_filter_.reset();
  has_callback_error_.store(false, std::memory_order_relaxed);
  callback_error_ = Status::OK();
}

void DocFilter::attach_invert_lookup() {
  if (!invert_result_) {
    return;
  }
  if (const auto *rb = invert_result_->roaring_bitmap()) {
    invert_roaring_ = rb;
  } else {
    invert_filter_ = invert_result_->make_filter();
  }
}

std::optional<std::vector<uint32_t>> DocFilter::try_extract_bf_ids(
    uint64_t doc_count, float ratio) {
  if (!invert_result_ || ratio < 0.0f) {
    return std::nullopt;
  }
  const uint64_t bf_threshold = static_cast<uint64_t>(doc_count * ratio);
  const size_t match_count = invert_result_->count();
  if (match_count > bf_threshold) {
    LOG_DEBUG(
        "Not use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
        "ratio[%.4f]",
        static_cast<size_t>(doc_count), match_count, ratio);
    return std::nullopt;
  }
  std::vector<uint32_t> ids;
  invert_result_->extract_ids(&ids);
  invert_roaring_ = nullptr;
  invert_filter_.reset();
  invert_result_.reset();
  LOG_INFO(
      "Use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
      "ratio[%.4f]",
      static_cast<size_t>(doc_count), match_count, ratio);
  return ids;
}

void DocFilter::record_callback_error(const Status &status) const {
  if (!has_callback_error_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(callback_error_mtx_);
    if (!has_callback_error_.load(std::memory_order_relaxed)) {
      callback_error_ = status;
      has_callback_error_.store(true, std::memory_order_release);
    }
  }
}

bool DocFilter::has_live_deletions() {
  if (!delete_filter_) {
    delete_filter_ = segment_->get_filter();
  }
  return delete_filter_ != nullptr;
}

void DocFilter::refresh_live_deletion() {
  if (!has_live_deletions()) {
    return;
  }
  if (!sealed_deletion_) {
    auto prep = segment_->prepare_forward_read({}, true);
    if (prep.ok()) {
      sealed_deletion_ = std::move(prep->deletion_filter);
    }
  }
}

bool DocFilter::is_deleted(uint64_t id) const {
  if (!delete_filter_) {
    return false;
  }
  const auto *active_del =
      sealed_deletion_ ? sealed_deletion_.get() : delete_filter_.get();
  return active_del->is_filtered(id);
}

bool DocFilter::is_excluded_by_invert(uint64_t id) const {
  if (invert_roaring_) {
    return id > std::numeric_limits<uint32_t>::max() ||
           !roaring_bitmap_contains(invert_roaring_, static_cast<uint32_t>(id));
  }
  return invert_filter_ && invert_filter_->is_filtered(id);
}

bool DocFilter::handle_out_of_bitmap_row(uint64_t id) const {
  // When an inverted filter's max_id was already validated <
  // static_mask_.size(), any row at or beyond static_mask_.size() (e.g. a
  // concurrent insert arriving after hybrid filter preparation) cannot belong
  // to the inverted snapshot and is excluded without error. For pure-forward
  // queries, deleted rows are also excluded cleanly while live out-of-bitmap
  // rows surface an internal error.
  if (invert_bounded_by_static_mask_ || is_deleted(id) ||
      is_excluded_by_invert(id)) {
    return true;
  }
  record_callback_error(
      Status::InternalError("Row outside forward bitmap: id=", id));
  return true;
}

Status DocFilter::prepare_per_candidate_forward(bool with_deletion) {
  const auto &columns = query_info_->get_forward_filter_field_names();
  auto prepared = segment_->prepare_forward_read(columns, with_deletion);
  if (!prepared.ok()) {
    return status_from_arrow(prepared.status(),
                             "Prepare forward read failed: ");
  }
  auto state = prepared.MoveValueUnsafe();
  forward_rows_ = state.num_rows;
  forward_view_ = std::move(state.view);
  sealed_deletion_ = std::move(state.deletion_filter);
  if (forward_view_) {
    LOG_DEBUG("Forward filter view: segment[%d] rows[%zu] columns[%zu]",
              segment_->id(), static_cast<size_t>(forward_rows_),
              columns.size());
  } else {
    LOG_DEBUG("Forward filter locked fetch: segment[%d] rows[%zu]",
              segment_->id(), static_cast<size_t>(forward_rows_));
  }
  auto bound_res =
      bind_bool_filter_expr(*forward_filter_expr_, *state.schema,
                            "Bind forward filter expression failed: ");
  if (!bound_res.has_value()) {
    return bound_res.error();
  }
  auto bound = std::move(bound_res.value());
  if (forward_view_) {
    auto compiled = TryCompileRowPredicate(bound, *forward_view_);
    if (!compiled.ok()) {
      return status_from_arrow(compiled.status(),
                               "Compile forward filter failed: ");
    }
    interpreted_predicate_ = compiled.MoveValueUnsafe();
  }
  bound_forward_filter_ = std::move(bound);
  per_candidate_active_ = true;
  forward_prepared_ = true;
  LOG_DEBUG("Forward filter evaluator: segment[%d] backend[%s]", segment_->id(),
            interpreted_predicate_ ? "row_interpreter" : "arrow");
  return Status::OK();
}

Status DocFilter::filter_bf_candidates(const std::vector<uint32_t> &ids,
                                       bool with_deletion,
                                       size_t validated_doc_count,
                                       std::vector<uint64_t> *surviving) {
  // Evaluate forward filter only on these H BF candidates instead of scanning
  // all N segment rows, propagating any fetch/evaluation errors cleanly.
  auto s = prepare_per_candidate_forward(with_deletion);
  if (!s.ok()) {
    return s;
  }
  if ((interpreted_predicate_ || forward_view_) &&
      !(validated_doc_count > 0 && forward_rows_ >= validated_doc_count)) {
    for (uint32_t id : ids) {
      if (id >= forward_rows_) {
        return Status::InternalError(
            "Inverted candidate row ID out of range: id=", id,
            " num_rows=", forward_rows_);
      }
    }
  }

  surviving->reserve(std::min(ids.size(), kMaxBfFetchBatchRows));
  if (interpreted_predicate_) {
    match_ids_with_compiled_predicate(
        *interpreted_predicate_,
        [&](auto &&emit) {
          for (uint32_t id : ids) {
            emit(id);
          }
        },
        [&](uint64_t id) { surviving->push_back(id); });
  } else if (forward_view_) {
    constexpr size_t kSmallBfScalarLimit = 16;
    if (ids.size() <= kSmallBfScalarLimit) {
      for (uint32_t id : ids) {
        auto matched = is_matched_by_forward_filter(id);
        if (!matched.has_value()) {
          return matched.error();
        }
        if (matched.value()) {
          surviving->push_back(id);
        }
      }
    } else {
      const auto &expr = bound_forward_filter_.has_value()
                             ? *bound_forward_filter_
                             : *forward_filter_expr_;
      auto bs = filter_candidates_via_forward_view(*forward_view_, expr, ids,
                                                   surviving);
      if (!bs.ok()) {
        return bs;
      }
    }
  } else {
    // Writing / Parquet fallback: convert and batch-fetch candidate rows in
    // chunks bounded by kMaxBfFetchBatchRows while reusing Arrow expression
    // binding and adaptive byte-budget / retry state across batches.
    const auto &filter_cols = query_info_->get_forward_filter_field_names();
    const size_t initial_cap = std::min(ids.size(), kMaxBfFetchBatchRows);
    std::vector<int> batch_ids;
    batch_ids.reserve(initial_cap);
    std::vector<int> batch_matched;
    batch_matched.reserve(initial_cap);
    size_t byte_budget_row_cap = kMaxBfFetchBatchRows;
    ArrowFilterBindState arrow_bind_state;

    for (size_t off = 0; off < ids.size();) {
      const size_t chunk = std::min<size_t>(
          ids.size() - off,
          std::max<size_t>(
              1, std::min(byte_budget_row_cap, kMaxBfFetchBatchRows)));
      batch_ids.resize(chunk);
      for (size_t i = 0; i < chunk; ++i) {
        batch_ids[i] = static_cast<int>(ids[off + i]);
      }
      batch_matched.clear();
      auto bs = filter_candidates_via_arrow_fetch(
          *segment_, filter_cols, *forward_filter_expr_, batch_ids, chunk,
          kMaxBfFetchBatchRows, &byte_budget_row_cap, &arrow_bind_state,
          &batch_matched);
      if (!bs.ok()) {
        return bs;
      }
      for (int row : batch_matched) {
        surviving->push_back(static_cast<uint64_t>(row));
      }
      off += chunk;
    }
  }

  // Release temporary per-candidate forward state once BF candidates have been
  // filtered; keep sealed_deletion_ for live deletion checks during search.
  per_candidate_active_ = false;
  interpreted_predicate_.reset();
  forward_view_.reset();
  bound_forward_filter_.reset();
  forward_rows_ = 0;
  forward_satisfied_in_bf_ = true;
  if (surviving->empty()) {
    all_filtered_ = true;
  }
  return Status::OK();
}

Status DocFilter::evaluate_precomputed_via_arrow() {
  const auto &columns = query_info_->get_forward_filter_field_names();
  // Pure constant forward predicates need no column scan.
  if (columns.empty()) {
    auto matched = FilterExprBuilder::EvalConstantBool(*forward_filter_expr_);
    if (!matched.has_value()) {
      return matched.error();
    }
    if (!matched.value()) {
      all_filtered_ = true;
    }
    return Status::OK();
  }

  auto reader = segment_->scan(columns);
  if (!reader || !reader->schema()) {
    return Status::InternalError("Scan forward filter columns failed");
  }
  auto bound_res =
      bind_bool_filter_expr(*forward_filter_expr_, *reader->schema(),
                            "Bind forward filter expression failed: ",
                            "Filter bitmap is not boolean type");
  if (!bound_res.has_value()) {
    return bound_res.error();
  }
  const auto &bound = bound_res.value();
  const roaring_bitmap_t *invert_roaring =
      invert_result_ ? invert_result_->roaring_bitmap() : nullptr;

  static_mask_.clear_all();
  arrow::compute::ExecContext exec_ctx(arrow::default_memory_pool());
  std::shared_ptr<arrow::RecordBatch> batch;
  uint64_t base_row = 0;
  while (true) {
    auto s = reader->ReadNext(&batch);
    if (!s.ok()) {
      return status_from_arrow(s, "Read forward filter batch failed: ");
    }
    if (!batch) {
      break;
    }
    const int64_t num_rows = batch->num_rows();
    if (num_rows <= 0) {
      continue;
    }

    // Skip Arrow expression evaluation for batches with zero inverted matches.
    if (invert_roaring != nullptr &&
        roaring_bitmap_range_cardinality(
            invert_roaring, base_row,
            base_row + static_cast<uint64_t>(num_rows)) == 0) {
      static_mask_.append_constant(static_cast<size_t>(num_rows), false);
      base_row += static_cast<uint64_t>(num_rows);
      continue;
    }

    arrow::compute::ExecBatch exec_batch(*batch);
    auto eval_res =
        arrow::compute::ExecuteScalarExpression(bound, exec_batch, &exec_ctx);
    if (!eval_res.ok()) {
      return status_from_arrow(eval_res.status(),
                               "Execute filter bitmap failed: ");
    }
    arrow::Datum datum = eval_res.MoveValueUnsafe();
    if (!datum.type() || datum.type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Filter bitmap is not boolean type");
    }
    if (datum.is_scalar()) {
      const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
      static_mask_.append_constant(static_cast<size_t>(num_rows),
                                   scalar.is_valid && scalar.value);
    } else if (datum.is_array()) {
      auto bool_arr =
          std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
      if (bool_arr->length() != num_rows) {
        return Status::InternalError("Filter bitmap length mismatch");
      }
      append_arrow_boolean_array(*bool_arr, &static_mask_);
    } else {
      return Status::InternalError("Filter bitmap is not boolean type");
    }
    base_row += static_cast<uint64_t>(num_rows);
  }

  // Validate inverted index bounds against the scanned forward row count so
  // out-of-range inverted IDs are never silently dropped and out-of-bitmap
  // rows can be identified in O(1).
  if (invert_result_) {
    auto range_status = validate_invert_max_id(*invert_result_, base_row);
    if (!range_status.ok()) {
      return range_status;
    }
    invert_bounded_by_static_mask_ = invert_result_->max_id().has_value();
  }

  // Keep `static_mask_` and `invert_roaring_`/`invert_filter_` separate so
  // `is_filtered()` checks both lazily only on candidates actually visited
  // by vector/FTS search, avoiding O(|forward_matches|) eager roaring lookups.
  has_static_mask_ = true;
  if (!static_mask_.any()) {
    all_filtered_ = true;
  }
  return Status::OK();
}

Status DocFilter::prepare_precomputed_forward(bool with_deletion,
                                              size_t validated_doc_count) {
  const auto &columns = query_info_->get_forward_filter_field_names();
  // Fast path: when inverted index already narrowed candidates very tightly on
  // a sealed IPC segment with a compilable row predicate (~<3% of rows),
  // evaluate only the inverted candidates instead of SIMD-scanning all rows.
  if (invert_result_ && !columns.empty()) {
    auto prepared = segment_->prepare_forward_read(columns, with_deletion);
    if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
      return Status(StatusCode::RESOURCE_EXHAUSTED,
                    prepared.status().message());
    }
    if (prepared.ok() && prepared->view) {
      auto state = prepared.MoveValueUnsafe();
      const uint64_t total_rows = state.num_rows;
      if (total_rows > 0 && invert_result_->count() * 32 < total_rows) {
        auto bound_res =
            bind_bool_filter_expr(*forward_filter_expr_, *state.schema,
                                  "Bind forward filter expression failed: ",
                                  "Filter bitmap is not boolean type");
        if (!bound_res.has_value()) {
          return bound_res.error();
        }
        auto compiled = TryCompileRowPredicate(bound_res.value(), *state.view);
        if (!compiled.ok()) {
          return status_from_arrow(compiled.status(),
                                   "Compile forward filter failed: ");
        }
        if (auto pred = compiled.MoveValueUnsafe()) {
          // Only validate against `total_rows` when `validated_doc_count` did
          // not already prove `max_id < validated_doc_count <= total_rows`.
          if (!(validated_doc_count > 0 && total_rows >= validated_doc_count)) {
            auto range_status =
                validate_invert_max_id(*invert_result_, total_rows);
            if (!range_status.ok()) {
              return range_status;
            }
          }
          invert_bounded_by_static_mask_ = invert_result_->max_id().has_value();
          sealed_deletion_ = std::move(state.deletion_filter);
          static_mask_.reset(static_cast<size_t>(total_rows), false);
          bool any_match = false;
          match_ids_with_compiled_predicate(
              *pred,
              [&](auto &&emit) {
                if (invert_result_->roaring_bitmap() != nullptr) {
                  invert_result_->visit_bitmap_ids([&](uint32_t id) {
                    emit(id);
                    return true;
                  });
                } else {
                  auto iter = invert_result_->create_iterator();
                  for (; iter && iter->valid(); iter->next()) {
                    emit(iter->doc_id());
                  }
                }
              },
              [&](uint64_t id) {
                any_match = true;
                static_mask_.set(id);
              });

          has_static_mask_ = true;
          invert_roaring_ = nullptr;
          invert_filter_.reset();
          invert_result_.reset();
          if (!any_match) {
            all_filtered_ = true;
          }
          return Status::OK();
        }
      }
      // Keep sealed deletion captured if available before falling back.
      if (with_deletion) {
        sealed_deletion_ = std::move(state.deletion_filter);
      }
    }
  }

  return evaluate_precomputed_via_arrow();
}

Status DocFilter::compute_filter(float bf_ratio) {
  reset_state();

  size_t validated_doc_count = 0;
  if (invert_cond_) {
    InvertSearch search(segment_.get());
    auto invert_res = search.exec_invert_cond_tree(invert_cond_.get());
    if (!invert_res) {
      return Status::InternalError("Execute invert search failed: ",
                                   invert_res.error().message());
    }
    invert_result_ = invert_res.value();

    // Zero inverted hits: short-circuit before scanning forward columns.
    if (invert_result_->count() == 0) {
      all_filtered_ = true;
      if (bf_ratio >= 0.0f) {
        // Preserve empty-vector BF contract for FTS/Vector when 0 <= threshold.
        precomputed_bf_keys_.emplace();
        invert_result_.reset();
      }
      return Status::OK();
    }

    // Validate inverted candidate max ID once up front against the segment's
    // locked doc_count snapshot (captured after inverted search), covering
    // pure inverted, pure-BF, BF+forward, and hybrid paths uniformly.
    const size_t doc_count = segment_->doc_count_snapshot();
    if (doc_count > 0 || segment_->meta() != nullptr) {
      auto range_status = validate_invert_max_id(*invert_result_, doc_count);
      if (!range_status.ok()) {
        return range_status;
      }
      validated_doc_count = doc_count;
    }

    // Early original-inverted BF routing check: preserve the exact original
    // threshold decision (invert_result->count() <= doc_count * bf_ratio), but
    // avoid scanning all N segment rows when only H sparse BF candidates exist.
    if (auto bf_ids = try_extract_bf_ids(doc_count, bf_ratio)) {
      if (forward_mode_ == ForwardFilterMode::kPrecomputed &&
          forward_filter_expr_) {
        std::vector<uint64_t> surviving;
        auto s = filter_bf_candidates(*bf_ids, has_live_deletions(),
                                      validated_doc_count, &surviving);
        if (!s.ok()) {
          return s;
        }
        precomputed_bf_keys_ = std::move(surviving);
        if (!all_filtered_) {
          refresh_live_deletion();
        }
        return Status::OK();
      }
      precomputed_bf_keys_.emplace(bf_ids->begin(), bf_ids->end());
    } else {
      attach_invert_lookup();
    }
  }

  // Phase 1: check deletion state once before preparing forward reads so
  // prepare_forward_read() captures SealedDeletionFilter when deletions exist.
  const bool with_deletion = has_live_deletions();
  Status status = Status::OK();
  if (forward_mode_ == ForwardFilterMode::kPrecomputed &&
      forward_filter_expr_) {
    status = prepare_precomputed_forward(with_deletion, validated_doc_count);
    if (status.ok()) {
      forward_prepared_ = true;
    }
  } else if (forward_mode_ == ForwardFilterMode::kPerCandidate &&
             forward_filter_expr_) {
    status = prepare_per_candidate_forward(with_deletion);
  }
  if (!status.ok()) {
    return status;
  }

  // Phase 2: refresh live deletion state once after filter preparation so any
  // concurrent first delete arriving before recall is observed.
  if (!all_filtered_) {
    refresh_live_deletion();
  }
  return Status::OK();
}

bool DocFilter::has_predicate() const {
  return all_filtered_ || invert_filter_ || invert_roaring_ ||
         has_static_mask_ ||
         (forward_filter_expr_ && !forward_satisfied_in_bf_);
}

bool DocFilter::empty() const {
  return !delete_filter_ && !has_predicate();
}

DocFilter::VectorFilter::VectorFilter(const DocFilter &filter)
    : filter_(filter),
      skip_deletion_(filter.sealed_deletion_ &&
                     filter.sealed_deletion_->range_is_clean()) {}

const IndexFilter *DocFilter::VectorFilter::get() const {
  if (!skip_deletion_) return filter_.empty() ? nullptr : &filter_;
  return filter_.has_predicate() ? this : nullptr;
}

bool DocFilter::VectorFilter::is_filtered(uint64_t id) const {
  return filter_.is_filtered_impl(id, !skip_deletion_);
}

bool DocFilter::VectorFilter::needs_retry() const {
  return skip_deletion_ && !filter_.sealed_deletion_->range_is_clean();
}

bool DocFilter::is_statically_excluded(uint64_t id) const {
  if (all_filtered_) {
    return true;
  }
  if (forward_filter_expr_ && !forward_satisfied_in_bf_ && !forward_prepared_) {
    return true;
  }
  if (per_candidate_active_ && forward_view_ && id >= forward_rows_) {
    return true;
  }
  // 1. Static mask / inverted filter FIRST to reject non-matching candidates
  //    before acquiring DeleteStore's shared_mutex.
  if (has_static_mask_ && !static_mask_.test(id)) {
    return true;
  }
  return is_excluded_by_invert(id);
}

bool DocFilter::is_filtered(uint64_t id) const {
  return is_filtered_impl(id, true);
}

bool DocFilter::is_filtered_impl(uint64_t id, bool check_deletion) const {
  if (has_callback_error_.load(std::memory_order_acquire)) {
    return true;
  }

  if (has_static_mask_ && id >= static_mask_.size()) {
    return handle_out_of_bitmap_row(id);
  }
  if (is_statically_excluded(id)) {
    return true;
  }

  // 2. Live deletion check (never frozen into static_mask_).
  if (check_deletion && is_deleted(id)) {
    return true;
  }

  // 3. Per-candidate forward predicate (single-stage mode).
  if (per_candidate_active_) {
    auto matched = is_matched_by_forward_filter(id);
    if (!matched.has_value()) {
      record_callback_error(matched.error());
      return true;
    }
    return !matched.value();
  }
  return false;
}

void DocFilter::is_filtered_batch(const uint64_t *ids, size_t count,
                                  uint8_t *out_filtered) const {
  constexpr size_t kChunk = 64;
  uint64_t candidates[kChunk];
  uint8_t positions[kChunk], deleted[kChunk];
  int64_t rows[kChunk];
  bool matches[kChunk];
  const auto &active_del = sealed_deletion_ ? sealed_deletion_ : delete_filter_;
  std::fill_n(out_filtered, count, 1);
  for (size_t pos = 0; pos < count; pos += kChunk) {
    if (has_callback_error_.load(std::memory_order_acquire)) {
      return;
    }
    const size_t n = std::min(count - pos, kChunk);
    size_t live = 0;
    for (size_t i = 0; i < n; ++i) {
      const uint64_t id = ids[pos + i];
      if (has_static_mask_ && id >= static_mask_.size()) {
        // Replay this exceptional chunk in order so the first error only
        // rejects this row and subsequent rows, just like scalar callbacks.
        IndexFilter::is_filtered_batch(ids + pos, n, out_filtered + pos);
        live = 0;
        break;
      }
      if (is_statically_excluded(id)) {
        continue;
      }
      positions[live] = i;
      candidates[live++] = id;
    }
    if (!live) {
      continue;
    }
    if (delete_filter_) {
      active_del->is_filtered_batch(candidates, live, deleted);
    }
    size_t pending = 0;
    for (size_t i = 0; i < live; ++i) {
      if (delete_filter_ && deleted[i]) {
        continue;
      }
      if (!per_candidate_active_) {
        out_filtered[pos + positions[i]] = 0;
      } else if (interpreted_predicate_) {
        positions[pending] = positions[i];
        rows[pending++] = static_cast<int64_t>(candidates[i]);
      } else {
        auto matched = is_matched_by_forward_filter(candidates[i]);
        if (!matched.has_value()) {
          record_callback_error(matched.error());
          return;
        }
        out_filtered[pos + positions[i]] = !matched.value();
      }
    }
    if (pending) {
      interpreted_predicate_->match_many(rows, pending, matches);
      for (size_t i = 0; i < pending; ++i) {
        out_filtered[pos + positions[i]] = !matches[i];
      }
    }
  }
}

std::optional<std::vector<uint64_t>> DocFilter::get_bf_by_keys_and_update(
    float ratio) {
  if (all_filtered_) {
    precomputed_bf_keys_.reset();
    return std::vector<uint64_t>{};
  }
  if (precomputed_bf_keys_.has_value()) {
    auto out = std::move(precomputed_bf_keys_);
    precomputed_bf_keys_.reset();
    return out;
  }
  if (!invert_result_) {
    return std::nullopt;
  }
  // Insert/flush() rewrite the block behind doc_count(), so read it locked.
  auto ids = try_extract_bf_ids(segment_->doc_count_snapshot(), ratio);
  if (!ids) {
    return std::nullopt;
  }
  return std::vector<uint64_t>(ids->begin(), ids->end());
}

Result<bool> DocFilter::is_matched_by_forward_filter(uint64_t id) const {
  if (interpreted_predicate_) {
    return interpreted_predicate_->matches(static_cast<int64_t>(id));
  }
  ExecBatchPtr exec_batch;
  if (forward_view_) {
    exec_batch = forward_view_->read_row(id);
  } else {
    const auto &columns = query_info_->get_forward_filter_field_names();
    // Literal predicates need a one-row batch but no scalar storage access.
    if (columns.empty()) {
      exec_batch = std::make_shared<arrow::compute::ExecBatch>(
          std::vector<arrow::Datum>{}, 1);
    } else {
      auto fetch_res = segment_->fetch(columns, static_cast<int>(id));
      if (!fetch_res.ok()) {
        LOG_ERROR("Fetch forward failed, id[%zu] err[%s]", (size_t)id,
                  fetch_res.status().ToString().c_str());
        if (fetch_res.status().IsOutOfMemory()) {
          return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED,
                                            fetch_res.status().message()));
        }
        return tl::make_unexpected(
            Status::InternalError("Fetch forward failed, id=", id,
                                  " err=", fetch_res.status().ToString()));
      }
      exec_batch = std::move(*fetch_res);
    }
  }
  if (!exec_batch) {
    LOG_ERROR("Fetch forward failed, id[%zu]", (size_t)id);
    return tl::make_unexpected(
        Status::InternalError("Fetch forward failed, id=", id));
  }
  const auto &expr = bound_forward_filter_.has_value() ? *bound_forward_filter_
                                                       : *forward_filter_expr_;
  auto maybe_result =
      arrow::compute::ExecuteScalarExpression(expr, *exec_batch);
  if (!maybe_result.ok()) {
    LOG_ERROR("Execute scalar expression failed, id[%zu] err[%s]", (size_t)id,
              maybe_result.status().ToString().c_str());
    return tl::make_unexpected(status_from_arrow(
        maybe_result.status(), "Execute scalar expression failed: "));
  }
  arrow::Datum datum = maybe_result.MoveValueUnsafe();
  if (datum.is_scalar()) {
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    return scalar.is_valid && scalar.value;
  }
  LOG_ERROR("Datum is not scalar, id[%zu] type[%s]", (size_t)id,
            datum.type()->ToString().c_str());
  return tl::make_unexpected(Status::InternalError(
      "Forward filter result is not scalar: ", datum.type()->ToString()));
}

}  // namespace zvec::sqlengine
