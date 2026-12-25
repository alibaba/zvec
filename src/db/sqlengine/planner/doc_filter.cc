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
#include <new>
#include <optional>
#include <vector>
#include <arrow/acero/exec_plan.h>
#include <arrow/table.h>
#include <zvec/ailego/logger/logger.h>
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

Status DocFilter::compute_filter() {
  read_error_ = StatusCode::OK;
  forward_prepared_ = false;
  interpreted_predicate_.reset();
  forward_view_.reset();
  forward_rows_ = 0;
  sealed_deletion_.reset();
  if (invert_cond_) {
    InvertSearch search(segment_.get());
    auto invert_res = search.exec_invert_cond_tree(invert_cond_.get());
    if (!invert_res) {
      if (invert_res.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
        return invert_res.error();
      }
      return Status::InternalError("Execute invert search failed: ",
                                   invert_res.error().message());
    }
    invert_result_ = invert_res.value();
    invert_filter_ = invert_result_->make_filter();
  }

  if (forward_plan_) {
    auto forward_result = arrow::acero::DeclarationToTable(
        *forward_plan_, true, segment_->query_memory_pool());
    if (!forward_result.ok()) {
      if (forward_result.status().IsOutOfMemory()) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      forward_result.status().message());
      }
      return Status::InternalError("Execute filter bitmap failed: ",
                                   forward_result.status().ToString());
    }
    // has only one column with boolean type
    auto &forward_table = forward_result.ValueUnsafe();
    if (forward_table->num_columns() != 1 ||
        forward_table->column(0)->type() != arrow::boolean()) {
      return Status::InternalError("Filter bitmap is not boolean type");
    }
    forward_bitmap_ = forward_table->column(0);
  }

  // A sealed IPC segment also supplies a lock-free deletion check. Only a
  // filter that exists now is replaced, so the delete bitmap observed at
  // construction still decides whether deletion is checked at all.
  const bool with_deletion = delete_filter_ != nullptr;
  if (forward_filter_expr_) {
    // get schema to bind to Expression
    const auto columns = query_info_->get_forward_filter_field_names();
    auto prepared = segment_->prepare_forward_read(columns, with_deletion);
    if (!prepared.ok()) {
      if (prepared.status().IsOutOfMemory()) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      prepared.status().message());
      }
      return Status::InternalError("Prepare forward read failed: ",
                                   prepared.status().ToString());
    }
    auto state = prepared.MoveValueUnsafe();
    forward_rows_ = state.num_rows;
    forward_view_ = std::move(state.view);
    sealed_deletion_ = std::move(state.deletion_filter);
    const auto &schema = state.schema;
    // Log outside segment synchronization.
    if (forward_view_) {
      LOG_DEBUG("Forward filter view: segment[%d] rows[%zu] columns[%zu]",
                segment_->id(), static_cast<size_t>(forward_rows_),
                columns.size());
    } else {
      LOG_DEBUG("Forward filter locked fetch: segment[%d] rows[%zu]",
                segment_->id(), static_cast<size_t>(forward_rows_));
    }
    arrow::compute::ExecContext context(segment_->query_memory_pool());
    auto bind_res = forward_filter_expr_->Bind(*schema, &context);
    if (!bind_res.ok()) {
      if (bind_res.status().IsOutOfMemory()) {
        return Status(StatusCode::RESOURCE_EXHAUSTED,
                      bind_res.status().message());
      }
      return Status::InternalError("Bind forward filter expression failed: ",
                                   bind_res.status().ToString());
    }
    auto bound = bind_res.MoveValueUnsafe();
    if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Forward filter expression is not boolean");
    }
    if (forward_view_) {
      auto compiled = TryCompileRowPredicate(bound, *forward_view_);
      if (!compiled.ok()) {
        return Status::InternalError("Compile forward filter failed: ",
                                     compiled.status().ToString());
      }
      interpreted_predicate_ = compiled.MoveValueUnsafe();
    }
    *forward_filter_expr_ = std::move(bound);
    forward_prepared_ = true;
    // Record the backend once during preparation, outside the candidate loop.
    LOG_DEBUG("Forward filter evaluator: segment[%d] backend[%s]",
              segment_->id(),
              interpreted_predicate_ ? "row_interpreter" : "arrow");
  } else if (with_deletion) {
    // Without a forward predicate the capture is only an optimization: on
    // any failure keep the segment's filter, which gives the same results.
    auto prepared = segment_->prepare_forward_read({}, true);
    if (prepared.ok()) {
      sealed_deletion_ = std::move(prepared->deletion_filter);
    }
  }
  return Status::OK();
}

bool DocFilter::empty() const {
  return !(delete_filter_ || invert_filter_ || forward_plan_ ||
           forward_filter_expr_);
}

bool DocFilter::is_filtered(uint64_t id) const {
  // An unprepared (or failed) forward filter never admits candidates.
  if (forward_filter_expr_ && !forward_prepared_) return true;
  // An owning view holds exactly the rows captured at preparation; nothing
  // beyond them can be read. Locked fetch keeps reading the live segment.
  if (forward_view_ && id >= forward_rows_) return true;
  if (delete_filter_ &&
      (sealed_deletion_ ? sealed_deletion_ : delete_filter_)->is_filtered(id)) {
    return true;
  }
  if (invert_filter_ && invert_filter_->is_filtered(id)) {
    return true;
  }
  auto forward_bit = get_forward_bit(id);
  if (!forward_bit) {
    return false;
  }
  // revert to return false if forward filter is matched
  return !forward_bit.value();
}

std::optional<bool> DocFilter::get_forward_bit(uint64_t id) const {
  if (forward_filter_expr_) {
    return is_matched_by_forward_filter(id);
  }
  if (!forward_bitmap_) {
    return std::nullopt;
  }
  uint64_t rows_seen = 0;
  for (int c = 0; c < forward_bitmap_->num_chunks(); c++) {
    const auto &arr = forward_bitmap_->chunk(c);
    if (id < rows_seen + arr->length()) {
      auto *bool_array = static_cast<arrow::BooleanArray *>(arr.get());
      return (*bool_array)[id - rows_seen].value_or(false);
    }
    rows_seen += arr->length();
  }
  record_read_error(arrow::Status::IndexError("Row outside forward bitmap"));
  return false;
}

std::shared_ptr<QueryKeys> DocFilter::get_bf_by_keys_and_update(float ratio) {
  // TODO: support forward
  if (!invert_result_) {
    return nullptr;
  }
  // Insert/flush() rewrite the block behind doc_count(), so read it locked.
  size_t doc_count = segment_->doc_count_snapshot();
  uint64_t bf_by_keys_threshold = static_cast<uint64_t>(doc_count * ratio);

  // decide to use brute force by keys or not
  if (size_t match_count = invert_result_->count();
      match_count <= bf_by_keys_threshold) {
    std::shared_ptr<QueryKeys> keys;
    try {
      keys = std::make_shared<QueryKeys>(match_count,
                                         segment_->uses_buffer_storage());
      auto &ids = keys->ids;
      // Widen directly into the sole owned candidate list, without a
      // temporary uint32 list that duplicates all matching document IDs.
      auto iter = invert_result_->create_iterator();
      for (; iter->valid(); iter->next()) {
        if (ids.size() == match_count) return nullptr;
        ids.push_back(iter->doc_id());
      }
      if (ids.size() != match_count) return nullptr;
    } catch (const std::bad_alloc &) {
      // Key enumeration is optional. Leave the original filter intact.
      return nullptr;
    }
    invert_filter_.reset();
    invert_result_.reset();
    LOG_INFO(
        "Use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
        "ratio[%.4f]",
        doc_count, match_count, ratio);
    return keys;
  } else {
    LOG_DEBUG(
        "Not use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
        "ratio[%.4f]",
        doc_count, match_count, ratio);
  }
  return nullptr;
}

std::optional<bool> DocFilter::is_matched_by_forward_filter(uint64_t id) const {
  if (read_error_ != StatusCode::OK) return false;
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
      auto result = segment_->fetch(columns, id);
      if (!result.ok()) {
        record_read_error(result.status());
        return false;
      }
      exec_batch = std::move(*result);
    }
  }
  if (!exec_batch) {
    LOG_ERROR("Fetch forward failed, id[%zu]", (size_t)id);
    record_read_error(arrow::Status::ExecutionError("Missing forward row"));
    return false;
  }
  std::optional<arrow::compute::ExecContext> context;
  if (segment_->uses_buffer_storage()) {
    context.emplace(segment_->query_memory_pool());
  }
  auto maybe_result = arrow::compute::ExecuteScalarExpression(
      *forward_filter_expr_, *exec_batch, context ? &*context : nullptr);
  if (!maybe_result.ok()) {
    LOG_ERROR("Execute scalar expression failed, id[%zu] err[%s]", (size_t)id,
              maybe_result.status().ToString().c_str());
    record_read_error(maybe_result.status());
    return false;
  }
  arrow::Datum datum = maybe_result.MoveValueUnsafe();
  if (datum.is_scalar()) {
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    return scalar.is_valid && scalar.value;
  }
  LOG_ERROR("Datum is not scalar, id[%zu] type[%s]", (size_t)id,
            datum.type()->ToString().c_str());
  return std::nullopt;
}

}  // namespace zvec::sqlengine
