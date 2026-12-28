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
#include <new>
#include <optional>
#include <vector>
#include <arrow/array/array_binary.h>
#include <arrow/array/array_nested.h>
#include <arrow/array/array_primitive.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/compute/api.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/logger/logger.h>
#include "db/sqlengine/common/fetch_retry.h"
#include "db/sqlengine/executor/filter_expr_builder.h"
#include "db/sqlengine/planner/invert_search.h"

namespace zvec::sqlengine {
namespace {

Status status_from_arrow(const arrow::Status &status, const char *prefix) {
  if (status.IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
  }
  return Status::InternalError(prefix, status.ToString());
}

constexpr size_t kMaxBfFetchBatchRows = 4096;
constexpr size_t kTargetBfFetchBatchBytes = 32 * 1024 * 1024;  // 32 MiB
// Cap per-batch gathered bytes well below Arrow's 2 GiB 32-bit offset limit so
// cross-chunk arrow::Concatenate never overflows offsets (which returns Invalid
// in Arrow 21 rather than CapacityError) and first-batch memory stays bounded.
constexpr size_t kMaxBfGatherBatchBytes = 64 * 1024 * 1024;  // 64 MiB

Status append_matching_bf_ids_from_datum(const arrow::Datum &datum,
                                         const uint32_t *batch_ids,
                                         size_t expected_rows,
                                         std::vector<uint64_t> *surviving) {
  if (datum.is_scalar()) {
    if (datum.type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Forward filter expression is not boolean");
    }
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    if (scalar.is_valid && scalar.value) {
      for (size_t i = 0; i < expected_rows; ++i) {
        surviving->push_back(batch_ids[i]);
      }
    }
    return Status::OK();
  }
  if (datum.is_array()) {
    if (datum.type()->id() != arrow::Type::BOOL) {
      return Status::InternalError("Forward filter expression is not boolean");
    }
    auto bool_arr =
        std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
    if (bool_arr->length() != static_cast<int64_t>(expected_rows)) {
      return Status::InternalError("BF forward filter length mismatch");
    }
    for (size_t pos = 0; pos < expected_rows; pos += 64) {
      const size_t chunk = std::min<size_t>(64, expected_rows - pos);
      uint64_t word = bit_detail::load_arrow_bool_match_word(
          *bool_arr, static_cast<int64_t>(pos), chunk);
      while (word != 0) {
        const uint32_t bit = bit_detail::ctz64(word);
        surviving->push_back(batch_ids[pos + bit]);
        word &= (word - 1);
      }
    }
    return Status::OK();
  }
  return Status::InternalError("Forward filter expression is not boolean");
}

size_t compute_next_bf_batch_limit(size_t current_rows, int64_t batch_bytes,
                                   size_t max_rows) {
  if (current_rows == 0 || batch_bytes <= 0) {
    return max_rows;
  }
  const size_t bytes = static_cast<size_t>(batch_bytes);
  const size_t avg_row_bytes =
      std::max<size_t>(1, (bytes + current_rows - 1) / current_rows);
  const size_t target_rows = kTargetBfFetchBatchBytes / avg_row_bytes;
  return std::clamp<size_t>(target_rows, size_t{1}, max_rows);
}

Status validate_invert_result_max_id(const InvertedSearchResult &inv,
                                     uint64_t num_rows) {
  if (inv.count() == 0) {
    return Status::OK();
  }
  uint64_t max_id = 0;
  if (const auto *rb = inv.roaring_bitmap()) {
    max_id = roaring_bitmap_maximum(rb);
  } else {
    auto iter = const_cast<InvertedSearchResult &>(inv).create_iterator();
    for (; iter && iter->valid(); iter->next()) {
      max_id = std::max<uint64_t>(max_id, iter->doc_id());
    }
  }
  if (max_id >= num_rows ||
      max_id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::InternalError("Inverted candidate row ID out of range: id=",
                                 max_id, " num_rows=", num_rows);
  }
  return Status::OK();
}

// Estimates the output byte footprint of selecting `[start, start + len)` from
// `arr` (used for child arrays of List/LargeList columns) in O(1) per row.
bool accumulate_array_slice_bytes(const arrow::Array &arr, int64_t start,
                                  int64_t len, uint64_t max_batch_bytes,
                                  uint64_t *accumulated_bytes) {
  if (len <= 0) {
    return *accumulated_bytes <= max_batch_bytes;
  }
  const auto type_id = arr.type_id();
  if (type_id == arrow::Type::STRING || type_id == arrow::Type::BINARY) {
    const auto &bin = static_cast<const arrow::BinaryArray &>(arr);
    const int64_t data_bytes =
        static_cast<int64_t>(bin.value_offset(start + len)) -
        static_cast<int64_t>(bin.value_offset(start));
    const uint64_t add =
        static_cast<uint64_t>(std::max<int64_t>(0, data_bytes)) +
        static_cast<uint64_t>(len) * sizeof(int32_t);
    *accumulated_bytes += add;
    return *accumulated_bytes <= max_batch_bytes;
  }
  if (type_id == arrow::Type::LARGE_STRING ||
      type_id == arrow::Type::LARGE_BINARY) {
    const auto &bin = static_cast<const arrow::LargeBinaryArray &>(arr);
    const int64_t data_bytes =
        bin.value_offset(start + len) - bin.value_offset(start);
    const uint64_t add =
        static_cast<uint64_t>(std::max<int64_t>(0, data_bytes)) +
        static_cast<uint64_t>(len) * sizeof(int64_t);
    *accumulated_bytes += add;
    return *accumulated_bytes <= max_batch_bytes;
  }
  if (type_id == arrow::Type::BOOL) {
    *accumulated_bytes += static_cast<uint64_t>((len + 7) / 8);
    return *accumulated_bytes <= max_batch_bytes;
  }
  if (type_id == arrow::Type::LIST) {
    const auto &list_arr = static_cast<const arrow::ListArray &>(arr);
    const int64_t child_start = list_arr.value_offset(start);
    const int64_t child_end = list_arr.value_offset(start + len);
    const int64_t child_len = std::max<int64_t>(0, child_end - child_start);
    // Include both output offsets and Arrow ListTake's temporary int32
    // child-indices buffer (`child_len * sizeof(int32_t)`).
    *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(int32_t) +
                          static_cast<uint64_t>(child_len) * sizeof(int32_t);
    if (*accumulated_bytes > max_batch_bytes) return false;
    return accumulate_array_slice_bytes(*list_arr.values(), child_start,
                                        child_len, max_batch_bytes,
                                        accumulated_bytes);
  }
  if (type_id == arrow::Type::LARGE_LIST) {
    const auto &list_arr = static_cast<const arrow::LargeListArray &>(arr);
    const int64_t child_start = list_arr.value_offset(start);
    const int64_t child_end = list_arr.value_offset(start + len);
    const int64_t child_len = std::max<int64_t>(0, child_end - child_start);
    if (static_cast<uint64_t>(len) > max_batch_bytes / sizeof(int64_t) ||
        static_cast<uint64_t>(child_len) > max_batch_bytes / sizeof(int64_t)) {
      return false;
    }
    *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(int64_t) +
                          static_cast<uint64_t>(child_len) * sizeof(int64_t);
    if (*accumulated_bytes > max_batch_bytes) return false;
    return accumulate_array_slice_bytes(*list_arr.values(), child_start,
                                        child_len, max_batch_bytes,
                                        accumulated_bytes);
  }
  const int byte_width = arr.type()->byte_width();
  if (byte_width > 0) {
    *accumulated_bytes +=
        static_cast<uint64_t>(len) * static_cast<uint64_t>(byte_width);
  }
  return *accumulated_bytes <= max_batch_bytes;
}

// Estimates the output byte footprint of selecting `local_offsets` from `arr`
// before invoking arrow::compute::Take, covering primitive, string/binary, and
// nested List/LargeList (e.g. ARRAY_STRING / ARRAY_BINARY) columns in O(rows).
bool estimate_selected_rows_within_budget(
    const arrow::Array &arr, const std::vector<int64_t> &local_offsets,
    uint64_t max_batch_bytes, uint64_t *accumulated_bytes) {
  const auto type_id = arr.type_id();
  if (type_id == arrow::Type::STRING || type_id == arrow::Type::BINARY) {
    const auto &bin = static_cast<const arrow::BinaryArray &>(arr);
    for (int64_t off : local_offsets) {
      const uint64_t add =
          static_cast<uint64_t>(std::max<int32_t>(0, bin.value_length(off))) +
          sizeof(int32_t);
      *accumulated_bytes += add;
      if (*accumulated_bytes > max_batch_bytes) return false;
    }
    return true;
  }
  if (type_id == arrow::Type::LARGE_STRING ||
      type_id == arrow::Type::LARGE_BINARY) {
    const auto &bin = static_cast<const arrow::LargeBinaryArray &>(arr);
    for (int64_t off : local_offsets) {
      const uint64_t add =
          static_cast<uint64_t>(std::max<int64_t>(0, bin.value_length(off))) +
          sizeof(int64_t);
      *accumulated_bytes += add;
      if (*accumulated_bytes > max_batch_bytes) return false;
    }
    return true;
  }
  if (type_id == arrow::Type::LIST) {
    const auto &list_arr = static_cast<const arrow::ListArray &>(arr);
    const auto &values = *list_arr.values();
    for (int64_t off : local_offsets) {
      *accumulated_bytes += sizeof(int32_t);
      if (*accumulated_bytes > max_batch_bytes) return false;
      if (list_arr.IsNull(off)) continue;
      const int64_t start = list_arr.value_offset(off);
      const int64_t len = std::max<int64_t>(0, list_arr.value_length(off));
      // Arrow's ListTake materializes a temporary int32 child-indices array
      // covering every selected child element before invoking Take on values().
      *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(int32_t);
      if (*accumulated_bytes > max_batch_bytes) return false;
      if (!accumulate_array_slice_bytes(values, start, len, max_batch_bytes,
                                        accumulated_bytes)) {
        return false;
      }
    }
    return true;
  }
  if (type_id == arrow::Type::LARGE_LIST) {
    const auto &list_arr = static_cast<const arrow::LargeListArray &>(arr);
    const auto &values = *list_arr.values();
    for (int64_t off : local_offsets) {
      *accumulated_bytes += sizeof(int64_t);
      if (*accumulated_bytes > max_batch_bytes) return false;
      if (list_arr.IsNull(off)) continue;
      const int64_t start = list_arr.value_offset(off);
      const int64_t len = std::max<int64_t>(0, list_arr.value_length(off));
      if (static_cast<uint64_t>(len) > max_batch_bytes / sizeof(int64_t)) {
        return false;
      }
      *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(int64_t);
      if (*accumulated_bytes > max_batch_bytes) return false;
      if (!accumulate_array_slice_bytes(values, start, len, max_batch_bytes,
                                        accumulated_bytes)) {
        return false;
      }
    }
    return true;
  }
  const int byte_width = arr.type()->byte_width();
  if (byte_width > 0) {
    *accumulated_bytes += static_cast<uint64_t>(local_offsets.size()) *
                          static_cast<uint64_t>(byte_width);
  } else if (type_id == arrow::Type::BOOL) {
    *accumulated_bytes += static_cast<uint64_t>((local_offsets.size() + 7) / 8);
  }
  return *accumulated_bytes <= max_batch_bytes;
}

arrow::Result<std::shared_ptr<arrow::Array>> gather_rows_from_forward_column(
    const ForwardColumn &col, const uint32_t *ids, size_t n,
    bool enforce_budget, size_t max_batch_bytes,
    arrow::compute::ExecContext *exec_ctx, uint64_t *out_effective_bytes) {
  if (col.layout() == ForwardColumn::Layout::kRowId) {
    const uint64_t needed_bytes = static_cast<uint64_t>(n) * sizeof(uint64_t);
    if (enforce_budget && needed_bytes > max_batch_bytes) {
      return arrow::Status::CapacityError(
          "BF gather row_id batch exceeds byte budget");
    }
    ARROW_ASSIGN_OR_RAISE(
        auto buf, arrow::AllocateBuffer(static_cast<int64_t>(needed_bytes),
                                        exec_ctx->memory_pool()));
    auto *dst = reinterpret_cast<uint64_t *>(buf->mutable_data());
    for (size_t i = 0; i < n; ++i) {
      dst[i] = static_cast<uint64_t>(ids[i]);
    }
    if (out_effective_bytes) {
      *out_effective_bytes = needed_bytes;
    }
    return std::make_shared<arrow::UInt64Array>(static_cast<int64_t>(n),
                                                std::move(buf));
  }

  std::vector<int64_t> local_offsets;
  local_offsets.reserve(n);
  std::vector<std::shared_ptr<arrow::Array>> pieces;
  const auto take_opts = arrow::compute::TakeOptions::NoBoundsCheck();
  uint64_t accumulated_bytes = 0;
  uint64_t peak_effective_bytes = 0;

  size_t i = 0;
  while (i < n) {
    auto first_loc = col.locate(ids[i]);
    if (!first_loc) {
      return arrow::Status::IndexError("Forward row out of range");
    }
    const int chunk_idx = first_loc->chunk_index;
    local_offsets.clear();
    local_offsets.push_back(first_loc->offset);
    ++i;
    while (i < n) {
      auto loc = col.locate(ids[i]);
      if (!loc) {
        return arrow::Status::IndexError("Forward row out of range");
      }
      if (loc->chunk_index != chunk_idx) {
        break;
      }
      local_offsets.push_back(loc->offset);
      ++i;
    }

    const arrow::Array &chunk_arr = *col.arrays()[chunk_idx];
    // Pre-check estimated bytes (including STRING/BINARY, nested
    // LIST/ARRAY_STRING, and Arrow ListTake temporary child-index buffers)
    // BEFORE invoking Take so wide batches split before allocating large
    // buffers or overflowing 32-bit offsets.
    if (enforce_budget) {
      uint64_t est_bytes = accumulated_bytes;
      if (!estimate_selected_rows_within_budget(chunk_arr, local_offsets,
                                                max_batch_bytes, &est_bytes)) {
        return arrow::Status::CapacityError(
            "BF gather batch exceeds byte budget before Take");
      }
      peak_effective_bytes = std::max(peak_effective_bytes, est_bytes);
    }

    auto idx_buf = arrow::Buffer::Wrap(
        local_offsets.data(), static_cast<int64_t>(local_offsets.size()));
    arrow::Int64Array idx_arr(static_cast<int64_t>(local_offsets.size()),
                              std::move(idx_buf));
    ARROW_ASSIGN_OR_RAISE(
        auto piece,
        arrow::compute::Take(chunk_arr, idx_arr, take_opts, exec_ctx));
    const int64_t piece_bytes = arrow::util::TotalBufferSize(*piece);
    if (piece_bytes > 0) {
      accumulated_bytes += static_cast<uint64_t>(piece_bytes);
      peak_effective_bytes = std::max(peak_effective_bytes, accumulated_bytes);
    }
    if (enforce_budget && accumulated_bytes > max_batch_bytes) {
      return arrow::Status::CapacityError(
          "BF gather batch exceeds byte budget before Concatenate");
    }
    if (pieces.empty() && i == n) {
      if (out_effective_bytes) {
        *out_effective_bytes = peak_effective_bytes;
      }
      return piece;
    }
    pieces.push_back(std::move(piece));
  }
  if (out_effective_bytes) {
    *out_effective_bytes = peak_effective_bytes;
  }
  return arrow::Concatenate(pieces, exec_ctx->memory_pool());
}

// Batch-evaluate an uncompilable `bound_expr` directly against a sealed IPC
// ForwardReadView for BF candidate IDs without per-row scalar execution or
// full-column concatenation. Handles byte-budget / CapacityError halving
// backoff before Take or cross-chunk concatenation can OOM or overflow offsets.
Status filter_bf_ids_via_forward_view(
    const ForwardReadView &view, const arrow::compute::Expression &bound_expr,
    const std::vector<uint32_t> &ids, std::vector<uint64_t> *surviving) {
  if (ids.empty()) {
    return Status::OK();
  }
  arrow::compute::ExecContext exec_ctx(arrow::default_memory_pool());
  const int num_cols = view.num_columns();
  if (num_cols == 0) {
    arrow::compute::ExecBatch empty_batch({}, 1);
    auto eval_res = arrow::compute::ExecuteScalarExpression(
        bound_expr, empty_batch, &exec_ctx);
    if (!eval_res.ok()) {
      return status_from_arrow(eval_res.status(),
                               "Execute BF forward filter expression failed: ");
    }
    return append_matching_bf_ids_from_datum(eval_res.MoveValueUnsafe(),
                                             ids.data(), ids.size(), surviving);
  }

  size_t batch_limit = std::min(ids.size(), kMaxBfFetchBatchRows);
  std::vector<arrow::Datum> col_datums;
  col_datums.reserve(static_cast<size_t>(num_cols));

  size_t off = 0;
  while (off < ids.size()) {
    const size_t n = std::min(batch_limit, ids.size() - off);
    const bool enforce_budget = (n > 1);
    col_datums.clear();
    int64_t batch_bytes = 0;
    bool capacity_retry = false;
    for (int c = 0; c < num_cols; ++c) {
      if (enforce_budget &&
          static_cast<size_t>(batch_bytes) >= kMaxBfGatherBatchBytes) {
        batch_limit = std::max<size_t>(1, n / 2);
        capacity_retry = true;
        break;
      }
      const size_t remaining_budget =
          kMaxBfGatherBatchBytes - static_cast<size_t>(batch_bytes);
      uint64_t col_effective_bytes = 0;
      auto arr_res = gather_rows_from_forward_column(
          *view.column(c), ids.data() + off, n, enforce_budget,
          remaining_budget, &exec_ctx, &col_effective_bytes);
      if (!arr_res.ok()) {
        if (arr_res.status().IsCapacityError() && n > 1) {
          batch_limit = std::max<size_t>(1, n / 2);
          capacity_retry = true;
          break;
        }
        return status_from_arrow(
            arr_res.status(),
            "Gather forward filter columns failed for BF candidates: ");
      }
      auto arr = arr_res.MoveValueUnsafe();
      batch_bytes +=
          std::max<int64_t>(arrow::util::TotalBufferSize(*arr),
                            static_cast<int64_t>(col_effective_bytes));
      if (enforce_budget &&
          static_cast<size_t>(batch_bytes) > kMaxBfGatherBatchBytes) {
        batch_limit = std::max<size_t>(1, n / 2);
        capacity_retry = true;
        break;
      }
      col_datums.emplace_back(std::move(arr));
    }
    if (capacity_retry) {
      continue;
    }

    arrow::compute::ExecBatch exec_batch(std::move(col_datums),
                                         static_cast<int64_t>(n));
    auto eval_res = arrow::compute::ExecuteScalarExpression(
        bound_expr, exec_batch, &exec_ctx);
    if (!eval_res.ok()) {
      return status_from_arrow(eval_res.status(),
                               "Execute BF forward filter expression failed: ");
    }
    auto s = append_matching_bf_ids_from_datum(eval_res.MoveValueUnsafe(),
                                               ids.data() + off, n, surviving);
    if (!s.ok()) {
      return s;
    }

    off += n;
    if (off < ids.size() && batch_bytes > 0) {
      batch_limit =
          compute_next_bf_batch_limit(n, batch_bytes, kMaxBfFetchBatchRows);
    }
  }
  return Status::OK();
}

// Batch-evaluate `unbound_expr` over a fetched Table for BF candidate IDs
// (Writing/Parquet fallback without row_interpreter). Any fetch or evaluation
// error is propagated cleanly instead of silently dropping candidates, while
// Arrow CapacityError triggers halving backoff and byte-budget adaptation.
Status filter_bf_ids_via_arrow_batch(
    const Segment &segment, const std::vector<std::string> &columns,
    const arrow::compute::Expression &unbound_expr,
    const std::vector<uint32_t> &ids, std::vector<uint64_t> *surviving) {
  if (ids.empty()) {
    return Status::OK();
  }
  if (columns.empty()) {
    auto matched = FilterExprBuilder::EvalConstantBool(unbound_expr);
    if (!matched.has_value()) {
      return matched.error();
    }
    if (matched.value()) {
      surviving->assign(ids.begin(), ids.end());
    }
    return Status::OK();
  }

  std::vector<int> batch_ids;
  size_t max_batch_rows = kMaxBfFetchBatchRows;
  size_t batch_limit = std::min(ids.size(), max_batch_rows);
  batch_ids.reserve(batch_limit);
  arrow::compute::ExecContext exec_ctx(arrow::default_memory_pool());
  std::optional<arrow::compute::Expression> bound_expr;

  size_t off = 0;
  while (off < ids.size()) {
    const size_t n = std::min(batch_limit, ids.size() - off);
    batch_ids.resize(n);
    for (size_t i = 0; i < n; ++i) {
      batch_ids[i] = static_cast<int>(ids[off + i]);
    }
    auto table_res = segment.fetch(columns, batch_ids);
    if (!table_res.ok()) {
      if (should_retry_multirow_fetch(table_res.status(), n)) {
        batch_limit = std::max<size_t>(1, n / 2);
        max_batch_rows = std::min(max_batch_rows, batch_limit);
        continue;
      }
      return status_from_arrow(
          table_res.status(),
          "Fetch forward filter columns failed for BF candidates: ");
    }
    auto table = std::move(*table_res);
    if (!table || table->num_rows() != static_cast<int64_t>(n)) {
      return Status::InternalError(
          "Fetch forward filter columns failed for BF candidates");
    }
    if (!bound_expr.has_value()) {
      auto bind_res = unbound_expr.Bind(*table->schema());
      if (!bind_res.ok()) {
        return status_from_arrow(bind_res.status(),
                                 "Bind forward filter failed: ");
      }
      bound_expr = bind_res.MoveValueUnsafe();
      if (!bound_expr->type() ||
          bound_expr->type()->id() != arrow::Type::BOOL) {
        return Status::InternalError(
            "Forward filter expression is not boolean");
      }
    }

    arrow::TableBatchReader reader(*table);
    std::shared_ptr<arrow::RecordBatch> batch;
    size_t local_base = 0;
    while (true) {
      auto s = reader.ReadNext(&batch);
      if (!s.ok()) {
        return status_from_arrow(s, "Read BF forward filter batch failed: ");
      }
      if (!batch) break;
      const int64_t rows = batch->num_rows();
      if (rows <= 0) continue;

      arrow::compute::ExecBatch exec_batch(*batch);
      auto eval_res = arrow::compute::ExecuteScalarExpression(
          *bound_expr, exec_batch, &exec_ctx);
      if (!eval_res.ok()) {
        return status_from_arrow(
            eval_res.status(), "Execute BF forward filter expression failed: ");
      }
      auto as = append_matching_bf_ids_from_datum(
          eval_res.MoveValueUnsafe(), ids.data() + off + local_base,
          static_cast<size_t>(rows), surviving);
      if (!as.ok()) {
        return as;
      }
      local_base += static_cast<size_t>(rows);
    }

    const int64_t table_bytes = arrow::util::TotalBufferSize(*table);
    table.reset();
    off += n;

    if (off < ids.size() && table_bytes > 0) {
      batch_limit = compute_next_bf_batch_limit(n, table_bytes, max_batch_rows);
    }
  }
  return Status::OK();
}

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

void DocFilter::record_callback_error(const Status &status) const {
  if (!has_callback_error_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(callback_error_mtx_);
    if (!has_callback_error_.load(std::memory_order_relaxed)) {
      callback_error_ = status;
      has_callback_error_.store(true, std::memory_order_release);
    }
  }
}

void DocFilter::refresh_live_deletion() {
  if (!delete_filter_) {
    delete_filter_ = segment_->get_filter();
  }
  if (delete_filter_ && !sealed_deletion_) {
    auto prep = segment_->prepare_forward_read({}, true);
    if (prep.ok()) {
      sealed_deletion_ = std::move(prep->deletion_filter);
    }
  }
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
  const auto &schema = state.schema;
  if (forward_view_) {
    LOG_DEBUG("Forward filter view: segment[%d] rows[%zu] columns[%zu]",
              segment_->id(), static_cast<size_t>(forward_rows_),
              columns.size());
  } else {
    LOG_DEBUG("Forward filter locked fetch: segment[%d] rows[%zu]",
              segment_->id(), static_cast<size_t>(forward_rows_));
  }
  auto bind_res = forward_filter_expr_->Bind(*schema);
  if (!bind_res.ok()) {
    return status_from_arrow(bind_res.status(),
                             "Bind forward filter expression failed: ");
  }
  auto bound = bind_res.MoveValueUnsafe();
  if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
    return Status::InternalError("Forward filter expression is not boolean");
  }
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
    refresh_live_deletion();
    return Status::OK();
  }

  auto reader = segment_->scan(columns);
  if (!reader || !reader->schema()) {
    return Status::InternalError("Scan forward filter columns failed");
  }
  // Re-check deletion state AFTER scan() captures its snapshot so a concurrent
  // first delete/upsert arriving between planning and scan is never missed.
  refresh_live_deletion();
  auto bind_res = forward_filter_expr_->Bind(*reader->schema());
  if (!bind_res.ok()) {
    return status_from_arrow(bind_res.status(),
                             "Bind forward filter expression failed: ");
  }
  auto bound = bind_res.MoveValueUnsafe();
  if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
    return Status::InternalError("Filter bitmap is not boolean type");
  }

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
    if (datum.is_scalar()) {
      if (datum.type()->id() != arrow::Type::BOOL) {
        return Status::InternalError("Filter bitmap is not boolean type");
      }
      const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
      static_mask_.append_constant(static_cast<size_t>(num_rows),
                                   scalar.is_valid && scalar.value);
    } else if (datum.is_array()) {
      if (datum.type()->id() != arrow::Type::BOOL) {
        return Status::InternalError("Filter bitmap is not boolean type");
      }
      auto bool_arr =
          std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
      if (bool_arr->length() != num_rows) {
        return Status::InternalError("Filter bitmap length mismatch");
      }
      static_mask_.append_arrow_boolean_array(*bool_arr);
    } else {
      return Status::InternalError("Filter bitmap is not boolean type");
    }
    base_row += static_cast<uint64_t>(num_rows);
  }

  // Validate inverted index bounds against the scanned forward row count before
  // intersecting into static_mask_, so out-of-range inverted IDs are never
  // silently dropped.
  if (invert_result_) {
    auto range_status =
        validate_invert_result_max_id(*invert_result_, base_row);
    if (!range_status.ok()) {
      return range_status;
    }
  }

  // Keep `static_mask_` and `invert_roaring_`/`invert_filter_` separate so
  // `is_filtered()` checks both lazily only on the candidates actually visited
  // by vector/FTS search, avoiding O(|forward_matches|) eager roaring lookups.
  has_static_mask_ = true;
  if (!static_mask_.any()) {
    all_filtered_ = true;
  }

  refresh_live_deletion();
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
      const size_t inv_count = invert_result_->count();
      if (total_rows > 0 && inv_count * 32 < total_rows) {
        auto bind_res = forward_filter_expr_->Bind(*state.schema);
        if (!bind_res.ok()) {
          return status_from_arrow(bind_res.status(),
                                   "Bind forward filter expression failed: ");
        }
        auto bound = bind_res.MoveValueUnsafe();
        if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
          return Status::InternalError("Filter bitmap is not boolean type");
        }
        auto compiled = TryCompileRowPredicate(bound, *state.view);
        if (!compiled.ok()) {
          return status_from_arrow(compiled.status(),
                                   "Compile forward filter failed: ");
        }
        if (compiled.ValueUnsafe()) {
          // Only validate against `total_rows` when `validated_doc_count` did
          // not already prove `max_id < validated_doc_count <= total_rows`.
          if (!(validated_doc_count > 0 && total_rows >= validated_doc_count)) {
            auto range_status =
                validate_invert_result_max_id(*invert_result_, total_rows);
            if (!range_status.ok()) {
              return range_status;
            }
          }
          auto pred = compiled.MoveValueUnsafe();
          sealed_deletion_ = std::move(state.deletion_filter);
          static_mask_.reset(static_cast<size_t>(total_rows), false);

          int64_t batch_rows[64];
          bool batch_matches[64];
          size_t batch_len = 0;
          bool any_match = false;
          auto flush = [&]() {
            if (batch_len == 0) return;
            const size_t hits =
                pred->match_many(batch_rows, batch_len, batch_matches);
            if (hits > 0) {
              any_match = true;
              for (size_t i = 0; i < batch_len; ++i) {
                if (batch_matches[i]) {
                  static_mask_.set(static_cast<uint64_t>(batch_rows[i]));
                }
              }
            }
            batch_len = 0;
          };

          auto visit = [&](uint64_t id) -> bool {
            batch_rows[batch_len++] = static_cast<int64_t>(id);
            if (batch_len == 64) flush();
            return true;
          };
          if (invert_result_->roaring_bitmap() != nullptr) {
            invert_result_->visit_bitmap_ids(
                [&](uint32_t id) { return visit(id); });
          } else {
            auto iter = invert_result_->create_iterator();
            for (; iter && iter->valid(); iter->next()) {
              if (!visit(iter->doc_id())) break;
            }
          }
          flush();

          has_static_mask_ = true;
          invert_roaring_ = nullptr;
          invert_filter_.reset();
          if (!any_match) {
            all_filtered_ = true;
          }
          refresh_live_deletion();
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
  forward_prepared_ = false;
  per_candidate_active_ = false;
  bound_forward_filter_.reset();
  interpreted_predicate_.reset();
  forward_view_.reset();
  forward_rows_ = 0;
  sealed_deletion_.reset();
  has_static_mask_ = false;
  static_mask_.clear_all();
  all_filtered_ = false;
  precomputed_bf_keys_.reset();
  forward_satisfied_in_bf_ = false;
  invert_roaring_ = nullptr;
  invert_result_.reset();
  invert_filter_.reset();
  has_callback_error_.store(false, std::memory_order_relaxed);
  callback_error_ = Status::OK();

  // Re-check deletion state at execution time in case the first delete arrived
  // after DocFilter construction.
  if (!delete_filter_) {
    delete_filter_ = segment_->get_filter();
  }
  bool with_deletion = delete_filter_ != nullptr;
  size_t validated_doc_count = 0;

  if (invert_cond_) {
    InvertSearch search(segment_.get());
    auto invert_res = search.exec_invert_cond_tree(invert_cond_.get());
    if (!invert_res) {
      return Status::InternalError("Execute invert search failed: ",
                                   invert_res.error().message());
    }
    invert_result_ = invert_res.value();

    // Refresh deletion state after inverted search completes.
    if (!delete_filter_) {
      delete_filter_ = segment_->get_filter();
      with_deletion = delete_filter_ != nullptr;
    }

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
      auto range_status =
          validate_invert_result_max_id(*invert_result_, doc_count);
      if (!range_status.ok()) {
        return range_status;
      }
      validated_doc_count = doc_count;
    }

    // Early original-inverted BF routing check: preserve the exact original
    // threshold decision (invert_result->count() <= doc_count * bf_ratio), but
    // avoid scanning all N segment rows when only H sparse BF candidates exist.
    if (bf_ratio >= 0.0f) {
      const uint64_t bf_threshold = static_cast<uint64_t>(doc_count * bf_ratio);
      const size_t match_count = invert_result_->count();
      if (match_count <= bf_threshold) {
        std::vector<uint32_t> ids;
        invert_result_->extract_ids(&ids);
        invert_roaring_ = nullptr;
        invert_result_.reset();
        invert_filter_.reset();
        LOG_INFO(
            "Use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
            "ratio[%.4f]",
            doc_count, match_count, bf_ratio);

        if (forward_mode_ == ForwardFilterMode::kPrecomputed &&
            forward_filter_expr_) {
          // Evaluate forward filter only on these H BF candidates instead of
          // scanning all N rows, propagating any fetch/evaluation errors.
          auto s = prepare_per_candidate_forward(with_deletion);
          if (!s.ok()) {
            return s;
          }
          if ((interpreted_predicate_ || forward_view_) &&
              !(validated_doc_count > 0 &&
                forward_rows_ >= validated_doc_count)) {
            for (uint32_t id : ids) {
              if (id >= forward_rows_) {
                return Status::InternalError(
                    "Inverted candidate row ID out of range: id=", id,
                    " num_rows=", forward_rows_);
              }
            }
          }
          std::vector<uint64_t> surviving;
          surviving.reserve(ids.size());
          if (interpreted_predicate_) {
            int64_t batch_rows[64];
            bool batch_matches[64];
            for (size_t off = 0; off < ids.size(); off += 64) {
              const size_t n = std::min<size_t>(64, ids.size() - off);
              for (size_t i = 0; i < n; ++i) {
                batch_rows[i] = static_cast<int64_t>(ids[off + i]);
              }
              if (interpreted_predicate_->match_many(batch_rows, n,
                                                     batch_matches) > 0) {
                for (size_t i = 0; i < n; ++i) {
                  if (batch_matches[i]) {
                    surviving.push_back(ids[off + i]);
                  }
                }
              }
            }
          } else if (forward_view_) {
            constexpr size_t kSmallBfScalarLimit = 16;
            if (ids.size() <= kSmallBfScalarLimit) {
              for (uint32_t id : ids) {
                auto matched = is_matched_by_forward_filter(id);
                if (!matched.has_value()) {
                  return matched.error();
                }
                if (matched.value()) {
                  surviving.push_back(id);
                }
              }
            } else {
              const auto &expr = bound_forward_filter_.has_value()
                                     ? *bound_forward_filter_
                                     : *forward_filter_expr_;
              auto bs = filter_bf_ids_via_forward_view(*forward_view_, expr,
                                                       ids, &surviving);
              if (!bs.ok()) {
                return bs;
              }
            }
          } else {
            // Writing / Parquet fallback: batch-fetch candidate rows instead
            // of single-row fetches to avoid repeated Parquet concatenations
            // and propagate read/evaluation errors cleanly.
            auto bs = filter_bf_ids_via_arrow_batch(
                *segment_, query_info_->get_forward_filter_field_names(),
                *forward_filter_expr_, ids, &surviving);
            if (!bs.ok()) {
              return bs;
            }
          }
          refresh_live_deletion();
          forward_satisfied_in_bf_ = true;
          if (surviving.empty()) {
            all_filtered_ = true;
          }
          precomputed_bf_keys_ = std::move(surviving);
          return Status::OK();
        }

        precomputed_bf_keys_.emplace(ids.begin(), ids.end());
      } else if (const auto *rb = invert_result_->roaring_bitmap()) {
        invert_roaring_ = rb;
      } else {
        invert_filter_ = invert_result_->make_filter();
      }
    } else if (const auto *rb = invert_result_->roaring_bitmap()) {
      invert_roaring_ = rb;
    } else {
      invert_filter_ = invert_result_->make_filter();
    }
  }

  if (forward_mode_ == ForwardFilterMode::kPrecomputed &&
      forward_filter_expr_) {
    auto s = prepare_precomputed_forward(with_deletion, validated_doc_count);
    if (s.ok()) {
      forward_prepared_ = true;
    }
    return s;
  }
  if (forward_mode_ == ForwardFilterMode::kPerCandidate &&
      forward_filter_expr_) {
    auto s = prepare_per_candidate_forward(with_deletion);
    if (!s.ok()) return s;
    refresh_live_deletion();
    return Status::OK();
  }

  refresh_live_deletion();
  return Status::OK();
}

bool DocFilter::empty() const {
  if (all_filtered_) return false;
  if (delete_filter_ || invert_filter_ || invert_roaring_ || has_static_mask_) {
    return false;
  }
  if (forward_filter_expr_ && !forward_satisfied_in_bf_) return false;
  return true;
}

bool DocFilter::is_filtered(uint64_t id) const {
  if (has_callback_error_.load(std::memory_order_acquire)) return true;

  if (has_static_mask_ && id >= static_mask_.size()) {
    // Match legacy DocFilter ordering on the cold out-of-bitmap path: rows
    // already excluded by live deletion or by the inverted index snapshot
    // (such as concurrent inserts arriving after hybrid inverted + forward
    // filter preparation) are filtered out without raising an error.
    if (delete_filter_ && (sealed_deletion_ ? sealed_deletion_ : delete_filter_)
                              ->is_filtered(id)) {
      return true;
    }
    if (invert_result_) {
      if (const auto *rb = invert_result_->roaring_bitmap()) {
        if (id > std::numeric_limits<uint32_t>::max() ||
            !roaring_bitmap_contains(rb, static_cast<uint32_t>(id))) {
          return true;
        }
      } else if (invert_filter_) {
        if (invert_filter_->is_filtered(id)) {
          return true;
        }
      } else {
        bool in_invert = false;
        auto iter = invert_result_->create_iterator();
        for (; iter && iter->valid(); iter->next()) {
          if (iter->doc_id() == id) {
            in_invert = true;
            break;
          }
        }
        if (!in_invert) {
          return true;
        }
      }
    }
    record_callback_error(
        Status::InternalError("Row outside forward bitmap: id=", id));
    return true;
  }

  if (all_filtered_) return true;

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
  if (invert_roaring_) {
    if (id > std::numeric_limits<uint32_t>::max() ||
        !roaring_bitmap_contains(invert_roaring_, static_cast<uint32_t>(id))) {
      return true;
    }
  } else if (invert_filter_ && invert_filter_->is_filtered(id)) {
    return true;
  }

  // 2. Live deletion check (never frozen into static_mask_).
  if (delete_filter_ &&
      (sealed_deletion_ ? sealed_deletion_ : delete_filter_)->is_filtered(id)) {
    return true;
  }

  // 3. Per-candidate forward predicate (single-stage mode).
  if (per_candidate_active_ && forward_filter_expr_ &&
      !forward_satisfied_in_bf_) {
    auto matched = is_matched_by_forward_filter(id);
    if (!matched.has_value()) {
      record_callback_error(matched.error());
      return true;
    }
    return !matched.value();
  }
  return false;
}

std::optional<std::vector<uint64_t>> DocFilter::get_bf_by_keys_and_update(
    float ratio) {
  if (precomputed_bf_keys_.has_value()) {
    auto out = std::move(precomputed_bf_keys_);
    precomputed_bf_keys_.reset();
    return out;
  }
  if (!invert_result_) {
    return std::nullopt;
  }
  // Insert/flush() rewrite the block behind doc_count(), so read it locked.
  size_t doc_count = segment_->doc_count_snapshot();
  uint64_t bf_by_keys_threshold = static_cast<uint64_t>(doc_count * ratio);

  // decide to use brute force by keys or not
  if (size_t match_count = invert_result_->count();
      match_count <= bf_by_keys_threshold) {
    std::vector<uint32_t> ids;
    invert_result_->extract_ids(&ids);
    invert_roaring_ = nullptr;
    invert_filter_.reset();
    invert_result_.reset();
    LOG_INFO(
        "Use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
        "ratio[%.4f]",
        doc_count, match_count, ratio);
    return std::vector<uint64_t>(ids.begin(), ids.end());
  } else {
    LOG_DEBUG(
        "Not use brute force by keys, doc_count[%zu] invert_result_count[%zu] "
        "ratio[%.4f]",
        doc_count, match_count, ratio);
  }
  return std::nullopt;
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
