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

#include "db/sqlengine/executor/forward_candidate_filter.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <arrow/array/array_binary.h>
#include <arrow/array/array_nested.h>
#include <arrow/array/concatenate.h>
#include <arrow/buffer.h>
#include <arrow/compute/api.h>
#include <arrow/scalar.h>
#include <arrow/table.h>
#include <arrow/util/byte_size.h>
#include <zvec/ailego/internal/platform.h>
#include "db/sqlengine/common/fetch_retry.h"
#include "db/sqlengine/executor/filter_expr_builder.h"

namespace zvec::sqlengine {
namespace cp = ::arrow::compute;
namespace {

constexpr size_t kTargetFilterBatchBytes = 32 * 1024 * 1024;  // 32 MiB
// Cap per-batch gathered bytes well below Arrow's 2 GiB 32-bit offset limit so
// cross-chunk arrow::Concatenate never overflows offsets (which returns Invalid
// in Arrow 21 rather than CapacityError) and first-batch memory stays bounded.
constexpr size_t kMaxGatherBatchBytes = 64 * 1024 * 1024;  // 64 MiB

constexpr uint64_t low_bits_mask(size_t bits) noexcept {
  if (bits == 0) return 0;
  if (bits >= 64) return ~uint64_t{0};
  return (uint64_t{1} << bits) - 1;
}

// Read up to 64 bits from an Arrow bitmap starting at `bit_offset`.
uint64_t load_arrow_bitmap_word(const uint8_t *bitmap, int64_t bit_offset,
                                size_t count) noexcept {
  const size_t byte_idx = static_cast<size_t>(bit_offset >> 3);
  const unsigned bit_shift = static_cast<unsigned>(bit_offset & 7);
  const size_t bytes_needed = (bit_shift + count + 7) >> 3;
  uint64_t lo = 0;
  std::memcpy(&lo, bitmap + byte_idx,
              std::min<size_t>(bytes_needed, sizeof(uint64_t)));
  uint64_t word = lo >> bit_shift;
  if (bit_shift != 0 && bytes_needed > sizeof(uint64_t)) {
    word |= static_cast<uint64_t>(bitmap[byte_idx + 8]) << (64 - bit_shift);
  }
  return word & low_bits_mask(count);
}

// Compute up to 64 match bits (`validity & data`) from a BooleanArray starting
// at logical element index `pos` (0 <= pos, pos + count <= arr.length()).
uint64_t load_arrow_bool_match_word(const arrow::BooleanArray &arr, int64_t pos,
                                    size_t count) noexcept {
  const auto &data = *arr.data();
  const int64_t abs_offset = data.offset + pos;
  const uint8_t *values = data.GetValues<uint8_t>(1, 0);
  if (!values) {
    return 0;
  }
  uint64_t word = load_arrow_bitmap_word(values, abs_offset, count);
  if (data.buffers[0] && arr.null_count() != 0) {
    if (const uint8_t *validity = data.GetValues<uint8_t>(0, 0)) {
      word &= load_arrow_bitmap_word(validity, abs_offset, count);
    }
  }
  return word;
}

size_t compute_next_batch_limit(size_t current_rows, int64_t batch_bytes,
                                size_t max_rows) {
  if (current_rows == 0 || batch_bytes <= 0) {
    return max_rows;
  }
  const size_t bytes = static_cast<size_t>(batch_bytes);
  const size_t avg_row_bytes =
      std::max<size_t>(1, (bytes + current_rows - 1) / current_rows);
  return std::clamp<size_t>(kTargetFilterBatchBytes / avg_row_bytes, size_t{1},
                            max_rows);
}

void append_all_non_deleted(size_t num_rows, uint64_t base_row,
                            const IndexFilter *live_del, size_t max_take,
                            FilterOffsets *out_offsets) {
  const size_t cap = std::min(max_take, num_rows);
  out_offsets->reserve(std::min<size_t>(cap, 4096));
  if (!live_del) {
    out_offsets->resize(cap);
    for (size_t i = 0; i < cap; ++i) {
      (*out_offsets)[i] = static_cast<uint32_t>(i);
    }
    return;
  }
  for (size_t i = 0; i < num_rows && out_offsets->size() < max_take; ++i) {
    if (!live_del->is_filtered(base_row + static_cast<uint64_t>(i))) {
      out_offsets->push_back(static_cast<uint32_t>(i));
    }
  }
}

template <typename Emit>
Status visit_bool_matches(const arrow::Datum &datum, size_t expected_rows,
                          uint64_t base_row, const IndexFilter *live_del,
                          size_t max_take, Emit emit) {
  if (expected_rows == 0 || max_take == 0) {
    return Status::OK();
  }
  if (!datum.type() || datum.type()->id() != arrow::Type::BOOL) {
    return Status::InternalError("Forward filter expression is not boolean");
  }
  if (datum.is_scalar()) {
    const auto &scalar = datum.scalar_as<arrow::BooleanScalar>();
    if (scalar.is_valid && scalar.value) {
      for (size_t i = 0; i < expected_rows && max_take; ++i) {
        if (!live_del || !live_del->is_filtered(base_row + i)) {
          emit(static_cast<uint32_t>(i));
          --max_take;
        }
      }
    }
    return Status::OK();
  }
  if (!datum.is_array()) {
    return Status::InternalError("Forward filter expression is not boolean");
  }
  auto bool_arr =
      std::static_pointer_cast<arrow::BooleanArray>(datum.make_array());
  if (bool_arr->length() != static_cast<int64_t>(expected_rows)) {
    return Status::InternalError("Forward filter result length mismatch");
  }
  for (size_t pos = 0; pos < expected_rows && max_take != 0; pos += 64) {
    const size_t n = std::min<size_t>(64, expected_rows - pos);
    uint64_t word =
        load_arrow_bool_match_word(*bool_arr, static_cast<int64_t>(pos), n);
    while (word != 0 && max_take != 0) {
      const uint32_t local_row = static_cast<uint32_t>(pos) +
                                 static_cast<uint32_t>(ailego_ctz64(word));
      if (!live_del || !live_del->is_filtered(base_row + local_row)) {
        emit(local_row);
        --max_take;
      }
      word &= (word - 1);
    }
  }
  return Status::OK();
}

Status extract_offsets_from_bool_datum(const arrow::Datum &datum,
                                       size_t expected_rows, uint64_t base_row,
                                       const IndexFilter *live_del,
                                       size_t max_take,
                                       FilterOffsets *out_offsets) {
  out_offsets->clear();
  return visit_bool_matches(datum, expected_rows, base_row, live_del, max_take,
                            [&](uint32_t row) { out_offsets->push_back(row); });
}

bool accumulate_array_slice_bytes(const arrow::Array &arr, int64_t start,
                                  int64_t len, uint64_t max_batch_bytes,
                                  uint64_t *accumulated_bytes);

template <typename BinaryArrayT, typename OffsetT>
bool accumulate_binary_slice(const arrow::Array &arr, int64_t start,
                             int64_t len, uint64_t max_batch_bytes,
                             uint64_t *accumulated_bytes) {
  const auto &bin = static_cast<const BinaryArrayT &>(arr);
  const int64_t data_bytes =
      static_cast<int64_t>(bin.value_offset(start + len)) -
      static_cast<int64_t>(bin.value_offset(start));
  *accumulated_bytes +=
      static_cast<uint64_t>(std::max<int64_t>(0, data_bytes)) +
      static_cast<uint64_t>(len) * sizeof(OffsetT);
  return *accumulated_bytes <= max_batch_bytes;
}

template <typename ListArrayT, typename OffsetT>
bool accumulate_list_slice(const arrow::Array &arr, int64_t start, int64_t len,
                           uint64_t max_batch_bytes,
                           uint64_t *accumulated_bytes) {
  const auto &list_arr = static_cast<const ListArrayT &>(arr);
  const int64_t child_start = list_arr.value_offset(start);
  const int64_t child_len =
      std::max<int64_t>(0, list_arr.value_offset(start + len) - child_start);
  if (static_cast<uint64_t>(len) > max_batch_bytes / sizeof(OffsetT) ||
      static_cast<uint64_t>(child_len) > max_batch_bytes / sizeof(OffsetT)) {
    return false;
  }
  // Include output offsets and Arrow ListTake's temporary child-indices buffer.
  *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(OffsetT) +
                        static_cast<uint64_t>(child_len) * sizeof(OffsetT);
  return *accumulated_bytes <= max_batch_bytes &&
         accumulate_array_slice_bytes(*list_arr.values(), child_start,
                                      child_len, max_batch_bytes,
                                      accumulated_bytes);
}

// Estimates the output byte footprint of selecting `[start, start + len)` from
// `arr` (used for child arrays of List/LargeList columns) in O(1) per row.
bool accumulate_array_slice_bytes(const arrow::Array &arr, int64_t start,
                                  int64_t len, uint64_t max_batch_bytes,
                                  uint64_t *accumulated_bytes) {
  if (len <= 0) {
    return *accumulated_bytes <= max_batch_bytes;
  }
  switch (arr.type_id()) {
    case arrow::Type::STRING:
    case arrow::Type::BINARY:
      return accumulate_binary_slice<arrow::BinaryArray, int32_t>(
          arr, start, len, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LARGE_STRING:
    case arrow::Type::LARGE_BINARY:
      return accumulate_binary_slice<arrow::LargeBinaryArray, int64_t>(
          arr, start, len, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LIST:
      return accumulate_list_slice<arrow::ListArray, int32_t>(
          arr, start, len, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LARGE_LIST:
      return accumulate_list_slice<arrow::LargeListArray, int64_t>(
          arr, start, len, max_batch_bytes, accumulated_bytes);
    case arrow::Type::BOOL:
      *accumulated_bytes += static_cast<uint64_t>((len + 7) / 8);
      return *accumulated_bytes <= max_batch_bytes;
    default:
      if (const int byte_width = arr.type()->byte_width(); byte_width > 0) {
        *accumulated_bytes +=
            static_cast<uint64_t>(len) * static_cast<uint64_t>(byte_width);
      }
      return *accumulated_bytes <= max_batch_bytes;
  }
}

template <typename BinaryArrayT, typename OffsetT>
bool estimate_binary_rows_within_budget(
    const arrow::Array &arr, const std::vector<int64_t> &local_offsets,
    uint64_t max_batch_bytes, uint64_t *accumulated_bytes) {
  const auto &bin = static_cast<const BinaryArrayT &>(arr);
  for (int64_t off : local_offsets) {
    *accumulated_bytes +=
        static_cast<uint64_t>(std::max<OffsetT>(0, bin.value_length(off))) +
        sizeof(OffsetT);
    if (*accumulated_bytes > max_batch_bytes) return false;
  }
  return true;
}

template <typename ListArrayT, typename OffsetT>
bool estimate_list_rows_within_budget(const arrow::Array &arr,
                                      const std::vector<int64_t> &local_offsets,
                                      uint64_t max_batch_bytes,
                                      uint64_t *accumulated_bytes) {
  const auto &list_arr = static_cast<const ListArrayT &>(arr);
  const auto &values = *list_arr.values();
  for (int64_t off : local_offsets) {
    *accumulated_bytes += sizeof(OffsetT);
    if (*accumulated_bytes > max_batch_bytes) return false;
    if (list_arr.IsNull(off)) continue;
    const int64_t start = list_arr.value_offset(off);
    const int64_t len = std::max<int64_t>(0, list_arr.value_length(off));
    if (static_cast<uint64_t>(len) > max_batch_bytes / sizeof(OffsetT)) {
      return false;
    }
    // Arrow's ListTake materializes a temporary child-indices array covering
    // every selected child element before invoking Take on values().
    *accumulated_bytes += static_cast<uint64_t>(len) * sizeof(OffsetT);
    if (*accumulated_bytes > max_batch_bytes ||
        !accumulate_array_slice_bytes(values, start, len, max_batch_bytes,
                                      accumulated_bytes)) {
      return false;
    }
  }
  return true;
}

// Estimates the output byte footprint of selecting `local_offsets` from `arr`
// before invoking arrow::compute::Take, covering primitive, string/binary, and
// nested List/LargeList (e.g. ARRAY_STRING / ARRAY_BINARY) columns in O(rows).
bool estimate_selected_rows_within_budget(
    const arrow::Array &arr, const std::vector<int64_t> &local_offsets,
    uint64_t max_batch_bytes, uint64_t *accumulated_bytes) {
  switch (arr.type_id()) {
    case arrow::Type::STRING:
    case arrow::Type::BINARY:
      return estimate_binary_rows_within_budget<arrow::BinaryArray, int32_t>(
          arr, local_offsets, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LARGE_STRING:
    case arrow::Type::LARGE_BINARY:
      return estimate_binary_rows_within_budget<arrow::LargeBinaryArray,
                                                int64_t>(
          arr, local_offsets, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LIST:
      return estimate_list_rows_within_budget<arrow::ListArray, int32_t>(
          arr, local_offsets, max_batch_bytes, accumulated_bytes);
    case arrow::Type::LARGE_LIST:
      return estimate_list_rows_within_budget<arrow::LargeListArray, int64_t>(
          arr, local_offsets, max_batch_bytes, accumulated_bytes);
    case arrow::Type::BOOL:
      *accumulated_bytes +=
          static_cast<uint64_t>((local_offsets.size() + 7) / 8);
      return *accumulated_bytes <= max_batch_bytes;
    default:
      if (const int byte_width = arr.type()->byte_width(); byte_width > 0) {
        *accumulated_bytes += static_cast<uint64_t>(local_offsets.size()) *
                              static_cast<uint64_t>(byte_width);
      }
      return *accumulated_bytes <= max_batch_bytes;
  }
}

arrow::Result<std::shared_ptr<arrow::Array>> gather_rows_from_forward_column(
    const ForwardColumn &col, const uint64_t *ids, size_t n,
    bool enforce_budget, size_t max_batch_bytes, cp::ExecContext *exec_ctx,
    uint64_t *out_effective_bytes) {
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
    if (out_effective_bytes) *out_effective_bytes = needed_bytes;
    return std::make_shared<arrow::UInt64Array>(static_cast<int64_t>(n),
                                                std::move(buf));
  }

  std::vector<int64_t> local_offsets;
  local_offsets.reserve(n);
  std::vector<std::shared_ptr<arrow::Array>> pieces;
  const auto take_opts = cp::TakeOptions::NoBoundsCheck();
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
    for (++i; i < n; ++i) {
      auto loc = col.locate(ids[i]);
      if (!loc) return arrow::Status::IndexError("Forward row out of range");
      if (loc->chunk_index != chunk_idx) break;
      local_offsets.push_back(loc->offset);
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
    ARROW_ASSIGN_OR_RAISE(auto piece,
                          cp::Take(chunk_arr, idx_arr, take_opts, exec_ctx));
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
      if (out_effective_bytes) *out_effective_bytes = peak_effective_bytes;
      return piece;
    }
    pieces.push_back(std::move(piece));
  }
  if (out_effective_bytes) *out_effective_bytes = peak_effective_bytes;
  return arrow::Concatenate(pieces, exec_ctx->memory_pool());
}

}  // namespace

void append_arrow_boolean_array(const arrow::BooleanArray &arr,
                                FlatBitset *out) {
  const int64_t len = arr.length();
  if (len <= 0) return;
  for (int64_t pos = 0; pos < len; pos += 64) {
    const size_t n = static_cast<size_t>(std::min<int64_t>(64, len - pos));
    out->append_word(load_arrow_bool_match_word(arr, pos, n), n);
  }
}

Result<cp::Expression> bind_bool_filter_expr(const cp::Expression &expr,
                                             const arrow::Schema &schema,
                                             cp::ExecContext *exec_ctx,
                                             const char *bind_err_prefix,
                                             const char *type_err) {
  auto bind_res = expr.Bind(schema, exec_ctx);
  if (!bind_res.ok()) {
    return tl::make_unexpected(
        status_from_arrow(bind_res.status(), bind_err_prefix));
  }
  auto bound = bind_res.MoveValueUnsafe();
  if (!bound.type() || bound.type()->id() != arrow::Type::BOOL) {
    return tl::make_unexpected(Status::InternalError(type_err));
  }
  return bound;
}

Status validate_invert_max_id(const InvertedSearchResult &inv,
                              uint64_t num_rows) {
  const auto max_doc = inv.max_id();
  if (!max_doc.has_value()) {
    return Status::OK();
  }
  if (*max_doc >= num_rows ||
      *max_doc > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return Status::InternalError("Inverted candidate row ID out of range: id=",
                                 *max_doc, " num_rows=", num_rows);
  }
  return Status::OK();
}

bool is_heavy_filter_type(arrow::Type::type id) noexcept {
  switch (id) {
    case arrow::Type::STRING:
    case arrow::Type::LARGE_STRING:
    case arrow::Type::BINARY:
    case arrow::Type::LARGE_BINARY:
    case arrow::Type::LIST:
    case arrow::Type::LARGE_LIST:
    case arrow::Type::FIXED_SIZE_LIST:
      return true;
    default:
      return false;
  }
}

// Marks columns referenced by `bound_expr` in `referenced` and returns true
// when at least one referenced column is a variable-length or nested type
// (e.g., STRING/BINARY/LIST for LIKE or CONTAIN_*).
bool batch_has_heavy_filter_column(const arrow::RecordBatch &batch,
                                   const cp::Expression &bound_expr,
                                   std::vector<uint8_t> *referenced) {
  const auto &schema = *batch.schema();
  referenced->assign(static_cast<size_t>(batch.num_columns()), 0);
  bool has_heavy = false;
  for (const auto &ref : cp::FieldsInExpression(bound_expr)) {
    auto found = ref.FindOne(schema);
    if (!found.ok() || found->empty()) {
      return false;
    }
    const int col_idx = found->indices()[0];
    if (col_idx < 0 || col_idx >= batch.num_columns()) {
      return false;
    }
    (*referenced)[static_cast<size_t>(col_idx)] = 1;
    if (const auto &field = schema.field(col_idx);
        field && field->type() && is_heavy_filter_type(field->type()->id())) {
      has_heavy = true;
    }
  }
  return has_heavy;
}

// Evaluates `bound_expr` only on the surviving live rows of `batch` when a
// batch has a heavy variable-length/nested filter column and high deletion
// ratio (>= 75% deleted). Returns std::nullopt when pre-filtering is skipped
// (e.g., < 75% deleted or gathered live rows exceed the 64 MiB Take budget),
// letting the caller fall back to direct full-batch evaluation.
std::optional<Status> try_eval_high_deletion_heavy_batch(
    const arrow::RecordBatch &batch, uint64_t base_row,
    const cp::Expression &bound_expr, cp::ExecContext *exec_ctx,
    const IndexFilter &live_del, size_t max_take, FilterOffsets *out_offsets) {
  std::vector<uint8_t> referenced;
  if (!batch_has_heavy_filter_column(batch, bound_expr, &referenced)) {
    return std::nullopt;
  }
  const size_t num_rows = static_cast<size_t>(batch.num_rows());
  const size_t max_live = num_rows / 4;
  const bool buffered = out_offsets->get_allocator().enabled();
  ailego::MemoryReservation live_memory, index_memory;
  std::vector<uint32_t> live_offsets;
  if (buffered) {
    // This compaction is optional. Evaluate the full batch if scratch space
    // cannot be admitted immediately.
    try {
      live_memory.add_for_allocation<false>(
          max_live * sizeof(uint32_t), [&] { live_offsets.reserve(max_live); });
    } catch (const std::bad_alloc &) {
      return std::nullopt;
    }
  }
  if (!live_del.collect_unfiltered_offsets_bounded(base_row, num_rows, max_live,
                                                   &live_offsets)) {
    return std::nullopt;
  }
  if (live_offsets.empty()) {
    return Status::OK();
  }

  std::vector<int64_t> live_i64;
  if (buffered) {
    ailego::ReserveVectorCapacity(live_i64, index_memory, live_offsets.size());
  }
  live_i64.resize(live_offsets.size());
  for (size_t i = 0; i < live_offsets.size(); ++i) {
    live_i64[i] = static_cast<int64_t>(live_offsets[i]);
  }
  uint64_t est_bytes = 0;
  for (int c = 0; c < batch.num_columns(); ++c) {
    if (!referenced[static_cast<size_t>(c)]) continue;
    if (!estimate_selected_rows_within_budget(
            *batch.column(c), live_i64, kMaxGatherBatchBytes, &est_bytes)) {
      return std::nullopt;
    }
  }

  auto idx_buf = arrow::Buffer::Wrap(live_i64.data(),
                                     static_cast<int64_t>(live_i64.size()));
  arrow::Int64Array idx_arr(static_cast<int64_t>(live_i64.size()),
                            std::move(idx_buf));
  const auto take_opts = cp::TakeOptions::NoBoundsCheck();

  std::vector<arrow::Datum> values(static_cast<size_t>(batch.num_columns()));
  for (int c = 0; c < batch.num_columns(); ++c) {
    if (!referenced[static_cast<size_t>(c)]) {
      // Unreferenced columns (e.g. output-only columns in single-pass scans)
      // need only matching type and length without copying data.
      values[static_cast<size_t>(c)] =
          batch.column(c)->Slice(0, static_cast<int64_t>(live_offsets.size()));
      continue;
    }
    auto taken = cp::Take(*batch.column(c), idx_arr, take_opts, exec_ctx);
    if (!taken.ok()) {
      if (taken.status().IsOutOfMemory()) {
        return status_from_arrow(taken.status(),
                                 "Compact live filter rows failed: ");
      }
      return std::nullopt;
    }
    values[static_cast<size_t>(c)] = taken.MoveValueUnsafe();
  }

  cp::ExecBatch compact_batch(std::move(values),
                              static_cast<int64_t>(live_offsets.size()));
  auto eval_res =
      cp::ExecuteScalarExpression(bound_expr, compact_batch, exec_ctx);
  if (!eval_res.ok()) {
    return status_from_arrow(eval_res.status(),
                             "Execute forward filter expression failed: ");
  }

  FilterOffsets compact_offsets(out_offsets->get_allocator());
  auto st = extract_offsets_from_bool_datum(
      eval_res.MoveValueUnsafe(), live_offsets.size(), 0, nullptr,
      live_offsets.size(), &compact_offsets);
  if (!st.ok()) {
    return st;
  }
  out_offsets->reserve(std::min(max_take, compact_offsets.size()));
  for (uint32_t co : compact_offsets) {
    const uint32_t orig_off = live_offsets[co];
    // Re-check winners against live deletions so deletes arriving mid-batch
    // remain visible while skipping per-row checks on non-matching rows.
    if (!live_del.is_filtered(base_row + orig_off)) {
      out_offsets->push_back(orig_off);
      if (out_offsets->size() >= max_take) {
        break;
      }
    }
  }
  return Status::OK();
}

Status extract_batch_selected_offsets(
    const arrow::RecordBatch &batch, uint64_t base_row,
    const cp::Expression *bound_expr, cp::ExecContext *exec_ctx,
    const IndexFilter *live_del, size_t max_take, FilterOffsets *out_offsets) {
  out_offsets->clear();
  const int64_t num_rows = batch.num_rows();
  if (num_rows <= 0 || max_take == 0) {
    return Status::OK();
  }
  if (!bound_expr) {
    append_all_non_deleted(static_cast<size_t>(num_rows), base_row, live_del,
                           max_take, out_offsets);
    return Status::OK();
  }
  if (live_del != nullptr) {
    if (auto status = try_eval_high_deletion_heavy_batch(
            batch, base_row, *bound_expr, exec_ctx, *live_del, max_take,
            out_offsets)) {
      return *status;
    }
  }
  cp::ExecBatch exec_batch(batch);
  auto eval_res =
      cp::ExecuteScalarExpression(*bound_expr, exec_batch, exec_ctx);
  if (!eval_res.ok()) {
    return status_from_arrow(eval_res.status(),
                             "Execute forward filter expression failed: ");
  }
  return extract_offsets_from_bool_datum(
      eval_res.MoveValueUnsafe(), static_cast<size_t>(num_rows), base_row,
      live_del, max_take, out_offsets);
}

Status filter_candidates_via_forward_view(const ForwardReadView &view,
                                          const cp::Expression &bound_expr,
                                          std::vector<uint64_t> &ids,
                                          size_t *written,
                                          ArrowFilterBindState &state) {
  if (ids.empty()) {
    return Status::OK();
  }
  auto &exec_ctx = state.exec_ctx;
  const int num_cols = view.num_columns();
  if (num_cols == 0) {
    cp::ExecBatch empty_batch({}, 1);
    auto eval_res =
        cp::ExecuteScalarExpression(bound_expr, empty_batch, &exec_ctx);
    if (!eval_res.ok()) {
      return status_from_arrow(eval_res.status(),
                               "Execute BF forward filter expression failed: ");
    }
    return visit_bool_matches(eval_res.MoveValueUnsafe(), ids.size(), 0,
                              nullptr, ids.size(),
                              [&](uint32_t i) { ids[(*written)++] = ids[i]; });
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
          static_cast<size_t>(batch_bytes) >= kMaxGatherBatchBytes) {
        batch_limit = std::max<size_t>(1, n / 2);
        capacity_retry = true;
        break;
      }
      const size_t remaining_budget =
          kMaxGatherBatchBytes - static_cast<size_t>(batch_bytes);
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
          static_cast<size_t>(batch_bytes) > kMaxGatherBatchBytes) {
        batch_limit = std::max<size_t>(1, n / 2);
        capacity_retry = true;
        break;
      }
      col_datums.emplace_back(std::move(arr));
    }
    if (capacity_retry) {
      continue;
    }

    cp::ExecBatch exec_batch(std::move(col_datums), static_cast<int64_t>(n));
    auto eval_res =
        cp::ExecuteScalarExpression(bound_expr, exec_batch, &exec_ctx);
    if (!eval_res.ok()) {
      return status_from_arrow(eval_res.status(),
                               "Execute BF forward filter expression failed: ");
    }
    auto s = visit_bool_matches(
        eval_res.MoveValueUnsafe(), n, 0, nullptr, n,
        [&](uint32_t i) { ids[(*written)++] = ids[off + i]; });
    if (!s.ok()) return s;

    off += n;
    if (off < ids.size() && batch_bytes > 0) {
      batch_limit =
          compute_next_batch_limit(n, batch_bytes, kMaxBfFetchBatchRows);
    }
  }
  return Status::OK();
}

Status filter_candidates_via_arrow_fetch(
    const Segment &segment, const std::vector<std::string> &filter_cols,
    const cp::Expression &unbound_expr, std::vector<int> &candidate_ids,
    size_t max_take, size_t max_batch_rows, size_t *byte_budget_row_cap,
    ArrowFilterBindState &bind_state, size_t *written) {
  *written = 0;
  if (candidate_ids.empty() || max_take == 0) {
    return Status::OK();
  }
  if (filter_cols.empty()) {
    auto matched =
        FilterExprBuilder::EvalConstantBool(unbound_expr, &bind_state.exec_ctx);
    if (!matched.has_value()) return matched.error();
    if (matched.value()) {
      *written = std::min(max_take, candidate_ids.size());
    }
    return Status::OK();
  }

  ailego::MemoryReservation sub_memory;
  std::vector<int> sub_ids;
  size_t max_rows_cap = max_batch_rows;
  if (byte_budget_row_cap && *byte_budget_row_cap > 0) {
    max_rows_cap = std::min(max_rows_cap, *byte_budget_row_cap);
  }
  size_t batch_limit = std::min(candidate_ids.size(), max_rows_cap);
  size_t off = 0;
  while (off < candidate_ids.size() && *written < max_take) {
    const size_t n = std::min(batch_limit, candidate_ids.size() - off);
    const std::vector<int> *req_ids = &candidate_ids;
    if (off != 0 || n != candidate_ids.size()) {
      if (segment.uses_buffer_storage()) {
        ailego::ReserveVectorCapacity(sub_ids, sub_memory, n);
      }
      sub_ids.assign(
          candidate_ids.begin() + static_cast<std::ptrdiff_t>(off),
          candidate_ids.begin() + static_cast<std::ptrdiff_t>(off + n));
      req_ids = &sub_ids;
    }

    auto table_res = segment.fetch(filter_cols, *req_ids);
    if (!table_res.ok()) {
      if (should_retry_multirow_fetch(table_res.status(), n)) {
        batch_limit = std::max<size_t>(1, n / 2);
        max_rows_cap = std::min(max_rows_cap, batch_limit);
        if (byte_budget_row_cap) {
          *byte_budget_row_cap = std::min(*byte_budget_row_cap, batch_limit);
        }
        continue;
      }
      return status_from_arrow(table_res.status(),
                               "Fetch forward filter columns failed: ");
    }
    auto table = std::move(*table_res);
    if (!table || table->num_rows() != static_cast<int64_t>(n)) {
      return Status::InternalError("Fetch forward filter columns failed");
    }
    if (!bind_state.bound.has_value() || !bind_state.bound_schema ||
        !bind_state.bound_schema->Equals(*table->schema(),
                                         /*check_metadata=*/false)) {
      auto bound_res = bind_bool_filter_expr(unbound_expr, *table->schema(),
                                             &bind_state.exec_ctx);
      if (!bound_res.has_value()) return bound_res.error();
      bind_state.bound = std::move(bound_res.value());
      bind_state.bound_schema = table->schema();
    }

    arrow::TableBatchReader reader(*table);
    std::shared_ptr<arrow::RecordBatch> batch;
    size_t base = 0;
    while (*written < max_take) {
      auto s = reader.ReadNext(&batch);
      if (!s.ok()) {
        return status_from_arrow(s, "Read filter table batch failed: ");
      }
      if (!batch) break;
      cp::ExecBatch input(*batch);
      auto result = cp::ExecuteScalarExpression(*bind_state.bound, input,
                                                &bind_state.exec_ctx);
      if (!result.ok()) {
        return status_from_arrow(result.status(),
                                 "Execute forward filter expression failed: ");
      }
      // Offsets are visited in order, so writes never reach unread IDs.
      auto st = visit_bool_matches(*result, batch->num_rows(), 0, nullptr,
                                   max_take - *written, [&](uint32_t row) {
                                     candidate_ids[(*written)++] =
                                         candidate_ids[off + base + row];
                                   });
      if (!st.ok()) return st;
      base += static_cast<size_t>(batch->num_rows());
    }

    const int64_t table_bytes = arrow::util::TotalBufferSize(*table);
    table.reset();
    off += n;
    if (table_bytes > 0) {
      const size_t target_rows =
          compute_next_batch_limit(n, table_bytes, max_rows_cap);
      if (byte_budget_row_cap) *byte_budget_row_cap = target_rows;
      batch_limit = std::min(candidate_ids.size(), target_rows);
    }
  }
  return Status::OK();
}

}  // namespace zvec::sqlengine
