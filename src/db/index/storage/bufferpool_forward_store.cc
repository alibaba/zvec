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

#include "bufferpool_forward_store.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#include <variant>
#include <arrow/acero/exec_plan.h>
#include <arrow/compute/api.h>
#include <arrow/filesystem/api.h>
#include <arrow/ipc/reader.h>
#include <arrow/ipc/writer.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/util/byte_size.h>
#include <arrow/util/thread_pool.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/doc.h>
#include "db/common/read_doc_budget.h"
#include "db/index/storage/store_helper.h"
#include "lazy_record_batch_reader.h"
#include "parquet_buffer_pool.h"
#include "parquet_memory_pool.h"
#include "selected_rows_plan.h"


namespace zvec {

namespace {

// Isolate Arrow's internal CPU thread pool query so scan batch-splitting
// policy stays in one place.
bool ShouldSplitScanBatch(const arrow::Table &table, bool with_cache) {
  // A table fitting in one 4096-row batch cannot benefit from splitting.
  // Avoid walking buffers or consulting the shared executor for small groups.
  if (!with_cache || table.num_rows() <= 4096) return false;
  // A decoded row group can be much larger than an IPC batch. Bounded
  // zero-copy slices let Acero overlap source and filter work on warm scans.
  if (arrow::util::TotalBufferSize(table) > 4 * 1024 * 1024) return true;
  // Short strings can have expensive predicates despite small buffers.
  // Overlap their work when the executor is nearly idle. Concurrent scans
  // already supply parallel work, so retain coarse batches under load.
  const auto &fields = table.schema()->fields();
  const bool has_strings =
      std::any_of(fields.begin(), fields.end(), [](const auto &field) {
        return field->type()->id() == arrow::Type::STRING ||
               field->type()->id() == arrow::Type::LARGE_STRING;
      });
  if (!has_strings) return false;
  auto *executor = arrow::internal::GetCpuThreadPool();
  return executor && executor->GetCapacity() > 1 &&
         executor->GetNumTasks() <= 1;
}

}  // namespace

ParquetRecordBatchReader::ParquetRecordBatchReader(
    std::unique_ptr<parquet::arrow::FileReader> &reader,
    const std::vector<std::string> &columns,
    std::shared_ptr<arrow::Schema> schema, const std::string &file_path,
    bool with_cache, std::shared_ptr<const ParquetFileContext> file_context)
    : reader_(std::move(reader)),
      schema_(std::move(schema)),
      columns_(columns),
      file_path_(file_path),
      with_cache_(with_cache && file_context != nullptr),
      file_context_(std::move(file_context)) {
  project_columns();

  auto parquet_metadata = reader_->parquet_reader()->metadata();
  total_rows_ = parquet_metadata->num_rows();
  num_row_groups_ = parquet_metadata->num_row_groups();
  int64_t offset = 0;
  for (int64_t rg = 0; rg < num_row_groups_; ++rg) {
    auto row_group_metadata = parquet_metadata->RowGroup(rg);
    int64_t num_rows_in_group = row_group_metadata->num_rows();
    row_group_row_nums_.push_back(num_rows_in_group);
    row_group_offsets_.push_back(offset);
    offset += num_rows_in_group;
  }
}

ParquetRecordBatchReader::ParquetRecordBatchReader(
    const std::vector<std::string> &columns,
    std::shared_ptr<arrow::Schema> schema,
    std::shared_ptr<const ParquetFileContext> file_context,
    const std::vector<int64_t> &row_group_rows)
    : schema_(std::move(schema)),
      columns_(columns),
      num_row_groups_(row_group_rows.size()),
      row_group_row_nums_(row_group_rows),
      with_cache_(true),
      file_context_(std::move(file_context)) {
  project_columns();
  row_group_offsets_.reserve(num_row_groups_);
  int64_t offset = 0;
  for (int64_t rows : row_group_row_nums_) {
    row_group_offsets_.push_back(offset);
    offset += rows;
  }
  total_rows_ = offset;
}

int64_t ParquetRecordBatchReader::locate_row_group(int64_t logical_row) const {
  if (logical_row < 0 || logical_row >= total_rows_ || num_row_groups_ <= 0) {
    return num_row_groups_;
  }
  auto it = std::upper_bound(row_group_offsets_.begin(),
                             row_group_offsets_.end(), logical_row);
  int64_t rg = static_cast<int64_t>(it - row_group_offsets_.begin()) - 1;
  while (rg < num_row_groups_ && row_group_row_nums_[rg] == 0) {
    ++rg;
  }
  return rg;
}

bool ParquetRecordBatchReader::downgrade_to_streaming(int64_t logical_row,
                                                      int64_t held_batch_rows) {
  if (!with_cache_ || !file_context_) return false;
  const int64_t rg = locate_row_group(logical_row);
  if (rg >= num_row_groups_) return false;

  const bool in_full_column =
      active_reader_ != nullptr ||
      (held_batch_rows > 0 && !last_batch_was_streaming_);
  int64_t next_limit = 0;
  if (in_full_column) {
    if (last_downgraded_rg_ == rg) {
      return false;
    }
    next_limit = kMaxRecordBatchNumRows;
  } else if (held_batch_rows > 0 && last_batch_was_streaming_) {
    const int64_t current_cap =
        (last_downgraded_rg_ == rg && downgrade_limit_ > 0)
            ? std::min(downgrade_limit_, held_batch_rows)
            : held_batch_rows;
    if (current_cap <= 1) {
      return false;
    }
    next_limit = std::max<int64_t>(1, current_cap / 8);
  } else {
    return false;
  }

  active_reader_.reset();
  stream_.reset();
  reader_.reset();
  last_batch_was_streaming_ = false;
  current_row_group_ = rg;
  emitted_ = logical_row - row_group_offsets_[rg];
  const int64_t remaining = row_group_row_nums_[rg] - emitted_;
  last_downgraded_rg_ = rg;
  downgrade_limit_ = next_limit;
  stream_batch_size_ = std::min(downgrade_limit_, remaining);
  return true;
}

void ParquetRecordBatchReader::project_columns() {
  std::vector<std::shared_ptr<arrow::Field>> fields;
  for (const auto &col : columns_) {
    int index = schema_->GetFieldIndex(col);
    if (index != -1) {
      fields.push_back(schema_->field(index));
      col_indices_.push_back(index);
    }
  }
  projected_schema_ = arrow::schema(fields);
}

ParquetRecordBatchReader::~ParquetRecordBatchReader() = default;

arrow::Result<std::shared_ptr<arrow::RecordBatch>>
ParquetRecordBatchReader::next_stream_batch(int64_t batch_size) try {
  ParquetBufferPool::LoadSlot slot(ParquetBufferPool::get_instance());
  int64_t skip = 0;
  if (!stream_) {
    if (!reader_) {
      ARROW_ASSIGN_OR_RAISE(reader_, file_context_->buffer_id.open_reader());
    }
    const int group = current_row_group_;
    ARROW_ASSIGN_OR_RAISE(stream_,
                          reader_->GetRecordBatchReader({group}, col_indices_));
    // A failed Arrow stream cannot resume. Replay only on retry, skipping
    // rows already returned even if the new batch boundaries differ.
    skip = emitted_;
  }
  reader_->set_batch_size(batch_size);
  for (;;) {
    ARROW_ASSIGN_OR_RAISE(auto batch, stream_->Next());
    if (!batch || !batch->num_rows())
      return arrow::Status::Invalid("Incomplete Parquet row group");
    if (skip >= batch->num_rows()) {
      skip -= batch->num_rows();
      continue;
    }
    if (skip) batch = batch->Slice(skip);
    if (batch->num_rows() > row_group_row_nums_[current_row_group_] - emitted_)
      return arrow::Status::Invalid("Unexpected Parquet row group length");

    // Arrow deduplicates physical columns. Restore the requested projection
    // without copying any values.
    arrow::ArrayVector columns;
    for (const auto &field : projected_schema_->fields()) {
      auto column = batch->GetColumnByName(field->name());
      if (!column) return arrow::Status::Invalid("Missing Parquet column");
      columns.push_back(std::move(column));
    }
    return arrow::RecordBatch::Make(projected_schema_, batch->num_rows(),
                                    std::move(columns));
  }
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const parquet::ParquetException &error) {
  return arrow::Status::Invalid(error.what());
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet scan");
}

arrow::Status ParquetRecordBatchReader::read_next(
    std::shared_ptr<arrow::RecordBatch> *batch, int64_t max_stream_rows) {
  *batch = nullptr;
  while (true) {
    if (active_reader_) {
      ARROW_RETURN_NOT_OK(active_reader_->ReadNext(batch));
      if (*batch) {
        last_batch_was_streaming_ = false;
        return arrow::Status::OK();
      }
      active_reader_.reset();
    }
    if (current_row_group_ >= num_row_groups_) {
      stream_.reset();
      reader_.reset();
      return arrow::Status::OK();
    }
    const int rg_id = current_row_group_;
    if (row_group_row_nums_[rg_id] == 0) {
      ++current_row_group_;
      continue;
    }
    const int64_t rg_cap =
        (last_downgraded_rg_ == rg_id && downgrade_limit_ > 0)
            ? downgrade_limit_
            : kMaxRecordBatchNumRows;
    // A one-row stream must bypass even warm hits on every row group.
    if (force_streaming_ && with_cache_) stream_batch_size_ = 1;
    if (stream_batch_size_) {
      // A short sibling tail must not permanently shrink this row group, while
      // an established budget downgrade cap must never be exceeded on retry.
      const auto batch_size =
          std::min({stream_batch_size_, max_stream_rows, rg_cap});
      auto next = next_stream_batch(batch_size);
      if (!next.ok()) {
        stream_.reset();
        const size_t footer_bytes =
            detail::parquet_footer_refusal_bytes(next.status());
        if (!next.status().IsOutOfMemory() || batch_size == 1 ||
            footer_bytes > 0) {
          // The caller may retry after releasing memory. Never expand above an
          // established downgrade cap for this row group. Fixed footer
          // refusals cannot be helped by shrinking this reader's batch size.
          stream_batch_size_ =
              (emitted_ || last_downgraded_rg_ == rg_id) ? rg_cap : 0;
          return next.status();
        }
        stream_batch_size_ = std::max<int64_t>(1, batch_size / 8);
        continue;
      }
      *batch = std::move(*next);
      last_batch_was_streaming_ = true;
      emitted_ += (*batch)->num_rows();
      if (emitted_ == row_group_row_nums_[rg_id]) {
        stream_.reset();
        stream_batch_size_ = emitted_ = 0;
        ++current_row_group_;
        while (current_row_group_ < num_row_groups_ &&
               row_group_row_nums_[current_row_group_] == 0) {
          ++current_row_group_;
        }
        if (current_row_group_ >= num_row_groups_) {
          reader_.reset();
        }
      }
      return arrow::Status::OK();
    }
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    columns.reserve(col_indices_.size());
    if (with_cache_) {
      // If the merger has already narrowed the batch window, keep hot cache
      // hits but avoid cold full-column loads that would pin budget away from
      // streaming siblings.
      const bool allow_cold_full = max_stream_rows >= kMaxRecordBatchNumRows;
      for (int index : col_indices_) {
        auto column =
            allow_cold_full
                ? ParquetBufferPool::get_instance().read_for_scan(
                      *file_context_, index, rg_id, reader_)
                : ParquetBufferPool::get_instance().try_read_cached_for_scan(
                      *file_context_, index, rg_id);
        if (column.status().IsOutOfMemory() && row_group_row_nums_[rg_id]) {
          const size_t footer_bytes =
              detail::parquet_footer_refusal_bytes(column.status());
          if (footer_bytes > 0) {
            columns.clear();
            detail::reclaim_parquet_budget(footer_bytes);
            if (ailego::MemoryLimitPool::get_instance().available() <
                footer_bytes) {
              return column.status();
            }
          }
          // Drop all leases for this group before decoding it in batches.
          stream_batch_size_ = std::min(rg_cap, row_group_row_nums_[rg_id]);
          break;
        }
        ARROW_RETURN_NOT_OK(column.status());
        if (!*column) {
          stream_batch_size_ = std::min(rg_cap, row_group_row_nums_[rg_id]);
          break;
        }
        columns.push_back(std::move(*column));
      }
      if (stream_batch_size_) continue;
    } else {
      std::shared_ptr<arrow::Table> table;
      ARROW_RETURN_NOT_OK(
          reader_->RowGroup(rg_id)->ReadTable(col_indices_, &table));
      columns = table->columns();
    }
    if (columns.size() != col_indices_.size())
      return arrow::Status::Invalid("Unexpected Parquet column count");
    for (const auto &column : columns) {
      if (!column || column->length() != row_group_row_nums_[rg_id])
        return arrow::Status::Invalid("Unexpected Parquet row group length");
    }
    auto table = arrow::Table::Make(projected_schema_, std::move(columns),
                                    row_group_row_nums_[rg_id]);
    // Align chunk boundaries across columns without concatenating their data.
    const bool split_batches = ShouldSplitScanBatch(*table, with_cache_);
    active_reader_ =
        std::make_unique<arrow::TableBatchReader>(std::move(table));
    active_reader_->set_chunksize(
        split_batches ? 4096 : std::numeric_limits<int64_t>::max());
    // A failed read must leave this group available for retry.
    ++current_row_group_;
    while (current_row_group_ < num_row_groups_ &&
           row_group_row_nums_[current_row_group_] == 0) {
      ++current_row_group_;
    }
    if (current_row_group_ >= num_row_groups_) {
      reader_.reset();
    }
  }
}

namespace {

template <typename ArrayType, typename ScalarType, typename BuilderType,
          typename CppType>
struct DirectScalarTraits {
  using Array = ArrayType;
  using Scalar = ScalarType;
  using Builder = BuilderType;
  using Value = CppType;
  static constexpr bool kIsBytes =
      std::is_same_v<ArrayType, arrow::StringArray> ||
      std::is_same_v<ArrayType, arrow::BinaryArray>;
};

template <typename Fn>
bool DispatchDirectScalarType(arrow::Type::type type, Fn &&fn) {
  switch (type) {
    case arrow::Type::BOOL:
      fn(DirectScalarTraits<arrow::BooleanArray, arrow::BooleanScalar,
                            arrow::BooleanBuilder, bool>{});
      return true;
    case arrow::Type::INT32:
      fn(DirectScalarTraits<arrow::Int32Array, arrow::Int32Scalar,
                            arrow::Int32Builder, int32_t>{});
      return true;
    case arrow::Type::INT64:
      fn(DirectScalarTraits<arrow::Int64Array, arrow::Int64Scalar,
                            arrow::Int64Builder, int64_t>{});
      return true;
    case arrow::Type::UINT32:
      fn(DirectScalarTraits<arrow::UInt32Array, arrow::UInt32Scalar,
                            arrow::UInt32Builder, uint32_t>{});
      return true;
    case arrow::Type::UINT64:
      fn(DirectScalarTraits<arrow::UInt64Array, arrow::UInt64Scalar,
                            arrow::UInt64Builder, uint64_t>{});
      return true;
    case arrow::Type::FLOAT:
      fn(DirectScalarTraits<arrow::FloatArray, arrow::FloatScalar,
                            arrow::FloatBuilder, float>{});
      return true;
    case arrow::Type::DOUBLE:
      fn(DirectScalarTraits<arrow::DoubleArray, arrow::DoubleScalar,
                            arrow::DoubleBuilder, double>{});
      return true;
    case arrow::Type::STRING:
      fn(DirectScalarTraits<arrow::StringArray, arrow::StringScalar,
                            arrow::StringBuilder, std::string>{});
      return true;
    case arrow::Type::BINARY:
      fn(DirectScalarTraits<arrow::BinaryArray, arrow::BinaryScalar,
                            arrow::BinaryBuilder, std::string>{});
      return true;
    default:
      return false;
  }
}

std::shared_ptr<arrow::Scalar> ReadOwnedScalar(const arrow::Array &array,
                                               int64_t row) {
  std::shared_ptr<arrow::Scalar> scalar;
  DispatchDirectScalarType(array.type_id(), [&](auto traits) {
    using Traits = decltype(traits);
    const auto &values = static_cast<const typename Traits::Array &>(array);
    if (values.IsNull(row)) {
      scalar = arrow::MakeNullScalar(values.type());
    } else if constexpr (Traits::kIsBytes) {
      // Own the selected bytes, so returning a scalar cannot keep an entire
      // cached column alive after the buffer handle is released.
      scalar = std::make_shared<typename Traits::Scalar>(
          std::string(values.GetView(row)));
    } else {
      scalar = std::make_shared<typename Traits::Scalar>(values.Value(row));
    }
  });
  return scalar;
}

// Short byte views point into request-local storage until the Doc takes
// ownership, never into the cached Arrow array after its lock is released.
using DocFieldValue =
    std::variant<std::monostate, bool, int32_t, int64_t, uint32_t, uint64_t,
                 float, double, std::string_view, std::string>;

bool SupportsDirectDocValues(arrow::Type::type type) {
  return DispatchDirectScalarType(type, [](auto) {});
}

bool ReadListDocField(const arrow::ListArray &array, int64_t row,
                      const std::string &name, Doc &doc) {
  const auto &child = *array.values();
  const int64_t offset = array.value_offset(row);
  const int64_t length = array.value_length(row);
  // zvec array fields do not support null elements. Keep Arrow's existing
  // scalar fallback for externally supplied lists that contain them.
  if (child.null_count() != 0) {
    for (int64_t i = offset; i < offset + length; ++i) {
      if (child.IsNull(i)) return false;
    }
  }
  // Copy directly from the selected child range while the column is pinned.
  // In particular, do not allocate a sliced Arrow array or ListScalar.
  return DispatchDirectScalarType(child.type_id(), [&](auto traits) {
    using Traits = decltype(traits);
    const auto &values = static_cast<const typename Traits::Array &>(child);
    std::vector<typename Traits::Value> owned;
    owned.reserve(length);
    for (int64_t i = offset; i < offset + length; ++i) {
      if constexpr (Traits::kIsBytes) {
        owned.emplace_back(values.GetView(i));
      } else {
        owned.emplace_back(values.Value(i));
      }
    }
    doc.set(name, std::move(owned));
  });
}

bool ReadDocFieldValue(const arrow::Array &array, int64_t row, char *scratch,
                       size_t scratch_size, const std::string &name, Doc &doc,
                       DocFieldValue &value) {
  if (array.type_id() == arrow::Type::LIST) {
    return ReadListDocField(static_cast<const arrow::ListArray &>(array), row,
                            name, doc);
  }
  return DispatchDirectScalarType(array.type_id(), [&](auto traits) {
    using Traits = decltype(traits);
    const auto &values = static_cast<const typename Traits::Array &>(array);
    if constexpr (Traits::kIsBytes) {
      const auto bytes = values.GetView(row);
      if (bytes.size() <= scratch_size) {
        if (!bytes.empty()) std::memcpy(scratch, bytes.data(), bytes.size());
        value = std::string_view(scratch, bytes.size());
      } else {
        // Large values are copied while pinned, outside the lock.
        value = std::string(bytes);
      }
    } else {
      value = values.Value(row);
    }
  });
}

template <typename ArrayType, typename BuilderType>
arrow::Status AppendTypedRows(const arrow::ChunkedArray &column,
                              const detail::SelectedRowsPlan &plan,
                              arrow::ArrayBuilder *builder) {
  auto &typed_builder = static_cast<BuilderType &>(*builder);
  const bool no_null = column.null_count() == 0;
  return plan.visit<ArrayType>(
      column, [&](const ArrayType &array, int64_t row, int) {
        if (!no_null && array.IsNull(row)) return typed_builder.AppendNull();
        if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                      std::is_same_v<ArrayType, arrow::BinaryArray>) {
          return typed_builder.Append(array.GetView(row));
        } else {
          return typed_builder.Append(array.Value(row));
        }
      });
}

template <typename ArrayType, typename BuilderType>
arrow::Status ReserveSelectedBytes(const arrow::ChunkedArray &column,
                                   const detail::SelectedRowsPlan &plan,
                                   arrow::ArrayBuilder *builder) {
  int64_t bytes = 0;
  const bool no_null = column.null_count() == 0;
  ARROW_RETURN_NOT_OK(plan.visit<ArrayType>(column, [&](const ArrayType &array,
                                                        int64_t row, int) {
    if (no_null || !array.IsNull(row)) {
      const int64_t length = array.value_length(row);
      if (length > std::numeric_limits<int64_t>::max() - bytes) {
        return arrow::Status::CapacityError("Selected strings are too large");
      }
      bytes += length;
    }
    return arrow::Status::OK();
  }));
  return static_cast<BuilderType &>(*builder).ReserveData(bytes);
}

arrow::Status AppendSelectedRows(const arrow::ChunkedArray &column,
                                 detail::SelectedRowsPlan &plan,
                                 arrow::ArrayBuilder *builder,
                                 bool *builder_untouched = nullptr) {
  if (builder_untouched) *builder_untouched = false;
  ARROW_RETURN_NOT_OK(plan.prepare(column));
  arrow::Status status;
  const bool handled =
      DispatchDirectScalarType(column.type()->id(), [&](auto traits) {
        using Traits = decltype(traits);
        if constexpr (Traits::kIsBytes) {
          // Reserve selected bytes while the source column is pinned.
          // Reserve(row_count) alone only reserves offsets and null bitmap.
          status = ReserveSelectedBytes<typename Traits::Array,
                                        typename Traits::Builder>(column, plan,
                                                                  builder);
          if (!status.ok()) {
            // No row from this group has been appended yet.
            if (builder_untouched) *builder_untouched = true;
            return;
          }
        }
        status =
            AppendTypedRows<typename Traits::Array, typename Traits::Builder>(
                column, plan, builder);
      });
  if (handled) return status;
  // Nested and other uncommon types keep Arrow's general append semantics.
  std::vector<arrow::ArraySpan> spans;
  spans.reserve(column.num_chunks());
  for (const auto &chunk : column.chunks()) spans.emplace_back(*chunk->data());
  return plan.visit<arrow::Array>(
      column, [&](const arrow::Array &, int64_t row, int chunk) {
        return builder->AppendArraySlice(spans[chunk], row, 1);
      });
}

template <typename Read>
arrow::Result<bool> ReadRow(const ParquetFileContext &context, int column,
                            int group, int64_t expected_rows, int64_t row,
                            bool allow_inline, Read read,
                            arrow::Status *callback_status = nullptr) {
  auto &pool = ParquetBufferPool::get_instance();
  arrow::Status failure;
  const bool ok = pool.read_owned_column(
      context, column, group,
      [&](const arrow::ChunkedArray &data) {
        if (data.length() != expected_rows) return false;
        int64_t local = row;
        for (const auto &chunk : data.chunks()) {
          if (local < chunk->length())
            return read(*chunk, local, /*streaming=*/false);
          local -= chunk->length();
        }
        return false;
      },
      allow_inline ? row : -1, &failure);
  if (ok) return true;
  const arrow::Status &oom_status =
      !failure.ok()
          ? failure
          : (callback_status ? *callback_status : arrow::Status::OK());
  if (!oom_status.IsOutOfMemory() ||
      detail::parquet_footer_refusal_bytes(oom_status) > 0) {
    if (!failure.ok()) return failure;
    return false;
  }
  ARROW_ASSIGN_OR_RAISE(
      auto selected,
      pool.read_selected(context, column, group, {static_cast<uint64_t>(row)}));
  if (callback_status) *callback_status = arrow::Status::OK();
  return read(*selected.values, 0, /*streaming=*/true);
}

enum class GatherFailureKind {
  kNone,
  kCopyOom,
};

arrow::Status GatherColumn(const ParquetFileContext &context, int column,
                           int group, int64_t expected_rows,
                           detail::SelectedRowsPlan &plan,
                           arrow::ArrayBuilder *builder, bool allow_cached_copy,
                           bool allow_copy_oom_stream_retry,
                           GatherFailureKind *failure_kind) {
  if (failure_kind) *failure_kind = GatherFailureKind::kNone;
  auto &pool = ParquetBufferPool::get_instance();
  if (allow_cached_copy) {
    arrow::Status failure;
    arrow::Status append_status;
    bool builder_untouched = false;
    const bool ok = pool.read_owned_column(
        context, column, group,
        [&](const arrow::ChunkedArray &data) {
          if (data.length() != expected_rows) return false;
          append_status =
              AppendSelectedRows(data, plan, builder, &builder_untouched);
          if (!append_status.ok() && !append_status.IsOutOfMemory() &&
              !append_status.IsCapacityError())
            LOG_ERROR("Append forward row failed: %s",
                      append_status.ToString().c_str());
          return append_status.ok();
        },
        -1, &failure);
    if (ok) return arrow::Status::OK();
    if (!failure.ok()) {
      // Load-phase failure: AppendSelectedRows was never invoked, so `builder`
      // is untouched. Fall back to streaming only on recoverable load OOM.
      if (!failure.IsOutOfMemory() ||
          detail::parquet_footer_refusal_bytes(failure) > 0) {
        return failure;
      }
    } else if (!append_status.ok()) {
      if (!allow_copy_oom_stream_retry || !append_status.IsOutOfMemory() ||
          detail::parquet_footer_refusal_bytes(append_status) > 0) {
        return append_status;
      }
      // Only a failed byte reservation can reuse the completed prefix.
      // A ListBuilder may advance its parent before a child append fails.
      if (!builder_untouched) {
        if (failure_kind) *failure_kind = GatherFailureKind::kCopyOom;
        return append_status;
      }
    } else {
      return arrow::Status::ExecutionError("Failed to gather Parquet column");
    }
  }
  ARROW_ASSIGN_OR_RAISE(
      auto selected, pool.read_selected(context, column, group, plan.rows()));
  const arrow::ArraySpan span(*selected.values->data());
  if (selected.request_to_unique.empty()) {
    return builder->AppendArraySlice(span, 0, selected.values->length());
  }
  for (const size_t pos : selected.request_to_unique) {
    ARROW_RETURN_NOT_OK(builder->AppendArraySlice(span, pos, 1));
  }
  return arrow::Status::OK();
}

arrow::Result<std::shared_ptr<arrow::Array>> GatherColumnArray(
    const ParquetFileContext &context, int column, int group,
    int64_t expected_rows, detail::SelectedRowsPlan &plan,
    const std::shared_ptr<arrow::DataType> &type, arrow::MemoryPool *pool,
    bool allow_copy_oom_stream_retry) {
  auto &bp = ParquetBufferPool::get_instance();
  arrow::Status failure;
  arrow::Status append_status;
  std::shared_ptr<arrow::Array> result;
  arrow::MemoryPool *copy_pool =
      allow_copy_oom_stream_retry ? pool
                                  : detail::parquet_non_evicting_memory_pool();
  const bool ok = bp.read_owned_column(
      context, column, group,
      [&](const arrow::ChunkedArray &data) {
        if (data.length() != expected_rows) return false;
        auto builder_res = arrow::MakeBuilder(type, copy_pool);
        if (!builder_res.ok()) {
          append_status = builder_res.status();
          return false;
        }
        auto builder = std::move(*builder_res);
        append_status = builder->Reserve(plan.rows().size());
        if (append_status.ok()) {
          append_status = AppendSelectedRows(data, plan, builder.get());
        }
        if (append_status.ok()) {
          auto finished = builder->Finish();
          if (finished.ok()) {
            result = std::move(*finished);
          } else {
            append_status = finished.status();
          }
        }
        if (!append_status.ok() && !append_status.IsOutOfMemory() &&
            !append_status.IsCapacityError()) {
          LOG_ERROR("Append forward row failed: %s",
                    append_status.ToString().c_str());
        }
        return append_status.ok();
      },
      -1, &failure);
  if (ok) return result;
  if (!failure.ok()) {
    if (!failure.IsOutOfMemory() ||
        detail::parquet_footer_refusal_bytes(failure) > 0) {
      return failure;
    }
  } else if (!append_status.ok()) {
    if (!allow_copy_oom_stream_retry || !append_status.IsOutOfMemory() ||
        detail::parquet_footer_refusal_bytes(append_status) > 0) {
      return append_status;
    }
  } else {
    return arrow::Status::ExecutionError("Failed to gather Parquet column");
  }
  ARROW_ASSIGN_OR_RAISE(auto selected,
                        bp.read_selected(context, column, group, plan.rows()));
  // Ordered unique rows in a single row group already match the requested
  // order and are allocated in parquet_memory_pool(); transfer directly without
  // duplicating the full column into a second builder.
  if (selected.request_to_unique.empty()) {
    return std::move(selected.values);
  }
  ARROW_ASSIGN_OR_RAISE(auto builder, arrow::MakeBuilder(type, pool));
  ARROW_RETURN_NOT_OK(builder->Reserve(selected.request_to_unique.size()));
  if (auto *bin_builder = dynamic_cast<arrow::BinaryBuilder *>(builder.get())) {
    const auto &src = static_cast<const arrow::BinaryArray &>(*selected.values);
    int64_t data_bytes = 0;
    for (const size_t pos : selected.request_to_unique) {
      const int64_t idx = static_cast<int64_t>(pos);
      if (!src.IsNull(idx)) data_bytes += src.value_length(idx);
    }
    ARROW_RETURN_NOT_OK(bin_builder->ReserveData(data_bytes));
  }
  const arrow::ArraySpan span(*selected.values->data());
  for (const size_t pos : selected.request_to_unique) {
    ARROW_RETURN_NOT_OK(builder->AppendArraySlice(span, pos, 1));
  }
  return builder->Finish();
}

}  // namespace

BufferPoolForwardStore::BufferPoolForwardStore(const std::string &uri)
    : file_path_(uri) {}

Status BufferPoolForwardStore::open() {
  std::string path;
  std::shared_ptr<arrow::io::RandomAccessFile> file;
  auto status = CreateRandomAccessFileByUri(
      file_path_, &file, &path, /*use_mmap=*/false,
      arrow::io::IOContext(detail::parquet_memory_pool()));
  if (!status.ok()) {
    if (status.IsOutOfMemory())
      return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
    return Status::InternalError("Failed to create random access uri: ",
                                 file_path_, " : ", status.ToString());
  }
  if (InferFileFormat(path) != FileFormat::PARQUET)
    return Status::InternalError("Unsupported format, file: ", path);
  status = open_parquet(path, file);
  if (!status.ok()) {
    if (status.IsOutOfMemory())
      return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
    return Status::InternalError("Failed to open parquet file: ", path, " : ",
                                 status.ToString());
  }
  return Status::OK();
}

arrow::Status BufferPoolForwardStore::open_parquet(
    const std::string &path,
    const std::shared_ptr<arrow::io::RandomAccessFile> &file) {
  std::unique_ptr<parquet::arrow::FileReader> reader;
  ARROW_ASSIGN_OR_RAISE(auto context,
                        ParquetFileContext::make(path, file, &reader));
  std::shared_ptr<arrow::Schema> schema;
  ARROW_RETURN_NOT_OK(reader->GetSchema(&schema));
  const auto &metadata = reader->parquet_reader()->metadata();
  const int groups = metadata->num_row_groups();
  std::vector<int64_t> offsets(groups);
  std::vector<int64_t> counts(groups);
  int64_t offset = 0;
  for (int rg = 0; rg < groups; ++rg) {
    offsets[rg] = offset;
    counts[rg] = metadata->RowGroup(rg)->num_rows();
    offset += counts[rg];
  }

  // Replace all state only after a successful open. Existing readers retain
  // their original context and row counts across a subsequent reopen.
  num_rows_ = metadata->num_rows();
  row_group_offsets_ = std::move(offsets);
  row_group_row_nums_ = std::move(counts);
  physic_schema_ = std::move(schema);
  file_context_ = std::move(context);
  LOG_INFO("Opened Parquet with %lld rows, %d cols, %d row groups",
           static_cast<long long>(num_rows_), physic_schema_->num_fields(),
           groups);
  return arrow::Status::OK();
}


bool BufferPoolForwardStore::validate(
    const std::vector<std::string> &columns) const {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return false;
  }
  // TODO : for persist segment, after add new column, this check is not
  // correct.
  for (auto &column : columns) {
    if (column == LOCAL_ROW_ID) {
      continue;
    }
    if (physic_schema_->GetFieldIndex(column) == -1) {
      LOG_ERROR("Validate failed. unknown column: %s", column.c_str());
      return false;
    }
  }
  return true;
}

int BufferPoolForwardStore::find_row_group_for_row(int64_t row) {
  auto it = std::upper_bound(row_group_offsets_.begin(),
                             row_group_offsets_.end(), row);
  if (it == row_group_offsets_.begin()) {
    return 0;
  }
  return static_cast<int>(std::distance(row_group_offsets_.begin(), it) - 1);
}

int64_t BufferPoolForwardStore::get_row_group_offset(int rg_id) {
  if (rg_id < 0 || rg_id >= static_cast<int>(row_group_offsets_.size())) {
    LOG_ERROR("Invalid row group id: %d, max: %zu", rg_id,
              row_group_offsets_.size());
    return -1;
  }
  return row_group_offsets_[rg_id];
}


TablePtr BufferPoolForwardStore::fetch_blocks(
    const std::vector<std::string> &columns,
    const std::vector<FetchBlock> &blocks, int row_count) {
  return fetch_blocks_result(columns, blocks, row_count).ValueOr(nullptr);
}

arrow::Result<TablePtr> BufferPoolForwardStore::fetch_blocks_result(
    const std::vector<std::string> &columns,
    const std::vector<FetchBlock> &blocks, int row_count,
    bool allow_copy_oom_stream_retry) {
  if (columns.empty() || blocks.empty() || row_count <= 0) {
    return arrow::Status::Invalid("Invalid fetch_blocks request");
  }
  struct GatherRow {
    size_t block;
    int group;
    int output;
    int64_t local;
  };
  using Rows = detail::SelectedRowsPlan::Rows;
  std::vector<GatherRow> rows(row_count);
  std::vector<uint8_t> seen(row_count, 0);
  size_t count = 0;
  for (size_t block = 0; block < blocks.size(); ++block) {
    const auto &request = blocks[block];
    if (!request.store || !request.store->validate(columns)) {
      return arrow::Status::Invalid("Invalid store in fetch_blocks");
    }
    for (const auto &[output, row] : request.rows) {
      if (output < 0 || output >= row_count || seen[output] || row < 0 ||
          row >= request.store->num_rows_) {
        return arrow::Status::IndexError("Invalid row in fetch_blocks");
      }
      seen[output] = true;
      const int rg = request.store->find_row_group_for_row(row);
      rows[count++] = {block, rg, output,
                       row - request.store->row_group_offsets_[rg]};
    }
  }
  if (count != rows.size()) {
    return arrow::Status::Invalid("Incomplete fetch_blocks rows");
  }

  // Keep the grouped rows for cold columns. For resident columns address the
  // same groups as one virtual chunked array in the requested output order.
  auto less = [](const GatherRow &a, const GatherRow &b) {
    return a.block != b.block ? a.block < b.block : a.group < b.group;
  };
  if (!std::is_sorted(rows.begin(), rows.end(), less))
    std::sort(rows.begin(), rows.end(), less);
  Rows selected(row_count);
  std::vector<size_t> starts;
  int64_t offset = 0;
  bool needs_reordering = false;
  for (size_t begin = 0; begin < count;) {
    starts.push_back(begin);
    const auto &key = rows[begin];
    const auto length = blocks[key.block].store->row_group_row_nums_[key.group];
    if (length > std::numeric_limits<int64_t>::max() - offset) {
      return arrow::Status::Invalid("Row offset overflow in fetch_blocks");
    }
    do {
      const auto &row = rows[begin];
      selected[row.output] = static_cast<uint64_t>(offset + row.local);
      needs_reordering |= static_cast<size_t>(row.output) != begin;
      ++begin;
    } while (begin < count && rows[begin].block == key.block &&
             rows[begin].group == key.group);
    offset += length;
  }

  auto &pool = ParquetBufferPool::get_instance();
  detail::SelectedRowsPlan plan(selected);
  arrow::ArrayVector arrays(columns.size());
  arrow::FieldVector fields;
  fields.reserve(columns.size());
  std::vector<int> column_ids(blocks.size());
  auto bind_column = [&](size_t i) {
    for (size_t b = 0; b < blocks.size(); ++b) {
      const auto &schema = blocks[b].store->physic_schema_;
      int id = schema->GetFieldIndex(columns[i]);
      if (id < 0 || !schema->field(id)->type()->Equals(fields[i]->type()))
        return false;
      column_ids[b] = id;
    }
    return true;
  };
  auto buffer_id = [&](const GatherRow &key) {
    auto id = blocks[key.block].store->file_context_->buffer_id;
    id.column = column_ids[key.block];
    id.row_group = key.group;
    return id;
  };
  auto resident = [&](size_t i) -> std::shared_ptr<arrow::Array> {
    std::vector<ParquetBufferContextHandle> pins;
    pins.reserve(starts.size());
    arrow::ArrayVector chunks;
    chunks.reserve(starts.size());
    for (size_t g = 0; g < starts.size(); ++g) {
      const auto &key = rows[starts[g]];
      pins.push_back(pool.try_acquire_buffer(buffer_id(key)));
      const auto *data = pins.back().borrowed_data();
      if (!data || data->length() !=
                       blocks[key.block].store->row_group_row_nums_[key.group])
        return nullptr;
      chunks.insert(chunks.end(), data->chunks().begin(), data->chunks().end());
    }
    const arrow::ChunkedArray source(std::move(chunks), fields[i]->type());
    auto builder = arrow::MakeBuilder(
        fields[i]->type(), allow_copy_oom_stream_retry
                               ? detail::parquet_memory_pool()
                               : detail::parquet_non_evicting_memory_pool());
    if (!builder.ok() || !(*builder)->Reserve(row_count).ok() ||
        !AppendSelectedRows(source, plan, builder->get()).ok())
      return nullptr;
    return (*builder)->Finish().ValueOr(nullptr);
  };

  // Finish hot columns before loading any missing groups. No speculative pin
  // survives a column, so a cold load can reclaim even its own earlier groups.
  bool missing = false;
  for (size_t i = 0; i < columns.size(); ++i) {
    fields.push_back(
        blocks.front().store->physic_schema_->GetFieldByName(columns[i]));
    if (!fields.back() || !bind_column(i)) {
      return arrow::Status::Invalid("Column mismatch in fetch_blocks");
    }
    try {
      arrays[i] = resident(i);
    } catch (const std::bad_alloc &) {
      // A single-group copy can still fit when the extra pins do not.
    }
    missing |= !arrays[i];
  }

  if (missing) {
    std::vector<Rows> local(starts.size());
    Rows reordered(needs_reordering ? row_count : 0);
    for (size_t g = 0; g < starts.size(); ++g) {
      const size_t end = g + 1 < starts.size() ? starts[g + 1] : count;
      local[g].reserve(end - starts[g]);
      for (size_t j = starts[g]; j < end; ++j) {
        const auto &row = rows[j];
        local[g].push_back(static_cast<uint64_t>(row.local));
        if (needs_reordering) reordered[row.output] = j;
      }
    }
    detail::SelectedRowsPlan reorder_plan(reordered);
    auto *mem_pool = detail::parquet_memory_pool();
    for (size_t i = 0; i < columns.size(); ++i) {
      if (arrays[i]) continue;
      if (!bind_column(i)) {
        return arrow::Status::Invalid("Column mismatch in fetch_blocks");
      }
      if (starts.size() == 1 && !needs_reordering) {
        const auto &key = rows[starts[0]];
        const auto &store = *blocks[key.block].store;
        detail::SelectedRowsPlan row_plan(local[0]);
        ARROW_ASSIGN_OR_RAISE(
            arrays[i],
            GatherColumnArray(*store.file_context_, column_ids[key.block],
                              key.group, store.row_group_row_nums_[key.group],
                              row_plan, fields[i]->type(), mem_pool,
                              allow_copy_oom_stream_retry));
        continue;
      }
      size_t failed_group = starts.size();
      auto build_column = [&](size_t cache_until,
                              GatherFailureKind *failure_kind)
          -> arrow::Result<std::shared_ptr<arrow::Array>> {
        arrow::MemoryPool *builder_pool =
            allow_copy_oom_stream_retry
                ? mem_pool
                : detail::parquet_non_evicting_memory_pool();
        ARROW_ASSIGN_OR_RAISE(
            auto builder, arrow::MakeBuilder(fields[i]->type(), builder_pool));
        ARROW_RETURN_NOT_OK(builder->Reserve(row_count));
        for (size_t g = 0; g < starts.size(); ++g) {
          const auto &key = rows[starts[g]];
          const auto &store = *blocks[key.block].store;
          detail::SelectedRowsPlan row_plan(local[g]);
          auto status = GatherColumn(
              *store.file_context_, column_ids[key.block], key.group,
              store.row_group_row_nums_[key.group], row_plan, builder.get(),
              g < cache_until, allow_copy_oom_stream_retry, failure_kind);
          if (!status.ok()) {
            failed_group = g;
            return status;
          }
        }
        ARROW_ASSIGN_OR_RAISE(auto result, builder->Finish());
        if (needs_reordering) {
          const arrow::ChunkedArray copied(result);
          ARROW_RETURN_NOT_OK(builder->Reserve(row_count));
          ARROW_RETURN_NOT_OK(
              AppendSelectedRows(copied, reorder_plan, builder.get()));
          ARROW_ASSIGN_OR_RAISE(result, builder->Finish());
        }
        return result;
      };
      GatherFailureKind failure_kind = GatherFailureKind::kNone;
      auto array_res = build_column(starts.size(), &failure_kind);
      if (!array_res.ok() && allow_copy_oom_stream_retry &&
          failure_kind == GatherFailureKind::kCopyOom) {
        // Rebuild once. Earlier groups can still use their cached columns.
        array_res = build_column(failed_group, nullptr);
      }
      ARROW_ASSIGN_OR_RAISE(arrays[i], std::move(array_res));
    }
  }
  return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays),
                            row_count);
}

TablePtr BufferPoolForwardStore::fetch(const std::vector<std::string> &columns,
                                       const std::vector<int> &indices) {
  return fetch_result(columns, indices).ValueOr(nullptr);
}

arrow::Result<TablePtr> BufferPoolForwardStore::fetch_result(
    const std::vector<std::string> &columns, const std::vector<int> &indices) {
  return fetch_result(columns, indices, /*allow_copy_oom_stream_retry=*/true);
}

arrow::Result<TablePtr> BufferPoolForwardStore::fetch_result(
    const std::vector<std::string> &columns, const std::vector<int> &indices,
    bool allow_copy_oom_stream_retry) {
  if (!validate(columns)) {
    return arrow::Status::Invalid("Invalid columns in fetch");
  }

  if (indices.empty()) {
    arrow::ArrayVector empty_arrays;
    auto fields = SelectFields(physic_schema_, columns);
    for (const auto &field : fields) {
      ARROW_ASSIGN_OR_RAISE(auto array, arrow::MakeEmptyArray(field->type()));
      empty_arrays.push_back(std::move(array));
    }
    return arrow::Table::Make(std::make_shared<arrow::Schema>(fields),
                              empty_arrays, 0);
  }

  if (indices.size() > std::numeric_limits<int>::max()) {
    return arrow::Status::Invalid("Row selection exceeds max size");
  }
  // The caller already supplies the synthetic IDs in output order. Keep
  // them out of the Parquet projection, including for unordered requests.
  if (std::find(columns.begin(), columns.end(), LOCAL_ROW_ID) !=
      columns.end()) {
    arrow::UInt64Builder ids(detail::parquet_memory_pool());
    ARROW_RETURN_NOT_OK(ids.Reserve(indices.size()));
    for (int row : indices) {
      if (row < 0 || row >= num_rows_) {
        return arrow::Status::IndexError("Row index out of range");
      }
      ids.UnsafeAppend(static_cast<uint64_t>(row));
    }
    ARROW_ASSIGN_OR_RAISE(auto values, ids.Finish());
    auto local = std::make_shared<arrow::ChunkedArray>(std::move(values));
    std::vector<std::string> physical;
    for (const auto &name : columns) {
      if (name != LOCAL_ROW_ID) physical.push_back(name);
    }
    TablePtr data;
    if (!physical.empty()) {
      ARROW_ASSIGN_OR_RAISE(
          data, fetch_result(physical, indices, allow_copy_oom_stream_retry));
    }
    arrow::ChunkedArrayVector arrays;
    arrays.reserve(columns.size());
    int column = 0;
    for (const auto &name : columns)
      arrays.push_back(name == LOCAL_ROW_ID ? local : data->column(column++));
    return arrow::Table::Make(
        arrow::schema(SelectFields(physic_schema_, columns)), std::move(arrays),
        indices.size());
  }

  // Keep rows in request order within a group. Only a backwards transition
  // across groups requires a gather to avoid copying every output twice.
  struct Group {
    int id;
    detail::SelectedRowsPlan::Rows rows;
  };
  std::vector<Group> groups;
  for (size_t i = 0; i < indices.size(); ++i) {
    const int row = indices[i];
    if (row < 0 || row >= num_rows_) {
      return arrow::Status::IndexError("Row index out of range");
    }
    const int rg = find_row_group_for_row(row);
    if (groups.empty() || rg != groups.back().id) {
      if (!groups.empty() && rg < groups.back().id) {
        std::vector<FetchBlock> request(1);
        request[0].store = this;
        request[0].rows.reserve(indices.size());
        for (size_t j = 0; j < indices.size(); ++j)
          request[0].rows.emplace_back(static_cast<int>(j), indices[j]);
        return fetch_blocks_result(columns, request,
                                   static_cast<int>(indices.size()),
                                   allow_copy_oom_stream_retry);
      }
      groups.push_back({rg, {}});
    }
    groups.back().rows.push_back(
        static_cast<uint64_t>(row - row_group_offsets_[rg]));
  }

  auto *mem_pool = detail::parquet_memory_pool();
  arrow::FieldVector fields;
  std::vector<int> column_ids(columns.size());
  fields.reserve(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    column_ids[i] = physic_schema_->GetFieldIndex(columns[i]);
    fields.push_back(physic_schema_->field(column_ids[i]));
  }

  arrow::ArrayVector arrays;
  arrays.reserve(columns.size());
  if (groups.size() == 1) {
    detail::SelectedRowsPlan plan(groups[0].rows);
    for (size_t i = 0; i < columns.size(); ++i) {
      ARROW_ASSIGN_OR_RAISE(
          auto array,
          GatherColumnArray(*file_context_, column_ids[i], groups[0].id,
                            row_group_row_nums_[groups[0].id], plan,
                            fields[i]->type(), mem_pool,
                            allow_copy_oom_stream_retry));
      arrays.push_back(std::move(array));
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)),
                              std::move(arrays), indices.size());
  }

  for (size_t i = 0; i < columns.size(); ++i) {
    size_t failed_group = groups.size();
    auto build_column = [&](size_t cache_until, GatherFailureKind *failure_kind)
        -> arrow::Result<std::shared_ptr<arrow::Array>> {
      arrow::MemoryPool *builder_pool =
          allow_copy_oom_stream_retry
              ? mem_pool
              : detail::parquet_non_evicting_memory_pool();
      ARROW_ASSIGN_OR_RAISE(
          auto builder, arrow::MakeBuilder(fields[i]->type(), builder_pool));
      ARROW_RETURN_NOT_OK(builder->Reserve(indices.size()));
      for (size_t g = 0; g < groups.size(); ++g) {
        const auto &group = groups[g];
        detail::SelectedRowsPlan plan(group.rows);
        auto status = GatherColumn(*file_context_, column_ids[i], group.id,
                                   row_group_row_nums_[group.id], plan,
                                   builder.get(), g < cache_until,
                                   allow_copy_oom_stream_retry, failure_kind);
        if (!status.ok()) {
          failed_group = g;
          return status;
        }
      }
      return builder->Finish();
    };
    GatherFailureKind failure_kind = GatherFailureKind::kNone;
    auto array_res = build_column(groups.size(), &failure_kind);
    if (!array_res.ok() && allow_copy_oom_stream_retry &&
        failure_kind == GatherFailureKind::kCopyOom) {
      array_res = build_column(failed_group, nullptr);
    }
    ARROW_ASSIGN_OR_RAISE(auto array, std::move(array_res));
    arrays.push_back(std::move(array));
  }
  return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays),
                            indices.size());
}

ExecBatchPtr BufferPoolForwardStore::fetch(
    const std::vector<std::string> &columns, int index) {
  return fetch_result(columns, index).ValueOr(nullptr);
}

arrow::Result<ExecBatchPtr> BufferPoolForwardStore::fetch_result(
    const std::vector<std::string> &columns, int index) {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return arrow::Status::Invalid("Empty columns");
  }
  if (index < 0 || index >= num_rows_) {
    return arrow::Status::IndexError("Row index out of range");
  }

  // Resolving each physical column also validates the projection.
  std::vector<int> col_indices;
  col_indices.reserve(columns.size());
  for (const auto &col : columns) {
    int idx = physic_schema_->GetFieldIndex(col);
    if (idx == -1) {
      LOG_ERROR("Unknown column: %s", col.c_str());
      return arrow::Status::Invalid("Unknown column: ", col);
    }
    col_indices.push_back(idx);
  }

  int rg_id = find_row_group_for_row(index);
  int64_t offset = get_row_group_offset(rg_id);

  std::vector<arrow::Datum> scalars;
  scalars.reserve(col_indices.size());
  for (int column : col_indices) {
    arrow::Status copy_status;
    ARROW_ASSIGN_OR_RAISE(
        const bool copied,
        ReadRow(
            *file_context_, column, rg_id, row_group_row_nums_[rg_id],
            index - offset, /*allow_inline=*/false,
            [&](const arrow::Array &chunk, int64_t row, bool /*streaming*/) {
              copy_status = arrow::Status::OK();
              auto scalar = ReadOwnedScalar(chunk, row);
              if (!scalar) {
                // Nested scalars can alias child buffers. Copy just this
                // row using the budgeted Parquet pool.
                auto owned = arrow::Concatenate({chunk.Slice(row, 1)},
                                                detail::parquet_memory_pool());
                if (!owned.ok()) {
                  copy_status = owned.status();
                  return false;
                }
                auto result = (*owned)->GetScalar(0);
                if (!result.ok()) {
                  copy_status = result.status();
                  return false;
                }
                scalar = std::move(*result);
              }
              scalars.emplace_back(std::move(scalar));
              return true;
            },
            &copy_status));
    if (!copied) {
      if (!copy_status.ok()) return copy_status;
      return arrow::Status::ExecutionError("Failed to read Parquet row");
    }
  }

  return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
}

std::shared_ptr<Doc> BufferPoolForwardStore::fetch_doc(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int index,
    std::optional<uint64_t> known_doc_id) {
  return fetch_doc_result(columns, schema, index, known_doc_id)
      .ValueOr(nullptr);
}

arrow::Result<bool> BufferPoolForwardStore::fetch_doc_fields_result(
    const std::vector<std::string> &columns,
    const std::vector<std::shared_ptr<arrow::Field>> &fields, int index,
    std::optional<uint64_t> known_doc_id, Doc *doc,
    detail::ReadDocBudget *budget) {
  if (!doc || index < 0 || index >= num_rows_ || columns.empty() ||
      fields.size() != columns.size()) {
    return false;
  }
  std::vector<int> selected(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    if (!fields[i] || fields[i]->name() != columns[i]) {
      return false;
    }
    const int column = physic_schema_->GetFieldIndex(columns[i]);
    if (column < 0 ||
        !fields[i]->type()->Equals(physic_schema_->field(column)->type())) {
      return false;
    }
    const auto &field_type = fields[i]->type();
    const auto type = field_type->id();
    if ((columns[i] == GLOBAL_DOC_ID && type != arrow::Type::UINT64) ||
        (columns[i] == USER_ID && type != arrow::Type::STRING)) {
      return false;
    }
    if (type == arrow::Type::LIST) {
      const auto &list_type = static_cast<const arrow::ListType &>(*field_type);
      if (!SupportsDirectDocValues(list_type.value_type()->id())) return false;
    } else if (!SupportsDirectDocValues(type)) {
      return false;
    }
    selected[i] = column;
  }
  const int group = find_row_group_for_row(index);
  const int64_t local_row = index - get_row_group_offset(group);
  char scratch[ParquetBufferPool::kMaxInlineValueBytes];
  for (size_t i = 0; i < selected.size(); ++i) {
    const bool is_doc_id = (columns[i] == GLOBAL_DOC_ID);
    const bool is_uid = (columns[i] == USER_ID);
    if (is_doc_id && known_doc_id) {
      doc->set_doc_id(*known_doc_id);
      continue;
    }
    DocFieldValue value;
    arrow::Status copy_status;
    auto read_value = [&](const arrow::Array &chunk, int64_t row,
                          bool streaming) {
      if (chunk.IsNull(row)) return !is_doc_id && !is_uid;
      // Inline values can be under a shard lock. For larger copies, let
      // ReadRow release the full column before waiting for capacity.
      try {
        if (budget && chunk.type_id() == arrow::Type::LIST) {
          budget->reserve_payload(*chunk.Slice(row, 1), streaming);
        } else if (budget && (chunk.type_id() == arrow::Type::STRING ||
                              chunk.type_id() == arrow::Type::BINARY)) {
          const auto bytes =
              static_cast<const arrow::BinaryArray &>(chunk).value_length(row);
          if (bytes > static_cast<int64_t>(sizeof(scratch)))
            budget->reserve_bytes(bytes, streaming);
        }
      } catch (const std::bad_alloc &) {
        copy_status = arrow::Status::OutOfMemory("Fetch result exceeds budget");
        return false;
      }
      return ReadDocFieldValue(chunk, row, scratch, sizeof(scratch), columns[i],
                               *doc, value);
    };
    ARROW_ASSIGN_OR_RAISE(
        const bool read,
        ReadRow(*file_context_, selected[i], group, row_group_row_nums_[group],
                local_row, fields[i]->type()->id() != arrow::Type::LIST,
                read_value, &copy_status));
    if (!read) {
      if (!copy_status.ok()) return copy_status;
      return false;
    }

    // String allocation and the Doc's field map stay outside the shard lock.
    std::visit(
        [&](auto v) {
          using T = decltype(v);
          if constexpr (std::is_same_v<T, std::string_view> ||
                        std::is_same_v<T, std::string>) {
            if constexpr (std::is_same_v<T, std::string_view>) {
              if (budget && !v.empty()) budget->reserve_bytes(v.size());
            }
            std::string owned(std::move(v));
            if (is_uid)
              doc->set_pk(std::move(owned));
            else
              doc->set(columns[i], std::move(owned));
          } else if constexpr (std::is_same_v<T, uint64_t>) {
            if (is_doc_id)
              doc->set_doc_id(v);
            else
              doc->set(columns[i], v);
          } else if constexpr (!std::is_same_v<T, std::monostate>) {
            doc->set(columns[i], v);
          }
        },
        std::move(value));
  }
  return true;
}

arrow::Result<std::shared_ptr<Doc>> BufferPoolForwardStore::fetch_doc_result(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int index,
    std::optional<uint64_t> known_doc_id, detail::ReadDocBudget *budget) {
  if (index < 0 || index >= num_rows_ || columns.size() < 2 || !schema ||
      schema->num_fields() != static_cast<int>(columns.size()) ||
      columns[0] != GLOBAL_DOC_ID || columns[1] != USER_ID) {
    return std::shared_ptr<Doc>(nullptr);
  }
  auto doc = std::make_shared<Doc>();
  ARROW_ASSIGN_OR_RAISE(
      const bool ok, fetch_doc_fields_result(columns, schema->fields(), index,
                                             known_doc_id, doc.get(), budget));
  return ok ? std::move(doc) : std::shared_ptr<Doc>(nullptr);
}

RecordBatchReaderPtr BufferPoolForwardStore::scan(
    const std::vector<std::string> &columns) {
  if (!validate(columns)) {
    return nullptr;
  }

  return std::make_shared<ParquetRecordBatchReader>(
      columns, physic_schema_, file_context_, row_group_row_nums_);
}

}  // namespace zvec
