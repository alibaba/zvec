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
#include "db/index/storage/store_helper.h"
#include "lazy_record_batch_reader.h"
#include "parquet_buffer_pool.h"
#include "request_scratch.h"
#include "selected_rows_plan.h"


namespace zvec {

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

arrow::Status ParquetRecordBatchReader::ReadNext(
    std::shared_ptr<arrow::RecordBatch> *batch) {
  *batch = nullptr;
  while (true) {
    if (active_reader_) {
      ARROW_RETURN_NOT_OK(active_reader_->ReadNext(batch));
      if (*batch) return arrow::Status::OK();
      active_reader_.reset();
    }
    if (current_row_group_ >= num_row_groups_) return arrow::Status::OK();
    const int rg_id = current_row_group_;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns;
    columns.reserve(col_indices_.size());
    if (with_cache_) {
      for (int index : col_indices_) {
        auto buffer_id = file_context_->buffer_id;
        buffer_id.column = index;
        buffer_id.row_group = rg_id;
        auto handle =
            ParquetBufferPool::get_instance().acquire_buffer(buffer_id);
        auto column = std::move(handle).borrow_for_scan(*file_context_);
        if (!column) {
          auto cached = handle.data();
          if (cached) {
            // Borrowing is bounded independently of result lifetime.
            ARROW_ASSIGN_OR_RAISE(
                auto owned, arrow::Concatenate(cached->chunks(),
                                               arrow::default_memory_pool()));
            column = std::make_shared<arrow::ChunkedArray>(std::move(owned));
          } else {
            // Other live batches may pin the cache. Read owned buffers rather
            // than failing a scan or retaining unpinned cached memory.
            if (!reader_) {
              ARROW_ASSIGN_OR_RAISE(reader_,
                                    file_context_->buffer_id.open_reader());
            }
            ARROW_RETURN_NOT_OK(
                reader_->RowGroup(rg_id)->Column(index)->Read(&column));
          }
        }
        columns.push_back(std::move(column));
      }
    } else {
      std::shared_ptr<arrow::Table> table;
      ARROW_RETURN_NOT_OK(
          reader_->RowGroup(rg_id)->ReadTable(col_indices_, &table));
      columns = table->columns();
    }
    auto table = arrow::Table::Make(projected_schema_, std::move(columns),
                                    row_group_row_nums_[rg_id]);
    // Align chunk boundaries across columns without concatenating their data.
    // A decoded row group can be much larger than an IPC batch. Bounded
    // zero-copy slices let Acero overlap source and filter work on warm scans.
    bool split_batches =
        with_cache_ && arrow::util::TotalBufferSize(*table) > 4 * 1024 * 1024;
    // A table fitting in one batch cannot benefit from splitting. Avoid
    // consulting the shared executor for these common small row groups.
    if (with_cache_ && !split_batches && table->num_rows() > 4096) {
      // Short strings can have expensive predicates despite small buffers.
      // Overlap their work when the executor is nearly idle. Concurrent scans
      // already supply parallel work, so retain coarse batches under load.
      const bool strings =
          std::any_of(projected_schema_->fields().begin(),
                      projected_schema_->fields().end(), [](const auto &field) {
                        return field->type()->id() == arrow::Type::STRING ||
                               field->type()->id() == arrow::Type::LARGE_STRING;
                      });
      if (strings) {
        auto *executor = arrow::internal::GetCpuThreadPool();
        const int capacity = executor->GetCapacity();
        split_batches = capacity > 1 && executor->GetNumTasks() <= 1;
      }
    }
    active_reader_ =
        std::make_unique<arrow::TableBatchReader>(std::move(table));
    active_reader_->set_chunksize(
        split_batches ? 4096 : std::numeric_limits<int64_t>::max());
    // A failed read must leave this group available for retry.
    ++current_row_group_;
  }
}

namespace {

template <typename ArrayType, typename ScalarType>
std::shared_ptr<arrow::Scalar> ReadOwnedScalar(const arrow::Array &array,
                                               int64_t row) {
  const auto &values = static_cast<const ArrayType &>(array);
  if (values.IsNull(row)) return arrow::MakeNullScalar(values.type());
  if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                std::is_same_v<ArrayType, arrow::BinaryArray>) {
    // Own the selected bytes, so returning a scalar cannot keep an entire
    // cached column alive after the buffer handle is released.
    return std::make_shared<ScalarType>(std::string(values.GetView(row)));
  } else {
    return std::make_shared<ScalarType>(values.Value(row));
  }
}

std::shared_ptr<arrow::Scalar> ReadOwnedScalar(const arrow::Array &array,
                                               int64_t row) {
  switch (array.type_id()) {
    case arrow::Type::BOOL:
      return ReadOwnedScalar<arrow::BooleanArray, arrow::BooleanScalar>(array,
                                                                        row);
    case arrow::Type::INT32:
      return ReadOwnedScalar<arrow::Int32Array, arrow::Int32Scalar>(array, row);
    case arrow::Type::INT64:
      return ReadOwnedScalar<arrow::Int64Array, arrow::Int64Scalar>(array, row);
    case arrow::Type::UINT32:
      return ReadOwnedScalar<arrow::UInt32Array, arrow::UInt32Scalar>(array,
                                                                      row);
    case arrow::Type::UINT64:
      return ReadOwnedScalar<arrow::UInt64Array, arrow::UInt64Scalar>(array,
                                                                      row);
    case arrow::Type::FLOAT:
      return ReadOwnedScalar<arrow::FloatArray, arrow::FloatScalar>(array, row);
    case arrow::Type::DOUBLE:
      return ReadOwnedScalar<arrow::DoubleArray, arrow::DoubleScalar>(array,
                                                                      row);
    case arrow::Type::STRING:
      return ReadOwnedScalar<arrow::StringArray, arrow::StringScalar>(array,
                                                                      row);
    case arrow::Type::BINARY:
      return ReadOwnedScalar<arrow::BinaryArray, arrow::BinaryScalar>(array,
                                                                      row);
    default:
      return nullptr;
  }
}

// Short byte views point into request-local storage until the Doc takes
// ownership, never into the cached Arrow array after its lock is released.
using DocFieldValue =
    std::variant<std::monostate, bool, int32_t, int64_t, uint32_t, uint64_t,
                 float, double, std::string_view, std::string>;

bool SupportsDirectDocValues(arrow::Type::type type) {
  switch (type) {
    case arrow::Type::BOOL:
    case arrow::Type::INT32:
    case arrow::Type::INT64:
    case arrow::Type::UINT32:
    case arrow::Type::UINT64:
    case arrow::Type::FLOAT:
    case arrow::Type::DOUBLE:
    case arrow::Type::STRING:
    case arrow::Type::BINARY:
      return true;
    default:
      return false;
  }
}

template <typename ArrayType, typename ValueType>
void ReadListDocField(const arrow::Array &child, int64_t offset, int64_t length,
                      const std::string &name, Doc &doc) {
  const auto &values = static_cast<const ArrayType &>(child);
  std::vector<ValueType> owned;
  owned.reserve(length);
  for (int64_t i = offset; i < offset + length; ++i) {
    if constexpr (std::is_same_v<ArrayType, arrow::StringArray> ||
                  std::is_same_v<ArrayType, arrow::BinaryArray>) {
      owned.emplace_back(values.GetView(i));
    } else {
      owned.emplace_back(values.Value(i));
    }
  }
  doc.set(name, std::move(owned));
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
  switch (child.type_id()) {
    case arrow::Type::BOOL:
      ReadListDocField<arrow::BooleanArray, bool>(child, offset, length, name,
                                                  doc);
      break;
    case arrow::Type::INT32:
      ReadListDocField<arrow::Int32Array, int32_t>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::INT64:
      ReadListDocField<arrow::Int64Array, int64_t>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::UINT32:
      ReadListDocField<arrow::UInt32Array, uint32_t>(child, offset, length,
                                                     name, doc);
      break;
    case arrow::Type::UINT64:
      ReadListDocField<arrow::UInt64Array, uint64_t>(child, offset, length,
                                                     name, doc);
      break;
    case arrow::Type::FLOAT:
      ReadListDocField<arrow::FloatArray, float>(child, offset, length, name,
                                                 doc);
      break;
    case arrow::Type::DOUBLE:
      ReadListDocField<arrow::DoubleArray, double>(child, offset, length, name,
                                                   doc);
      break;
    case arrow::Type::STRING:
      ReadListDocField<arrow::StringArray, std::string>(child, offset, length,
                                                        name, doc);
      break;
    case arrow::Type::BINARY:
      ReadListDocField<arrow::BinaryArray, std::string>(child, offset, length,
                                                        name, doc);
      break;
    default:
      return false;
  }
  return true;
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
                                 arrow::ArrayBuilder *builder) {
  ARROW_RETURN_NOT_OK(plan.prepare(column));
  // Reserve selected bytes while the source column is pinned.
  // Reserve(row_count) alone only reserves the string offsets and null bitmap.
  if (column.type()->id() == arrow::Type::STRING) {
    ARROW_RETURN_NOT_OK(
        (ReserveSelectedBytes<arrow::StringArray, arrow::StringBuilder>(
            column, plan, builder)));
  } else if (column.type()->id() == arrow::Type::BINARY) {
    ARROW_RETURN_NOT_OK(
        (ReserveSelectedBytes<arrow::BinaryArray, arrow::BinaryBuilder>(
            column, plan, builder)));
  }
  switch (column.type()->id()) {
    case arrow::Type::BOOL:
      return AppendTypedRows<arrow::BooleanArray, arrow::BooleanBuilder>(
          column, plan, builder);
    case arrow::Type::INT32:
      return AppendTypedRows<arrow::Int32Array, arrow::Int32Builder>(
          column, plan, builder);
    case arrow::Type::INT64:
      return AppendTypedRows<arrow::Int64Array, arrow::Int64Builder>(
          column, plan, builder);
    case arrow::Type::UINT32:
      return AppendTypedRows<arrow::UInt32Array, arrow::UInt32Builder>(
          column, plan, builder);
    case arrow::Type::UINT64:
      return AppendTypedRows<arrow::UInt64Array, arrow::UInt64Builder>(
          column, plan, builder);
    case arrow::Type::FLOAT:
      return AppendTypedRows<arrow::FloatArray, arrow::FloatBuilder>(
          column, plan, builder);
    case arrow::Type::DOUBLE:
      return AppendTypedRows<arrow::DoubleArray, arrow::DoubleBuilder>(
          column, plan, builder);
    case arrow::Type::STRING:
      return AppendTypedRows<arrow::StringArray, arrow::StringBuilder>(
          column, plan, builder);
    case arrow::Type::BINARY:
      return AppendTypedRows<arrow::BinaryArray, arrow::BinaryBuilder>(
          column, plan, builder);
    default:
      break;
  }
  // Nested and other uncommon types keep Arrow's general append semantics.
  std::vector<arrow::ArraySpan> spans;
  spans.reserve(column.num_chunks());
  for (const auto &chunk : column.chunks()) spans.emplace_back(*chunk->data());
  return plan.visit<arrow::Array>(
      column, [&](const arrow::Array &, int64_t row, int chunk) {
        return builder->AppendArraySlice(spans[chunk], row, 1);
      });
}

}  // namespace

BufferPoolForwardStore::BufferPoolForwardStore(const std::string &uri)
    : file_path_(uri) {}

Status BufferPoolForwardStore::open() {
  std::string uri = file_path_;
  std::shared_ptr<arrow::io::RandomAccessFile> file;
  auto status = CreateRandomAccessFileByUri(uri, &file, &file_path_);
  if (!status.ok()) {
    return Status::InternalError("Failed to create random access uri: ", uri,
                                 " : ", status.ToString());
  }
  auto format = InferFileFormat(file_path_);
  if (format == FileFormat::PARQUET) {
    status = open_parquet(file);
    if (!status.ok()) {
      return Status::InternalError("Failed to open parquet file: ", file_path_,
                                   " : ", status.ToString());
    }
  } else {
    return Status::InternalError("Unsupported format, file: ", file_path_);
  }
  return Status::OK();
}
arrow::Status BufferPoolForwardStore::open_parquet(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file) {
  std::unique_ptr<parquet::arrow::FileReader> reader;
  ARROW_ASSIGN_OR_RAISE(file_context_,
                        ParquetFileContext::make(file_path_, file, &reader));
  const auto &parquet_metadata = file_context_->metadata;
  num_rows_ = parquet_metadata->num_rows();
  num_row_groups_ = parquet_metadata->num_row_groups();

  // Initialize row group offsets and row counts
  int64_t offset = 0;
  for (int64_t rg = 0; rg < num_row_groups_; ++rg) {
    auto row_group_metadata = parquet_metadata->RowGroup(rg);
    int64_t num_rows_in_group = row_group_metadata->num_rows();
    row_group_row_nums_.push_back(num_rows_in_group);
    row_group_offsets_.push_back(offset);
    offset += num_rows_in_group;
  }

  ARROW_RETURN_NOT_OK(reader->GetSchema(&physic_schema_));

  LOG_INFO("Opened Parquet with %lld rows, %d cols, %d row groups",
           static_cast<long long>(num_rows_), physic_schema_->num_fields(),
           parquet_metadata->num_row_groups());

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
  if (columns.empty() || blocks.empty() || row_count <= 0) return nullptr;
  struct GatherRow {
    size_t block;
    int group;
    int output;
    int64_t local;
  };
  using Rows = detail::SelectedRowsPlan::Rows;
  detail::RequestScratchArray<GatherRow, 64> rows(row_count);
  detail::RequestScratchArray<uint8_t, 64> seen(row_count);
  size_t count = 0;
  for (size_t block = 0; block < blocks.size(); ++block) {
    const auto &request = blocks[block];
    if (!request.store || !request.store->validate(columns)) return nullptr;
    for (const auto &[output, row] : request.rows) {
      if (output < 0 || output >= row_count || seen[output] || row < 0 ||
          row >= request.store->num_rows_)
        return nullptr;
      seen[output] = true;
      const int rg = request.store->find_row_group_for_row(row);
      rows[count++] = {block, rg, output,
                       row - request.store->row_group_offsets_[rg]};
    }
  }
  if (count != rows.size()) return nullptr;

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
    if (length > std::numeric_limits<int64_t>::max() - offset) return nullptr;
    do {
      const auto &row = rows[begin];
      selected[row.output] = {row.output, offset + row.local};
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
  detail::RequestScratchArray<int, 8> column_ids(blocks.size());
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
    detail::RequestScratchArray<std::optional<ParquetBufferContextHandle>, 4>
        pins(starts.size());
    arrow::ArrayVector chunks;
    chunks.reserve(starts.size());
    for (size_t g = 0; g < starts.size(); ++g) {
      const auto &key = rows[starts[g]];
      pins[g].emplace(pool.try_acquire_buffer(buffer_id(key)));
      const auto *data = pins[g]->borrowed_data();
      if (!data || data->length() !=
                       blocks[key.block].store->row_group_row_nums_[key.group])
        return nullptr;
      chunks.insert(chunks.end(), data->chunks().begin(), data->chunks().end());
    }
    const arrow::ChunkedArray source(std::move(chunks), fields[i]->type());
    auto builder = arrow::MakeBuilder(fields[i]->type());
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
    if (!fields.back() || !bind_column(i)) return nullptr;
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
        local[g].emplace_back(row.output, row.local);
        if (needs_reordering) reordered[row.output] = {row.output, j};
      }
    }
    detail::SelectedRowsPlan reorder_plan(reordered);
    for (size_t i = 0; i < columns.size(); ++i) {
      if (arrays[i]) continue;
      if (!bind_column(i)) return nullptr;
      auto builder = arrow::MakeBuilder(fields[i]->type());
      if (!builder.ok() || !(*builder)->Reserve(row_count).ok()) return nullptr;
      for (size_t g = 0; g < starts.size(); ++g) {
        const auto &key = rows[starts[g]];
        auto pin = pool.acquire_buffer(buffer_id(key));
        const auto *data = pin.borrowed_data();
        detail::SelectedRowsPlan row_plan(local[g]);
        if (!data ||
            data->length() !=
                blocks[key.block].store->row_group_row_nums_[key.group] ||
            !AppendSelectedRows(*data, row_plan, builder->get()).ok())
          return nullptr;
      }
      auto result = (*builder)->Finish();
      if (!result.ok()) return nullptr;
      if (needs_reordering) {
        const arrow::ChunkedArray copied(*result);
        if (!(*builder)->Reserve(row_count).ok() ||
            !AppendSelectedRows(copied, reorder_plan, builder->get()).ok())
          return nullptr;
        result = (*builder)->Finish();
        if (!result.ok()) return nullptr;
      }
      arrays[i] = std::move(*result);
    }
  }
  return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays),
                            row_count);
}

TablePtr BufferPoolForwardStore::fetch(const std::vector<std::string> &columns,
                                       const std::vector<int> &indices) {
  if (!validate(columns)) {
    return nullptr;
  }

  if (indices.empty()) {
    arrow::ArrayVector empty_arrays;
    auto fields = SelectFields(physic_schema_, columns);
    for (const auto &field : fields) {
      empty_arrays.push_back(arrow::MakeEmptyArray(field->type()).ValueOrDie());
    }
    return arrow::Table::Make(std::make_shared<arrow::Schema>(fields),
                              empty_arrays, 0);
  }

  if (indices.size() > std::numeric_limits<int>::max()) return nullptr;
  // The caller already supplies the synthetic IDs in output order. Keep
  // them out of the Parquet projection, including for unordered requests.
  if (std::find(columns.begin(), columns.end(), LOCAL_ROW_ID) !=
      columns.end()) {
    arrow::UInt64Builder ids;
    if (!ids.Reserve(indices.size()).ok()) return nullptr;
    for (int row : indices) {
      if (row < 0 || row >= num_rows_) return nullptr;
      ids.UnsafeAppend(static_cast<uint64_t>(row));
    }
    auto values = ids.Finish();
    if (!values.ok()) return nullptr;
    auto local = std::make_shared<arrow::ChunkedArray>(*values);
    std::vector<std::string> physical;
    for (const auto &name : columns) {
      if (name != LOCAL_ROW_ID) physical.push_back(name);
    }
    TablePtr data;
    if (!physical.empty()) {
      data = fetch(physical, indices);
      if (!data) return nullptr;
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
    if (row < 0 || row >= num_rows_) return nullptr;
    const int rg = find_row_group_for_row(row);
    if (groups.empty() || rg != groups.back().id) {
      if (!groups.empty() && rg < groups.back().id) {
        std::vector<FetchBlock> request(1);
        request[0].store = this;
        request[0].rows.reserve(indices.size());
        for (size_t j = 0; j < indices.size(); ++j)
          request[0].rows.emplace_back(static_cast<int>(j), indices[j]);
        return fetch_blocks(columns, request, static_cast<int>(indices.size()));
      }
      groups.push_back({rg, {}});
    }
    groups.back().rows.emplace_back(static_cast<int>(i),
                                    row - row_group_offsets_[rg]);
  }

  arrow::FieldVector fields;
  std::vector<std::unique_ptr<arrow::ArrayBuilder>> builders;
  detail::RequestScratchArray<int, 16> column_ids(columns.size());
  fields.reserve(columns.size());
  builders.reserve(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    column_ids[i] = physic_schema_->GetFieldIndex(columns[i]);
    fields.push_back(physic_schema_->field(column_ids[i]));
    auto builder = arrow::MakeBuilder(fields.back()->type());
    if (!builder.ok() || !(*builder)->Reserve(indices.size()).ok())
      return nullptr;
    builders.push_back(std::move(*builder));
  }

  auto &pool = ParquetBufferPool::get_instance();
  for (const auto &group : groups) {
    detail::SelectedRowsPlan plan(group.rows);
    for (size_t i = 0; i < columns.size(); ++i) {
      auto key = file_context_->buffer_id;
      key.column = column_ids[i];
      key.row_group = group.id;
      auto pin = pool.acquire_buffer(std::move(key));
      const auto *data = pin.borrowed_data();
      if (!data || data->length() != row_group_row_nums_[group.id])
        return nullptr;
      auto status = AppendSelectedRows(*data, plan, builders[i].get());
      if (!status.ok()) {
        LOG_ERROR("Append forward row failed: %s", status.ToString().c_str());
        return nullptr;
      }
    }
  }
  arrow::ArrayVector arrays;
  arrays.reserve(columns.size());
  for (auto &builder : builders) {
    auto array = builder->Finish();
    if (!array.ok()) return nullptr;
    arrays.push_back(std::move(*array));
  }
  return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(arrays),
                            indices.size());
}

ExecBatchPtr BufferPoolForwardStore::fetch(
    const std::vector<std::string> &columns, int index) {
  if (columns.empty()) {
    LOG_ERROR("Empty columns");
    return nullptr;
  }
  if (index < 0 || index >= num_rows_) {
    return nullptr;
  }

  // Resolving each physical column also validates the projection.
  std::vector<int> col_indices;
  col_indices.reserve(columns.size());
  for (const auto &col : columns) {
    int idx = physic_schema_->GetFieldIndex(col);
    if (idx == -1) {
      LOG_ERROR("Unknown column: %s", col.c_str());
      return nullptr;
    }
    col_indices.push_back(idx);
  }

  int rg_id = find_row_group_for_row(index);
  int64_t offset = get_row_group_offset(rg_id);

  const auto &file_identity = file_context_->buffer_id;
  std::vector<arrow::Datum> scalars;
  scalars.reserve(col_indices.size());
  for (size_t i = 0; i < col_indices.size(); ++i) {
    int col_idx = col_indices[i];
    auto buffer_id = file_identity;
    buffer_id.column = col_idx;
    buffer_id.row_group = rg_id;
    auto buffer_handle =
        ParquetBufferPool::get_instance().acquire_buffer(std::move(buffer_id));
    const auto *col_chunked_array = buffer_handle.borrowed_data();

    if (!col_chunked_array) {
      LOG_ERROR(
          "Failed to pin parquet data for file: %s, column: %d, row_group: "
          "%d",
          file_path_.c_str(), col_idx, rg_id);
      return nullptr;
    }

    if (col_chunked_array->num_chunks() == 0) {
      LOG_WARN(
          "No chunks in chunked array for file: %s, column: %d, row_group: "
          "%d",
          file_path_.c_str(), col_idx, rg_id);
      continue;
    }
    int64_t row_in_chunk = index - offset;
    std::shared_ptr<arrow::Scalar> owned_scalar;
    for (const auto &chunk : col_chunked_array->chunks()) {
      if (row_in_chunk < chunk->length()) {
        owned_scalar = ReadOwnedScalar(*chunk, row_in_chunk);
        break;
      }
      row_in_chunk -= chunk->length();
    }
    if (owned_scalar) {
      scalars.emplace_back(std::move(owned_scalar));
      continue;
    }

    auto row = col_chunked_array->Slice(index - offset, 1);
    auto concat_result =
        arrow::Concatenate(row->chunks(), arrow::default_memory_pool());
    if (!concat_result.ok()) {
      LOG_ERROR("Concatenate failed for file: %s, column: %d, row_group: %d",
                file_path_.c_str(), col_idx, rg_id);
      return nullptr;
    }
    auto concat = concat_result.ValueOrDie();
    auto scalar_result = concat->GetScalar(0);
    if (!scalar_result.ok()) {
      LOG_ERROR("Failed to get scalar for row %zu status: %s", (size_t)offset,
                scalar_result.status().ToString().c_str());
    }

    scalars.emplace_back(std::move(scalar_result.ValueOrDie()));
  }

  return std::make_shared<arrow::compute::ExecBatch>(std::move(scalars), 1);
}

std::shared_ptr<Doc> BufferPoolForwardStore::fetch_doc(
    const std::vector<std::string> &columns,
    const std::shared_ptr<arrow::Schema> &schema, int index,
    std::optional<uint64_t> known_doc_id) {
  if (index < 0 || index >= num_rows_ || columns.size() < 2 || !schema ||
      schema->num_fields() != static_cast<int>(columns.size()) ||
      columns[0] != GLOBAL_DOC_ID || columns[1] != USER_ID) {
    return nullptr;
  }
  detail::RequestScratchArray<int, 16> selected(columns.size());
  for (size_t i = 0; i < columns.size(); ++i) {
    const int column = physic_schema_->GetFieldIndex(columns[i]);
    if (column < 0 || schema->field(i)->name() != columns[i] ||
        !schema->field(i)->type()->Equals(
            physic_schema_->field(column)->type())) {
      return nullptr;
    }
    const auto &field_type = schema->field(i)->type();
    const auto type = field_type->id();
    if ((i == 0 && type != arrow::Type::UINT64) ||
        (i == 1 && type != arrow::Type::STRING)) {
      return nullptr;
    }
    if (type == arrow::Type::LIST) {
      const auto &list_type = static_cast<const arrow::ListType &>(*field_type);
      if (!SupportsDirectDocValues(list_type.value_type()->id()))
        return nullptr;
    } else if (!SupportsDirectDocValues(type)) {
      return nullptr;
    }
    selected[i] = column;
  }
  const int group = find_row_group_for_row(index);
  const int64_t local_row = index - get_row_group_offset(group);
  auto doc = std::make_shared<Doc>();
  char scratch[ParquetBufferPool::kMaxInlineValueBytes];
  for (size_t i = 0; i < selected.size(); ++i) {
    if (i == 0 && known_doc_id) {
      doc->set_doc_id(*known_doc_id);
      continue;
    }
    DocFieldValue value;
    const bool read = ParquetBufferPool::get_instance().read_owned_column(
        *file_context_, selected[i], group,
        [&](const arrow::ChunkedArray &column) {
          int64_t row = local_row;
          for (const auto &chunk : column.chunks()) {
            if (row >= chunk->length()) {
              row -= chunk->length();
              continue;
            }
            if (chunk->IsNull(row)) return i >= 2;
            switch (chunk->type_id()) {
              case arrow::Type::BOOL:
                value =
                    static_cast<const arrow::BooleanArray &>(*chunk).Value(row);
                break;
              case arrow::Type::INT32:
                value =
                    static_cast<const arrow::Int32Array &>(*chunk).Value(row);
                break;
              case arrow::Type::INT64:
                value =
                    static_cast<const arrow::Int64Array &>(*chunk).Value(row);
                break;
              case arrow::Type::UINT32:
                value =
                    static_cast<const arrow::UInt32Array &>(*chunk).Value(row);
                break;
              case arrow::Type::UINT64:
                value =
                    static_cast<const arrow::UInt64Array &>(*chunk).Value(row);
                break;
              case arrow::Type::FLOAT:
                value =
                    static_cast<const arrow::FloatArray &>(*chunk).Value(row);
                break;
              case arrow::Type::DOUBLE:
                value =
                    static_cast<const arrow::DoubleArray &>(*chunk).Value(row);
                break;
              case arrow::Type::STRING:
              case arrow::Type::BINARY: {
                const auto bytes =
                    static_cast<const arrow::BinaryArray &>(*chunk).GetView(
                        row);
                if (bytes.size() <= sizeof(scratch)) {
                  if (!bytes.empty())
                    std::memcpy(scratch, bytes.data(), bytes.size());
                  value = std::string_view(scratch, bytes.size());
                } else {
                  // Large values are copied while pinned, outside the lock.
                  value = std::string(bytes);
                }
                break;
              }
              case arrow::Type::LIST:
                return ReadListDocField(
                    static_cast<const arrow::ListArray &>(*chunk), row,
                    columns[i], *doc);
              default:
                return false;
            }
            return true;
          }
          return false;
        },
        schema->fields()[i]->type()->id() == arrow::Type::LIST ? -1
                                                               : local_row);
    if (!read) return nullptr;

    // String allocation and the Doc's field map stay outside the shard lock.
    std::visit(
        [&](auto v) {
          using T = decltype(v);
          if constexpr (std::is_same_v<T, std::string_view> ||
                        std::is_same_v<T, std::string>) {
            std::string owned(std::move(v));
            if (i == 1)
              doc->set_pk(std::move(owned));
            else
              doc->set(columns[i], std::move(owned));
          } else if constexpr (std::is_same_v<T, uint64_t>) {
            if (i == 0)
              doc->set_doc_id(v);
            else
              doc->set(columns[i], v);
          } else if constexpr (!std::is_same_v<T, std::monostate>) {
            doc->set(columns[i], v);
          }
        },
        std::move(value));
  }
  return doc;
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
