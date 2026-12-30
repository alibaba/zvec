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

#include "db/sqlengine/executor/group_key_reader.h"
#include <charconv>
#include <cstring>
#include <vector>
#include <arrow/array/array_binary.h>
#include <arrow/array/array_primitive.h>
#include <arrow/util/bit_util.h>
#include <zvec/ailego/logger/logger.h>

namespace zvec::sqlengine {
namespace {

template <typename IntT>
std::string int_to_string(IntT value) {
  char buf[32];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), value);
  if (ec == std::errc{}) {
    return std::string(buf, static_cast<size_t>(ptr - buf));
  }
  return std::to_string(value);
}

std::string decode_group_id_from_array(const FieldSchema *schema,
                                       const arrow::Array &array, int64_t row,
                                       Status *out_error) {
  if (row < 0 || row >= array.length()) {
    if (out_error) {
      *out_error = Status::InternalError(
          "GroupBy row index out of range: row=", row, " len=", array.length());
    }
    return {};
  }
  if (array.IsNull(row)) {
    return {};
  }
  const auto tid = array.type() ? array.type()->id() : arrow::Type::NA;
  auto expect_type = [&](arrow::Type::type expected) -> bool {
    if (tid != expected) {
      if (out_error) {
        *out_error = Status::InternalError(
            "GroupBy column type mismatch: field=", schema->name(),
            " actual=", array.type() ? array.type()->ToString() : "null");
      }
      return false;
    }
    return true;
  };
  switch (schema->data_type()) {
    case DataType::INT32:
      if (!expect_type(arrow::Type::INT32)) return {};
      return int_to_string(
          static_cast<const arrow::Int32Array &>(array).Value(row));
    case DataType::UINT32:
      if (!expect_type(arrow::Type::UINT32)) return {};
      return int_to_string(
          static_cast<const arrow::UInt32Array &>(array).Value(row));
    case DataType::INT64:
      if (!expect_type(arrow::Type::INT64)) return {};
      return int_to_string(
          static_cast<const arrow::Int64Array &>(array).Value(row));
    case DataType::UINT64:
      if (!expect_type(arrow::Type::UINT64)) return {};
      return int_to_string(
          static_cast<const arrow::UInt64Array &>(array).Value(row));
    case DataType::STRING: {
      if (!expect_type(arrow::Type::STRING)) return {};
      auto view = static_cast<const arrow::StringArray &>(array).GetView(row);
      return std::string(view.data(), view.size());
    }
    case DataType::FLOAT:
      if (!expect_type(arrow::Type::FLOAT)) return {};
      return std::to_string(
          static_cast<const arrow::FloatArray &>(array).Value(row));
    case DataType::DOUBLE:
      if (!expect_type(arrow::Type::DOUBLE)) return {};
      return std::to_string(
          static_cast<const arrow::DoubleArray &>(array).Value(row));
    case DataType::BOOL:
      if (!expect_type(arrow::Type::BOOL)) return {};
      return static_cast<const arrow::BooleanArray &>(array).Value(row)
                 ? "true"
                 : "false";
    default:
      LOG_ERROR("Unsupported group by data type: %d", (int)schema->data_type());
      if (out_error) {
        *out_error = Status::InvalidArgument(
            "Unsupported group by data type for field: ", schema->name());
      }
      return {};
  }
}

template <typename T>
T read_aligned_or_memcpy(const uint8_t *base, int64_t idx) {
  T v{};
  std::memcpy(&v, base + idx * static_cast<int64_t>(sizeof(T)), sizeof(T));
  return v;
}

Status validate_forward_column_for_group_by(const ForwardColumn &col,
                                            const FieldSchema &schema) {
  if (!col.type()) {
    return Status::InternalError("GroupBy ForwardColumn has null type: field=",
                                 schema.name());
  }
  const auto tid = col.type()->id();
  const auto layout = col.layout();
  const int bw = col.byte_width();
  auto expect_fixed = [&](arrow::Type::type expected_type,
                          int expected_width) -> Status {
    if (tid != expected_type || layout != ForwardColumn::Layout::kFixedWidth ||
        bw != expected_width) {
      return Status::InternalError(
          "GroupBy ForwardColumn type/layout mismatch: field=", schema.name(),
          " actual=", col.type()->ToString(), " byte_width=", bw);
    }
    return Status::OK();
  };
  switch (schema.data_type()) {
    case DataType::INT32:
      return expect_fixed(arrow::Type::INT32, sizeof(int32_t));
    case DataType::UINT32:
      return expect_fixed(arrow::Type::UINT32, sizeof(uint32_t));
    case DataType::INT64:
      return expect_fixed(arrow::Type::INT64, sizeof(int64_t));
    case DataType::UINT64:
      return expect_fixed(arrow::Type::UINT64, sizeof(uint64_t));
    case DataType::FLOAT:
      return expect_fixed(arrow::Type::FLOAT, sizeof(float));
    case DataType::DOUBLE:
      return expect_fixed(arrow::Type::DOUBLE, sizeof(double));
    case DataType::BOOL:
      if (tid != arrow::Type::BOOL ||
          layout != ForwardColumn::Layout::kBitmap) {
        return Status::InternalError(
            "GroupBy ForwardColumn bool type/layout mismatch: field=",
            schema.name(), " actual=", col.type()->ToString());
      }
      return Status::OK();
    case DataType::STRING:
      if ((tid == arrow::Type::STRING &&
           layout == ForwardColumn::Layout::kBinary) ||
          (tid == arrow::Type::LARGE_STRING &&
           layout == ForwardColumn::Layout::kLargeBinary)) {
        return Status::OK();
      }
      return Status::InternalError(
          "GroupBy ForwardColumn string type/layout mismatch: field=",
          schema.name(), " actual=", col.type()->ToString());
    default:
      return Status::InvalidArgument(
          "Unsupported group by data type for field: ", schema.name());
  }
}

}  // namespace

GroupKeyReader::Ptr GroupKeyReader::Create(const Segment::Ptr &segment,
                                           std::string field_name,
                                           const FieldSchema *field_schema) {
  ForwardColumn::Ptr column;
  Status init_error = Status::OK();
  if (segment && field_schema) {
    auto prepared = segment->prepare_forward_read({field_name}, false);
    if (!prepared.ok() && prepared.status().IsOutOfMemory()) {
      init_error =
          Status(StatusCode::RESOURCE_EXHAUSTED, prepared.status().message());
    } else if (prepared.ok() && prepared->view &&
               prepared->view->num_columns() == 1) {
      auto col = prepared->view->column(0);
      if (col && col->supports_typed_cpu_reads() &&
          col->layout() != ForwardColumn::Layout::kOpaque &&
          col->layout() != ForwardColumn::Layout::kRowId) {
        init_error = validate_forward_column_for_group_by(*col, *field_schema);
        if (init_error.ok()) {
          column = std::move(col);
        }
      }
    }
  }
  Ptr reader(new GroupKeyReader(std::move(column),
                                std::weak_ptr<Segment>(segment),
                                std::move(field_name), field_schema));
  if (!init_error.ok()) {
    reader->record_error(init_error);
  }
  return reader;
}

void GroupKeyReader::record_error(const Status &status) const {
  if (!has_error_.load(std::memory_order_relaxed)) {
    std::lock_guard<std::mutex> lock(error_mtx_);
    if (!has_error_.load(std::memory_order_relaxed)) {
      first_error_ = status;
      has_error_.store(true, std::memory_order_release);
    }
  }
}

std::string GroupKeyReader::read(uint64_t row_id) const {
  if (has_error_.load(std::memory_order_acquire)) {
    return {};
  }
  if (!field_schema_) {
    record_error(Status::InternalError("Missing field schema for group_by: ",
                                       field_name_));
    return {};
  }
  if (column_) {
    return read_from_column(row_id);
  }
  return read_from_segment(row_id);
}

std::string GroupKeyReader::read_from_column(uint64_t row_id) const {
  const auto loc = column_->locate(row_id);
  if (!loc) {
    record_error(Status::InternalError(
        "GroupBy row_id out of range in ForwardColumn: field=", field_name_,
        " row_id=", row_id));
    return {};
  }
  const auto &span = column_->spans()[static_cast<size_t>(loc->chunk_index)];
  const int64_t abs_idx = span.offset + loc->offset;
  if (span.validity && !arrow::bit_util::GetBit(span.validity, abs_idx)) {
    return {};
  }
  switch (field_schema_->data_type()) {
    case DataType::INT32:
      return int_to_string(read_aligned_or_memcpy<int32_t>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::UINT32:
      return int_to_string(read_aligned_or_memcpy<uint32_t>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::INT64:
      return int_to_string(read_aligned_or_memcpy<int64_t>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::UINT64:
      return int_to_string(read_aligned_or_memcpy<uint64_t>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::FLOAT:
      return std::to_string(read_aligned_or_memcpy<float>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::DOUBLE:
      return std::to_string(read_aligned_or_memcpy<double>(
          static_cast<const uint8_t *>(span.values), abs_idx));
    case DataType::BOOL:
      return arrow::bit_util::GetBit(static_cast<const uint8_t *>(span.values),
                                     abs_idx)
                 ? "true"
                 : "false";
    case DataType::STRING: {
      if (column_->layout() == ForwardColumn::Layout::kBinary) {
        const auto *offsets = reinterpret_cast<const int32_t *>(span.offsets);
        const int32_t start = offsets[abs_idx];
        const int32_t end = offsets[abs_idx + 1];
        return std::string(reinterpret_cast<const char *>(span.values) + start,
                           static_cast<size_t>(end - start));
      }
      if (column_->layout() == ForwardColumn::Layout::kLargeBinary) {
        const auto *offsets = reinterpret_cast<const int64_t *>(span.offsets);
        const int64_t start = offsets[abs_idx];
        const int64_t end = offsets[abs_idx + 1];
        return std::string(reinterpret_cast<const char *>(span.values) + start,
                           static_cast<size_t>(end - start));
      }
      const auto *arr =
          column_->arrays()[static_cast<size_t>(loc->chunk_index)];
      Status decode_err;
      auto val = decode_group_id_from_array(field_schema_, *arr, loc->offset,
                                            &decode_err);
      if (!decode_err.ok()) {
        record_error(decode_err);
      }
      return val;
    }
    default:
      LOG_ERROR("Unsupported group by data type: %d",
                (int)field_schema_->data_type());
      record_error(Status::InvalidArgument(
          "Unsupported group by data type for field: ", field_name_));
      return {};
  }
}

std::string GroupKeyReader::read_from_segment(uint64_t row_id) const {
  auto seg = weak_segment_.lock();
  if (!seg) {
    return {};
  }
  auto table_res =
      seg->fetch({field_name_}, std::vector<int>{static_cast<int>(row_id)});
  if (!table_res.ok()) {
    LOG_ERROR("Fetch group by field failed: field[%s] row_id[%zu] err[%s]",
              field_name_.c_str(), static_cast<size_t>(row_id),
              table_res.status().ToString().c_str());
    if (table_res.status().IsOutOfMemory()) {
      record_error(
          Status(StatusCode::RESOURCE_EXHAUSTED, table_res.status().message()));
    } else {
      record_error(Status::InternalError(
          "Fetch group_by field failed: field=", field_name_,
          " row_id=", row_id, " err=", table_res.status().ToString()));
    }
    return {};
  }
  auto table = std::move(*table_res);
  if (!table || table->num_rows() != 1 || table->num_columns() != 1 ||
      table->column(0)->num_chunks() == 0 ||
      table->column(0)->chunk(0)->length() != 1) {
    LOG_ERROR("Fetch group by field failed: field[%s] row_id[%zu]",
              field_name_.c_str(), static_cast<size_t>(row_id));
    record_error(Status::InternalError("Fetch group_by field failed: field=",
                                       field_name_, " row_id=", row_id));
    return {};
  }
  Status decode_err;
  auto val = decode_group_id_from_array(
      field_schema_, *table->column(0)->chunk(0), 0, &decode_err);
  if (!decode_err.ok()) {
    record_error(decode_err);
  }
  return val;
}

std::function<std::string(uint64_t)> GroupKeyReader::make_callback() const {
  std::weak_ptr<const GroupKeyReader> weak_self = shared_from_this();
  return [weak_self = std::move(weak_self)](uint64_t row_id) -> std::string {
    auto reader = weak_self.lock();
    if (!reader) {
      return {};
    }
    return reader->read(row_id);
  };
}

}  // namespace zvec::sqlengine
