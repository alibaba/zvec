// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "table_binding.h"
#include <limits>
#include <utility>
#include <arrow/type_traits.h>
#include <arrow/util/bit_util.h>
#include <arrow/util/checked_cast.h>
#include "validation.h"

namespace zvec::row_interpreter {
namespace {

using Layout = ColumnBinding::Layout;

Layout LayoutOf(const arrow::DataType &type, int *byte_width) {
  *byte_width = 0;
  switch (type.id()) {
    case arrow::Type::BOOL:
      return Layout::kBitmap;
    case arrow::Type::STRING:
    case arrow::Type::BINARY:
      return Layout::kBinary;
    case arrow::Type::LARGE_STRING:
    case arrow::Type::LARGE_BINARY:
      return Layout::kLargeBinary;
    case arrow::Type::LIST:
      return Layout::kList;
    case arrow::Type::LARGE_LIST:
      return Layout::kLargeList;
    default:
      break;
  }
  if (arrow::is_primitive(type.id()) ||
      arrow::is_fixed_size_binary(type.id())) {
    const auto bits =
        arrow::internal::checked_cast<const arrow::FixedWidthType &>(type)
            .bit_width();
    if (bits > 0 && bits % 8 == 0) {
      *byte_width = bits / 8;
      return Layout::kFixedWidth;
    }
  }
  return Layout::kOpaque;  // dictionary, struct, map, extension, ...
}

bool HasSpans(Layout layout) {
  return layout == Layout::kFixedWidth || layout == Layout::kBitmap ||
         layout == Layout::kBinary || layout == Layout::kLargeBinary;
}

const uint8_t *CpuData(const std::shared_ptr<arrow::Buffer> &buffer) {
  return buffer && buffer->is_cpu() ? buffer->data() : nullptr;
}

struct OwnedChunks {
  std::vector<const arrow::Array *> arrays;
  std::vector<int64_t> ends;
  std::vector<ColumnBinding::Span> spans;
  std::vector<uint32_t> buckets;
};

}  // namespace

ColumnBinding::ColumnBinding() {
  // Virtual row numbers also expose empty chunk lists.
  static const std::vector<const arrow::Array *> empty_arrays;
  static const std::vector<int64_t> empty_ends;
  chunks_.arrays = &empty_arrays;
  chunks_.ends = &empty_ends;
}

void ColumnBinding::set_layout(BorrowedLayout layout) {
  chunks_ = std::move(layout);
  const auto &ends = chunk_ends();
  end_rows_ = ends.data();
  if (ends.size() == 1) {
    stride_shift_ = std::numeric_limits<int64_t>::digits;
    local_mask_ = std::numeric_limits<int64_t>::max();
  } else if (chunks_.stride > 0 &&
             arrow::bit_util::IsPowerOf2(chunks_.stride)) {
    stride_shift_ = arrow::bit_util::CountTrailingZeros(
        static_cast<uint64_t>(chunks_.stride));
    local_mask_ = chunks_.stride - 1;
  } else if (chunks_.buckets && !chunks_.buckets->empty()) {
    bucket_chunks_ = chunks_.buckets->data();
  } else if (length_ > 0) {
    chunks_per_row_ = static_cast<double>(ends.size()) / length_;
  }
}

arrow::Result<ColumnBinding::Ptr> ColumnBinding::Bind(
    std::shared_ptr<arrow::Field> field,
    std::shared_ptr<arrow::ChunkedArray> data, BorrowedLayout layout) try {
  if (!field || !field->type() || !data || !data->type() || !layout.owner ||
      !layout.arrays || !layout.ends) {
    return arrow::Status::Invalid("Incomplete borrowed Arrow column");
  }
  if (!data->type()->Equals(*field->type())) {
    return arrow::Status::TypeError("Column type differs from its field: ",
                                    field->name());
  }
  const auto length = data->length();
  const auto &ends = *layout.ends;
  if (length < 0 || ends.size() != layout.arrays->size() ||
      ends.size() > static_cast<size_t>(data->num_chunks()) ||
      (length == 0) != ends.empty() ||
      (!ends.empty() && (ends.front() <= 0 || ends.back() != length)) ||
      layout.stride < 0 ||
      (layout.stride > 0 &&
       (ends.empty() || ends.front() != layout.stride ||
        static_cast<uint64_t>((length - 1) / layout.stride + 1) !=
            ends.size()))) {
    return arrow::Status::Invalid("Inconsistent borrowed Arrow chunk layout");
  }
  if (layout.buckets && !layout.buckets->empty()) {
    if (!length || layout.stride || layout.bucket_shift < 0 ||
        layout.bucket_shift >= std::numeric_limits<int64_t>::digits ||
        layout.buckets->size() !=
            ((static_cast<uint64_t>(length - 1) >> layout.bucket_shift) + 2) ||
        layout.buckets->front() != 0 ||
        layout.buckets->back() != ends.size() - 1) {
      return arrow::Status::Invalid(
          "Inconsistent borrowed Arrow chunk buckets");
    }
  }
  auto column = std::shared_ptr<ColumnBinding>(new ColumnBinding);
  if (layout.cpu_accessible) {
    column->layout_ = LayoutOf(*field->type(), &column->byte_width_);
    if (HasSpans(column->layout_) && !ends.empty() && !layout.read_span) {
      return arrow::Status::Invalid("Missing borrowed Arrow span reader");
    }
  }
  column->cpu_accessible_ = layout.cpu_accessible;
  column->borrowed_ = true;
  column->field_ = std::move(field);
  column->data_ = std::move(data);
  column->length_ = length;
  column->set_layout(std::move(layout));
  return Ptr(std::move(column));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("row interpreter: binding an Arrow column");
}

arrow::Result<ColumnBinding::Ptr> ColumnBinding::Make(
    std::shared_ptr<arrow::Field> field,
    std::shared_ptr<arrow::ChunkedArray> data, bool validate_full) try {
  if (!field || !field->type() || !data || !data->type())
    return arrow::Status::Invalid("Missing column");
  if (!data->type()->Equals(*field->type())) {
    return arrow::Status::TypeError("Column type differs from its field: ",
                                    field->name());
  }
  auto column = std::shared_ptr<ColumnBinding>(new ColumnBinding);
  column->layout_ = LayoutOf(*field->type(), &column->byte_width_);
  auto owned = std::make_shared<OwnedChunks>();
  BorrowedLayout layout;
  owned->arrays.reserve(static_cast<size_t>(data->num_chunks()));
  owned->ends.reserve(static_cast<size_t>(data->num_chunks()));
  if (HasSpans(column->layout_)) owned->spans.reserve(data->num_chunks());
  static const uint8_t kEmptyValues = 0;
  int64_t end = 0;
  for (const auto &chunk : data->chunks()) {
    if (!chunk || !chunk->type() || !chunk->type()->Equals(*field->type()))
      return arrow::Status::Invalid("Unexpected chunk type");
    if (chunk->length() < 0 ||
        chunk->length() > std::numeric_limits<int64_t>::max() - end)
      return arrow::Status::Invalid("Invalid chunk length");
    auto readable = internal::CheckReadable(*chunk->data());
    if (!validate_full && readable.IsNotImplemented()) {
      // Other columns in the same projection can still be compiled.
      column->cpu_accessible_ = false;
      column->layout_ = Layout::kOpaque;
      column->byte_width_ = 0;
      owned->spans.clear();
    } else {
      ARROW_RETURN_NOT_OK(readable);
      ARROW_RETURN_NOT_OK(validate_full ? chunk->ValidateFull()
                                        : chunk->Validate());
    }
    if (chunk->length() == 0) continue;
    end += chunk->length();
    owned->arrays.push_back(chunk.get());
    owned->ends.push_back(end);
    if (!HasSpans(column->layout_)) continue;
    const auto &array = *chunk->data();
    const bool variable = column->layout_ == Layout::kBinary ||
                          column->layout_ == Layout::kLargeBinary;
    Span span{CpuData(array.buffers[0]), nullptr, nullptr, array.offset,
              array.length};
    bool usable = !array.buffers[0] || span.validity;
    if (variable) {
      span.offsets = CpuData(array.buffers[1]);
      // An all-empty binary chunk may have no value bytes at all.
      const auto &bytes = array.buffers[2];
      span.values =
          !bytes || bytes->size() == 0 ? &kEmptyValues : CpuData(bytes);
      usable = usable && span.offsets && span.values;
    } else {
      span.values = CpuData(array.buffers[1]);
      usable = usable && span.values;
    }
    if (!usable) {
      // Non-CPU memory: no spans, Arrow access only.
      column->layout_ = Layout::kOpaque;
      column->byte_width_ = 0;
      owned->spans.clear();
      continue;
    }
    owned->spans.push_back(span);
  }
  const auto &ends = owned->ends;
  const int64_t length = data->length();
  if (!ends.empty()) {
    layout.stride = ends.front();
    for (size_t i = 1; i < ends.size(); ++i) {
      const int64_t rows = ends[i] - ends[i - 1];
      const bool last = i + 1 == ends.size();
      if (last ? rows > layout.stride : rows != layout.stride) {
        layout.stride = 0;
        break;
      }
    }
  }
  if (layout.stride == 0 && !ends.empty()) {
    // Use the largest power of two no greater than the average chunk length
    // so the number of buckets grows in proportion to the number of chunks.
    const int64_t average =
        std::max<int64_t>(1, length / static_cast<int64_t>(ends.size()));
    while ((int64_t{1} << layout.bucket_shift) <= average / 2) {
      ++layout.bucket_shift;
    }
    const int shift = layout.bucket_shift;
    const int64_t buckets = ((length - 1) >> shift) + 1;
    owned->buckets.resize(static_cast<size_t>(buckets) + 1);
    uint32_t chunk = 0;
    for (int64_t bucket = 0; bucket < buckets; ++bucket) {
      while (ends[chunk] <= (bucket << shift)) ++chunk;
      owned->buckets[static_cast<size_t>(bucket)] = chunk;
    }
    owned->buckets.back() = static_cast<uint32_t>(ends.size() - 1);
  }
  column->field_ = std::move(field);
  column->data_ = std::move(data);
  column->length_ = length;
  layout.arrays = &owned->arrays;
  layout.ends = &owned->ends;
  layout.buckets = &owned->buckets;
  column->owned_spans_ = owned->spans.data();
  layout.owner = std::move(owned);
  column->set_layout(std::move(layout));
  return Ptr(std::move(column));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory(
      "row interpreter: preparing a column binding");
} catch (const std::length_error &e) {
  return arrow::Status::CapacityError("row interpreter: ", e.what());
}

ColumnBinding::Ptr ColumnBinding::MakeRowNumber(
    std::shared_ptr<arrow::Field> field, int64_t length) try {
  return MakeRowNumberChecked(std::move(field), length).ValueOr(nullptr);
} catch (const std::bad_alloc &) {
  return nullptr;  // The checked factory could not allocate an Arrow status.
}

arrow::Result<ColumnBinding::Ptr> ColumnBinding::MakeRowNumberChecked(
    std::shared_ptr<arrow::Field> field, int64_t length) try {
  if (!field || !field->type() || length < 0)
    return arrow::Status::Invalid("Invalid row-number field or length");
  if (field->type()->id() != arrow::Type::UINT64)
    return arrow::Status::TypeError("Row numbers require uint64");
  auto column = std::shared_ptr<ColumnBinding>(new ColumnBinding);
  column->field_ = std::move(field);
  column->length_ = length;
  column->layout_ = Layout::kRowNumber;
  return column;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory(
      "row interpreter: building a row-number column");
}

arrow::Result<TableBinding::Ptr> TableBinding::Make(
    const std::shared_ptr<arrow::Table> &table, bool validate_full) try {
  if (!table || !table->schema() || table->num_rows() < 0 ||
      static_cast<size_t>(table->num_columns()) != table->columns().size())
    return arrow::Status::Invalid("Missing table or inconsistent schema");
  std::vector<ColumnBinding::Ptr> columns;
  columns.reserve(static_cast<size_t>(table->num_columns()));
  for (int i = 0; i < table->num_columns(); ++i) {
    const auto &data = table->columns()[i];
    if (!data || data->length() != table->num_rows())
      return arrow::Status::Invalid(
          "Missing column or inconsistent table row count");
    ARROW_ASSIGN_OR_RAISE(
        auto column,
        ColumnBinding::Make(table->schema()->field(i), data, validate_full));
    columns.push_back(std::move(column));
  }
  return Make(table->schema(), table->num_rows(), std::move(columns));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory(
      "row interpreter: preparing a table binding");
} catch (const std::length_error &e) {
  return arrow::Status::CapacityError("row interpreter: ", e.what());
}

arrow::Result<TableBinding::Ptr> TableBinding::Make(
    std::shared_ptr<arrow::Schema> schema, int64_t num_rows,
    const std::vector<ColumnBinding::Ptr> &columns) try {
  return Make(std::move(schema), num_rows,
              std::vector<ColumnBinding::Ptr>(columns));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("row interpreter: copying column bindings");
}

arrow::Result<TableBinding::Ptr> TableBinding::Make(
    std::shared_ptr<arrow::Schema> schema, int64_t num_rows,
    std::vector<ColumnBinding::Ptr> &&columns) try {
  if (!schema || num_rows < 0 ||
      static_cast<size_t>(schema->num_fields()) != columns.size()) {
    return arrow::Status::Invalid("Schema does not match the columns");
  }
  for (size_t i = 0; i < columns.size(); ++i) {
    const auto &column = columns[i];
    if (!column || !schema->field(static_cast<int>(i)) ||
        !schema->field(static_cast<int>(i))->type() ||
        column->length() != num_rows ||
        !column->type()->Equals(*schema->field(static_cast<int>(i))->type())) {
      return arrow::Status::Invalid("Column ", i,
                                    " does not match the schema or row count");
    }
  }
  return Ptr(new TableBinding(std::move(schema), num_rows, std::move(columns)));
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory(
      "row interpreter: composing a table binding");
}

}  // namespace zvec::row_interpreter
