// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "parquet_encoder.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>
#include <arrow/api.h>
#include <arrow/io/memory.h>
#include <arrow/util/byte_size.h>
#include <arrow/util/endian.h>
#include <parquet/arrow/schema.h>
#include <parquet/column_page.h>
#include <parquet/column_writer.h>
#include <parquet/encoding.h>
#include <parquet/file_writer.h>
#include "parquet_memory_pool.h"
#include "parquet_write_options.h"

namespace zvec::detail {
namespace {
using RecordBatchPtr = ParquetEncoder::RecordBatchPtr;
constexpr int64_t kWindow = 4096;

// One non-null forward cell has no null elements. Its definition levels
// are constant and only the first repetition level is zero. Encode these
// runs in bounded windows, independent of where the page ends.
arrow::Status append_levels(arrow::BufferBuilder &out, int16_t level,
                            int64_t count, bool repeated) {
  if (!level) return arrow::Status::OK();
  // Each non-final RLE stream must end on a complete group of 8 literals.
  static_assert(kWindow % 8 == 0);
  auto window = std::min<int64_t>(count, kWindow);
  ailego::BudgetedVector<int16_t> levels(window, level);
  if (repeated) levels[0] = 0;
  const auto prefix = out.length();
  ARROW_RETURN_NOT_OK(out.Advance(sizeof(uint32_t)));
  auto capacity = parquet::LevelEncoder::MaxBufferSize(parquet::Encoding::RLE,
                                                       level, window);
  while (count) {
    const int n = std::min(count, window);
    ARROW_RETURN_NOT_OK(out.Reserve(capacity));
    parquet::LevelEncoder encoder;
    encoder.Init(parquet::Encoding::RLE, level, n,
                 out.mutable_data() + out.length(), capacity);
    if (encoder.Encode(n, levels.data()) != n)
      return arrow::Status::Invalid("Incomplete forward level stream");
    out.UnsafeAdvance(encoder.len());
    levels[0] = level;
    count -= n;
  }
  auto size = arrow::bit_util::ToLittleEndian(
      static_cast<uint32_t>(out.length() - prefix - sizeof(uint32_t)));
  std::memcpy(out.mutable_data() + prefix, &size, sizeof(size));
  return arrow::Status::OK();
}

// A value larger than the group target is indivisible. Give the plain
// encoder the complete physical span once, so additional level windows
// cannot force it (or the reader) to grow an already oversized buffer.
arrow::Result<int64_t> write_wide_page(parquet::PageWriter &pager,
                                       const parquet::ColumnDescriptor &desc,
                                       std::shared_ptr<arrow::Array> values) {
  auto *pool = parquet_memory_pool();
  const auto count = values->length();
  if (values->null_count() || count > std::numeric_limits<int32_t>::max())
    return arrow::Status::Invalid("Invalid wide forward cell");
  auto encoder = parquet::MakeEncoder(
      desc.physical_type(), parquet::Encoding::PLAIN, false, &desc, pool);
  encoder->Put(*values);
  values.reset();  // Only private replay can release the backing here.
  auto payload = encoder->FlushValues();
  arrow::BufferBuilder levels(pool);
  ARROW_RETURN_NOT_OK(
      append_levels(levels, desc.max_repetition_level(), count, true));
  ARROW_RETURN_NOT_OK(
      append_levels(levels, desc.max_definition_level(), count, false));
  if (payload->size() + levels.length() > std::numeric_limits<int32_t>::max())
    return arrow::Status::CapacityError(
        "Forward page exceeds Parquet size limit");
  if (levels.length()) {
    ARROW_ASSIGN_OR_RAISE(auto prefix, levels.Finish());
    ARROW_ASSIGN_OR_RAISE(payload,
                          arrow::ConcatenateBuffers({prefix, payload}, pool));
  }
  parquet::DataPageV1 page(payload, count, parquet::Encoding::PLAIN,
                           parquet::Encoding::RLE, parquet::Encoding::RLE,
                           payload->size());
  auto written = pager.WriteDataPage(page);
  pager.Close(false, false);
  return written;
}

// Forward schema fields have one primitive leaf, optionally repeated.
// Limit the level window even within one row. A continuing list starts
// with repetition level one, regardless of page or window boundaries.
arrow::Status write_column(parquet::ColumnWriter &writer,
                           const arrow::Array &column,
                           parquet::ArrowWriteContext &ctx) {
  const auto *desc = writer.descr();
  const int16_t present = desc->max_definition_level();
  if (!present)
    return writer.WriteArrow(nullptr, nullptr, column.length(), column, &ctx,
                             false);
  const auto *list = dynamic_cast<const arrow::ListArray *>(&column);
  if (desc->max_repetition_level() != (list ? 1 : 0))
    return arrow::Status::Invalid("Unsupported forward nesting");
  const auto &values = list ? *list->values() : column;
  const auto capacity = std::min<int64_t>(
      kWindow, list ? column.length() + values.length() : column.length());
  ailego::BudgetedVector<int16_t> def(capacity), rep(list ? capacity : 0);
  int64_t levels = 0, count = 0;
  int64_t offset = list ? list->value_offset(0) : 0;
  for (int64_t row = 0; row < column.length(); ++row) {
    // Empty and null lists emit one level without consuming a child value.
    // A null scalar still occupies one slot in the Arrow array.
    const int64_t length = list ? list->value_length(row) : 1;
    const int64_t slots = std::max<int64_t>(1, length);
    const int16_t level =
        column.IsNull(row) ? 0 : (length ? present : present - 2);
    for (int64_t pos = 0; pos < slots;) {
      const auto n = std::min(slots - pos, capacity - levels);
      std::fill_n(def.data() + levels, n, level);
      if (list) {
        std::fill_n(rep.data() + levels, n, 1);
        if (pos == 0) rep[levels] = 0;
      }
      pos += n;
      if (length) count += n;
      levels += n;
      if (levels == capacity || row + 1 == column.length()) {
        auto slice = values.Slice(offset, count);
        ARROW_RETURN_NOT_OK(writer.WriteArrow(def.data(),
                                              list ? rep.data() : nullptr,
                                              levels, *slice, &ctx, true));
        offset += count;
        levels = count = 0;
      }
    }
  }
  return arrow::Status::OK();
}

// Admission and encoding must split the same physical slices. Counting
// one group per slice is conservative when adjacent slices coalesce.
template <class Visit>
arrow::Status visit_slices(RecordBatchPtr batch, int64_t target,
                           const Visit &visit) {
  if (!batch->num_rows()) return arrow::Status::OK();
  ARROW_ASSIGN_OR_RAISE(auto size, arrow::util::ReferencedBufferSize(*batch));
  // Keep splitting until the group fits or a single row remains. Release
  // the parent before encoding the final slice of a private replay batch.
  if (size > target && batch->num_rows() > 1) {
    const auto split = batch->num_rows() / 2;
    ARROW_RETURN_NOT_OK(visit_slices(batch->Slice(0, split), target, visit));
    auto tail = batch->Slice(split);
    batch.reset();
    return visit_slices(std::move(tail), target, visit);
  }
  return visit(std::move(batch), size);
}
}  // namespace

ParquetEncoder::ParquetEncoder()
    : target(ParquetWriteOptions::target_bytes()) {}

arrow::Status ParquetEncoder::open(
    std::shared_ptr<arrow::io::OutputStream> sink,
    const arrow::Schema &schema) {
  regular = ParquetWriteOptions::properties();
  ARROW_RETURN_NOT_OK(
      parquet::arrow::ToParquetSchema(&schema, *regular, &descr));
  if (descr->num_columns() != schema.num_fields())
    return arrow::Status::Invalid("Expected one leaf per forward field");
  for (int i = 0; i < schema.num_fields(); ++i) {
    const auto &field = schema.field(i);
    if (field->type()->id() != arrow::Type::LIST) continue;
    // Empty lists use present - 2. A nullable list with required elements
    // has the same levels as a required list with nullable elements, but
    // level zero denotes a null list in the former.
    const auto &list = static_cast<const arrow::ListType &>(*field->type());
    const auto *desc = descr->Column(i);
    if (!list.value_field()->nullable() ||
        desc->max_definition_level() != (field->nullable() ? 3 : 2) ||
        desc->max_repetition_level() != 1) {
      return arrow::Status::Invalid(
          "Unsupported forward list schema for field ", field->name());
    }
  }
  PARQUET_CATCH_NOT_OK(
      metadata = parquet::FileMetaDataBuilder::Make(descr.get(), regular));
  out = std::move(sink);
  return out->Write(parquet::kParquetMagic, sizeof(parquet::kParquetMagic));
}

// Prune ranges by the buffers they reference. A long run of small values
// still streams into regular pages, even when it spans many level windows.
arrow::Result<bool> ParquetEncoder::has_wide_value(
    const arrow::Array &values) const {
  if (!values.length()) return false;
  ARROW_ASSIGN_OR_RAISE(auto bytes, arrow::util::ReferencedBufferSize(values));
  if (bytes <= target) return false;
  if (values.length() == 1) return true;
  const auto mid = values.length() / 2;
  ARROW_ASSIGN_OR_RAISE(auto found, has_wide_value(*values.Slice(0, mid)));
  if (found) return true;
  return has_wide_value(*values.Slice(mid));
}

arrow::Result<size_t> ParquetEncoder::group_bound(const RecordBatchPtr &batch) {
  size_t count = 0;
  ARROW_RETURN_NOT_OK(visit_slices(batch, ParquetWriteOptions::target_bytes(),
                                   [&](const RecordBatchPtr &, int64_t) {
                                     ++count;
                                     return arrow::Status::OK();
                                   }));
  return count;
}

arrow::Status ParquetEncoder::write(RecordBatchPtr batch) {
  return visit_slices(std::move(batch), target,
                      [this](RecordBatchPtr piece, int64_t size) {
                        return write_slice(std::move(piece), size);
                      });
}

arrow::Status ParquetEncoder::write_slice(RecordBatchPtr batch, int64_t size) {
  if (rows && (rows + batch->num_rows() > ParquetWriteOptions::kMaxRows ||
               buffered + size > target))
    ARROW_RETURN_NOT_OK(finish_group());
  chunks.emplace_back(batch->columns().begin(), batch->columns().end());
  rows += batch->num_rows();
  buffered += size;
  batch.reset();
  if (buffered >= target || rows >= ParquetWriteOptions::kMaxRows)
    return finish_group();
  return arrow::Status::OK();
}

arrow::Status ParquetEncoder::finish_group() {
  if (!rows) return arrow::Status::OK();
  BEGIN_PARQUET_CATCH_EXCEPTIONS
  auto *group = metadata->AppendRowGroup();
  int64_t bytes = 0;
  for (int i = 0; i < descr->num_columns(); ++i) {
    auto *chunk = group->NextColumnChunk();
    auto pager = parquet::PageWriter::Open(
        out, regular->compression(descr->Column(i)->path()), chunk, -1, -1,
        regular->memory_pool());
    if (rows == 1 && buffered > target) {
      auto &cell = chunks.front()[i];
      const auto *list = dynamic_cast<const arrow::ListArray *>(cell.get());
      auto values = list ? list->value_slice(0) : cell;
      ARROW_ASSIGN_OR_RAISE(auto wide, has_wide_value(*values));
      if (wide) {
        cell.reset();
        ARROW_ASSIGN_OR_RAISE(
            auto written,
            write_wide_page(*pager, *descr->Column(i), std::move(values)));
        bytes += written;
        continue;
      }
    }
    auto writer =
        parquet::ColumnWriter::Make(chunk, std::move(pager), regular.get());
    auto arrow_props = parquet::default_arrow_writer_properties();
    parquet::ArrowWriteContext ctx(regular->memory_pool(), arrow_props.get());
    for (auto &columns : chunks) {
      ARROW_RETURN_NOT_OK(write_column(*writer, *columns[i], ctx));
      columns[i].reset();
    }
    if (writer->rows_written() != rows)
      return arrow::Status::Invalid("Forward column row count mismatch");
    bytes += writer->Close();
  }
  group->set_num_rows(rows);
  group->Finish(bytes);
  chunks.clear();
  rows = buffered = 0;
  END_PARQUET_CATCH_EXCEPTIONS
  return arrow::Status::OK();
}

arrow::Status ParquetEncoder::close() {
  ARROW_RETURN_NOT_OK(finish_group());
  PARQUET_CATCH_NOT_OK(
      parquet::WriteFileMetaData(*metadata->Finish(), out.get()));
  return out->Close();
}

// The trial discards data pages but retains the actual footer. Read it
// through the same managed admission path used to publish a checkpoint.
// Footer parsing never dereferences the column offsets.
arrow::Status ParquetEncoder::check_close() {
  ARROW_RETURN_NOT_OK(finish_group());
  ARROW_ASSIGN_OR_RAISE(auto footer, arrow::io::BufferOutputStream::Create(
                                         4096, regular->memory_pool()));
  out = footer;
  ARROW_RETURN_NOT_OK(
      out->Write(parquet::kParquetMagic, sizeof(parquet::kParquetMagic)));
  ARROW_RETURN_NOT_OK(close());
  ARROW_ASSIGN_OR_RAISE(auto buffer, footer->Finish());
  return read_managed_parquet_footer(
             std::make_shared<arrow::io::BufferReader>(buffer))
      .status();
}

}  // namespace zvec::detail
