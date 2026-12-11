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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <arrow/array.h>
#include <arrow/chunked_array.h>
#include <arrow/result.h>
#include <arrow/table.h>
#include <arrow/type.h>
#include "db/common/arrow_chunk_span.h"

namespace zvec::row_interpreter {

// An Arrow column bound for row-by-row access.
//
// The binding retains the column's buffers through `data()`. Regular chunk
// layouts use direct lookup. Irregular layouts search the chunk ends,
// narrowed by a bucket table when available. The binding is immutable
// and safe to share across threads and predicates.
class ColumnBinding final {
 public:
  using Ptr = std::shared_ptr<const ColumnBinding>;

  // How evaluators read the column.
  enum class Layout {
    kFixedWidth,   // spans: byte_width() bytes per row
    kBitmap,       // spans: one bit per row (boolean)
    kBinary,       // spans: int32 offsets + bytes
    kLargeBinary,  // spans: int64 offsets + bytes
    kList,         // arrays(): arrow::ListArray chunks
    kLargeList,    // arrays(): arrow::LargeListArray chunks
    kRowNumber,    // virtual uint64 column: value == row, never NULL
    kOpaque,       // other types: arrays() only
  };

  using Span = ArrowChunkSpan;

  // Immutable metadata prepared by an Arrow column owner. Each end is the
  // exclusive cumulative end of a non-empty chunk, in the order of arrays.
  // A positive stride is the size of every chunk except a possibly shorter
  // last chunk. Optional bucket b identifies the chunk containing row
  // b << bucket_shift; the final sentinel identifies the last chunk.
  struct BorrowedLayout {
    std::shared_ptr<const void> owner;
    const std::vector<const arrow::Array *> *arrays = nullptr;
    const std::vector<int64_t> *ends = nullptr;
    int64_t stride = 0;
    const std::vector<uint32_t> *buckets = nullptr;
    int bucket_shift = 0;
    const std::vector<Span> *spans = nullptr;
    bool cpu_accessible = true;
  };

  // Bind trusted metadata in constant time. The owner must keep all vectors
  // and span buffers immutable and alive. The caller guarantees that they
  // describe data and that the Arrow chunks have been validated. CPU access
  // requires naturally aligned, readable buffers, including children and
  // dictionaries. Use Make() for arbitrary Arrow input.
  static arrow::Result<Ptr> Bind(std::shared_ptr<arrow::Field> field,
                                 std::shared_ptr<arrow::ChunkedArray> data,
                                 BorrowedLayout layout);

  // `data` must have `field`'s type. Validate() runs on it; pass
  // `validate_full` for untrusted data so offsets are range-checked too.
  static arrow::Result<Ptr> Make(std::shared_ptr<arrow::Field> field,
                                 std::shared_ptr<arrow::ChunkedArray> data,
                                 bool validate_full = false);
  // A virtual uint64 column of `length` rows whose value is the row number.
  static arrow::Result<Ptr> MakeRowNumberChecked(
      std::shared_ptr<arrow::Field> field, int64_t length);
  // Returns nullptr on construction failure.
  static Ptr MakeRowNumber(std::shared_ptr<arrow::Field> field, int64_t length);

  const std::shared_ptr<arrow::Field> &field() const {
    return field_;
  }
  const std::shared_ptr<arrow::DataType> &type() const {
    return field_->type();
  }
  // Owner of every buffer; null for row-number columns.
  const std::shared_ptr<arrow::ChunkedArray> &data() const {
    return data_;
  }
  int64_t length() const {
    return length_;
  }
  Layout layout() const {
    return layout_;
  }
  int byte_width() const {
    return byte_width_;
  }
  bool cpu_accessible() const {
    return cpu_accessible_;
  }
  // Available on the fixed-width, bitmap and binary layouts.
  const std::vector<Span> &spans() const {
    static const std::vector<Span> empty;
    return chunks_.spans ? *chunks_.spans : empty;
  }
  const std::vector<const arrow::Array *> &arrays() const {
    return *chunks_.arrays;
  }
  const std::vector<int64_t> &chunk_ends() const {
    return *chunks_.ends;
  }
  bool shares_chunk_layout(const ColumnBinding &other) const {
    if (chunks_.ends == other.chunks_.ends) return true;
    if (borrowed_ && other.borrowed_) return false;
    return chunk_ends() == other.chunk_ends();
  }
  // Rows per chunk when all chunks but the last have this many; else 0.
  int64_t stride() const {
    return chunks_.stride;
  }

  // Resolve a valid physical row to its chunk and local offset together.
  // A single chunk or a power-of-two stride uses a precomputed shift and mask.
  size_t locate(int64_t row, int64_t *local) const {
    if (stride_shift_ >= 0) {
      *local = row & local_mask_;
      return static_cast<size_t>(row >> stride_shift_);
    }
    if (chunks_.stride > 0) {
      *local = row % chunks_.stride;
      return static_cast<size_t>(row / chunks_.stride);
    }
    const size_t chunk = irregular_chunk(row);
    *local = row - (chunk ? end_rows_[chunk - 1] : 0);
    return chunk;
  }

  // Chunk holding a physical row in [0, length()).
  size_t chunk_index(int64_t row) const {
    int64_t local;
    return locate(row, &local);
  }
  // First row of a chunk returned by chunk_index().
  int64_t chunk_begin(size_t chunk) const {
    if (chunks_.stride > 0) return static_cast<int64_t>(chunk) * chunks_.stride;
    return chunk == 0 ? 0 : end_rows_[chunk - 1];
  }

 private:
  ColumnBinding();
  void set_layout(BorrowedLayout layout);

  size_t irregular_chunk(int64_t row) const {
    if (bucket_chunks_) {
      const size_t bucket = static_cast<size_t>(row >> chunks_.bucket_shift);
      size_t chunk = bucket_chunks_[bucket];
      chunk += static_cast<size_t>(row >= end_rows_[chunk]);
      if (row >= end_rows_[chunk]) {
        const size_t last = bucket_chunks_[bucket + 1];
        chunk = static_cast<size_t>(
            std::upper_bound(end_rows_ + chunk, end_rows_ + last + 1, row) -
            end_rows_);
      }
      return chunk;
    }
    const auto &ends = *chunks_.ends;
    return static_cast<size_t>(std::upper_bound(ends.begin(), ends.end(), row) -
                               ends.begin());
  }

  std::shared_ptr<arrow::Field> field_;
  std::shared_ptr<arrow::ChunkedArray> data_;
  int64_t length_ = 0;
  Layout layout_ = Layout::kOpaque;
  int byte_width_ = 0;
  bool cpu_accessible_ = true;
  BorrowedLayout chunks_;
  const int64_t *end_rows_ = nullptr;
  const uint32_t *bucket_chunks_ = nullptr;
  bool borrowed_ = false;
  int stride_shift_ = -1;
  int64_t local_mask_ = 0;
};

// Equally long columns under one schema. Composing one from shared
// ColumnBinding objects copies no data, so callers can cache columns and build
// a TableBinding per projection. The projection schema supplies the field
// names.
class TableBinding final {
 public:
  using Ptr = std::shared_ptr<const TableBinding>;

  static arrow::Result<Ptr> Make(const std::shared_ptr<arrow::Table> &table,
                                 bool validate_full = false);
  static arrow::Result<Ptr> Make(
      std::shared_ptr<arrow::Schema> schema, int64_t num_rows,
      const std::vector<ColumnBinding::Ptr> &columns);
  static arrow::Result<Ptr> Make(std::shared_ptr<arrow::Schema> schema,
                                 int64_t num_rows,
                                 std::vector<ColumnBinding::Ptr> &&columns);

  const std::shared_ptr<arrow::Schema> &schema() const {
    return schema_;
  }
  int64_t num_rows() const {
    return num_rows_;
  }
  int num_columns() const {
    return static_cast<int>(columns_.size());
  }
  const ColumnBinding::Ptr &column(int i) const {
    return columns_[static_cast<size_t>(i)];
  }

 private:
  TableBinding(std::shared_ptr<arrow::Schema> schema, int64_t num_rows,
               std::vector<ColumnBinding::Ptr> columns)
      : schema_(std::move(schema)),
        num_rows_(num_rows),
        columns_(std::move(columns)) {}

  std::shared_ptr<arrow::Schema> schema_;
  int64_t num_rows_;
  std::vector<ColumnBinding::Ptr> columns_;
};

}  // namespace zvec::row_interpreter
