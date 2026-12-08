// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <arrow/api.h>
#include "db/common/constants.h"
#include "db/index/column/common/index_results.h"
#include "db/index/column/fts_column/fts_index_results.h"

namespace zvec::sqlengine {

inline std::shared_ptr<arrow::Schema> MakeRankBatchSchema() {
  return arrow::schema({arrow::field(LOCAL_ROW_ID, arrow::int32()),
                        arrow::field(FIELD_SCORE, arrow::float32())});
}

namespace detail {

template <typename FillFn>
inline arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeRankBatchImpl(
    size_t max_rows, const std::shared_ptr<arrow::Schema> &schema,
    arrow::MemoryPool *pool, FillFn &&fill) {
  static_assert(sizeof(int32_t) == sizeof(float));
  if (max_rows == 0) return arrow::Status::Invalid("Empty rank batch");
  if (max_rows > (std::numeric_limits<int64_t>::max() / 2 - 63) / sizeof(float))
    return arrow::Status::OutOfMemory("Rank batch size overflow");
  const int64_t cap_bytes = static_cast<int64_t>(max_rows) * sizeof(float);
  const int64_t stride = (cap_bytes + 63) & ~int64_t{63};
  ARROW_ASSIGN_OR_RAISE(auto allocation,
                        arrow::AllocateBuffer(2 * stride, pool));
  std::shared_ptr<arrow::Buffer> backing = std::move(allocation);
  auto *rows = reinterpret_cast<int32_t *>(backing->mutable_data());
  auto *scores = reinterpret_cast<float *>(backing->mutable_data() + stride);
  ARROW_ASSIGN_OR_RAISE(const size_t written, fill(rows, scores));
  if (written == 0) return arrow::Status::Invalid("Empty rank batch");
  const int64_t bytes = static_cast<int64_t>(written) * sizeof(float);
  std::memset(backing->mutable_data() + bytes, 0, stride - bytes);
  std::memset(backing->mutable_data() + stride + bytes, 0, stride - bytes);
  return arrow::RecordBatch::Make(
      schema, written,
      {std::make_shared<arrow::Int32Array>(
           written, arrow::SliceBuffer(backing, 0, bytes), nullptr, 0),
       std::make_shared<arrow::FloatArray>(
           written, arrow::SliceBuffer(backing, stride, bytes), nullptr, 0)});
}

}  // namespace detail

// Rank-only recall output has no nulls. Share one backing allocation
// between rows and scores instead of growing two builders and null bitmaps.
// Each slice retains the backing, including after the producing node dies.
inline arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeRankBatch(
    const FtsIndexResults &results, size_t offset, size_t max_rows,
    const std::shared_ptr<arrow::Schema> &schema, arrow::MemoryPool *pool) {
  if (offset >= results.count() || max_rows == 0)
    return arrow::Status::Invalid("Empty rank batch");
  const size_t count = std::min(max_rows, results.count() - offset);
  return detail::MakeRankBatchImpl(
      count, schema, pool,
      [&](int32_t *rows, float *scores) -> arrow::Result<size_t> {
        for (size_t i = 0; i < count; ++i) {
          const auto &result = results.results()[offset + i];
          if (result.doc_id >
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            return arrow::Status::Invalid("Local row ID overflow");
          rows[i] = static_cast<int32_t>(result.doc_id);
          scores[i] = result.score;
        }
        return count;
      });
}

inline arrow::Result<std::shared_ptr<arrow::RecordBatch>> MakeRankBatch(
    IndexResults::Iterator &iter, size_t max_rows,
    const std::shared_ptr<arrow::Schema> &schema, arrow::MemoryPool *pool) {
  if (!iter.valid() || max_rows == 0)
    return arrow::Status::Invalid("Empty rank batch");
  return detail::MakeRankBatchImpl(
      max_rows, schema, pool,
      [&](int32_t *rows, float *scores) -> arrow::Result<size_t> {
        size_t written = 0;
        for (; iter.valid() && written < max_rows; ++written, iter.next()) {
          const auto doc_id = iter.doc_id();
          if (doc_id >
              static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
            return arrow::Status::Invalid("Local row ID overflow");
          rows[written] = static_cast<int32_t>(doc_id);
          scores[written] = iter.score();
        }
        return written;
      });
}

}  // namespace zvec::sqlengine
