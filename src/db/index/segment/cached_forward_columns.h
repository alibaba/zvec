// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <optional>
#include <arrow/chunked_array.h>
#include "db/index/storage/parquet_buffer_pool.h"

namespace zvec {

// Short synchronous reads only. Keep the existing cache charge alive for
// every borrowed array, without exposing shared ownership of its buffers.
class CachedForwardColumns {
 public:
  static constexpr size_t kMaxColumns = 4;
  CachedForwardColumns() = default;
  CachedForwardColumns(const CachedForwardColumns &) = delete;
  CachedForwardColumns &operator=(const CachedForwardColumns &) = delete;

  const arrow::Array &column(size_t i) const {
    return *pins_[i]->borrowed_data()->chunk(0);
  }

 private:
  friend class SegmentImpl;
  std::array<std::optional<ParquetBufferContextHandle>, kMaxColumns> pins_;
};

}  // namespace zvec
