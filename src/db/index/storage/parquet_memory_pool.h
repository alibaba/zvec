// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>
#include <arrow/result.h>

namespace arrow {
class MemoryPool;
namespace io {
class RandomAccessFile;
}
}  // namespace arrow

namespace parquet {
class FileMetaData;
namespace arrow {
class FileReader;
}
}  // namespace parquet

namespace zvec::detail {

// Shared by footer admission and the buffered writer's flush estimate.
inline constexpr size_t kParquetFooterOverhead = 8 << 10;
inline constexpr size_t kParquetThriftExpansion = 4;

// Arrow buffers can outlive the reader and its cache entry.
arrow::MemoryPool *parquet_memory_pool();

// Same budgeted backing and accounting as parquet_memory_pool(), but refuses
// immediately instead of evicting cached Parquet columns/footers. Used for
// speculative warm-cache copies when the caller can fall back to direct
// zero-copy doc materialization without destroying cache residency.
arrow::MemoryPool *parquet_non_evicting_memory_pool();

// Best-effort synchronous eviction in bounded passes until `needed` bytes are
// available or a pass makes no progress. Callers remain responsible for the
// real allocation and RSS admission check.
void reclaim_parquet_budget(size_t needed);

// Tracks the exact byte count refused by parquet_memory_pool() on the current
// thread so callers can distinguish unrecoverable builder growth from decode
// batch contention without type-specific size estimates.
void clear_last_parquet_allocation_failure() noexcept;
size_t last_parquet_allocation_failure_bytes() noexcept;

// Returns the fixed footer budget requirement attached via Arrow StatusDetail
// when `status` originated from a Parquet footer budget refusal; returns 0
// otherwise. Automatically propagates across concurrent waiters sharing a
// FooterCache load.
size_t parquet_footer_refusal_bytes(const arrow::Status &status) noexcept;

arrow::Result<std::shared_ptr<parquet::FileMetaData>>
read_managed_parquet_footer(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    size_t *charged_bytes = nullptr);

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>>
open_managed_parquet_reader(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    std::shared_ptr<parquet::FileMetaData> metadata = {});

}  // namespace zvec::detail
