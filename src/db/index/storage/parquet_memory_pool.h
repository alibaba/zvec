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

// Arrow buffers can outlive the reader and its cache entry.
arrow::MemoryPool *parquet_memory_pool();

// Tracks the exact byte count refused by parquet_memory_pool() on the current
// thread so callers can distinguish unrecoverable builder growth from decode
// batch contention without type-specific size estimates.
void clear_last_parquet_allocation_failure() noexcept;
size_t last_parquet_allocation_failure_bytes() noexcept;

arrow::Result<std::shared_ptr<parquet::FileMetaData>>
read_managed_parquet_footer(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    size_t *charged_bytes = nullptr);

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>>
open_managed_parquet_reader(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    std::shared_ptr<parquet::FileMetaData> metadata = {});

}  // namespace zvec::detail
