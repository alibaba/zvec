// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <parquet/properties.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "parquet_memory_pool.h"

namespace zvec::detail {

// Shared by buffered checkpoints, WAL recovery and Arrow's batch writer.
struct ParquetWriteOptions {
  static constexpr int64_t kMaxRows = 8192;
  static constexpr size_t kPageBytes = 64 << 10;
  static size_t target_bytes() {
    constexpr size_t kMaxGroupBytes = 4 << 20;
    const auto capacity = ailego::MemoryLimitPool::get_instance().capacity();
    if (!capacity) return kMaxGroupBytes;
    return std::max(kPageBytes, std::min(kMaxGroupBytes, capacity / 16));
  }

  static std::shared_ptr<parquet::WriterProperties> properties() {
    parquet::WriterProperties::Builder properties;
    properties.memory_pool(parquet_memory_pool());
    // Arrow 21's dictionary memo table only DCHECKs its initial allocation.
    // A budget refusal can leave it invalid until WriteDictionaryPage at close.
    properties.disable_dictionary();
    // Plain pages can be much larger for repeated values. Parquet checks
    // the page target between write batches, so limit both for streaming reads.
    properties.data_pagesize(kPageBytes);
    properties.write_batch_size(32);
    // Forward reads use row groups and their statistics. Skip unused page
    // indexes whose metadata would accumulate outside Arrow's pool.
    properties.disable_write_page_index();
    return properties.build();
  }
};

}  // namespace zvec::detail
