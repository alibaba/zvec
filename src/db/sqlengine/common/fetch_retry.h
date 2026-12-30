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

#include <cstddef>
#include <arrow/status.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/storage/parquet_memory_pool.h"

namespace zvec::sqlengine {

// Returns true when a failed multi-row Segment::fetch() should be retried with
// a halved batch size. Handles both Arrow offset-limit CapacityError and
// Parquet memory-pool OutOfMemory while immediately preserving the error on
// single-row fetches or fixed Parquet footer budget refusals that still cannot
// fit after reclaiming evictable entries.
inline bool should_retry_multirow_fetch(const arrow::Status &status,
                                        size_t count) {
  if (count <= 1) {
    return false;
  }
  if (status.IsCapacityError()) {
    return true;
  }
  if (!status.IsOutOfMemory()) {
    return false;
  }
  const size_t footer_bytes = detail::parquet_footer_refusal_bytes(status);
  if (footer_bytes > 0) {
    // The failed batch's staging buffers have already been released. If even
    // after reclaiming evictable entries the fixed footer charge cannot fit,
    // halving the batch size cannot help.
    detail::reclaim_parquet_budget(footer_bytes);
    if (ailego::MemoryLimitPool::get_instance().available() < footer_bytes) {
      return false;
    }
  }
  return true;
}

}  // namespace zvec::sqlengine
