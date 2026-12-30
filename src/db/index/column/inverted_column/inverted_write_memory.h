// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <limits>
#include <string>
#include <zvec/ailego/buffer/memory_reservation.h>

namespace zvec::detail {

// Estimate the peak temporary storage for a single indexed field. Each
// WriteBatch entry carries lengths, a column family, the key and a doc ID.
// Allow for growth of the batch, one encoded key and the source conversion.
// The RocksDB block cache and memtables have their own lifetime and policy.
inline size_t InvertedWriteBytes(size_t count, size_t payload,
                                 bool materialize_list = false) {
  constexpr auto limit = std::numeric_limits<size_t>::max();
  const size_t per_term = 2 * 32 + (materialize_list ? sizeof(std::string) : 0);
  if (count > limit / per_term) throw std::bad_alloc();
  const size_t entries = count * per_term;
  if (payload > (limit - entries) / 4) throw std::bad_alloc();
  return entries + 4 * payload;
}

}  // namespace zvec::detail
