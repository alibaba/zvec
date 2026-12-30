// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <new>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec {

// Keep admission and storage together across segment, block and index calls.
// The index interface requires a standard vector.
struct QueryKeys {
  enum class Admission { kRequired, kOptional };

  QueryKeys(size_t count, bool buffered,
            Admission admission = Admission::kRequired)
      : budgeted(buffered) {
    if (!budgeted) {
      ids.reserve(count);
    } else if (admission == Admission::kRequired) {
      ailego::ReserveVectorCapacity(ids, memory, count);
    } else {
      // A bitmap fallback is cheaper than waiting for memory reclamation.
      if (count > ids.max_size()) throw std::bad_alloc();
      memory.add_for_allocation<false>(count * sizeof(uint64_t),
                                       [&] { ids.reserve(count); });
      if (ids.capacity() > count) {
        memory.add_for_allocation<false>(
            (ids.capacity() - count) * sizeof(uint64_t), [] {});
      }
    }
  }

  bool budgeted;
  ailego::MemoryReservation memory;
  std::vector<uint64_t> ids;
};

}  // namespace zvec
