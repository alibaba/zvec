// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec {

// Keep admission and storage together across segment, block and index calls.
// The index interface requires a standard vector.
struct QueryKeys {
  QueryKeys(size_t count, bool buffered) : budgeted(buffered) {
    if (budgeted) {
      ailego::ReserveVectorCapacity(ids, memory, count);
    } else {
      ids.reserve(count);
    }
  }

  bool budgeted;
  ailego::MemoryReservation memory;
  std::vector<uint64_t> ids;
};

}  // namespace zvec
