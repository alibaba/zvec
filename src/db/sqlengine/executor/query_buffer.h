// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec::sqlengine {

// Scratch storage passed to APIs that require a standard vector. Reserve before
// writing so growth accounts for both the old and the replacement allocation.
template <typename T>
struct QueryBuffer {
  explicit QueryBuffer(bool buffered) : buffered_(buffered) {}

  void reserve(size_t count) {
    if (buffered_) {
      ailego::ReserveVectorCapacity(values, memory_, count);
    } else {
      values.reserve(count);
    }
  }

  void prepare_append(size_t count) {
    if (!buffered_ || count <= values.capacity() - values.size()) return;
    if (count > values.max_size() - values.size()) throw std::bad_alloc();
    const auto cap = values.capacity();
    reserve(std::max(values.size() + count,
                     cap <= values.max_size() / 2 ? cap * 2 : cap));
  }

  void release() {
    std::vector<T>().swap(values);
    memory_.retain_at_most(0);
  }

 private:
  bool buffered_;
  ailego::MemoryReservation memory_;

 public:
  std::vector<T> values;
};

}  // namespace zvec::sqlengine
