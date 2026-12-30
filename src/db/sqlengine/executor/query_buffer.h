// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "db/index/segment/segment.h"

namespace zvec::sqlengine {

inline bool any_buffered_segment(const std::vector<Segment::Ptr> &segments) {
  return std::any_of(segments.begin(), segments.end(), [](const auto &seg) {
    return seg && seg->uses_buffer_storage();
  });
}

// Only explicit workspace allocation failures change the ranked executor's
// error contract. An unrelated exception from a fetch still propagates.
struct QueryBufferAllocationError final : std::bad_alloc {};

// Scratch storage passed to APIs that require a standard vector. Reserve before
// writing so growth accounts for both the old and the replacement allocation.
template <typename T>
struct QueryBuffer {
  explicit QueryBuffer(bool buffered) : buffered_(buffered) {}

  QueryBuffer(bool buffered, size_t count) : QueryBuffer(buffered) {
    resize(count);
  }

  void resize(size_t count) {
    reserve(count);
    values.resize(count);
  }

  void reserve(size_t count) try {
    if (buffered_) {
      ailego::ReserveVectorCapacity(values, memory_, count);
    } else {
      values.reserve(count);
    }
  } catch (const std::bad_alloc &) {
    throw QueryBufferAllocationError();
  }

  void prepare_append(size_t count) {
    if (!buffered_ || count <= values.capacity() - values.size()) return;
    if (count > values.max_size() - values.size())
      throw QueryBufferAllocationError();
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
