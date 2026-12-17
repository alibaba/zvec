// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <new>
#include <stdexcept>
#include "db/common/status_helper.h"

namespace zvec::segment_detail {

// Reserve the entire batch before publication. Grow geometrically even for
// small batches, without overflowing either addition or multiplication.
template <typename Vector>
Status ReserveForAppendN(Vector &items, size_t count) try {
  const auto maximum = items.max_size();
  if (count > maximum - items.size()) return ResourceExhausted();
  const auto needed = items.size() + count;
  if (needed <= items.capacity()) return Status::OK();
  size_t next = items.capacity() ? items.capacity() : 1;
  while (next < needed) next = next > maximum / 2 ? maximum : next * 2;
  items.reserve(next);
  return Status::OK();
} catch (const std::bad_alloc &) {
  return ResourceExhausted();
} catch (const std::length_error &) {
  return ResourceExhausted();
}

template <typename Vector>
Status ReserveForAppend(Vector &items) {
  return ReserveForAppendN(items, 1);
}

}  // namespace zvec::segment_detail
