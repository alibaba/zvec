// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <zvec/ailego/buffer/vector_page_table.h>

namespace zvec::core {

// Optional internal capability. Only immutable, cache-enabled segments may
// expose file pages. Offsets are relative to Segment::data_offset().
class ResidentPageSource {
 public:
  virtual ~ResidentPageSource() = default;
  virtual ailego::VecBufferPoolHandle::Pointer read_only_pages() const = 0;
};

}  // namespace zvec::core
