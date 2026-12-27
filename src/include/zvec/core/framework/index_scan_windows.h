// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

namespace zvec::core {

// Optional hint for immutable segments scanned in fixed-size windows. Offsets
// are segment-relative. Clones inherit the hint; registration reads no data.
class IndexScanWindows {
 public:
  virtual ~IndexScanWindows() = default;
  virtual void hint_scan_windows(size_t offset, size_t bytes,
                                 size_t window) = 0;
};

}  // namespace zvec::core
