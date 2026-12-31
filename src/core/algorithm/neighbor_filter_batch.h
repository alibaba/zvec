// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <zvec/core/framework/index_filter.h>

namespace zvec::core {

// Save neighbor positions so heap updates can replay the original order.
struct NeighborFilterBatch {
  static constexpr uint32_t kSize = 64;
  uint32_t positions[kSize];
  uint64_t keys[kSize];
  uint8_t excluded[kSize];

  void filter(const IndexFilter &predicate, uint32_t count) {
    if (count > 1) {
      predicate.filter_batch(keys, count, excluded);
    } else if (count == 1) {
      excluded[0] = predicate(keys[0]);
    }
  }

  // Group expansion visits consecutive neighbors without a distance gate.
  // Precondition: callers must invoke this sequentially for i = 0, 1, ...,
  // size - 1 (stopping early on break is allowed) within each neighbor list,
  // because each chunk is evaluated when i % kSize == 0.
  template <typename KeyAt>
  bool group_excluded(const IndexFilter &predicate, uint32_t i, uint32_t size,
                      KeyAt key_at) {
    if (!predicate.has_batch()) {
      return predicate.is_valid() && predicate(key_at(i));
    }
    const uint32_t slot = i % kSize;
    if (slot == 0) {
      const uint32_t n = std::min(kSize, size - i);
      for (uint32_t j = 0; j < n; ++j) {
        keys[j] = key_at(i + j);
      }
      predicate.filter_batch(keys, n, excluded);
    }
    return excluded[slot];
  }
};

}  // namespace zvec::core
