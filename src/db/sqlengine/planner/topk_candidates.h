// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include <zvec/ailego/container/heap.h>

namespace zvec::sqlengine {

struct RankedDoc {
  size_t segment;
  uint64_t ordinal;
  int32_t row;
  float score;
};

// Only compact row references survive global selection. The query workspace is
// bounded by topk; no result batches or payloads are retained.
class TopKCandidates {
 public:
  struct Better {
    bool descending;
    bool operator()(const RankedDoc &a, const RankedDoc &b) const {
      const bool a_nan = std::isnan(a.score), b_nan = std::isnan(b.score);
      // Match Arrow's default AtEnd placement for NaNs in either direction.
      if (a_nan != b_nan) return !a_nan;
      if (!a_nan && a.score != b.score)
        return descending ? a.score > b.score : a.score < b.score;
      // Stable ties follow SegmentNode's reverse segment traversal, independent
      // of the order in which concurrent segment searches finish.
      if (a.segment != b.segment) return a.segment > b.segment;
      return a.ordinal < b.ordinal;
    }
  };

  TopKCandidates(size_t limit, bool descending)
      : heap_(limit, Better{descending}) {}

  void offer(RankedDoc candidate) {
    heap_.push(std::move(candidate));
  }

  void finish() {
    heap_.sort();
  }

  const std::vector<RankedDoc> &rows() const {
    return heap_.container();
  }

 private:
  ailego::Heap<RankedDoc, Better> heap_;
};

}  // namespace zvec::sqlengine
