// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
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

  TopKCandidates(size_t limit, bool descending, bool budgeted = false)
      : limit_(limit),
        budgeted_(budgeted),
        heap_(ailego::Heap<RankedDoc, Better>::OnDemandTag{},
              budgeted ? 0 : limit, Better{descending}) {}

  void offer(RankedDoc candidate) {
    if (limit_ == 0) return;
    if (!heap_.full()) {
      auto &buf = heap_.mutable_container();
      if (buf.size() == buf.capacity()) {
        const size_t cap = buf.capacity();
        if (cap < limit_) {
          const size_t next =
              cap == 0 ? 16 : (cap > limit_ - cap ? limit_ : cap * 2);
          if (budgeted_) {
            ailego::ReserveVectorCapacity(buf, memory_, std::min(limit_, next));
            // Heap eagerly reserves small limits even with OnDemandTag.
            // Install the real limit only after admitting the first buffer.
            if (cap == 0) heap_.limit_on_demand(limit_);
          } else {
            buf.reserve(std::min(limit_, next));
          }
        }
      }
    }
    heap_.push(std::move(candidate));
  }

  void release() {
    std::vector<RankedDoc>().swap(heap_.mutable_container());
    memory_.retain_at_most(0);
  }

  void finish() {
    heap_.sort();
  }

  const std::vector<RankedDoc> &rows() const {
    return heap_.container();
  }

 private:
  size_t limit_{0};
  bool budgeted_;
  ailego::MemoryReservation memory_;
  ailego::Heap<RankedDoc, Better> heap_;
};

}  // namespace zvec::sqlengine
