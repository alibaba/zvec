// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#if defined(ZVEC_BEAM_AVX512) || defined(ZVEC_BEAM_NEON)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>
#include <zvec/ailego/internal/platform.h>

// Both kernels map incoming NaNs to +infinity. AVX-512 also pads with NaN.
#if (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__) || \
    defined(_M_FP_FAST)
#error "The graph beams require IEEE NaN comparisons"
#endif

namespace zvec::turbo {

// Acknowledgement
// The bounded search pool and its expanded-candidate semantics follow
// RaBitQ-Library's SymphonyQG SearchBuffer. zvec's LinearPool (adapted from
// pyglass) and BlockHeap provided comparison baselines.
// https://github.com/VectorDB-NTU/RaBitQ-Library/blob/de793e8a978a51a7031efefe96573043e8251bb7/include/rabitqlib/index/detail/buffer.hpp
//
// Both layouts retain expanded records and follow LinearPool's tie rule for
// non-NaN distances. Equal distances keep their insertion order, and a full
// pool rejects a distance equal to its worst. Beams treat NaN as +infinity.
// A pool that is still filling keeps it after every finite distance, and a
// full pool rejects it. In a full FlatBeam, evicted records past the logical
// capacity are never below the worst retained score.
template <typename Derived>
class BeamOperations {
 public:
  void push_block(const float *scores, const uint32_t *ids, int32_t count) {
    Derived &pool = static_cast<Derived &>(*this);
    if (count == 1) {
      const float score = nan_as_infinity(*scores);
      if (pool.capacity() && pool.admits(score)) {
        pool.insert_qualified(*ids, score);
      }
    } else {
      pool.push_filtered_block(scores, ids, count);
    }
  }

  uint32_t pop_with_next(uint32_t *next) {
    Derived &pool = static_cast<Derived &>(*this);
    const uint32_t id = pool.pop();
    if (next) *next = pool.has_next() ? pool.next_id() : UINT32_MAX;
    return id;
  }

 protected:
  static float nan_as_infinity(float score) {
    return std::isnan(score) ? std::numeric_limits<float>::infinity() : score;
  }
};

// AVX-512 uses quiet ordered comparisons to skip NaN padding. NEON ordered
// comparisons signal invalid on a quiet NaN, so its four-lane rows use
// +infinity and distinguish real infinities by the number of live records.
template <unsigned Lanes>
inline constexpr float kBeamPadding =
    Lanes == 4 ? std::numeric_limits<float>::infinity()
               : std::numeric_limits<float>::quiet_NaN();

template <unsigned Lanes>
class FlatBeamStorage {
 public:
  static constexpr unsigned kMaxCapacity = 128;
  FlatBeamStorage() = default;
  FlatBeamStorage(FlatBeamStorage &&other) noexcept
      : state_(std::exchange(other.state_, {})) {}
  FlatBeamStorage &operator=(FlatBeamStorage &&other) noexcept {
    state_ = std::exchange(other.state_, {});
    return *this;
  }
  void reset(int32_t capacity, int32_t block_size);

  unsigned capacity() const {
    return state_.capacity;
  }
  unsigned size() const {
    return state_.size;
  }
  bool has_next() const {
    return state_.cursor < state_.size;
  }
  uint32_t next_id() const {
    return state_.storage->ids[state_.cursor];
  }

  uint32_t pop() {
    const uint32_t id = next_id();
    state_.storage->ids[state_.cursor] |= kChecked;
    do {
      ++state_.cursor;
    } while (has_next() && (state_.storage->ids[state_.cursor] & kChecked));
    return id;
  }

  template <typename Fn>
  void for_each_sorted(size_t limit, Fn &&fn) const {
    const size_t end = std::min<size_t>(state_.size, limit);
    for (size_t i = 0; i < end; ++i) {
      if (!fn(state_.storage->ids[i] & ~kChecked, state_.storage->scores[i]))
        break;
    }
  }

 protected:
  static constexpr uint32_t kChecked = uint32_t{1} << 31;
  static constexpr float kUnused = kBeamPadding<Lanes>;
  bool full() const {
    return state_.size == state_.capacity;
  }
  // Valid only when the pool is full.
  float top_dist() const {
    return state_.storage->scores[state_.capacity - 1];
  }
  // The score must not be NaN.
  bool admits(float score) const {
    return !full() || score < top_dist();
  }
  // The SIMD rows have their own alignment so contexts embedding this pool
  // retain their natural alignment. Reuse the allocation between queries.
  struct Storage {
    alignas(Lanes * sizeof(float)) float scores[kMaxCapacity];
    alignas(Lanes * sizeof(float)) uint32_t ids[kMaxCapacity];
  };
  struct State {
    std::unique_ptr<Storage> storage;
    unsigned capacity{0}, blocks{0}, size{0}, cursor{0};
  } state_;
};

template <unsigned DirectoryWidth>
class BlockBeamStorage {
 protected:
  static constexpr unsigned kWidth = 16;
  static constexpr unsigned kGroupedLookupMinCapacity = 1024;
  // Leaves per directory group, which is also the SIMD width of a group lookup.
  static constexpr unsigned kDirectoryWidth = DirectoryWidth;
  static constexpr float kUnused = kBeamPadding<DirectoryWidth>;

  struct Block {
    alignas(DirectoryWidth * sizeof(float)) float scores[kWidth]{};
    alignas(DirectoryWidth * sizeof(float)) uint32_t ids[kWidth]{};
    unsigned size{0};
    unsigned pending{0};
  };

 public:
  static constexpr unsigned kMaxCapacity = 98304;
  BlockBeamStorage() = default;
  BlockBeamStorage(const BlockBeamStorage &) = delete;
  BlockBeamStorage &operator=(const BlockBeamStorage &) = delete;
  BlockBeamStorage(BlockBeamStorage &&) = default;
  BlockBeamStorage &operator=(BlockBeamStorage &&) = default;
  void reset(int32_t capacity, int32_t block_size);

  unsigned capacity() const {
    return capacity_;
  }
  unsigned size() const {
    return size_;
  }
  bool has_next() const {
    return cursor_ < count_;
  }

  uint32_t next_id() const {
    const Block &block = *order_[cursor_];
    return block.ids[ailego_ctz32(block.pending)];
  }

  uint32_t pop() {
    const uint32_t id = next_id();
    auto &pending = order_[cursor_]->pending;
    pending &= pending - 1;
    if (!pending) {
      do {
        ++cursor_;
      } while (has_next() && !order_[cursor_]->pending);
    }
    return id;
  }

  template <typename Fn>
  void for_each_sorted(size_t limit, Fn &&fn) const {
    for (unsigned i = 0; i < count_ && limit > 0; ++i) {
      const Block &block = *order_[i];
      const size_t n = std::min<size_t>(limit, block.size);
      for (size_t j = 0; j < n; ++j) {
        if (!fn(block.ids[j], block.scores[j])) return;
      }
      limit -= n;
    }
  }

 protected:
  bool full() const {
    return size_ == capacity_;
  }
  // Valid only when the pool is full.
  float top_dist() const {
    return maxima_[count_ - 1];
  }
  // The score must not be NaN.
  bool admits(float score) const {
    return !full() || score < top_dist();
  }
  void record_insert(Block &b, unsigned index, unsigned hole, float score) {
    const unsigned before = b.pending & (hole - 1);
    b.pending = before | hole | ((b.pending ^ before) << 1);
    // A score equal to the maximum is inserted after it and becomes the last
    // record, so the maximum also keeps that record's sign bit on a zero tie.
    if (!b.size || maxima_[index] <= score) maxima_[index] = score;
    ++b.size;
    cursor_ = std::min(cursor_, index);
  }

  void trim_tail() {
    unsigned remaining = size_ - capacity_;
    size_ = capacity_;
    while (remaining) {
      Block &tail = *order_[count_ - 1];
      const unsigned drop = std::min(remaining, tail.size);
      tail.size -= drop;
      remaining -= drop;
      if (tail.size == 0) {
        // trim_tail is called only with a positive capacity. At least one
        // leaf containing retained records survives.
        --count_;
        continue;
      }
      std::fill_n(tail.scores + tail.size, drop, kUnused);
      tail.pending &= (1u << tail.size) - 1;
      maxima_[count_ - 1] = tail.scores[tail.size - 1];
    }
    cursor_ = std::min(cursor_, count_);
    while (cursor_ < count_ && !order_[cursor_]->pending) ++cursor_;
  }

  void remove_worst() {
    Block &tail = *order_[count_ - 1];
    --tail.size;
    tail.scores[tail.size] = kUnused;
    tail.pending &= (1u << tail.size) - 1;
    if (tail.size) {
      maxima_[count_ - 1] = tail.scores[tail.size - 1];
    } else if (count_ > 1) {
      --count_;
    }
  }

  void split(unsigned block) {
    constexpr unsigned half = kWidth / 2;
    Block &left = *order_[block];
    Block *right = order_[count_];
    std::copy_n(left.scores + half, half, right->scores);
    std::copy_n(left.ids + half, half, right->ids);
    std::fill_n(left.scores + half, half, kUnused);
    std::fill_n(right->scores + half, half, kUnused);
    left.size = right->size = half;
    right->pending = left.pending >> half;
    left.pending &= (1u << half) - 1;

    const unsigned after = count_ - block - 1;
    std::memmove(order_.data() + block + 2, order_.data() + block + 1,
                 after * sizeof(Block *));
    std::memmove(maxima_.data() + block + 2, maxima_.data() + block + 1,
                 after * sizeof(float));
    order_[block + 1] = right;
    maxima_[block + 1] = maxima_[block];
    maxima_[block] = left.scores[half - 1];
    ++count_;
    if (capacity_ >= kGroupedLookupMinCapacity) {
      // Only a split can change which interior block ends a group.
      for (unsigned g = block / DirectoryWidth; g < count_ / DirectoryWidth;
           ++g) {
        group_maxima_[g] = maxima_[(g + 1) * DirectoryWidth - 1];
      }
    }
    // Pending records from the cursor block may all have moved right.
    if (cursor_ > block || (cursor_ == block && !left.pending)) ++cursor_;
  }

  std::vector<Block> storage_;
  // The sorted prefix owns live leaves. Its unused suffix supplies spare
  // leaves.
  std::vector<Block *> order_;
  std::vector<float> maxima_;
  // Last leaf maximum of each complete directory group.
  std::vector<float> group_maxima_;
  unsigned capacity_{0}, size_{0}, count_{0}, cursor_{0};
};

}  // namespace zvec::turbo

#else

namespace zvec::turbo {
// SearchHeap names this base in its type check even in fallback-only builds.
template <typename Derived>
class BeamOperations;
}  // namespace zvec::turbo

#endif  // defined(ZVEC_BEAM_AVX512) || defined(ZVEC_BEAM_NEON)
