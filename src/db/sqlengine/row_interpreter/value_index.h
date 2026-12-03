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

// Lookup tables for the Arrow is_in kernel.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace zvec::row_interpreter::internal {

template <typename T>
uint64_t Bits(T value) {
  uint64_t key = 0;
  std::memcpy(&key, &value, sizeof(value));
  return key;
}

// Open addressing on 64-bit keys, sized once for at most `max_keys`, plus
// a bitmap over the key range when it is small (typical integer IN lists),
// which answers contains() with one load and no branch.
class KeyIndex {
 public:
  explicit KeyIndex(size_t max_keys) {
    // Sparse tables keep most misses to one probe.
    const unsigned factor = max_keys <= 1024 ? 4 : 2;
    if (max_keys > std::numeric_limits<int32_t>::max() ||
        max_keys > slots_.max_size() / factor)
      throw std::length_error("set exceeds hash table capacity");
    const size_t slots = factor * max_keys;
    int bits = 3;
    size_t capacity = 8;
    while (capacity < slots) {
      if (capacity > slots_.max_size() / 2)
        throw std::length_error("set exceeds hash table capacity");
      capacity *= 2;
      ++bits;
    }
    shift_ = 64 - bits;
    slots_.resize(capacity);
  }
  void insert(uint64_t key) {
    dense_.clear();
    for (size_t i = home(key), probes = 0; probes < kMaxProbes;
         i = (i + 1) & (slots_.size() - 1), ++probes) {
      Slot &slot = slots_[i];
      if (!slot.occupied) {
        slot = Slot{key, true};
        ++size_;
        low_ = std::min(low_, key);
        high_ = std::max(high_, key);
        return;
      }
      if (slot.key == key) return;
    }
    // Cardinality budgets do not bound collision chains. Compile converts this
    // to CapacityError so the caller can fall back for the entire predicate.
    throw std::length_error("set hash probe budget exceeded");
  }
  // Builds the bitmap when the key range is small; call after inserting.
  void finish() {
    dense_.clear();
    if (size_ == 0) return;
    const uint64_t range = high_ - low_;
    const uint64_t limit = std::max<uint64_t>(65535, 16 * uint64_t(size_));
    if (range > std::min<uint64_t>(limit, uint64_t{1} << 24)) return;
    range_ = range;
    // One more bit, always clear, absorbs keys outside the range.
    dense_.assign(static_cast<size_t>((range + 1) / 64 + 1), 0);
    for (const Slot &slot : slots_) {
      if (!slot.occupied) continue;
      const uint64_t bit = slot.key - low_;
      dense_[bit >> 6] |= uint64_t{1} << (bit & 63);
    }
  }
  bool contains(uint64_t key) const {
    if (!dense_.empty()) {
      const uint64_t bit = std::min(key - low_, range_ + 1);
      return (dense_[bit >> 6] >> (bit & 63)) & 1;
    }
    for (size_t i = home(key), probes = 0; probes < kMaxProbes;
         i = (i + 1) & (slots_.size() - 1), ++probes) {
      const Slot &slot = slots_[i];
      if (!slot.occupied || slot.key == key) return slot.occupied;
    }
    // Every inserted key is within this probe bound of its home bucket, even
    // when the contiguous cluster of occupied buckets is longer.
    return false;
  }

 private:
  static constexpr size_t kMaxProbes = 64;
  struct Slot {
    uint64_t key = 0;
    bool occupied = false;
  };
  size_t home(uint64_t key) const {
    return static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> shift_);
  }
  std::vector<Slot> slots_;
  int shift_;
  int32_t size_ = 0;
  uint64_t low_ = std::numeric_limits<uint64_t>::max(), high_ = 0, range_ = 0;
  std::vector<uint64_t> dense_;
};

class StringIndex {
 public:
  explicit StringIndex(size_t max_keys) {
    if (max_keys > std::numeric_limits<int32_t>::max())
      throw std::length_error("set exceeds member index capacity");
    storage_.reserve(max_keys);  // The set's views must not move.
  }
  void insert(std::string_view key) {
    if (contains(key)) return;
    storage_.emplace_back(key);
    keys_.insert(storage_.back());
  }
  bool contains(std::string_view key) const {
    return keys_.find(key) != keys_.end();
  }
  void finish() {}

 private:
  std::vector<std::string> storage_;
  std::unordered_set<std::string_view> keys_;
};

template <typename Value>
using IndexFor = std::conditional_t<std::is_same_v<Value, std::string_view>,
                                    StringIndex, KeyIndex>;

}  // namespace zvec::row_interpreter::internal
