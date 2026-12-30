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
#include <memory>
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

// Open addressing on numeric keys or borrowed strings. Small numeric ranges
// (typical integer IN lists) can also use a bitmap for one-load lookups.
template <typename Key, template <typename> class Allocator,
          typename StringHash = void>
class BasicKeyIndex {
 public:
  explicit BasicKeyIndex(size_t max_keys, const Allocator<uint64_t> &alloc = {})
      : slots_(alloc), dense_(alloc) {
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
  bool try_insert(Key key) {
    dense_.clear();
    const auto hash = hash_key(key);
    for (size_t i = home(hash), probes = 0; probes < kMaxProbes;
         i = (i + 1) & (slots_.size() - 1), ++probes) {
      Slot &slot = slots_[i];
      if (!slot.hash) {
        slot = Slot{hash, key};
        ++size_;
        if constexpr (std::is_same_v<Key, uint64_t>) {
          low_ = std::min(low_, key);
          high_ = std::max(high_, key);
        }
        return true;
      }
      if (slot.hash == hash && equal(slot.key, key)) return true;
    }
    return false;
  }
  void insert(Key key) {
    // Cardinality budgets do not bound collision chains. Compile converts this
    // to CapacityError so the caller can fall back for the entire predicate.
    if (!try_insert(key))
      throw std::length_error("set hash probe budget exceeded");
  }
  // Builds the bitmap when the key range is small; call after inserting.
  void finish() {
    if constexpr (std::is_same_v<Key, uint64_t>) {
      build_bitmap();
    } else {
      // Reject most string misses with a single bit test before probing.
      // A positive bit still requires an exact comparison.
      dense_.assign(slots_.size() / 2, 0);
      for (const Slot &slot : slots_) {
        if (slot.hash) dense_[word(slot.hash)] |= mask(slot.hash);
      }
    }
  }

 private:
  size_t word(uint64_t hash) const {
    return (hash >> 6) & (dense_.size() - 1);
  }
  static uint64_t mask(uint64_t hash) {
    return uint64_t{1} << (hash & 63);
  }
  void build_bitmap() {
    dense_.clear();
    if (size_ == 0) return;
    const uint64_t range = high_ - low_;
    const uint64_t limit = std::max<uint64_t>(65535, 16 * uint64_t(size_));
    if (range > std::min<uint64_t>(limit, uint64_t{1} << 24)) return;
    range_ = range;
    // One more bit, always clear, absorbs keys outside the range.
    dense_.assign(static_cast<size_t>((range + 1) / 64 + 1), 0);
    for (const Slot &slot : slots_) {
      if (!slot.hash) continue;
      const uint64_t bit = slot.key - low_;
      dense_[bit >> 6] |= uint64_t{1} << (bit & 63);
    }
  }

 public:
  bool contains(Key key) const {
    if constexpr (std::is_same_v<Key, uint64_t>) {
      if (!dense_.empty()) {
        const uint64_t bit = std::min(key - low_, range_ + 1);
        return (dense_[bit >> 6] >> (bit & 63)) & 1;
      }
    }
    const auto hash = hash_key(key);
    if constexpr (!std::is_same_v<Key, uint64_t>) {
      if (!dense_.empty() && !(dense_[word(hash)] & mask(hash))) return false;
    }
    for (size_t i = home(hash), probes = 0; probes < kMaxProbes;
         i = (i + 1) & (slots_.size() - 1), ++probes) {
      const Slot &slot = slots_[i];
      if (!slot.hash) return false;
      if (slot.hash == hash && equal(slot.key, key)) return true;
    }
    // Every inserted key is within this probe bound of its home bucket, even
    // when the contiguous cluster of occupied buckets is longer.
    return false;
  }

 private:
  static constexpr size_t kMaxProbes = 64;
  struct Slot {
    uint64_t hash = 0;
    Key key{};
  };
  static bool equal(Key a, Key b) {
    if constexpr (std::is_same_v<Key, std::string_view>) {
      if (a.size() != b.size()) return false;
      // Two overlapping fixed-size comparisons cover the entire short key.
      // Stay within the view even for a slice ending at the buffer boundary.
      if (a.size() >= 8 && a.size() <= 16) {
        const size_t tail = a.size() - 8;
        return std::memcmp(a.data(), b.data(), 8) == 0 &&
               std::memcmp(a.data() + tail, b.data() + tail, 8) == 0;
      }
    }
    return a == b;
  }

  // A nonzero hash marks an occupied slot and avoids comparing string
  // contents on unrelated probes. Always compare keys on a hash match.
  static uint64_t hash_key(Key key) {
    if constexpr (std::is_same_v<Key, uint64_t>) {
      return (key * 0x9E3779B97F4A7C15ull) | 1;
    } else {
      return StringHash{}(key) | (uint64_t{1} << 63);
    }
  }
  size_t home(uint64_t hash) const {
    if constexpr (std::is_same_v<Key, uint64_t>) {
      return static_cast<size_t>(hash >> shift_);
    } else {
      return hash & (slots_.size() - 1);
    }
  }
  std::vector<Slot, Allocator<Slot>> slots_;
  int shift_;
  int32_t size_ = 0;
  uint64_t low_ = std::numeric_limits<uint64_t>::max(), high_ = 0, range_ = 0;
  std::vector<uint64_t, Allocator<uint64_t>> dense_;
};

using KeyIndex = BasicKeyIndex<uint64_t, std::allocator>;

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
