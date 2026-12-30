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

#include <cstddef>
#include <cstdint>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/internal/platform.h>

namespace zvec::sqlengine {

// Compact 64-bit word-aligned bitset for static filter masks.
// Tail padding bits beyond num_bits_ are always maintained as 0.
class FlatBitset {
 public:
  FlatBitset() = default;
  explicit FlatBitset(ailego::AllocationBudget budget)
      : words_(ailego::ConditionalBudgetedAllocator<uint64_t>(budget)) {}

  void release() {
    num_bits_ = 0;
    decltype(words_)(words_.get_allocator()).swap(words_);
  }

  explicit FlatBitset(size_t num_bits, bool init_value = false) {
    reset(num_bits, init_value);
  }

  void clear_all() {
    num_bits_ = 0;
    words_.clear();
  }

  void reset(size_t num_bits, bool init_value = false) {
    num_bits_ = num_bits;
    const size_t num_words = (num_bits + 63) >> 6;
    words_.assign(num_words, init_value ? ~uint64_t{0} : uint64_t{0});
    mask_tail();
  }

  size_t size() const noexcept {
    return num_bits_;
  }

  inline bool test(uint64_t row) const noexcept {
    return row < num_bits_ &&
           ((words_[row >> 6] >> (row & 63)) & uint64_t{1}) != 0;
  }

  inline void set(uint64_t row) noexcept {
    if (row < num_bits_) {
      words_[row >> 6] |= (uint64_t{1} << (row & 63));
    }
  }

  void grow_to(size_t new_num_bits, bool fill_value = false) {
    if (new_num_bits <= num_bits_) {
      return;
    }
    const size_t old_bits = num_bits_;
    const size_t new_words = (new_num_bits + 63) >> 6;
    if (fill_value && (old_bits & 63) != 0 && !words_.empty()) {
      words_.back() |= ~low_bits_mask(old_bits & 63);
    }
    words_.resize(new_words, fill_value ? ~uint64_t{0} : uint64_t{0});
    num_bits_ = new_num_bits;
    mask_tail();
  }

  // Appends `count` constant bits (true or false) at the end of the bitset.
  void append_constant(size_t count, bool value) {
    if (count == 0) return;
    grow_to(num_bits_ + count, value);
  }

  // Appends a 64-bit (or shorter) word of `count` bits (1 <= count <= 64).
  // Relies on std::vector's geometric growth rather than exact per-batch
  // reserve to avoid quadratic reallocations across many small batches.
  void append_word(uint64_t bits, size_t count) {
    if (count == 0) return;
    bits &= low_bits_mask(count);
    const size_t bit_pos = num_bits_;
    const size_t new_bits = bit_pos + count;
    const size_t new_words = (new_bits + 63) >> 6;
    if (new_words > words_.size()) {
      words_.resize(new_words, 0);
    }
    const size_t word_idx = bit_pos >> 6;
    const unsigned shift = static_cast<unsigned>(bit_pos & 63);
    words_[word_idx] |= (bits << shift);
    if (shift != 0 && (shift + count) > 64) {
      words_[word_idx + 1] |= (bits >> (64 - shift));
    }
    num_bits_ = new_bits;
  }

  size_t count() const noexcept {
    size_t total = 0;
    for (uint64_t w : words_) {
      total += static_cast<size_t>(ailego_popcount64(w));
    }
    return total;
  }

  bool any() const noexcept {
    for (uint64_t w : words_) {
      if (w != 0) return true;
    }
    return false;
  }

 private:
  // Safe mask for `bits` in [0, 64] without shifting by 64.
  static constexpr uint64_t low_bits_mask(size_t bits) noexcept {
    if (bits == 0) return 0;
    if (bits >= 64) return ~uint64_t{0};
    return (uint64_t{1} << bits) - 1;
  }

  void mask_tail() noexcept {
    const size_t rem = num_bits_ & 63;
    if (rem != 0 && !words_.empty()) {
      words_.back() &= low_bits_mask(rem);
    }
  }

  size_t num_bits_{0};
  ailego::ConditionalBudgetedVector<uint64_t> words_{
      ailego::ConditionalBudgetedAllocator<uint64_t>(false)};
};

}  // namespace zvec::sqlengine
