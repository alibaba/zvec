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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <arrow/array/array_primitive.h>
#include <arrow/util/bit_util.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace zvec::sqlengine {

namespace bit_detail {

inline uint32_t ctz64(uint64_t v) noexcept {
#if defined(_MSC_VER)
  unsigned long index = 0;
  _BitScanForward64(&index, v);
  return static_cast<uint32_t>(index);
#else
  return static_cast<uint32_t>(__builtin_ctzll(v));
#endif
}

inline uint32_t popcount64(uint64_t v) noexcept {
#if defined(_MSC_VER) && defined(_M_ARM64)
  return static_cast<uint32_t>(_CountOneBits64(v));
#elif defined(_MSC_VER) && defined(_M_X64)
  return static_cast<uint32_t>(__popcnt64(v));
#elif defined(_MSC_VER)
  v = v - ((v >> 1) & 0x5555555555555555ULL);
  v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
  return static_cast<uint32_t>(
      (((v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#else
  return static_cast<uint32_t>(__builtin_popcountll(v));
#endif
}

// Safe mask for `bits` in [0, 64] without shifting by 64.
inline uint64_t low_bits_mask(size_t bits) noexcept {
  if (bits == 0) return 0;
  if (bits >= 64) return ~uint64_t{0};
  return (uint64_t{1} << bits) - 1;
}

// Read up to 64 bits from an Arrow bitmap starting at bit offset `bit_offset`,
// given total readable bit length `bit_offset + count <= buffer_bits`.
inline uint64_t load_arrow_bitmap_word(const uint8_t *bitmap,
                                       int64_t bit_offset,
                                       size_t count) noexcept {
  const size_t byte_idx = static_cast<size_t>(bit_offset >> 3);
  const unsigned bit_shift = static_cast<unsigned>(bit_offset & 7);
  const size_t bytes_needed = (bit_shift + count + 7) >> 3;
  uint64_t lo = 0;
  const size_t first_copy = std::min<size_t>(bytes_needed, sizeof(uint64_t));
  std::memcpy(&lo, bitmap + byte_idx, first_copy);
  uint64_t word = lo >> bit_shift;
  if (bit_shift != 0 && bytes_needed > sizeof(uint64_t)) {
    const uint64_t extra = static_cast<uint64_t>(bitmap[byte_idx + 8]);
    word |= extra << (64 - bit_shift);
  }
  return word & low_bits_mask(count);
}

// Compute up to 64 match bits (`validity & data`) from a BooleanArray starting
// at logical element index `pos` (0 <= pos, pos + count <= arr.length()).
inline uint64_t load_arrow_bool_match_word(const arrow::BooleanArray &arr,
                                           int64_t pos, size_t count) noexcept {
  const auto &data = *arr.data();
  const int64_t abs_offset = data.offset + pos;
  const uint8_t *values = data.GetValues<uint8_t>(1, 0);
  if (!values) {
    return 0;
  }
  uint64_t word = load_arrow_bitmap_word(values, abs_offset, count);
  if (data.buffers[0] && arr.null_count() != 0) {
    const uint8_t *validity = data.GetValues<uint8_t>(0, 0);
    if (validity) {
      word &= load_arrow_bitmap_word(validity, abs_offset, count);
    }
  }
  return word;
}

}  // namespace bit_detail

// Compact 64-bit word-aligned bitset for static filter masks.
// Tail padding bits beyond num_bits_ are always maintained as 0.
class FlatBitset {
 public:
  FlatBitset() = default;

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

  void reserve_bits(size_t num_bits) {
    words_.reserve((num_bits + 63) >> 6);
  }

  size_t size() const noexcept {
    return num_bits_;
  }

  size_t num_words() const noexcept {
    return words_.size();
  }

  bool empty() const noexcept {
    return num_bits_ == 0;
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

  inline void clear(uint64_t row) noexcept {
    if (row < num_bits_) {
      words_[row >> 6] &= ~(uint64_t{1} << (row & 63));
    }
  }

  void grow_to(size_t new_num_bits, bool fill_value = false) {
    if (new_num_bits <= num_bits_) {
      return;
    }
    const size_t old_bits = num_bits_;
    const size_t new_words = (new_num_bits + 63) >> 6;
    if (fill_value && (old_bits & 63) != 0 && !words_.empty()) {
      words_.back() |= ~bit_detail::low_bits_mask(old_bits & 63);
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
  void append_word(uint64_t bits, size_t count) {
    if (count == 0) return;
    bits &= bit_detail::low_bits_mask(count);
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

  // Appends all `arr.length()` match bits (`validity & data`) from `arr`.
  // Relies on std::vector's geometric growth rather than exact per-batch
  // reserve to avoid quadratic reallocations across many small batches.
  void append_arrow_boolean_array(const arrow::BooleanArray &arr) {
    const int64_t len = arr.length();
    if (len <= 0) return;
    for (int64_t pos = 0; pos < len; pos += 64) {
      const size_t n = static_cast<size_t>(std::min<int64_t>(64, len - pos));
      const uint64_t word = bit_detail::load_arrow_bool_match_word(arr, pos, n);
      append_word(word, n);
    }
  }

  size_t count() const noexcept {
    size_t total = 0;
    for (uint64_t w : words_) {
      total += bit_detail::popcount64(w);
    }
    return total;
  }

  bool any() const noexcept {
    for (uint64_t w : words_) {
      if (w != 0) return true;
    }
    return false;
  }

  template <typename Fn>
  void for_each_set_bit(Fn &&fn) const {
    for (size_t w = 0; w < words_.size(); ++w) {
      uint64_t word = words_[w];
      const uint64_t base = static_cast<uint64_t>(w) << 6;
      while (word != 0) {
        const uint32_t bit = bit_detail::ctz64(word);
        if (!fn(base + bit)) {
          return;
        }
        word &= (word - 1);
      }
    }
  }

  void mask_tail() noexcept {
    const size_t rem = num_bits_ & 63;
    if (rem != 0 && !words_.empty()) {
      words_.back() &= bit_detail::low_bits_mask(rem);
    }
  }

 private:
  size_t num_bits_{0};
  std::vector<uint64_t> words_;
};

}  // namespace zvec::sqlengine
