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

#include "beam_avx512.h"

#if defined(ZVEC_TURBO_HAVE_AVX512)
#include <immintrin.h>

namespace zvec::turbo {
namespace {
// Clang can otherwise lower _CMP_LE_OQ to a signaling comparison, even
// though the input includes quiet NaNs in the unused lanes.
ailego_force_inline unsigned le_mask(__m512 a, __m512 b) {
#if defined(__clang__)
#pragma clang fp exceptions(maytrap)
#endif
  return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ);
}

// Scores before the insertion position are no greater, so equal scores keep
// their insertion order. Expanding the old lanes around one hole inserts the
// new pair and shifts the suffix to the right.
unsigned insert_lanes(float *scores, uint32_t *ids, float score, uint32_t id) {
  const __m512 old_scores = _mm512_load_ps(scores);
  const __m512 value = _mm512_set1_ps(score);
  const unsigned lower = le_mask(old_scores, value);
  const unsigned hole = lower + 1;
  const __mmask16 keep = static_cast<__mmask16>(~hole);
  _mm512_store_ps(scores, _mm512_mask_expand_ps(value, keep, old_scores));
  _mm512_store_si512(ids, _mm512_mask_expand_epi32(_mm512_set1_epi32(id), keep,
                                                   _mm512_load_si512(ids)));
  return hole;
}
}  // namespace

void FlatBeam::insert_qualified(uint32_t id, float score) {
  state_.size += state_.size < state_.capacity;

  auto *scores = state_.storage->scores;
  auto *ids = state_.storage->ids;
  unsigned block = 0;
  while (block + 1 < state_.blocks &&
         std::islessequal(scores[16 * block + 15], score)) {
    ++block;
  }
  // Copy from the preceding lane before it is overwritten. All loads, even
  // those spanning two blocks, stay inside the initialized arrays.
  for (unsigned b = state_.blocks - 1; b > block; --b) {
    _mm512_store_ps(scores + 16 * b, _mm512_loadu_ps(scores + 16 * b - 1));
    _mm512_store_si512(ids + 16 * b, _mm512_loadu_si512(ids + 16 * b - 1));
  }
  const unsigned offset = 16 * block;
  const unsigned hole = insert_lanes(scores + offset, ids + offset, score, id);
  state_.cursor = std::min(state_.cursor,
                           offset + static_cast<unsigned>(ailego_ctz32(hole)));
}

namespace {
// A full pool admits distances below its worst, which also rejects NaN. Until
// then every distance fits.
template <bool Full>
inline unsigned qualifying_lanes(const float *scores, unsigned count,
                                 __m512 bound) {
  const __mmask16 valid = static_cast<__mmask16>((1u << count) - 1);
  if constexpr (Full) {
    return _mm512_mask_cmp_ps_mask(valid, _mm512_maskz_loadu_ps(valid, scores),
                                   bound, _CMP_LT_OQ);
  } else {
    return valid;
  }
}

// The fill phase inserts NaN as +infinity.
inline __m512 nan_lanes_as_infinity(__m512 values) {
  const __mmask16 nan = _mm512_cmp_ps_mask(values, values, _CMP_UNORD_Q);
  return _mm512_mask_mov_ps(
      values, nan, _mm512_set1_ps(std::numeric_limits<float>::infinity()));
}

// The group index stays constant at each expansion so the compiler can keep
// both arrays in vector registers. A full mask advances to the next group.
template <unsigned Index, unsigned Groups>
ailego_force_inline unsigned insert_group(__m512 (&values)[Groups],
                                          __m512i (&keys)[Groups], __m512 v,
                                          __m512i id) {
  const unsigned lower = le_mask(values[Index], v);
  if (lower == 0xffff) {
    if constexpr (Index + 1 < Groups)
      return insert_group<Index + 1, Groups>(values, keys, v, id);
    return Groups * 16;
  }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned k = Groups - 1; k > Index; --k) {
    values[k] = _mm512_castsi512_ps(
        _mm512_alignr_epi32(_mm512_castps_si512(values[k]),
                            _mm512_castps_si512(values[k - 1]), 15));
    keys[k] = _mm512_alignr_epi32(keys[k], keys[k - 1], 15);
  }
  const unsigned hole = lower + 1;
  values[Index] = _mm512_mask_expand_ps(v, ~hole, values[Index]);
  keys[Index] = _mm512_mask_expand_epi32(id, ~hole, keys[Index]);
  return Index * 16 + static_cast<unsigned>(ailego_ctz32(hole));
}
}  // namespace

// For small windows the entire sorted pool fits in a few register pairs.
// Full selects the admission test in effect when the call starts.
template <unsigned Groups, bool Full>
void FlatBeam::push_registers(const float *scores, const uint32_t *ids,
                              int32_t count) {
  auto &base = *state_.storage;
  const __m512 bound = _mm512_set1_ps(Full ? top_dist() : 0.0f);

  // Empty packets are common. Load the pool only after the first survivor.
  unsigned n = 0, mask = 0;
  while (count > 0) {
    n = std::min(16, count);
    mask = qualifying_lanes<Full>(scores, n, bound);
    if (mask) break;
    scores += n;
    ids += n;
    count -= n;
  }
  if (!mask) return;
  unsigned size = state_.size, cursor = state_.cursor;
  __m512 values[Groups];
  __m512i keys[Groups];
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned g = 0; g < Groups; ++g) {
    values[g] = _mm512_load_ps(base.scores + g * 16);
    keys[g] = _mm512_load_si512(base.ids + g * 16);
  }
  // Each inserted item still displaces the suffix, entirely within registers.
  // A now-worse candidate can only alter padding outside the logical capacity.
  while (true) {
    size = std::min(state_.capacity,
                    size + static_cast<unsigned>(ailego_popcount32(mask)));
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      const float score = Full ? scores[lane] : nan_as_infinity(scores[lane]);
      cursor = std::min(
          cursor, insert_group<0, Groups>(values, keys, _mm512_set1_ps(score),
                                          _mm512_set1_epi32(ids[lane])));
    }
    scores += n;
    ids += n;
    count -= n;
    if (!count) break;
    n = std::min(16, count);
    mask = qualifying_lanes<Full>(scores, n, bound);
  }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned g = 0; g < Groups; ++g) {
    _mm512_store_ps(base.scores + g * 16, values[g]);
    _mm512_store_si512(base.ids + g * 16, keys[g]);
  }
  state_.cursor = cursor;
  state_.size = size;
}

void FlatBeam::push_filtered_block(const float *scores, const uint32_t *ids,
                                   int32_t count) {
  if (!state_.capacity || count <= 0) return;
  // Bound the amount of work admitted by a stale cutoff on large input arrays.
  // Ordinary graph batches need one load and one write of the retained rows.
  constexpr int32_t kBatchSize = 128;
  while (count > kBatchSize) {
    push_window(scores, ids, kBatchSize);
    scores += kBatchSize;
    ids += kBatchSize;
    count -= kBatchSize;
  }
  push_window(scores, ids, count);
}

void FlatBeam::push_window(const float *scores, const uint32_t *ids,
                           int32_t count) {
  // The pool never shrinks, so most windows see a full pool.
  if (full()) return push_groups<true>(scores, ids, count);
  push_groups<false>(scores, ids, count);
}

template <bool Full>
void FlatBeam::push_groups(const float *scores, const uint32_t *ids,
                           int32_t count) {
  if (state_.blocks == 1) return push_registers<1, Full>(scores, ids, count);
  if (state_.blocks == 2) return push_registers<2, Full>(scores, ids, count);
  if (state_.blocks == 3) return push_registers<3, Full>(scores, ids, count);
  if (state_.blocks == 4) return push_registers<4, Full>(scores, ids, count);
  if (state_.blocks == 5) return push_registers<5, Full>(scores, ids, count);
  if (state_.blocks == 6) return push_registers<6, Full>(scores, ids, count);
  if (state_.blocks == 7) return push_registers<7, Full>(scores, ids, count);
  return push_registers<8, Full>(scores, ids, count);
}

unsigned BlockBeam::find_block(float score) const {
  // Find the first block whose maximum exceeds the score. The last block also
  // receives scores no less than every existing key.
  unsigned first_group = 0;
  unsigned groups = (count_ + kDirectoryWidth - 1) / kDirectoryWidth;
  const unsigned limit =
      capacity_ >= kGroupedLookupMinCapacity ? kDirectoryWidth : 1;
  while (groups > limit) {
    const unsigned half = groups / 2;
    groups -= half;
    if (maxima_[(first_group + half) * kDirectoryWidth - 1] <= score) {
      first_group += half;
    }
  }
  if (groups > 1) {
    // The last group is the fallback. Its maximum may still be changing
    // as new entries arrive or the tail is evicted.
    const unsigned valid = (1u << (groups - 1)) - 1;
    const __m512 keys = _mm512_loadu_ps(group_maxima_.data() + first_group);
    const unsigned lower =
        _mm512_cmp_ps_mask(keys, _mm512_set1_ps(score), _CMP_LE_OQ) & valid;
    first_group += ailego_ctz32(~lower);
  }
  const unsigned first = first_group * kDirectoryWidth;
  const __m512 maxima = _mm512_loadu_ps(maxima_.data() + first);
  const unsigned lower =
      _mm512_cmp_ps_mask(maxima, _mm512_set1_ps(score), _CMP_LE_OQ);
  const unsigned slot = ailego_ctz32(~lower);
  return std::min(first + slot, count_ - 1);
}

void BlockBeam::insert_qualified(uint32_t id, float score) {
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;

  insert_at(insert_slot(score), id, score);
}

unsigned BlockBeam::insert_slot(float score) {
  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] <= score) ++index;
  }
  return index;
}

void BlockBeam::insert_at(unsigned index, uint32_t id, float score) {
  Block &b = *order_[index];
  const unsigned hole = insert_lanes(b.scores, b.ids, score, id);
  record_insert(b, index, hole, score);
}

void BlockBeam::push_filtered_block(const float *scores, const uint32_t *ids,
                                    int32_t count) {
  if (!capacity_ || count <= 0) return;
  // The pool never shrinks, so the admission test changes at most once.
  const int32_t first = full() ? 0 : push_packets<false>(scores, ids, count, 0);
  push_packets<true>(scores, ids, count, first);
}

// Full selects the admission test. The fill phase stops once the pool is full.
template <bool Full>
int32_t BlockBeam::push_packets(const float *scores, const uint32_t *ids,
                                int32_t count, int32_t first) {
  while (first < count) {
    if constexpr (!Full) {
      if (full()) break;
    }
    const unsigned width = std::min<int32_t>(kWidth, count - first);
    const __mmask16 live = static_cast<__mmask16>((1u << width) - 1);
    __m512 distances = _mm512_maskz_loadu_ps(live, scores + first);
    unsigned mask;
    if constexpr (Full) {
      mask = _mm512_mask_cmp_ps_mask(live, distances,
                                     _mm512_set1_ps(top_dist()), _CMP_LT_OQ);
    } else {
      distances = nan_lanes_as_infinity(distances);
      mask = live;
    }
    if (mask) {
      // No pop or export observes this packet before the cutoff is restored.
      // The best capacity_ of (old + all admitted lanes) are exactly the
      // sequential result, including the input order of equal distances.
      const unsigned admitted = static_cast<unsigned>(ailego_popcount32(mask));
      if (admitted < 3) {
        do {
          const unsigned lane = ailego_ctz32(mask);
          const float score = Full ? scores[first + lane]
                                   : nan_as_infinity(scores[first + lane]);
          insert_at(insert_slot(score), ids[first + lane], score);
          mask &= mask - 1;
        } while (mask);
      } else {
        alignas(64) float keys[kWidth];
        alignas(64) uint32_t nodes[kWidth];
        alignas(64) unsigned slots[kWidth];
        const __mmask16 valid = (1u << admitted) - 1;
        _mm512_mask_compressstoreu_ps(keys, mask, distances);
        _mm512_mask_compressstoreu_epi32(
            nodes, mask, _mm512_maskz_loadu_epi32(live, ids + first));
        const __m512 packet_keys = _mm512_maskz_load_ps(valid, keys);
        // Independent directory lookups can overlap. Insertion leaves the
        // interior separators intact until a leaf splits.
        for (unsigned j = 0; j < admitted; ++j) slots[j] = find_block(keys[j]);
        for (unsigned j = 0; j < admitted; ++j) {
          unsigned index = slots[j];
          if (order_[index]->size == kWidth) {
            split(index);
            const float pivot = maxima_[index];
            const __m512i where = _mm512_maskz_load_epi32(valid, slots);
            const __m512i split_index = _mm512_set1_epi32(index);
            const __mmask16 after = _mm512_cmpgt_epi32_mask(where, split_index);
            const __mmask16 same = _mm512_cmpeq_epi32_mask(where, split_index);
            const __mmask16 right = _mm512_cmp_ps_mask(
                packet_keys, _mm512_set1_ps(pivot), _CMP_GE_OQ);
            // Existing slots after the split shift by one. Requests for the
            // split leaf move right unless the key is below its new left
            // maximum, as an equal key follows that record.
            const __m512i updated = _mm512_mask_add_epi32(
                where, after | (same & right), where, _mm512_set1_epi32(1));
            _mm512_mask_store_epi32(slots, valid, updated);
            if (pivot <= keys[j]) ++index;
          }
          insert_at(index, nodes[j], keys[j]);
        }
      }
      size_ += admitted;
      if (size_ > capacity_) trim_tail();
    }
    first += width;
  }
  return first;
}

}  // namespace zvec::turbo
#endif  // ZVEC_TURBO_HAVE_BEAM_AVX512
