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

#include "beam_avx2.h"

#if defined(ZVEC_BEAM_AVX2)
#include <immintrin.h>
#include <array>

namespace zvec::turbo {
namespace {

constexpr unsigned kLanes = 8;

// vpermd reads the low three bits of each index. The sign bit selects the
// incoming score and ID for vblendvps, so both shuffles share one table load.
constexpr auto insertion_shuffles() {
  std::array<std::array<int32_t, kLanes>, kLanes> rows{};
  for (int pos = 0; pos < 8; ++pos) {
    for (int lane = 0; lane < 8; ++lane) {
      rows[pos][lane] = lane < pos ? lane : lane == pos ? INT32_MIN : lane - 1;
    }
  }
  return rows;
}
alignas(32) constexpr auto kInsertionShuffles = insertion_shuffles();

inline void insert_lanes(__m256 &scores, __m256 &ids, unsigned pos,
                         __m256 score, __m256 id) {
  const __m256i shuffle = _mm256_load_si256(
      reinterpret_cast<const __m256i *>(kInsertionShuffles[pos].data()));
  const __m256 mask = _mm256_castsi256_ps(shuffle);
  scores =
      _mm256_blendv_ps(_mm256_permutevar8x32_ps(scores, shuffle), score, mask);
  const __m256i moved =
      _mm256_permutevar8x32_epi32(_mm256_castps_si256(ids), shuffle);
  ids = _mm256_blendv_ps(_mm256_castsi256_ps(moved), id, mask);
}

inline __m256 load_ids(const uint32_t *ids) {
  return _mm256_castsi256_ps(
      _mm256_load_si256(reinterpret_cast<const __m256i *>(ids)));
}
inline void store_ids(uint32_t *ids, __m256 values) {
  _mm256_store_si256(reinterpret_cast<__m256i *>(ids),
                     _mm256_castps_si256(values));
}

inline void insert_half(float *scores, uint32_t *ids, unsigned pos,
                        __m256 value, __m256 id) {
  __m256 values = _mm256_load_ps(scores);
  __m256 keys = load_ids(ids);
  insert_lanes(values, keys, pos, value, id);
  _mm256_store_ps(scores, values);
  store_ids(ids, keys);
}

// Shift right one slot, carrying the preceding group's last lane into lane 0.
inline __m256 shift_group(__m256 left, __m256 right) {
  const __m256 middle = _mm256_permute2f128_ps(left, right, 0x21);
  return _mm256_castsi256_ps(_mm256_alignr_epi8(
      _mm256_castps_si256(right), _mm256_castps_si256(middle), 12));
}

// A full pool admits distances below its worst. Until then any number fits.
template <bool Full>
inline unsigned admitted_lanes(__m256 values, __m256 bound) {
  if constexpr (Full) {
    return _mm256_movemask_ps(_mm256_cmp_ps(values, bound, _CMP_LT_OQ));
  } else {
    return _mm256_movemask_ps(_mm256_cmp_ps(values, values, _CMP_ORD_Q));
  }
}

template <bool Full>
inline unsigned qualifying_lanes(const float *scores, unsigned count,
                                 __m256 bound) {
  if (count == kLanes) {
    return admitted_lanes<Full>(_mm256_loadu_ps(scores), bound);
  }
  const __m256i live = _mm256_cmpgt_epi32(
      _mm256_set1_epi32(count), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
  return admitted_lanes<Full>(_mm256_maskload_ps(scores, live), bound) &
         ((1u << count) - 1);
}

template <unsigned Index, unsigned Groups>
ailego_force_inline unsigned insert_group(__m256 (&scores)[Groups],
                                          __m256 (&ids)[Groups], __m256 score,
                                          __m256 id) {
  const unsigned lower =
      _mm256_movemask_ps(_mm256_cmp_ps(scores[Index], score, _CMP_LE_OQ));
  if (lower == 0xff) {
    if constexpr (Index + 1 < Groups)
      return insert_group<Index + 1, Groups>(scores, ids, score, id);
    return kLanes * Groups;
  }
  const unsigned pos = ailego_ctz32(lower + 1);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned group = Groups - 1; group > Index; --group) {
    scores[group] = shift_group(scores[group - 1], scores[group]);
    ids[group] = shift_group(ids[group - 1], ids[group]);
  }
  insert_lanes(scores[Index], ids[Index], pos, score, id);
  return kLanes * Index + pos;
}

// Keys no greater than the score precede it, as equal scores keep their
// insertion order.
inline unsigned lanes_before(const float *keys, __m256 score) {
  return _mm256_movemask_ps(
      _mm256_cmp_ps(_mm256_loadu_ps(keys), score, _CMP_LE_OQ));
}

}  // namespace

void FlatBeamAvx2::insert_qualified(uint32_t id, float score) {
  auto &storage = *state_.storage;
  unsigned group = 0;
  while (group + 1 < state_.blocks &&
         storage.scores[(group + 1) * kLanes - 1] <= score) {
    ++group;
  }
  const unsigned offset = group * kLanes;
  __m256 values = _mm256_load_ps(storage.scores + offset);
  const __m256 incoming = _mm256_set1_ps(score);
  const unsigned lower =
      _mm256_movemask_ps(_mm256_cmp_ps(values, incoming, _CMP_LE_OQ));
  // Filtering a packet uses its starting cutoff. A previous lane can tighten
  // it.
  if (lower == 0xff) return;
  for (unsigned end = (state_.blocks - 1) * kLanes; end > offset;
       end -= kLanes) {
    _mm256_store_ps(storage.scores + end,
                    _mm256_loadu_ps(storage.scores + end - 1));
    _mm256_store_si256(reinterpret_cast<__m256i *>(storage.ids + end),
                       _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                           storage.ids + end - 1)));
  }
  __m256 ids = load_ids(storage.ids + offset);
  const unsigned pos = ailego_ctz32(lower + 1);
  insert_lanes(values, ids, pos, incoming,
               _mm256_castsi256_ps(_mm256_set1_epi32(id)));
  _mm256_store_ps(storage.scores + offset, values);
  store_ids(storage.ids + offset, ids);
  state_.size += state_.size < state_.capacity;
  state_.cursor = std::min(state_.cursor, offset + pos);
}

// Full selects the admission test in effect when the call starts.
template <unsigned Groups, bool Full>
void FlatBeamAvx2::push_registers(const float *scores, const uint32_t *ids,
                                  int32_t count) {
  const __m256 bound = _mm256_set1_ps(Full ? top_dist() : 0.0f);
  // Delay loading the retained pool until the first qualifying candidate.
  unsigned width, mask;
  do {
    width = std::min<int32_t>(kLanes, count);
    mask = qualifying_lanes<Full>(scores, width, bound);
    if (mask) break;
    ids += width;
    scores += width;
    count -= width;
  } while (count);
  if (!mask) return;
  auto &storage = *state_.storage;
  __m256 values[Groups], keys[Groups];
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned g = 0; g < Groups; ++g) {
    values[g] = _mm256_load_ps(storage.scores + kLanes * g);
    keys[g] = load_ids(storage.ids + kLanes * g);
  }
  unsigned size = state_.size, cursor = state_.cursor;
  while (true) {
    size = std::min(state_.capacity,
                    size + static_cast<unsigned>(ailego_popcount32(mask)));
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      const __m256 id = _mm256_castsi256_ps(_mm256_set1_epi32(ids[lane]));
      const unsigned pos = insert_group<0, Groups>(
          values, keys, _mm256_set1_ps(scores[lane]), id);
      cursor = std::min(cursor, pos);
    }
    scores += width;
    ids += width;
    count -= width;
    if (!count) break;
    width = std::min<int32_t>(kLanes, count);
    mask = qualifying_lanes<Full>(scores, width, bound);
  }
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 8
#endif
  for (unsigned g = 0; g < Groups; ++g) {
    _mm256_store_ps(storage.scores + kLanes * g, values[g]);
    store_ids(storage.ids + kLanes * g, keys[g]);
  }
  state_.size = size;
  state_.cursor = cursor;
}

void FlatBeamAvx2::push_window(const float *scores, const uint32_t *ids,
                               int32_t count) {
  // The pool never shrinks, so most windows see a full pool.
  if (full()) return push_groups<true>(scores, ids, count);
  push_groups<false>(scores, ids, count);
}

template <bool Full>
void FlatBeamAvx2::push_groups(const float *scores, const uint32_t *ids,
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

void FlatBeamAvx2::push_filtered_block(const float *scores, const uint32_t *ids,
                                       int32_t count) {
  if (!state_.capacity || count <= 0) return;
  // Eight YMM register pairs cover 64 rows. Wider windows use the in-memory
  // insertion path so batches don't repeatedly spill the entire retained pool.
  if (state_.blocks <= 8) {
    constexpr int32_t kBatchSize = 64;
    while (count > kBatchSize) {
      push_window(scores, ids, kBatchSize);
      scores += kBatchSize;
      ids += kBatchSize;
      count -= kBatchSize;
    }
    return push_window(scores, ids, count);
  }
  while (count >= static_cast<int32_t>(kLanes)) {
    unsigned mask =
        full()
            ? qualifying_lanes<true>(scores, kLanes, _mm256_set1_ps(top_dist()))
            : qualifying_lanes<false>(scores, kLanes, _mm256_setzero_ps());
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      insert_qualified(ids[lane], scores[lane]);
    }
    scores += kLanes;
    ids += kLanes;
    count -= kLanes;
  }
  for (int32_t i = 0; i < count; ++i) {
    if (admits(scores[i])) insert_qualified(ids[i], scores[i]);
  }
}

inline unsigned BlockBeamAvx2::find_block(float score) const {
  unsigned first = 0;
  unsigned groups = (count_ + kLanes - 1) / kLanes;
  const unsigned limit = capacity_ >= kGroupedLookupMinCapacity ? kLanes : 1;
  while (groups > limit) {
    const unsigned half = groups / 2;
    groups -= half;
    if (maxima_[(first + half) * kLanes - 1] <= score) first += half;
  }
  const __m256 key = _mm256_set1_ps(score);
  if (groups > 1) {
    const unsigned valid = (1u << (groups - 1)) - 1;
    first += ailego_ctz32(
        ~(lanes_before(group_maxima_.data() + first, key) & valid));
  }
  first *= kLanes;
  const unsigned slot =
      ailego_ctz32(~lanes_before(maxima_.data() + first, key));
  return std::min(first + slot, count_ - 1);
}


inline void BlockBeamAvx2::insert_at(unsigned index, uint32_t id, float score) {
  Block &leaf = *order_[index];
  const __m256 value = _mm256_set1_ps(score);
  const __m256 key = _mm256_castsi256_ps(_mm256_set1_epi32(id));
  unsigned pos = ailego_ctz32(~lanes_before(leaf.scores, value));
  if (pos < kLanes) {
    if (leaf.size >= kLanes) {
      // Two aligned reads avoid a partially overlapping load immediately
      // after an earlier insertion updated this leaf.
      _mm256_store_ps(leaf.scores + kLanes,
                      shift_group(_mm256_load_ps(leaf.scores),
                                  _mm256_load_ps(leaf.scores + kLanes)));
      store_ids(leaf.ids + kLanes,
                shift_group(load_ids(leaf.ids), load_ids(leaf.ids + kLanes)));
    }
    insert_half(leaf.scores, leaf.ids, pos, value, key);
  } else {
    pos = ailego_ctz32(~lanes_before(leaf.scores + kLanes, value));
    insert_half(leaf.scores + kLanes, leaf.ids + kLanes, pos, value, key);
    pos += kLanes;
  }
  record_insert(leaf, index, 1u << pos, score);
}

inline unsigned BlockBeamAvx2::insert_slot(float score) {
  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] <= score) ++index;
  }
  return index;
}

void BlockBeamAvx2::insert_qualified(uint32_t id, float score) {
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;
  insert_at(insert_slot(score), id, score);
}

void BlockBeamAvx2::push_filtered_block(const float *scores,
                                        const uint32_t *ids, int32_t count) {
  if (!capacity_ || count <= 0) return;
  // The pool never shrinks, so the admission test changes at most once.
  const int32_t first = full() ? 0 : push_packets<false>(scores, ids, count, 0);
  push_packets<true>(scores, ids, count, first);
}

// Full selects the admission test. The fill phase stops once the pool is full.
template <bool Full>
int32_t BlockBeamAvx2::push_packets(const float *scores, const uint32_t *ids,
                                    int32_t count, int32_t first) {
  while (first < count) {
    if constexpr (!Full) {
      if (full()) break;
    }
    const unsigned width = std::min<int32_t>(kLanes, count - first);
    const __m256i live = _mm256_cmpgt_epi32(
        _mm256_set1_epi32(width), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    const __m256 values = width == kLanes
                              ? _mm256_loadu_ps(scores + first)
                              : _mm256_maskload_ps(scores + first, live);
    unsigned mask =
        admitted_lanes<Full>(values, _mm256_set1_ps(Full ? top_dist() : 0.0f)) &
        ((1u << width) - 1);
    if (mask) {
      const unsigned admitted = ailego_popcount32(mask);
      if (admitted < 3) {
        do {
          const unsigned lane = ailego_ctz32(mask);
          mask &= mask - 1;
          const float score = scores[first + lane];
          insert_at(insert_slot(score), ids[first + lane], score);
        } while (mask);
      } else {
        // Interior maxima stay fixed until a leaf splits. Resolve independent
        // lookups together and update the remaining slots after each split.
        unsigned slots[kLanes]{};
        for (unsigned todo = mask; todo; todo &= todo - 1) {
          const unsigned lane = ailego_ctz32(todo);
          slots[lane] = find_block(scores[first + lane]);
        }
        while (mask) {
          const unsigned lane = ailego_ctz32(mask);
          mask &= mask - 1;
          unsigned index = slots[lane];
          if (order_[index]->size == kWidth) {
            split(index);
            const float pivot = maxima_[index];
            const __m256i where =
                _mm256_loadu_si256(reinterpret_cast<const __m256i *>(slots));
            const __m256i split_index = _mm256_set1_epi32(index);
            const __m256i after = _mm256_cmpgt_epi32(where, split_index);
            const __m256i same = _mm256_cmpeq_epi32(where, split_index);
            const __m256i right = _mm256_castps_si256(
                _mm256_cmp_ps(values, _mm256_set1_ps(pivot), _CMP_GE_OQ));
            const __m256i advance =
                _mm256_or_si256(after, _mm256_and_si256(same, right));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(slots),
                                _mm256_sub_epi32(where, advance));
            // An equal key follows the new left maximum.
            if (scores[first + lane] >= pivot) ++index;
          }
          insert_at(index, ids[first + lane], scores[first + lane]);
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
#endif  // ZVEC_BEAM_AVX2
