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

#include "beam_neon.h"

#if defined(ZVEC_TURBO_HAVE_NEON) && defined(__APPLE__) && TARGET_OS_OSX
#include <arm_neon.h>

namespace zvec::turbo {
namespace {
constexpr unsigned kLanes = 4;

unsigned lane_mask(uint32x4_t matches) {
  constexpr uint32_t bits[] = {1, 2, 4, 8};
  return vaddvq_u32(vandq_u32(matches, vld1q_u32(bits)));
}

// Lanes no greater than the key become UINT_MAX. The other lanes retain their
// indices.
unsigned first_greater(const float *keys, float32x4_t key) {
  constexpr uint32_t lanes[] = {0, 1, 2, 3};
  return vminvq_u32(
      vorrq_u32(vcleq_f32(vld1q_f32(keys), key), vld1q_u32(lanes)));
}

// A full pool admits distances below its worst, which also rejects NaN. Until
// then every distance fits.
template <bool Full>
unsigned qualifying_lanes(const float *scores, unsigned count, float cutoff) {
  if constexpr (!Full) return (1u << count) - 1;
  const float32x4_t bound = vdupq_n_f32(cutoff);
  if (count > kLanes) {
    const uint32x4_t first = vcltq_f32(vld1q_f32(scores), bound);
    const uint32x4_t last =
        vcltq_f32(vld1q_f32(scores + count - kLanes), bound);
    const uint16x8_t hits =
        vuzp1q_u16(vreinterpretq_u16_u32(first), vreinterpretq_u16_u32(last));
    constexpr uint8_t bits[] = {1, 2, 4, 8, 16, 32, 64, 128};
    const unsigned mask = vaddv_u8(vand_u8(vmovn_u16(hits), vld1_u8(bits)));
    // Short packets overlap the two loads. Keep one bit per original lane.
    return (mask & 15u) | ((mask >> 4) << (count - kLanes));
  }
  if (count == kLanes) return lane_mask(vcltq_f32(vld1q_f32(scores), bound));
  unsigned mask = 0;
  for (unsigned i = 0; i < count; ++i)
    mask |= static_cast<unsigned>(scores[i] < cutoff) << i;
  return mask;
}

// Each row holds four sorted pairs padded with +infinity. Find the first
// greater lane to preserve insertion order on ties. Move the following rows
// back to front, then open a slot in the insertion row with a lane shift and a
// pair of selects.
unsigned insert_sorted(float *scores, uint32_t *ids, unsigned rows,
                       unsigned size, float score, uint32_t id) {
  unsigned row = 0;
  while (row < rows && scores[kLanes * row + kLanes - 1] <= score) ++row;
  if (row == rows) {
    // A real +infinity sorts after existing +infinities but before padding.
    if (size < rows * kLanes) {
      scores[size] = score;
      ids[size] = id;
    }
    return size;
  }
  for (unsigned r = rows - 1; r > row; --r) {
    const unsigned offset = kLanes * r;
    vst1q_f32(scores + offset, vld1q_f32(scores + offset - 1));
    vst1q_u32(ids + offset, vld1q_u32(ids + offset - 1));
  }
  const unsigned offset = kLanes * row;
  const float32x4_t old = vld1q_f32(scores + offset);
  const uint32x4_t keys = vld1q_u32(ids + offset);
  const float32x4_t value = vdupq_n_f32(score);
  const uint32x4_t before = vcleq_f32(old, value);
  // Inclusive prefix up to the insertion position.
  const uint32x4_t through = vextq_u32(vdupq_n_u32(UINT32_MAX), before, 3);
  vst1q_f32(scores + offset, vbslq_f32(through, vbslq_f32(before, old, value),
                                       vextq_f32(old, old, 3)));
  vst1q_u32(ids + offset,
            vbslq_u32(through, vbslq_u32(before, keys, vdupq_n_u32(id)),
                      vextq_u32(keys, keys, 3)));
  // Each true comparison contributes -1 to the unsigned sum.
  return offset - vaddvq_u32(before);
}

}  // namespace

void FlatBeamNeon::insert_qualified(uint32_t id, float score) {
  const unsigned rows = std::min(state_.blocks, state_.size / kLanes + 1);
  auto &storage = *state_.storage;
  const unsigned pos =
      insert_sorted(storage.scores, storage.ids, rows, state_.size, score, id);
  state_.size += state_.size < state_.capacity;
  state_.cursor = std::min(state_.cursor, pos);
}

void FlatBeamNeon::push_filtered_block(const float *scores, const uint32_t *ids,
                                       int32_t count) {
  if (!capacity()) return;
  const auto insert = [&](unsigned mask, unsigned n, bool filling) {
    while (mask) {
      const unsigned lane = ailego_ctz32(mask);
      mask &= mask - 1;
      // The fill phase inserts NaN as +infinity.
      insert_qualified(ids[lane],
                       filling ? nan_as_infinity(scores[lane]) : scores[lane]);
    }
    scores += n;
    ids += n;
    count -= n;
  };
  // The pool never shrinks. Once full it admits only scores below its worst.
  while (count > 0 && !full()) {
    const unsigned n = std::min<unsigned>(count, 2 * kLanes);
    insert(qualifying_lanes<false>(scores, n, 0.0f), n, true);
  }
  while (count > 0) {
    const unsigned n = std::min<unsigned>(count, 2 * kLanes);
    insert(qualifying_lanes<true>(scores, n, top_dist()), n, false);
  }
}

unsigned BlockBeamNeon::find_block(float score) const {
  unsigned first = 0;
  unsigned groups = (count_ + kLanes - 1) / kLanes;
  const unsigned limit = capacity_ >= kGroupedLookupMinCapacity ? kLanes : 1;
  while (groups > limit) {
    const unsigned half = groups / 2;
    groups -= half;
    if (maxima_[(first + half) * kLanes - 1] <= score) first += half;
  }
  const float32x4_t value = vdupq_n_f32(score);
  if (groups > 1) {
    first += std::min(first_greater(group_maxima_.data() + first, value),
                      groups - 1);
  }
  first *= kLanes;
  return first + std::min(first_greater(maxima_.data() + first, value),
                          count_ - first - 1);
}

void BlockBeamNeon::insert_in_leaf(uint32_t id, float score) {
  unsigned index = find_block(score);
  if (order_[index]->size == kWidth) {
    split(index);
    if (maxima_[index] <= score) ++index;
  }
  Block &block = *order_[index];
  const unsigned pos = insert_sorted(
      block.scores, block.ids, block.size / kLanes + 1, block.size, score, id);
  record_insert(block, index, 1u << pos, score);
}

void BlockBeamNeon::insert_qualified(uint32_t id, float score) {
  if (size_ == capacity_)
    remove_worst();
  else
    ++size_;
  insert_in_leaf(id, score);
}

void BlockBeamNeon::push_filtered_block(const float *scores,
                                        const uint32_t *ids, int32_t count) {
  if (!capacity() || count <= 0) return;
  // The pool never shrinks, so the admission test changes at most once.
  const int32_t first = full() ? 0 : push_packets<false>(scores, ids, count, 0);
  push_packets<true>(scores, ids, count, first);
}

// Full selects the admission test. The fill phase stops once the pool is full.
template <bool Full>
int32_t BlockBeamNeon::push_packets(const float *scores, const uint32_t *ids,
                                    int32_t count, int32_t first) {
  while (first < count) {
    if constexpr (!Full) {
      if (full()) break;
    }
    const unsigned n = std::min<unsigned>(count - first, 2 * kLanes);
    unsigned mask =
        qualifying_lanes<Full>(scores + first, n, Full ? top_dist() : 0.0f);
    if (mask) {
      size_ += vaddv_u8(vcnt_u8(vcreate_u8(mask)));
      do {
        const unsigned lane = first + ailego_ctz32(mask);
        mask &= mask - 1;
        // The fill phase inserts NaN as +infinity.
        insert_in_leaf(ids[lane],
                       Full ? scores[lane] : nan_as_infinity(scores[lane]));
      } while (mask);
      if (size_ > capacity_) trim_tail();
    }
    first += n;
  }
  return first;
}

}  // namespace zvec::turbo
#endif  // ZVEC_TURBO_HAVE_BEAM_NEON
