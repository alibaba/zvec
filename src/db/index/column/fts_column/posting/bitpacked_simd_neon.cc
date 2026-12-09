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

#include "bitpacked_simd_neon.h"

#if defined(ZVEC_FTS_NEON)
#include <algorithm>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <arm_neon.h>

namespace zvec::fts::simd {
namespace {

inline uint32x4_t load_u32x4(const uint8_t *ptr) {
  uint32x4_t v;
  std::memcpy(&v, ptr, sizeof(v));
  return v;
}

inline void store_u32x4(uint8_t *ptr, uint32x4_t v) {
  std::memcpy(ptr, &v, sizeof(v));
}

template <int W, size_t K>
inline void pack_step(const uint32_t *in, uint8_t *out, uint32x4_t &acc) {
  constexpr int bit = static_cast<int>(K) * W;
  constexpr int w = bit / 32;
  constexpr int b = bit % 32;
  const uint32x4_t v =
      load_u32x4(reinterpret_cast<const uint8_t *>(in + K * 4));
  if constexpr (b == 0) {
    acc = v;
  } else {
    acc = vorrq_u32(acc, vshlq_n_u32(v, b));
  }
  if constexpr (b + W >= 32) {
    store_u32x4(out + w * 16, acc);
    if constexpr (b + W > 32) {
      acc = vshrq_n_u32(v, 32 - b);
    } else {
      acc = vdupq_n_u32(0);
    }
  }
}

template <int W, size_t... Ks>
inline void pack_all(const uint32_t *in, uint8_t *out,
                     std::index_sequence<Ks...>) {
  uint32x4_t acc = vdupq_n_u32(0);
  (pack_step<W, Ks>(in, out, acc), ...);
}

template <int W, size_t K>
inline void unpack_step(const uint8_t *in, uint32_t *out, uint32x4_t &cur,
                        uint32x4_t mask) {
  constexpr int bit = static_cast<int>(K) * W;
  constexpr int w = bit / 32;
  constexpr int b = bit % 32;
  uint32x4_t v = cur;
  if constexpr (b > 0) {
    v = vshrq_n_u32(cur, b);
  }
  if constexpr (b + W == 32) {
    if constexpr (K < 31) {
      cur = load_u32x4(in + (w + 1) * 16);
    }
  } else if constexpr (b + W > 32) {
    cur = load_u32x4(in + (w + 1) * 16);
    v = vandq_u32(vorrq_u32(v, vshlq_n_u32(cur, 32 - b)), mask);
  } else {
    v = vandq_u32(v, mask);
  }
  store_u32x4(reinterpret_cast<uint8_t *>(out + K * 4), v);
}

template <int W, size_t... Ks>
inline void unpack_all(const uint8_t *in, uint32_t *out,
                       std::index_sequence<Ks...>) {
  const uint32x4_t mask = vdupq_n_u32((uint32_t{1} << W) - 1u);
  uint32x4_t cur = load_u32x4(in);
  (unpack_step<W, Ks>(in, out, cur, mask), ...);
}

}  // namespace

void neon_max_128(const uint32_t *deltas, const uint32_t *tfs,
                  const uint32_t *doc_lens, size_t start, uint32_t count,
                  uint32_t &max_delta, uint32_t &max_tf, uint32_t &max_dl) {
  uint32x4_t vd = vdupq_n_u32(0);
  uint32x4_t vt = vdupq_n_u32(0);
  uint32x4_t vl = vdupq_n_u32(0);
  uint32_t i = 0;
  for (; i + 4 <= count; i += 4) {
    vd = vmaxq_u32(
        vd, load_u32x4(reinterpret_cast<const uint8_t *>(deltas + start + i)));
    vt = vmaxq_u32(
        vt, load_u32x4(reinterpret_cast<const uint8_t *>(tfs + start + i)));
    vl = vmaxq_u32(
        vl,
        load_u32x4(reinterpret_cast<const uint8_t *>(doc_lens + start + i)));
  }
  uint32_t md = vmaxvq_u32(vd);
  uint32_t mt = vmaxvq_u32(vt);
  uint32_t ml = vmaxvq_u32(vl);
  for (; i < count; ++i) {
    md = std::max(md, deltas[start + i]);
    mt = std::max(mt, tfs[start + i]);
    ml = std::max(ml, doc_lens[start + i]);
  }
  max_delta = md;
  max_tf = mt;
  max_dl = ml;
}

// clang-format off
#define ZVEC_NEON_FOR_WIDTHS(F)                 \
  F(1)  F(2)  F(3)  F(4)  F(5)  F(6)  F(7)  F(8)  \
  F(9)  F(10) F(11) F(12) F(13) F(14) F(15) F(16) \
  F(17) F(18) F(19) F(20) F(21) F(22) F(23) F(24) \
  F(25) F(26) F(27) F(28) F(29) F(30) F(31)
// clang-format on

void neon_pack_uint32_128(const uint32_t *in, uint8_t bitwidth, uint8_t *out) {
  if (bitwidth == 0 || bitwidth >= 32) {
    if (bitwidth >= 32) {
      std::memcpy(out, in, 128 * sizeof(uint32_t));
    }
    return;
  }
  switch (bitwidth) {
#define CASE_PACK(W)                                      \
  case W:                                                 \
    pack_all<W>(in, out, std::make_index_sequence<32>{}); \
    return;
    ZVEC_NEON_FOR_WIDTHS(CASE_PACK)
#undef CASE_PACK
    default:
      return;
  }
}

void neon_unpack_uint32_128(const uint8_t *in, uint8_t bitwidth,
                            uint32_t *out) {
  if (bitwidth == 0) {
    std::memset(out, 0, 128 * sizeof(uint32_t));
    return;
  }
  if (bitwidth >= 32) {
    std::memcpy(out, in, 128 * sizeof(uint32_t));
    return;
  }
  switch (bitwidth) {
#define CASE_UNPACK(W)                                      \
  case W:                                                   \
    unpack_all<W>(in, out, std::make_index_sequence<32>{}); \
    return;
    ZVEC_NEON_FOR_WIDTHS(CASE_UNPACK)
#undef CASE_UNPACK
    default:
      return;
  }
}
#undef ZVEC_NEON_FOR_WIDTHS

void neon_prefix_sum_128(const uint32_t *deltas, uint32_t min_doc_id,
                         uint32_t count, uint32_t *out) {
  if (count == 0) {
    return;
  }
  const uint32x4_t zero = vdupq_n_u32(0);
  uint32x4_t carry = vdupq_n_u32(min_doc_id);
  uint32_t i = 0;
  for (; i + 4 <= count; i += 4) {
    uint32x4_t x = load_u32x4(reinterpret_cast<const uint8_t *>(deltas + i));
    if (i == 0) {
      x = vsetq_lane_u32(0, x, 0);
    }
    x = vaddq_u32(x, vextq_u32(zero, x, 3));
    x = vaddq_u32(x, vextq_u32(zero, x, 2));
    x = vaddq_u32(x, carry);
    store_u32x4(reinterpret_cast<uint8_t *>(out + i), x);
    carry = vdupq_n_u32(vgetq_lane_u32(x, 3));
  }
  for (; i < count; ++i) {
    out[i] = (i == 0) ? min_doc_id : (out[i - 1] + deltas[i]);
  }
}

size_t neon_find_first_ge(const uint32_t *arr, uint32_t size, uint32_t target,
                          size_t start) {
  if (start >= size) {
    return size;
  }
  const uint32x4_t vt = vdupq_n_u32(target);
  size_t i = start;
  while (size - i >= 4) {
    const uint32x4_t v = load_u32x4(reinterpret_cast<const uint8_t *>(arr + i));
    const uint32x4_t cmp = vcgeq_u32(v, vt);
    if (vmaxvq_u32(cmp) != 0) {
      while (arr[i] < target) {
        ++i;
      }
      return i;
    }
    i += 4;
  }
  while (i < size && arr[i] < target) {
    ++i;
  }
  return i;
}

void neon_prefix_sum_gap1_128(const uint32_t *gaps, uint32_t first,
                              uint32_t *out) {
  const uint32x4_t zero = vdupq_n_u32(0);
  const uint32x4_t ones = vdupq_n_u32(1);
  const uint32x4_t first_ones = vsetq_lane_u32(0, ones, 0);
  uint32x4_t carry = vdupq_n_u32(first);
  for (uint32_t i = 0; i < 128; i += 4) {
    uint32x4_t x = load_u32x4(reinterpret_cast<const uint8_t *>(gaps + i));
    x = vaddq_u32(x, i == 0 ? first_ones : ones);
    x = vaddq_u32(x, vextq_u32(zero, x, 3));
    x = vaddq_u32(x, vextq_u32(zero, x, 2));
    x = vaddq_u32(x, carry);
    store_u32x4(reinterpret_cast<uint8_t *>(out + i), x);
    carry = vdupq_n_u32(vgetq_lane_u32(x, 3));
  }
}

float neon_bm25_score_batch(float weight, const uint32_t *tfs,
                            const uint32_t *dls, size_t count, float k1,
                            float b, float avg_dl, float *scores) {
  const float k1_plus_1 = k1 + 1.0f;
  const float one_minus_b = 1.0f - b;
  float max_norm = 0.0f;
  for (size_t i = 0; i < count; ++i) {
    const float tf = static_cast<float>(tfs[i]);
    const float dl = static_cast<float>(dls[i]);
    const float tf_norm =
        tf * k1_plus_1 / (tf + k1 * (one_minus_b + b * dl / avg_dl));
    scores[i] = weight * tf_norm;
    max_norm = std::isfinite(tf_norm) ? std::max(max_norm, tf_norm)
                                      : std::numeric_limits<float>::infinity();
  }
  return max_norm;
}

}  // namespace zvec::fts::simd

#endif  // ZVEC_FTS_NEON
