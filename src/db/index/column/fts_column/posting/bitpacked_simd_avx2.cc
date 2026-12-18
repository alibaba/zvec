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

#include "bitpacked_simd_avx2.h"

#if defined(__AVX2__) || \
    (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86)))

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "bitpacked_simd_sse41.h"

#ifdef _MSC_VER
#include <intrin.h>
static inline int ctz_u32(unsigned int v) {
  unsigned long index;
  _BitScanForward(&index, v);
  return static_cast<int>(index);
}
#else
static inline int ctz_u32(unsigned int v) {
  return __builtin_ctz(v);
}
#endif

namespace zvec::fts::simd {

// ------------------------------------------------------------
// avx2_max_128
// ------------------------------------------------------------

void avx2_max_128(const uint32_t *deltas, const uint32_t *tfs,
                  const uint32_t *doc_lens, size_t start, uint32_t count,
                  uint32_t &max_delta, uint32_t &max_tf, uint32_t &max_dl) {
  __m256i vmax_delta = _mm256_setzero_si256();
  __m256i vmax_tf = _mm256_setzero_si256();
  __m256i vmax_dl = _mm256_setzero_si256();

  for (uint32_t i = 0; i < count; i += 8) {
    vmax_delta = _mm256_max_epu32(
        vmax_delta, _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(&deltas[start + i])));
    vmax_tf = _mm256_max_epu32(
        vmax_tf,
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&tfs[start + i])));
    vmax_dl = _mm256_max_epu32(
        vmax_dl, _mm256_loadu_si256(
                     reinterpret_cast<const __m256i *>(&doc_lens[start + i])));
  }

  // Horizontal max: reduce 8 lanes to scalar
  auto hmax = [](__m256i v) -> uint32_t {
    // Reduce 256-bit to 128-bit by taking max of high and low halves
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epu32(lo, hi);
    // Reduce 128-bit to scalar
    m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_epu32(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    return static_cast<uint32_t>(_mm_extract_epi32(m, 0));
  };

  max_delta = hmax(vmax_delta);
  max_tf = hmax(vmax_tf);
  max_dl = hmax(vmax_dl);
}

// ------------------------------------------------------------
// avx2_pack_uint32_128 — fallback to SSE4.1
// ------------------------------------------------------------

void avx2_pack_uint32_128(const uint32_t *in, uint8_t bitwidth, uint8_t *out) {
  // FastPForLib does not provide AVX2 bitpacking; delegate to SSE4.1.
  sse41_pack_uint32_128(in, bitwidth, out);
}

// ------------------------------------------------------------
// avx2_unpack_uint32_128 — fallback to SSE4.1
// ------------------------------------------------------------

void avx2_unpack_uint32_128(const uint8_t *in, uint8_t bitwidth,
                            uint32_t *out) {
  // FastPForLib does not provide AVX2 bitpacking; delegate to SSE4.1.
  sse41_unpack_uint32_128(in, bitwidth, out);
}

// ------------------------------------------------------------
// avx2_prefix_sum_128
// ------------------------------------------------------------

void avx2_prefix_sum_128(const uint32_t *deltas, uint32_t min_doc_id,
                         uint32_t /*count*/, uint32_t *out) {
  // Process 8 elements per iteration (16 groups of 8 = 128 elements).
  // Within each 256-bit register we compute a prefix-sum, then propagate
  // the carry (last element) to the next group.
  __m256i carry = _mm256_set1_epi32(static_cast<int>(min_doc_id - deltas[0]));

  for (uint32_t g = 0; g < 16; ++g) {
    __m256i v =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&deltas[g * 8]));

    // In-register prefix-sum for 8 elements (two 128-bit lanes independently,
    // then cross-lane fixup).

    // Step 1: shift by 1 element (4 bytes) within each 128-bit lane
    __m256i shifted1 = _mm256_bslli_epi128(v, 4);
    v = _mm256_add_epi32(v, shifted1);

    // Step 2: shift by 2 elements (8 bytes) within each 128-bit lane
    __m256i shifted2 = _mm256_bslli_epi128(v, 8);
    v = _mm256_add_epi32(v, shifted2);

    // Step 3: cross-lane fixup — high lane needs the sum of the low lane's
    // last element (index 3) added to all its elements.
    // Broadcast low lane's element[3] to all positions of high lane.
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i lo_last = _mm_shuffle_epi32(lo, _MM_SHUFFLE(3, 3, 3, 3));
    __m256i cross = _mm256_set_m128i(lo_last, _mm_setzero_si128());
    v = _mm256_add_epi32(v, cross);

    // Add carry from previous group
    v = _mm256_add_epi32(v, carry);

    _mm256_storeu_si256(reinterpret_cast<__m256i *>(&out[g * 8]), v);

    // Broadcast the last element (index 7) as carry for next group.
    // Element 7 is in the high lane at position 3.
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i hi_last = _mm_shuffle_epi32(hi, _MM_SHUFFLE(3, 3, 3, 3));
    carry = _mm256_set_m128i(hi_last, hi_last);
  }
}

// ------------------------------------------------------------
// avx2_find_first_ge
// ------------------------------------------------------------

size_t avx2_find_first_ge(const uint32_t *arr, uint32_t size, uint32_t target,
                          size_t start) {
  const __m256i vtarget = _mm256_set1_epi32(static_cast<int>(target));
  const __m256i sign_bit = _mm256_set1_epi32(static_cast<int>(0x80000000u));
  const __m256i starget = _mm256_xor_si256(vtarget, sign_bit);

  size_t i = start;
  // Scalar until aligned to 4-element boundary (minimum for unaligned AVX2)
  for (; i < size && (i & 3); ++i) {
    if (arr[i] >= target) {
      return i;
    }
  }
  // SIMD scan: 8 elements at a time
  for (; i + 8 <= size; i += 8) {
    __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&arr[i]));
    __m256i sv = _mm256_xor_si256(v, sign_bit);
    // cmpgt: sv < starget means arr[i] < target
    __m256i cmp = _mm256_cmpgt_epi32(starget, sv);
    int mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
    if (mask != 0xFF) {
      // At least one element >= target
      int first = ctz_u32(static_cast<unsigned int>(~mask & 0xFF));
      return i + first;
    }
  }
  // Scalar tail
  for (; i < size; ++i) {
    if (arr[i] >= target) {
      return i;
    }
  }
  return size;
}

void avx2_prefix_sum_gap1_128(const uint32_t *gaps, uint32_t first,
                              uint32_t *out) {
  __m256i carry = _mm256_set1_epi32(static_cast<int>(first - gaps[0]));
  const __m256i ones = _mm256_set1_epi32(1);
  const __m256i first_ones = _mm256_set_epi32(1, 1, 1, 1, 1, 1, 1, 0);
  const __m256i all_sevens = _mm256_set1_epi32(7);
  const __m256i lo_bcast = _mm256_set_epi32(3, 3, 3, 3, 0, 0, 0, 0);
  const __m256i hi_mask = _mm256_set_epi32(-1, -1, -1, -1, 0, 0, 0, 0);
  for (uint32_t g = 0; g < 16; g += 2) {
    __m256i v0 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(&gaps[g * 8]));
    __m256i v1 = _mm256_loadu_si256(
        reinterpret_cast<const __m256i *>(&gaps[(g + 1) * 8]));
    v0 = _mm256_add_epi32(v0, g == 0 ? first_ones : ones);
    v1 = _mm256_add_epi32(v1, ones);

    v0 = _mm256_add_epi32(v0, _mm256_bslli_epi128(v0, 4));
    v1 = _mm256_add_epi32(v1, _mm256_bslli_epi128(v1, 4));

    v0 = _mm256_add_epi32(v0, _mm256_bslli_epi128(v0, 8));
    v1 = _mm256_add_epi32(v1, _mm256_bslli_epi128(v1, 8));

    __m256i t0 =
        _mm256_and_si256(_mm256_permutevar8x32_epi32(v0, lo_bcast), hi_mask);
    __m256i t1 =
        _mm256_and_si256(_mm256_permutevar8x32_epi32(v1, lo_bcast), hi_mask);
    v0 = _mm256_add_epi32(v0, t0);
    v1 = _mm256_add_epi32(v1, t1);

    v0 = _mm256_add_epi32(v0, carry);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(&out[g * 8]), v0);
    carry = _mm256_permutevar8x32_epi32(v0, all_sevens);

    v1 = _mm256_add_epi32(v1, carry);
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(&out[(g + 1) * 8]), v1);
    carry = _mm256_permutevar8x32_epi32(v1, all_sevens);
  }
}

// Keep exact IEEE-754 non-FMA rounding to match the -march=x86-64 scalar path
// bit-for-bit (0 ULP) even when compiled with -march=core-avx2.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
float avx2_bm25_score_batch(float weight, const uint32_t *tfs,
                            const uint32_t *dls, size_t count, float k1,
                            float b, float avg_dl, float *scores) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float k1_plus_1 = k1 + 1.0f;
  const float one_minus_b = 1.0f - b;
  const __m256 vk1 = _mm256_set1_ps(k1);
  const __m256 vk1p1 = _mm256_set1_ps(k1_plus_1);
  const __m256 vb = _mm256_set1_ps(b);
  const __m256 vomb = _mm256_set1_ps(one_minus_b);
  const __m256 vavg = _mm256_set1_ps(avg_dl);
  const __m256 vweight = _mm256_set1_ps(weight);
  __m256 vmax = _mm256_setzero_ps();
  bool non_finite = false;

  size_t i = 0;
  for (; i + 8 <= count; i += 8) {
    const __m256i vtf_i =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(tfs + i));
    const __m256i vdl_i =
        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(dls + i));
    if (_mm256_movemask_ps(
            _mm256_castsi256_ps(_mm256_or_si256(vtf_i, vdl_i))) != 0) {
      for (size_t k = i; k < i + 8; ++k) {
        const float tf = static_cast<float>(tfs[k]);
        const float dl = static_cast<float>(dls[k]);
        const float tf_norm =
            tf * k1_plus_1 / (tf + k1 * (one_minus_b + b * dl / avg_dl));
        scores[k] = weight * tf_norm;
        if (!std::isfinite(tf_norm)) {
          non_finite = true;
        } else {
          vmax = _mm256_max_ps(vmax, _mm256_set1_ps(tf_norm));
        }
      }
      continue;
    }
    const __m256 vtf = _mm256_cvtepi32_ps(vtf_i);
    const __m256 vdl = _mm256_cvtepi32_ps(vdl_i);
    const __m256 vnum = _mm256_mul_ps(vtf, vk1p1);
    const __m256 vdl_ratio = _mm256_div_ps(_mm256_mul_ps(vb, vdl), vavg);
    const __m256 vden =
        _mm256_add_ps(vtf, _mm256_mul_ps(vk1, _mm256_add_ps(vomb, vdl_ratio)));
    const __m256 vnorm = _mm256_div_ps(vnum, vden);
    _mm256_storeu_ps(scores + i, _mm256_mul_ps(vweight, vnorm));
    if (_mm256_movemask_ps(_mm256_cmp_ps(vnorm, vnorm, _CMP_UNORD_Q)) != 0) {
      non_finite = true;
    }
    vmax = _mm256_max_ps(vmax, vnorm);
  }
  __m128 lo = _mm256_castps256_ps128(vmax);
  __m128 hi = _mm256_extractf128_ps(vmax, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  float max_norm =
      non_finite ? std::numeric_limits<float>::infinity() : _mm_cvtss_f32(m);
  if (!std::isfinite(max_norm)) {
    max_norm = std::numeric_limits<float>::infinity();
  }
  for (; i < count; ++i) {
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

#else  // !defined(__AVX2__) && !(defined(_MSC_VER) && (defined(_M_X64) ||
       // defined(_M_IX86)))

#include "bitpacked_simd_scalar.h"

// Delegate to scalar when AVX2 is not enabled for this translation unit.
namespace zvec::fts::simd {

void avx2_max_128(const uint32_t *deltas, const uint32_t *tfs,
                  const uint32_t *doc_lens, size_t start, uint32_t count,
                  uint32_t &max_delta, uint32_t &max_tf, uint32_t &max_dl) {
  scalar_max_128(deltas, tfs, doc_lens, start, count, max_delta, max_tf,
                 max_dl);
}

void avx2_pack_uint32_128(const uint32_t *in, uint8_t bitwidth, uint8_t *out) {
  scalar_pack_uint32_128(in, bitwidth, out);
}

void avx2_unpack_uint32_128(const uint8_t *in, uint8_t bitwidth,
                            uint32_t *out) {
  scalar_unpack_uint32_128(in, bitwidth, out);
}

void avx2_prefix_sum_128(const uint32_t *deltas, uint32_t min_doc_id,
                         uint32_t count, uint32_t *out) {
  scalar_prefix_sum_128(deltas, min_doc_id, count, out);
}

void avx2_prefix_sum_gap1_128(const uint32_t *gaps, uint32_t first,
                              uint32_t *out) {
  scalar_prefix_sum_gap1_128(gaps, first, out);
}

size_t avx2_find_first_ge(const uint32_t *arr, uint32_t size, uint32_t target,
                          size_t start) {
  return scalar_find_first_ge(arr, size, target, start);
}

float avx2_bm25_score_batch(float weight, const uint32_t *tfs,
                            const uint32_t *dls, size_t count, float k1,
                            float b, float avg_dl, float *scores) {
  return scalar_bm25_score_batch(weight, tfs, dls, count, k1, b, avg_dl,
                                 scores);
}

}  // namespace zvec::fts::simd

#endif  // defined(__AVX2__)
