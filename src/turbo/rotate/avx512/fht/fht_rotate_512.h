// SPDX-License-Identifier: Apache-2.0
// AVX-512 specialization of RaBitQ's FHT/Kac rotation.
#pragma once

#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "turbo/rotate/common/fht_common.h"
#include "fht_512.h"

namespace zvec::turbo::avx512::detail {

static inline __m512 flip_16(__m512 x, const uint8_t *signs) {
  uint16_t mask;
  std::memcpy(&mask, signs, sizeof(mask));
  const __m512i bits = _mm512_castps_si512(x);
  const __m512i sign = _mm512_set1_epi32(INT32_MIN);
  return _mm512_castsi512_ps(_mm512_mask_xor_epi32(bits, mask, bits, sign));
}

static inline void flip_signs_512(float *data, size_t dim,
                                  const uint8_t *signs) {
  for (size_t i = 0; i < dim; i += 16) {
    const __m512 x = _mm512_loadu_ps(data + i);
    _mm512_storeu_ps(data + i, flip_16(x, signs + i / 8));
  }
}

static inline void kacs_walk_flip_512(float *data, size_t dim,
                                      const uint8_t *signs) {
  const size_t half = dim / 2;
  for (size_t i = 0; i < half; i += 16) {
    __m512 a = _mm512_loadu_ps(data + i);
    __m512 b = _mm512_loadu_ps(data + half + i);
    butterfly_512(a, b);
    _mm512_storeu_ps(data + i, flip_16(a, signs + i / 8));
    _mm512_storeu_ps(data + half + i, flip_16(b, signs + (half + i) / 8));
  }
}

static inline void kacs_walk_rescale_512(float *data, size_t dim) {
  const size_t half = dim / 2;
  const __m512 scale = _mm512_set1_ps(0.25F);
  for (size_t i = 0; i < half; i += 16) {
    __m512 a = _mm512_loadu_ps(data + i);
    __m512 b = _mm512_loadu_ps(data + half + i);
    butterfly_512(a, b);
    _mm512_storeu_ps(data + i, _mm512_mul_ps(a, scale));
    _mm512_storeu_ps(data + half + i, _mm512_mul_ps(b, scale));
  }
}

// Inspect unsigned float magnitudes so even a signaling NaN can fall back
// without changing floating-point exception state. The caller can apply the
// first sign mask while the input is already in registers.
template <typename Visit>
static inline bool fht_check_magnitudes(const float *input, size_t dim,
                                        float limit, Visit visit) {
  __m512i largest = _mm512_setzero_si512();
  const __m512i magnitude = _mm512_set1_epi32(0x7fffffff);
  for (size_t i = 0; i < dim; i += 16) {
    const __m512 x = _mm512_loadu_ps(input + i);
    largest = _mm512_max_epu32(
        largest, _mm512_and_si512(_mm512_castps_si512(x), magnitude));
    visit(x, i);
  }
  return !_mm512_cmpge_epu32_mask(largest,
                                  _mm512_castps_si512(_mm512_set1_ps(limit)));
}

// Callers supply four consecutive sign masks. On failure the original dim
// input values are available for the caller's fallback, including in place.
static inline bool try_fht_rotate_512(const float *in, float *out, size_t dim,
                                      size_t padded, size_t trunc_dim,
                                      float factor, const uint8_t *flip) {
  if (trunc_dim != 512 || dim < 512 || dim >= 1024 || padded < dim ||
      padded > 1024 || padded % 32 != 0 ||
      (_mm_getcsr() & _MM_MASK_MASK) != _MM_MASK_MASK) {
    return false;
  }
  const uintptr_t src = reinterpret_cast<uintptr_t>(in);
  const uintptr_t dst = reinterpret_cast<uintptr_t>(out);
  const bool in_place = in == out;
  if (!in_place && (src < dst ? dst - src < dim * sizeof(float)
                              : src - dst < padded * sizeof(float))) {
    return false;
  }

  // Each FHT grows magnitudes by at most 512. Scaling by at most 1/16
  // followed by a Kac walk grows them at most 64-fold. The fourth FHT stays
  // finite for |x| < 2^100. Compare the positive scale by its float bits.
  uint32_t factor_bits;
  std::memcpy(&factor_bits, &factor, sizeof(factor_bits));
  if (factor_bits == 0 || factor_bits > 0x3d800000U) return false;
  // Flip the padded zeros as well, preserving their sign bits.
  if (dim != padded) {
    if (!in_place) std::memcpy(out, in, dim * sizeof(float));
    std::memset(out + dim, 0, (padded - dim) * sizeof(float));
    in = out;
  }
  if (!fht_check_magnitudes(
          in, padded, 0x1p100F, [&](const __m512 x, size_t i) {
            _mm512_storeu_ps(out + i, flip_16(x, flip + i / 8));
          })) {
    // XOR is its own inverse, even for signed zeros and signaling NaNs.
    if (in_place) flip_signs_512(out, padded, flip);
    return false;
  }

  const size_t flip_offset = padded / 8;
  if (padded == trunc_dim) {
    fht_512(out, factor);
    for (size_t round = 1; round < 4; ++round) {
      const uint8_t *signs = flip + round * flip_offset;
      flip_signs_512(out, padded, signs);
      fht_512(out, factor);
    }
    return true;
  }
  fht_kac_rounds(
      out, out + (padded - trunc_dim), flip, flip_offset,
      [factor](float *block) { fht_512(block, factor); },
      [&](const uint8_t *signs) { kacs_walk_flip_512(out, padded, signs); });
  kacs_walk_rescale_512(out, padded);
  return true;
}

}  // namespace zvec::turbo::avx512::detail
