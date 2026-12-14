// SPDX-License-Identifier: Apache-2.0
// Register-blocked 512-point Hadamard transform.
#pragma once

#include <immintrin.h>
#include <cstddef>

namespace zvec::turbo::avx512::detail {

// The four low order bits of the Hadamard index are lanes of a ZMM vector.
template <int bit>
static inline __m512 lane_stage_512(__m512 x) {
  constexpr unsigned negative = bit == 0   ? 0xaaaa
                                : bit == 1 ? 0xcccc
                                : bit == 2 ? 0xf0f0
                                           : 0xff00;
  const __m512 sign = _mm512_mask_blend_ps(negative, _mm512_set1_ps(1.0F),
                                           _mm512_set1_ps(-1.0F));
  __m512 partner;
  if constexpr (bit == 0) partner = _mm512_permute_ps(x, 0xb1);
  if constexpr (bit == 1) partner = _mm512_permute_ps(x, 0x4e);
  if constexpr (bit == 2) partner = _mm512_shuffle_f32x4(x, x, 0xb1);
  if constexpr (bit == 3) partner = _mm512_shuffle_f32x4(x, x, 0x4e);
  return _mm512_fmadd_ps(x, sign, partner);
}

template <int bit, typename... Registers>
static inline void apply_lane_stage(Registers &...rows) {
  ((rows = lane_stage_512<bit>(rows)), ...);
}

static inline void butterfly_512(__m512 &a, __m512 &b) {
  const __m512 sum = _mm512_add_ps(a, b);
  b = _mm512_sub_ps(a, b);
  a = sum;
}

// Apply the final scale during stores. The unscaled Turbo transform uses 1.
static inline void fht_512(float *data, float factor) {
  for (size_t block = 0; block < 512; block += 128) {
    float *p = data + block;
    __m512 a = _mm512_loadu_ps(p), b = _mm512_loadu_ps(p + 16);
    __m512 c = _mm512_loadu_ps(p + 32), d = _mm512_loadu_ps(p + 48);
    __m512 e = _mm512_loadu_ps(p + 64), f = _mm512_loadu_ps(p + 80);
    __m512 g = _mm512_loadu_ps(p + 96), h = _mm512_loadu_ps(p + 112);
    apply_lane_stage<0>(a, b, c, d, e, f, g, h);
    apply_lane_stage<1>(a, b, c, d, e, f, g, h);
    apply_lane_stage<2>(a, b, c, d, e, f, g, h);
    apply_lane_stage<3>(a, b, c, d, e, f, g, h);
    butterfly_512(a, b);
    butterfly_512(c, d);
    butterfly_512(e, f);
    butterfly_512(g, h);
    butterfly_512(a, c);
    butterfly_512(b, d);
    butterfly_512(e, g);
    butterfly_512(f, h);
    butterfly_512(a, e);
    butterfly_512(b, f);
    butterfly_512(c, g);
    butterfly_512(d, h);
    _mm512_storeu_ps(p, a);
    _mm512_storeu_ps(p + 16, b);
    _mm512_storeu_ps(p + 32, c);
    _mm512_storeu_ps(p + 48, d);
    _mm512_storeu_ps(p + 64, e);
    _mm512_storeu_ps(p + 80, f);
    _mm512_storeu_ps(p + 96, g);
    _mm512_storeu_ps(p + 112, h);
  }
  const __m512 scale = _mm512_set1_ps(factor);
  for (size_t i = 0; i < 128; i += 16) {
    float *p = data + i;
    __m512 a = _mm512_loadu_ps(p), b = _mm512_loadu_ps(p + 128);
    __m512 c = _mm512_loadu_ps(p + 256), d = _mm512_loadu_ps(p + 384);
    butterfly_512(a, b);
    butterfly_512(c, d);
    butterfly_512(a, c);
    butterfly_512(b, d);
    _mm512_storeu_ps(p, _mm512_mul_ps(a, scale));
    _mm512_storeu_ps(p + 128, _mm512_mul_ps(b, scale));
    _mm512_storeu_ps(p + 256, _mm512_mul_ps(c, scale));
    _mm512_storeu_ps(p + 384, _mm512_mul_ps(d, scale));
  }
}

}  // namespace zvec::turbo::avx512::detail
