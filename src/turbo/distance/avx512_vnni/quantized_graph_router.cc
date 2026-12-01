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
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <turbo/distance/common/quantized_graph_router.h>

namespace zvec::turbo {
namespace {

__attribute__((always_inline)) inline __m512i reduce_products(
    const __m512i *rows) {
  __m512i halves[8], quarters[4], pairs[2];
#pragma GCC unroll 8
  for (size_t i = 0; i < 8; ++i)
    halves[i] = _mm512_add_epi32(
        _mm512_shuffle_i32x4(rows[2 * i], rows[2 * i + 1], 0x44),
        _mm512_shuffle_i32x4(rows[2 * i], rows[2 * i + 1], 0xEE));

#pragma GCC unroll 4
  for (size_t i = 0; i < 4; ++i)
    quarters[i] = _mm512_add_epi32(
        _mm512_shuffle_i32x4(halves[2 * i], halves[2 * i + 1], 0x88),
        _mm512_shuffle_i32x4(halves[2 * i], halves[2 * i + 1], 0xDD));

#pragma GCC unroll 2
  for (size_t i = 0; i < 2; ++i)
    pairs[i] = _mm512_add_epi32(
        _mm512_unpacklo_epi64(quarters[2 * i], quarters[2 * i + 1]),
        _mm512_unpackhi_epi64(quarters[2 * i], quarters[2 * i + 1]));

  const __m512i sums = _mm512_add_epi32(
      _mm512_castps_si512(_mm512_shuffle_ps(
          _mm512_castsi512_ps(pairs[0]), _mm512_castsi512_ps(pairs[1]), 0x88)),
      _mm512_castps_si512(_mm512_shuffle_ps(
          _mm512_castsi512_ps(pairs[0]), _mm512_castsi512_ps(pairs[1]), 0xDD)));
  return _mm512_permutexvar_epi32(
      _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15),
      sums);
}

template <size_t FixedStride = 0>
void score(const QuantizedGraphRouterCenters &g,
           const QuantizedGraphRouterQuery &q, size_t stride, size_t count,
           float factor, bool cosine, float *scores) {
  if constexpr (FixedStride != 0) stride = FixedStride;
  __m512i acc[16];
#pragma GCC unroll 16
  for (size_t i = 0; i < 16; ++i) acc[i] = _mm512_setzero_si512();

  for (size_t d = 0; d < stride; d += 64) {
    const __m512i query = _mm512_loadu_si512(q.codes.data() + d);
#pragma GCC unroll 16
    for (size_t i = 0; i < 16; ++i)
      acc[i] = _mm512_dpbusd_epi32(
          acc[i], _mm512_loadu_si512(g.codes.data() + i * stride + d), query);
  }

  const __m512i dots = reduce_products(acc);
  const __m512 residual =
      _mm512_fmadd_ps(_mm512_loadu_ps(g.scale), _mm512_cvtepi32_ps(dots),
                      _mm512_mul_ps(_mm512_loadu_ps(g.offset),
                                    _mm512_set1_ps(float(q.code_sum))));
  const __m512 value =
      _mm512_fmadd_ps(_mm512_set1_ps(q.scale * factor * (cosine ? 1.f : -2.f)),
                      residual, _mm512_loadu_ps(g.mean_dot));
  _mm512_storeu_ps(scores,
                   cosine ? _mm512_sub_ps(_mm512_setzero_ps(), value) : value);

  for (size_t i = count; i < 16; ++i)
    scores[i] = std::numeric_limits<float>::infinity();
}

bool prepare(const float *rotated_query, const float *mean, size_t projected,
             size_t stride, QuantizedGraphRouterQuery &q) {
  const size_t vectorized = projected & ~size_t{15};
  q.codes.resize(stride);
  std::fill(q.codes.begin() + vectorized, q.codes.end(), int8_t{0});

  __m512 maximum = _mm512_setzero_ps();
  for (size_t d = 0; d < vectorized; d += 16) {
    const __m512 r = _mm512_sub_ps(_mm512_loadu_ps(rotated_query + d),
                                   _mm512_loadu_ps(mean + d));
    if (_mm512_cmp_ps_mask(r, r, _CMP_UNORD_Q)) return false;
    maximum = _mm512_max_ps(
        maximum,
        _mm512_castsi512_ps(_mm512_andnot_si512(
            _mm512_set1_epi32(int32_t(0x80000000u)), _mm512_castps_si512(r))));
  }

  float max_abs = _mm512_reduce_max_ps(maximum);

  for (size_t d = vectorized; d < projected; ++d) {
    const float r = rotated_query[d] - mean[d];
    if (!std::isfinite(r)) return false;
    max_abs = std::max(max_abs, std::abs(r));
  }

  q.scale = max_abs / 127.f;
  if (!std::isfinite(q.scale)) return false;

  const __m512 inverse = _mm512_set1_ps(q.scale > 0 ? 1.f / q.scale : 0.f);
  __m512i sum = _mm512_setzero_si512();
  for (size_t d = 0; d < vectorized; d += 16) {
    const __m512 r = _mm512_sub_ps(_mm512_loadu_ps(rotated_query + d),
                                   _mm512_loadu_ps(mean + d));
    __m512i k =
        _mm512_cvt_roundps_epi32(_mm512_mul_ps(r, inverse),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    k = _mm512_max_epi32(_mm512_set1_epi32(-127),
                         _mm512_min_epi32(_mm512_set1_epi32(127), k));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(q.codes.data() + d),
                     _mm512_cvtsepi32_epi8(k));
    sum = _mm512_add_epi32(sum, k);
  }

  q.code_sum = _mm512_reduce_add_epi32(sum);

  for (size_t d = vectorized; d < projected; ++d) {
    const float v =
        (rotated_query[d] - mean[d]) * (q.scale > 0 ? 1.f / q.scale : 0.f);
    q.codes[d] = int8_t(std::clamp(std::nearbyint(v), -127.f, 127.f));
    q.code_sum += q.codes[d];
  }

  return true;
}

template <size_t Stride>
constexpr QuantizedGraphRouterKernels kernels{score<Stride>, prepare};

}  // namespace

const QuantizedGraphRouterKernels *quantized_graph_router_kernels_vnni(
    size_t stride) {
  switch (stride) {
    case 384:
      return &kernels<384>;
    case 512:
      return &kernels<512>;
    case 768:
      return &kernels<768>;
    case 1024:
      return &kernels<1024>;
    default:
      return &kernels<0>;
  }
}

}  // namespace zvec::turbo
