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

#include <immintrin.h>
#include <cstddef>
#include <cstdint>

namespace zvec::turbo {

// At n <= 4096, each signed 32-bit lane is bounded by
// 256 * 255 * 32768 < INT32_MAX. Widen before the final horizontal sum.
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline int64_t
quantized_graph_center_dot_vnni(const uint8_t *c, const int16_t *q, size_t n) {
  __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
  __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
  size_t i = 0;

  for (; i + 128 <= n; i += 128) {
    a0 = _mm512_dpwssd_epi32(a0,
                             _mm512_cvtepu8_epi16(_mm256_loadu_si256(
                                 reinterpret_cast<const __m256i *>(c + i + 0))),
                             _mm512_loadu_si512(q + i + 0));
    a1 = _mm512_dpwssd_epi32(
        a1,
        _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + i + 32))),
        _mm512_loadu_si512(q + i + 32));
    a2 = _mm512_dpwssd_epi32(
        a2,
        _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + i + 64))),
        _mm512_loadu_si512(q + i + 64));
    a3 = _mm512_dpwssd_epi32(
        a3,
        _mm512_cvtepu8_epi16(
            _mm256_loadu_si256(reinterpret_cast<const __m256i *>(c + i + 96))),
        _mm512_loadu_si512(q + i + 96));
  }

  __m512i acc =
      _mm512_add_epi32(_mm512_add_epi32(a0, a1), _mm512_add_epi32(a2, a3));
  for (; i + 32 <= n; i += 32)
    acc = _mm512_dpwssd_epi32(acc,
                              _mm512_cvtepu8_epi16(_mm256_loadu_si256(
                                  reinterpret_cast<const __m256i *>(c + i))),
                              _mm512_loadu_si512(q + i));

  const __m512i wide = _mm512_add_epi64(
      _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc)),
      _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(acc, 1)));
  int64_t sum = _mm512_reduce_add_epi64(wide);

  for (; i < n; ++i) sum += int64_t(c[i]) * q[i];
  return sum;
}

}  // namespace zvec::turbo
