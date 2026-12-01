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
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace zvec::turbo {

__attribute__((target("avx512f"))) inline void
quantized_graph_locate_bins_avx512(const float *distances, uint32_t *bins,
                                   size_t count, float inverse, uint32_t last) {
  const __m512 top = _mm512_set1_ps(float(last - 1));
  const __m512 zero = _mm512_setzero_ps();
  for (size_t i = 0; i < count; i += 16) {
    const auto lanes = std::min(size_t{16}, count - i);
    const __mmask16 active = __mmask16((1u << lanes) - 1);
    const __m512 d = _mm512_maskz_loadu_ps(active, distances + i);
    const __m512 x = _mm512_mul_ps(d, _mm512_set1_ps(inverse));
    const __m512 bounded = _mm512_max_ps(zero, _mm512_min_ps(x, top));
    const __m512i b = _mm512_maskz_add_epi32(
        _mm512_cmp_ps_mask(d, zero, _CMP_GE_OQ), _mm512_cvttps_epi32(bounded),
        _mm512_set1_epi32(1));
    _mm512_mask_storeu_epi32(bins + i, active, b);
  }
}

__attribute__((target("avx512f"))) inline uint32_t
quantized_graph_admissible_mask_avx512(const uint32_t *bins, size_t count,
                                       float worst, float allowance,
                                       float width) {
  assert(count <= 32);
  uint32_t keep = 0;

  for (size_t offset = 0; offset < count; offset += 16) {
    const size_t lanes = std::min(size_t{16}, count - offset);
    const __mmask16 valid = __mmask16((uint32_t{1} << lanes) - 1);
    const __m512i b = _mm512_maskz_loadu_epi32(valid, bins + offset);

    const __m512 product = _mm512_mul_ps(
        _mm512_cvtepi32_ps(_mm512_sub_epi32(b, _mm512_set1_epi32(1))),
        _mm512_set1_ps(width));
    const __mmask16 ordinary =
        _mm512_cmp_ps_mask(product, _mm512_setzero_ps(), _CMP_GT_OQ) &
        _mm512_cmp_ps_mask(
            product, _mm512_set1_ps(std::numeric_limits<float>::infinity()),
            _CMP_LT_OQ);

    const __m512 lower = _mm512_castsi512_ps(
        _mm512_sub_epi32(_mm512_castps_si512(product), _mm512_set1_epi32(1)));
    const __mmask16 rejected =
        ordinary &
        _mm512_cmp_ps_mask(_mm512_sub_ps(lower, _mm512_set1_ps(worst)),
                           _mm512_set1_ps(allowance), _CMP_GE_OQ);
    keep |= uint32_t(valid & ~rejected) << offset;
  }

  return keep;
}

template <class Visited>
__attribute__((target("avx512f"))) inline uint32_t
quantized_graph_unvisited_batch_avx512(const uint32_t *ids,
                                       const float *distances, size_t count,
                                       const uint32_t *dense, size_t words,
                                       const uint32_t *table, size_t mask,
                                       Visited visited, uint32_t eligible) {
  assert(count <= 32);
  uint32_t accepted = 0;
  const bool bitmap = words != 0;
  if (!bitmap && mask > size_t{INT32_MAX}) {
    for (size_t i = 0; i < count; ++i)
      if ((eligible & (uint32_t{1} << i)) && std::isfinite(distances[i]) &&
          !visited(ids[i]))
        accepted |= uint32_t{1} << i;
    return accepted;
  }

  const __m512i table_mask = _mm512_set1_epi32(int(mask));
  for (size_t first = 0; first < count; first += 16) {
    const size_t lanes = std::min(size_t{16}, count - first);
    const __mmask16 active =
        __mmask16((eligible >> first) & ((uint32_t{1} << lanes) - 1));
    if (!active) continue;
    const __m512i keys = _mm512_maskz_loadu_epi32(active, ids + first);
    uint32_t keep, pending;
    if (bitmap) {
      const __m512i offsets = _mm512_srli_epi32(keys, 5);
      const __mmask16 valid =
          active &
          _mm512_cmplt_epu32_mask(offsets, _mm512_set1_epi32(int(words)));
      const __m512i values = _mm512_mask_i32gather_epi32(
          _mm512_setzero_si512(), valid, offsets, dense, 4);
      const __m512i masks = _mm512_sllv_epi32(
          _mm512_set1_epi32(1), _mm512_and_si512(keys, _mm512_set1_epi32(31)));
      keep = valid & ~_mm512_test_epi32_mask(values, masks);
      pending = active & ~valid;
    } else {
      const __m512i offsets = _mm512_and_si512(keys, table_mask);
      const __m512i values = _mm512_mask_i32gather_epi32(
          _mm512_setzero_si512(), active, offsets, table, 4);
      const __mmask16 empty =
          _mm512_cmpeq_epi32_mask(values, _mm512_set1_epi32(-1));
      const __mmask16 equal = _mm512_cmpeq_epi32_mask(values, keys);
      keep = active & empty & ~equal;
      pending = active & ~empty & ~equal;
    }

    const __m512i bits = _mm512_maskz_loadu_epi32(active, distances + first);
    const __mmask16 finite = _mm512_cmplt_epi32_mask(
        _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff)),
        _mm512_set1_epi32(0x7f800000));
    keep &= finite;
    pending &= finite;

    while (pending) {
      const unsigned lane = __builtin_ctz(pending);
      pending &= pending - 1;
      if (!visited(ids[first + lane])) keep |= uint32_t{1} << lane;
    }

    accepted |= keep << first;
  }

  return accepted;
}

}  // namespace zvec::turbo
