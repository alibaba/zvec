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
#include <cstddef>
#include <cstdint>

namespace zvec::turbo {

// At least one key must remain below the consumed marker UINT64_MAX.
__attribute__((target("avx512f"))) inline size_t QuantizedGraphPopMinKey(
    uint64_t *keys, size_t size) {
  __m512i values = _mm512_set1_epi64(-1);
  __m512i offsets = _mm512_setzero_si512();
  const __m512i lanes = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
  for (size_t j = 0; j < size; j += 8) {
    const size_t count = std::min(size_t{8}, size - j);
    const __mmask8 active = __mmask8((1u << count) - 1);
    const __m512i batch =
        _mm512_mask_loadu_epi64(_mm512_set1_epi64(-1), active, keys + j);
    const __mmask8 better = _mm512_cmplt_epu64_mask(batch, values);
    values = _mm512_mask_mov_epi64(values, better, batch);
    offsets = _mm512_mask_mov_epi64(
        offsets, better, _mm512_add_epi64(lanes, _mm512_set1_epi64(j)));
  }

  const uint64_t minimum = _mm512_reduce_min_epu64(values);
  const unsigned lane = __builtin_ctz(
      unsigned(_mm512_cmpeq_epi64_mask(values, _mm512_set1_epi64(minimum))));
  alignas(64) uint64_t indices[8];
  _mm512_store_si512(indices, offsets);
  const size_t index = indices[lane];
  keys[index] = UINT64_MAX;
  return index;
}

}  // namespace zvec::turbo
