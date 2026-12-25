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

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include "quantized_graph_kernels.h"
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
#include <turbo/distance/avx512/quantized_graph/quantized_graph_frontier.h>
#include <turbo/distance/avx512/quantized_graph/quantized_graph_select.h>
#include <turbo/distance/avx512_vnni/quantized_graph/quantized_graph_center_dot.h>
#endif

namespace zvec::turbo {

template <bool Dispatched = false>
inline void quantized_graph_locate_bins(const float *distances, uint32_t *bins,
                                        size_t count, float inverse,
                                        uint32_t last) {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (Dispatched || __builtin_cpu_supports("avx512f"))
    return quantized_graph_locate_bins_avx512(distances, bins, count, inverse,
                                              last);
#endif
  for (size_t i = 0; i < count; ++i) {
    const float x = distances[i] * inverse;
    const float bounded = std::max(0.f, std::min(float(last - 1), x));
    bins[i] = distances[i] >= 0 ? uint32_t(bounded) + 1 : 0;
  }
}

template <bool Dispatched = false>
inline uint32_t quantized_graph_admissible_mask(const uint32_t *bins,
                                                size_t count, float worst,
                                                float allowance, float width) {
  assert(count <= 32);
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (Dispatched || __builtin_cpu_supports("avx512f"))
    return quantized_graph_admissible_mask_avx512(bins, count, worst, allowance,
                                                  width);
#endif
  uint32_t keep = 0;
  for (size_t i = 0; i < count; ++i) {
    const float product = (float(bins[i]) - 1.f) * width;
    if (product > 0 && std::isfinite(product) &&
        std::nextafter(product, -std::numeric_limits<float>::infinity()) -
                worst >=
            allowance)
      continue;
    keep |= uint32_t{1} << i;
  }
  return keep;
}

template <bool Dispatched = false, class Visited>
inline uint32_t quantized_graph_unvisited_batch(
    const uint32_t *ids, const float *distances, size_t count,
    [[maybe_unused]] const uint32_t *dense, [[maybe_unused]] size_t words,
    [[maybe_unused]] const uint32_t *table, [[maybe_unused]] size_t mask,
    Visited visited, uint32_t eligible) {
  assert(count <= 32);
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (Dispatched || __builtin_cpu_supports("avx512f"))
    return quantized_graph_unvisited_batch_avx512(
        ids, distances, count, dense, words, table, mask, visited, eligible);
#endif
  uint32_t accepted = 0;
  for (size_t i = 0; i < count; ++i)
    if ((eligible & (uint32_t{1} << i)) && std::isfinite(distances[i]) &&
        !visited(ids[i]))
      accepted |= uint32_t{1} << i;
  return accepted;
}

inline int64_t quantized_graph_search_center_dot(const uint8_t *center,
                                                 const int16_t *query,
                                                 size_t n) {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  return quantized_graph_center_dot_vnni(center, query, n);
#else
  return QuantizedGraphKernels::center_dot(center, query, n);
#endif
}

}  // namespace zvec::turbo
