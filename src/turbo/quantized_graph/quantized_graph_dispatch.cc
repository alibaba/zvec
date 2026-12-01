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
#include "quantized_graph_kernels.h"
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
#include <turbo/distance/avx512_vnni/quantized_graph/quantized_graph_center_dot.h>
#endif

namespace zvec::turbo {

#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
static bool quantized_graph_center_dot_vnni_available() {
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vnni");
}
#endif

bool quantized_graph_search_supported() {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  return quantized_graph_center_dot_vnni_available() &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
#else
  return false;
#endif
}

#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
const QuantizedGraphKernels *quantized_graph_kernels_vnni(size_t stride);
#else
bool QuantizedGraphKernels::prepare_router_query(
    const float *, const float *, size_t, size_t,
    QuantizedGraphRouterQuery &) const {
  return false;
}

bool QuantizedGraphKernels::prepare_center_query(const float *, const float *,
                                                 size_t,
                                                 QuantizedGraphCenterQuery &) {
  return false;
}
#endif

const QuantizedGraphKernels *QuantizedGraphKernels::select(
    [[maybe_unused]] size_t router_stride) {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (quantized_graph_search_supported() && router_stride &&
      router_stride % 64 == 0 && router_stride <= 16384)
    return quantized_graph_kernels_vnni(router_stride);
#endif
  return nullptr;
}

int64_t QuantizedGraphKernels::center_dot(const uint8_t *center,
                                          const int16_t *query, size_t n) {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (n <= 4096 && quantized_graph_center_dot_vnni_available())
    return quantized_graph_center_dot_vnni(center, query, n);
#endif
  int64_t sum = 0;
  for (size_t i = 0; i < n; ++i) sum += int64_t(center[i]) * query[i];
  return sum;
}

}  // namespace zvec::turbo
