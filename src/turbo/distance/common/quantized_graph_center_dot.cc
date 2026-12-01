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
#include <turbo/distance/avx512_vnni/quantized_graph_center_dot.h>
#endif

namespace zvec::turbo {

bool quantized_graph_center_dot_vnni_available() {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vnni");
#else
  return false;
#endif
}

int64_t quantized_graph_center_dot(const uint8_t *center, const int16_t *query,
                                   size_t n) {
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
  if (n <= 4096 && quantized_graph_center_dot_vnni_available())
    return quantized_graph_center_dot_vnni(center, query, n);
#endif
  int64_t sum = 0;
  for (size_t i = 0; i < n; ++i) sum += int64_t(center[i]) * query[i];
  return sum;
}

}  // namespace zvec::turbo
