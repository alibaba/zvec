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
#include <ailego/internal/cpu_features.h>
#include <turbo/distance/avx512/quantized_graph/quantized_graph_kernels_avx512.h>
#include "quantized_graph_kernels.h"
#if ZVEC_QUANTIZED_GRAPH_SUPPORTED
#include <turbo/distance/avx512_vnni/quantized_graph/quantized_graph_center_dot.h>
#endif

namespace zvec::turbo {

// Keep the feature check in this baseline translation unit. An AVX-512
// function can use extended registers even before its first statement.
static bool quantized_graph_avx512_available() {
  const auto &cpu = ailego::internal::CpuFeatures::static_flags_;
  return cpu.supports_avx512_target() && cpu.AVX512BW && cpu.AVX512DQ &&
         cpu.AVX512VL;
}

bool quantized_graph_h8_lut(const float *q, size_t dimension, size_t block,
                            size_t code_dim, float *scratch, uint8_t *lut,
                            float *delta, float *sum_min) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_h8_lut(q, dimension, block, code_dim, scratch,
                                        lut, delta, sum_min);
}

bool quantized_graph_rank_project(const float *matrix, const float *input,
                                  size_t rows, size_t columns, float *out) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_rank_project(matrix, input, rows, columns,
                                              out);
}

bool quantized_graph_rank_dot(const float *query, const char *codes, size_t n,
                              float *out) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_rank_dot(query, codes, n, out);
}

bool quantized_graph_block_mean_distance(const float *q, const float *mean,
                                         size_t n, bool cosine, float *out) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_block_mean_distance(q, mean, n, cosine, out);
}

bool quantized_graph_block_lut(const float *q, size_t dimension,
                               const float *book, size_t block, size_t code_dim,
                               float *scratch, uint8_t *lut, float *delta,
                               float *sum_min) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_block_lut(q, dimension, book, block, code_dim,
                                           scratch, lut, delta, sum_min);
}

bool quantized_graph_lut_build(const float *q, size_t padded_dim, uint8_t *lut,
                               float *delta, float *sum_vl, float *k1xsumq) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_lut_build(q, padded_dim, lut, delta, sum_vl,
                                           k1xsumq);
}

bool quantized_graph_hadamard(float *v, size_t padded_dim) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_hadamard(v, padded_dim);
}

bool quantized_graph_hadamard768(float *v) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_hadamard768(v);
}

bool quantized_graph_mul(const float *factors, float *v, size_t n) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_mul(factors, v, n);
}

bool quantized_graph_scan(const uint8_t *codes, const uint8_t *lut,
                          size_t padded_dim, const void *add, const void *scale,
                          float center_distance, float delta, float sum_vl,
                          float k1xsumq, float *distances) {
  return quantized_graph_avx512_available() &&
         avx512::quantized_graph_scan(codes, lut, padded_dim, add, scale,
                                      center_distance, delta, sum_vl, k1xsumq,
                                      distances);
}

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
