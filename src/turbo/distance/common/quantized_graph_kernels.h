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

#include <cstddef>
#include <cstdint>

namespace zvec::turbo {

bool quantized_graph_search_supported();
bool quantized_graph_center_dot_vnni_available();
int64_t quantized_graph_center_dot(const uint8_t *center, const int16_t *query,
                                   size_t n);

bool quantized_graph_rank_dot(const float *, const char *, size_t, float *);
bool quantized_graph_rank_project(const float *, const float *, size_t, size_t,
                                  float *);

bool quantized_graph_h8_lut(const float *, size_t, size_t, size_t, float *,
                            uint8_t *, float *, float *);

bool quantized_graph_block_mean_distance(const float *q, const float *mean,
                                         size_t n, bool cosine, float *out);
bool quantized_graph_block_lut(const float *q, size_t dimension,
                               const float *book, size_t block, size_t code_dim,
                               float *scratch, uint8_t *lut, float *delta,
                               float *sum_min);


bool quantized_graph_lut_build(const float *rotated_query, size_t padded_dim,
                               uint8_t *lut, float *delta, float *sum_vl,
                               float *k1xsumq);

bool quantized_graph_hadamard(float *v, size_t padded_dim);

bool quantized_graph_hadamard768(float *v);

bool quantized_graph_mul(const float *factors, float *v, size_t n);

bool quantized_graph_scan(const uint8_t *codes, const uint8_t *lut,
                          size_t padded_dim, const void *add, const void *scale,
                          float center_distance, float delta, float sum_vl,
                          float k1xsumq, float *distances);

}  // namespace zvec::turbo
