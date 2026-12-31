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

#include "opq.h"
#include <zvec/ailego/internal/platform.h>

namespace zvec::turbo::scalar {

#if defined(AILEGO_ARM64_NEON)
namespace {

// Match OpqRotator::apply_tile: round the product before adding it so
// filtered queries and full scans produce identical scores.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void RotateAligned(const float *in, float *out, size_t in_dim,
                   const float *matrix) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  constexpr size_t kRows = 8;
  for (size_t r = 0; r < in_dim; r += kRows) {
    float sums[kRows]{};
    const float *rows = matrix + r * in_dim;
    for (size_t c = 0; c < in_dim; ++c) {
      for (size_t j = 0; j < kRows; ++j)
        sums[j] += rows[j * in_dim + c] * in[c];
    }
    for (size_t j = 0; j < kRows; ++j) out[r + j] = sums[j];
  }
}

}  // namespace
#endif

void opq_rotate(const float *in, float *out, size_t in_dim, size_t /*out_dim*/,
                void *ctx) {
  // ctx is the dim x dim row-major rotation matrix; out = R * in.
  const float *matrix = reinterpret_cast<const float *>(ctx);
#if defined(AILEGO_ARM64_NEON)
  if (in_dim % 16 == 0) {
    RotateAligned(in, out, in_dim, matrix);
    return;
  }
#endif
  for (size_t r = 0; r < in_dim; ++r) {
    const float *row = matrix + r * in_dim;
    float acc = 0.0f;
    for (size_t c = 0; c < in_dim; ++c) {
      acc += row[c] * in[c];
    }
    out[r] = acc;
  }
}

void opq_unrotate(const float *in, float *out, size_t in_dim,
                  size_t /*out_dim*/, void *ctx) {
  // out = R^T * in via outer-product accumulation, keeping all accesses
  // sequential.
  const float *matrix = reinterpret_cast<const float *>(ctx);
  for (size_t r = 0; r < in_dim; ++r) {
    out[r] = 0.0f;
  }
  for (size_t c = 0; c < in_dim; ++c) {
    const float xc = in[c];
    const float *row = matrix + c * in_dim;
    for (size_t r = 0; r < in_dim; ++r) {
      out[r] += row[r] * xc;
    }
  }
}

}  // namespace zvec::turbo::scalar
