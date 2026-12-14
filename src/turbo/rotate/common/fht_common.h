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
#include <cstring>
#include "turbo/rotate/common/fht_ctx.h"

namespace zvec::turbo {

/// ISA-level FHT primitive function pointers.
/// Each ISA fills in its own SIMD-optimized (or scalar-fallback) functions.
struct FhtPrimitives {
  void (*flip_sign)(const uint8_t *flip, float *data, size_t dim);
  void (*inplace)(float *data, size_t n);
  void (*kacs_walk)(float *data, size_t len);
  void (*inv_kacs_walk)(float *data, size_t len);
  void (*rescale)(float *data, size_t n, float factor);
};

// Non-power-of-two rotations alternate between the leading and trailing
// Hadamard blocks. Each intermediate Kac walk precedes the next sign mask.
template <typename Transform, typename WalkAndFlip>
static inline void fht_kac_rounds(float *head, float *tail, const uint8_t *flip,
                                  size_t flip_offset, Transform transform,
                                  WalkAndFlip walk_and_flip) {
  transform(head);
  walk_and_flip(flip + flip_offset);
  transform(tail);
  walk_and_flip(flip + 2 * flip_offset);
  transform(head);
  walk_and_flip(flip + 3 * flip_offset);
  transform(tail);
}

// Read the context fields by byte address to support unaligned buffers.
struct FhtContextView {
  size_t flip_offset;
  size_t trunc_dim;
  float fac;
  const uint8_t *flip;
};

static inline FhtContextView read_fht_context(const void *ctx) {
  const auto *bytes = static_cast<const uint8_t *>(ctx);
  FhtContextView view;
  std::memcpy(&view.flip_offset, bytes + offsetof(FhtCtx, flip_offset),
              sizeof(view.flip_offset));
  std::memcpy(&view.trunc_dim, bytes + offsetof(FhtCtx, trunc_dim),
              sizeof(view.trunc_dim));
  std::memcpy(&view.fac, bytes + offsetof(FhtCtx, fac), sizeof(view.fac));
  view.flip = bytes + sizeof(FhtCtx);
  return view;
}

// `static`: compiled into TUs with different /arch flags (scalar, SSE2, AVX2,
// AVX512); a shared COMDAT copy could carry AVX512 encodings and crash
// lower-arch callers on CPUs without AVX512.
static inline void fht_rotate_impl(const float *in, float *out, size_t dim,
                                   void *ctx, const FhtPrimitives &p) {
  if (out != in) {
    std::memcpy(out, in, sizeof(float) * dim);
  }
  float *data = out;
  const auto fht = read_fht_context(ctx);

  if (fht.trunc_dim == dim) {
    for (size_t r = 0; r < 4; ++r) {
      p.flip_sign(fht.flip + r * fht.flip_offset, data, dim);
      p.inplace(data, fht.trunc_dim);
      p.rescale(data, fht.trunc_dim, fht.fac);
    }
    return;
  }

  p.flip_sign(fht.flip, data, dim);
  fht_kac_rounds(
      data, data + (dim - fht.trunc_dim), fht.flip, fht.flip_offset,
      [&](float *block) {
        p.inplace(block, fht.trunc_dim);
        p.rescale(block, fht.trunc_dim, fht.fac);
      },
      [&](const uint8_t *signs) {
        p.kacs_walk(data, dim);
        p.flip_sign(signs, data, dim);
      });
  p.kacs_walk(data, dim);
  p.rescale(data, dim, 0.25f);
}

static inline void fht_unrotate_impl(const float *in, float *out, size_t dim,
                                     void *ctx, const FhtPrimitives &p) {
  if (out != in) {
    std::memcpy(out, in, sizeof(float) * dim);
  }
  float *data = out;
  const auto [flip_offset, trunc_dim, fac, flip] = read_fht_context(ctx);

  if (trunc_dim == dim) {
    for (int round = 3; round >= 0; --round) {
      p.inplace(data, trunc_dim);
      p.rescale(data, trunc_dim, fac);
      p.flip_sign(flip + static_cast<size_t>(round) * flip_offset, data, dim);
    }
    return;
  }

  p.rescale(data, dim, 4.0f);

  size_t start = dim - trunc_dim;
  float *trunc_ptr = data + start;

  p.inv_kacs_walk(data, dim);
  p.inplace(trunc_ptr, trunc_dim);
  p.rescale(trunc_ptr, trunc_dim, fac);
  p.flip_sign(flip + 3 * flip_offset, data, dim);

  p.inv_kacs_walk(data, dim);
  p.inplace(data, trunc_dim);
  p.rescale(data, trunc_dim, fac);
  p.flip_sign(flip + 2 * flip_offset, data, dim);

  p.inv_kacs_walk(data, dim);
  p.inplace(trunc_ptr, trunc_dim);
  p.rescale(trunc_ptr, trunc_dim, fac);
  p.flip_sign(flip + flip_offset, data, dim);

  p.inv_kacs_walk(data, dim);
  p.inplace(data, trunc_dim);
  p.rescale(data, trunc_dim, fac);
  p.flip_sign(flip, data, dim);
}

}  // namespace zvec::turbo
