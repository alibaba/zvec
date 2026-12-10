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

// SIMD rotation kernels, including RaBitQ's AVX-512 rotator, read this layout
// through fht_common.h. Keep this header free of other headers so those
// translation units cannot emit wider-ISA copies of shared inline functions.
//
// The FHT context occupies sizeof(FhtCtx) + 4 * flip_offset bytes. Each
// round reads one bit per coordinate from its mask, least-significant bit
// first.
struct FhtCtx {
  alignas(8) size_t flip_offset;  // ceil(dim / 8) bytes per mask
  alignas(8) size_t trunc_dim;    // largest power of two <= dim
  alignas(8) float fac;           // 1 / sqrt(trunc_dim)
  uint8_t pad_[4];

  uint8_t *flip() {
    return reinterpret_cast<uint8_t *>(this + 1);
  }
  const uint8_t *flip() const {
    return reinterpret_cast<const uint8_t *>(this + 1);
  }
};
static_assert(offsetof(FhtCtx, trunc_dim) == 8 && offsetof(FhtCtx, fac) == 16 &&
              sizeof(FhtCtx) == 24);

}  // namespace zvec::turbo
