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

// NEON is the byte-shuffle equivalent of the x86 pshufb kernels: the
// 16-entry sub-quantizer LUT is exactly one vqtbl1q_u8 table, so one
// sub-quantizer's 32 look-ups are two TBL instructions (lo / hi nibble).

#include "neon/pq_quantizer_fast/pq_distance.h"
#include <zvec/ailego/internal/platform.h>
#if defined(AILEGO_ARM64_NEON)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include "common/fast_scan_common.h"
#include "scalar/pq_quantizer_fast/pq_distance.h"

namespace zvec::turbo::neon {

#if defined(AILEGO_ARM64_NEON)
namespace {
constexpr size_t kSpillPeriod = 128;

// A sub-quantizer contributes at most 255 to each lane. Accumulate up to
// kSpillPeriod chunks before widening to 32 bits.
template <size_t Blocks>
inline void scan_partial(const uint8_t *codes, const uint8_t *lut,
                         size_t chunks, uint16x8x4_t (&sums)[Blocks]) {
  const auto low_mask = vdupq_n_u8(0x0F);
  for (size_t m = 0; m < chunks; ++m) {
    const auto table = vld1q_u8(lut + m * 16);
    for (size_t i = 0; i < Blocks; ++i) {
      const auto code = vld1q_u8(codes + (i * chunks + m) * 16);
      const auto lo = vandq_u8(code, low_mask);
      const auto hi = vshrq_n_u8(code, 4);
      const auto r0 = vreinterpretq_u16_u8(vqtbl1q_u8(table, lo));
      const auto r1 = vreinterpretq_u16_u8(vqtbl1q_u8(table, hi));
      auto &s = sums[i].val;
      s[0] = vaddq_u16(s[0], r0);
      s[2] = vsraq_n_u16(s[2], r0, 8);
      s[1] = vaddq_u16(s[1], r1);
      s[3] = vsraq_n_u16(s[3], r1, 8);
    }
  }
  // Remove the high-byte contributions modulo 2^16. This preserves
  // carries from the low bytes. Return groups in kFastScanMapper order.
  for (auto &sum : sums) {
    auto &s = sum.val;
    s[0] = vsubq_u16(s[0], vshlq_n_u16(s[2], 8));
    s[1] = vsubq_u16(s[1], vshlq_n_u16(s[3], 8));
  }
}
}  // namespace

size_t pq_adc_fast_scan_blocks_neon(const uint8_t *codes, const uint8_t *lut,
                                    size_t num_chunk, size_t count, float delta,
                                    float bias, float *out) {
  const size_t chunks = fast_scan_even_chunk(num_chunk);
  if (chunks > kSpillPeriod) return 0;
  const size_t rows = count / kFastScanBlockSize * kFastScanBlockSize;
  const auto bias_vec = vdupq_n_f32(bias);
  auto store = [&](const uint16x8x4_t &sums, size_t i) {
    for (size_t j = 0; j < 4; ++j) {
      const auto x = sums.val[j];
      const auto lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(x)));
      const auto hi = vcvtq_f32_u32(vmovl_high_u16(x));
      vst1q_f32(out + i + 8 * j, vmlaq_n_f32(bias_vec, lo, delta));
      vst1q_f32(out + i + 8 * j + 4, vmlaq_n_f32(bias_vec, hi, delta));
    }
  };
  // Scan two blocks together to share LUT loads and overlap table lookups.
  size_t i = 0;
  for (; i + 2 * kFastScanBlockSize <= rows; i += 2 * kFastScanBlockSize) {
    uint16x8x4_t sums[2]{};
    scan_partial(codes, lut, chunks, sums);
    store(sums[0], i);
    store(sums[1], i + kFastScanBlockSize);
    codes += chunks * 32;
  }
  if (i < rows) {
    uint16x8x4_t sums[1]{};
    scan_partial(codes, lut, chunks, sums);
    store(sums[0], i);
  }
  return rows;
}
#endif

void pq_adc_fast_scan_neon(const void *packed_codes_v, const void *packed_lut_v,
                           size_t num_chunk, int32_t *accu32) {
#if defined(AILEGO_ARM64_NEON)
  const auto *packed_codes = reinterpret_cast<const uint8_t *>(packed_codes_v);
  const auto *packed_lut = reinterpret_cast<const uint8_t *>(packed_lut_v);
  const size_t nsq_even = fast_scan_even_chunk(num_chunk);
  uint32x4_t acc[8]{};
  for (size_t start = 0; start < nsq_even; start += kSpillPeriod) {
    uint16x8x4_t sums[1]{};
    scan_partial(packed_codes + start * 16, packed_lut + start * 16,
                 std::min(kSpillPeriod, nsq_even - start), sums);
    for (size_t j = 0; j < 4; ++j) {
      const auto x = sums[0].val[j];
      acc[2 * j] = vaddw_u16(acc[2 * j], vget_low_u16(x));
      acc[2 * j + 1] = vaddw_high_u16(acc[2 * j + 1], x);
    }
  }
  std::memcpy(accu32, acc, sizeof(acc));
#else
  // Unlike the float-returning PQ kernels, a no-op stub here would leave
  // accu32 untouched and silently yield zero distances, so forward instead.
  scalar::pq_adc_fast_scan(packed_codes_v, packed_lut_v, num_chunk, accu32);
#endif
}

}  // namespace zvec::turbo::neon
