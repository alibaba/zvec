// Copyright 2026-present the zvec project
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

#include "batch_topk_internal.h"
#include "turbo_simd_config.h"

#if defined(ZVEC_TURBO_HAVE_AVX512)
namespace zvec {
namespace turbo {
namespace batch_topk_internal {
namespace {
struct Avx512 {
  static constexpr unsigned kWidth = 16;
  static __m512 Broadcast(float value) {
    return _mm512_set1_ps(value);
  }
  static __m512 Load(const float *values) {
    return _mm512_loadu_ps(values);
  }
  template <bool Strict>
  static uint32_t Compare(__m512 values, __m512 bound) {
    return static_cast<uint32_t>(
        _mm512_cmp_ps_mask(values, bound, Strict ? _CMP_LT_OQ : _CMP_LE_OQ));
  }
  static uint32_t Equal(__m512 values, __m512 bound) {
    return static_cast<uint32_t>(_mm512_cmp_ps_mask(values, bound, _CMP_EQ_OQ));
  }
};
}  // namespace
const Ops &Avx512Ops(bool small) {
  return small ? Engine<Avx512, true>::Operations()
               : Engine<Avx512, false>::Operations();
}
}  // namespace batch_topk_internal
}  // namespace turbo
}  // namespace zvec
#endif
