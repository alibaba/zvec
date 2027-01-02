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

#include <gtest/gtest.h>
#include <turbo/isa.h>
#include "turbo/topk/batch_topk_internal.h"

namespace zvec::turbo {
namespace {
using isa_internal::CpuFlags;

// 合成 flags 仅用于纯 predicate 测试，不修改全局检测结果，不执行 SIMD kernel。
CpuFlags AllProfileFlags() {
  CpuFlags cpu;
  cpu.SSE2 = cpu.SSE3 = cpu.SSSE3 = cpu.SSE4_1 = cpu.SSE4_2 = true;
  cpu.AVX2 = cpu.AVX512F = cpu.POPCNT = true;
  cpu.FMA = cpu.F16C = cpu.BMI1 = cpu.BMI2 = cpu.LZCNT = true;
  cpu.AVX512BW = cpu.AVX512DQ = cpu.AVX512VL = cpu.AVX512CD = true;
  cpu.NEON = true;
  return cpu;
}

TEST(TurboIsaProfile, NamedAndImpliedFeaturesAreRequired) {
  bool CpuFlags::*const required[] = {
      &CpuFlags::AVX2,   &CpuFlags::SSE2,    &CpuFlags::SSE3,
      &CpuFlags::SSSE3,  &CpuFlags::SSE4_1,  &CpuFlags::SSE4_2,
      &CpuFlags::POPCNT};
  EXPECT_TRUE(isa_internal::supports_profile_avx2(AllProfileFlags()));
  EXPECT_TRUE(isa_internal::supports_profile_avx512(AllProfileFlags()));
  for (auto feature : required) {
    auto cpu = AllProfileFlags();
    cpu.*feature = false;
    EXPECT_FALSE(isa_internal::supports_profile_avx2(cpu));
    EXPECT_FALSE(isa_internal::supports_profile_avx512(cpu));
  }
  auto cpu = AllProfileFlags();
  cpu.AVX512F = false;
  EXPECT_TRUE(isa_internal::supports_profile_avx2(cpu));
  EXPECT_FALSE(isa_internal::supports_profile_avx512(cpu));
}

TEST(TurboIsaProfile, FmaAndF16cFollowTheCompilerProfile) {
  auto cpu = AllProfileFlags();
  cpu.FMA = cpu.F16C = false;
#if defined(_MSC_VER)
  EXPECT_FALSE(isa_internal::supports_profile_avx2(cpu));
  EXPECT_FALSE(isa_internal::supports_profile_avx512(cpu));
#else
  EXPECT_TRUE(isa_internal::supports_profile_avx2(cpu));
#if defined(__clang__)
  EXPECT_FALSE(isa_internal::supports_profile_avx512(cpu));
#else
  EXPECT_TRUE(isa_internal::supports_profile_avx512(cpu));
#endif
#endif
}

TEST(TurboIsaProfile, KernelRequirementsComeFromItsRegistration) {
  const auto cpu = AllProfileFlags();
  EXPECT_EQ(isa_internal::supports_profile_sse2(cpu),
            isa_internal::supports_batch_topk_sse2(cpu));
  EXPECT_EQ(isa_internal::supports_profile_avx2(cpu),
            isa_internal::supports_batch_topk_avx2(cpu));
  EXPECT_EQ(isa_internal::supports_profile_avx2(cpu),
            isa_internal::supports_block_heap_avx2(cpu));
  EXPECT_EQ(isa_internal::supports_profile_avx512(cpu),
            isa_internal::supports_batch_topk_avx512(cpu));
  EXPECT_EQ(isa_internal::supports_profile_avx512(cpu),
            isa_internal::supports_beam_avx512(cpu));
  EXPECT_EQ(isa_internal::supports_profile_neon(cpu),
            isa_internal::supports_batch_topk_neon(cpu));
  EXPECT_EQ(isa_internal::supports_profile_neon(cpu),
            isa_internal::supports_beam_neon(cpu));
}

TEST(TurboIsaProfile, CpuSupportCannotEnableAnUncompiledKernel) {
  using batch_topk_internal::Isa;
#if !defined(ZVEC_TURBO_HAVE_BATCH_TOPK_SSE2)
  EXPECT_FALSE(batch_topk_internal::Supported(Isa::kSSE2));
#endif
#if !defined(ZVEC_TURBO_HAVE_BATCH_TOPK_AVX2)
  EXPECT_FALSE(batch_topk_internal::Supported(Isa::kAVX2));
#endif
#if !defined(ZVEC_TURBO_HAVE_BATCH_TOPK_AVX512)
  EXPECT_FALSE(batch_topk_internal::Supported(Isa::kAVX512));
#endif
#if !defined(ZVEC_TURBO_HAVE_BATCH_TOPK_NEON)
  EXPECT_FALSE(batch_topk_internal::Supported(Isa::kNEON));
#endif
}

}  // namespace
}  // namespace zvec::turbo
