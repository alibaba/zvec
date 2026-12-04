// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <ailego/internal/cpu_features.h>
#include "turbo_simd_config.h"

namespace zvec::turbo::simd {

// Keep the CPU requirements paired with the compiler targets in
// turbo_simd.cmake.
enum class Target { Scalar, Sse2, Avx2, Avx2Fma, Avx512, Neon };

inline bool supports(Target target) {
  [[maybe_unused]] const auto &cpu =
      ailego::internal::CpuFeatures::static_flags_;
  switch (target) {
    case Target::Scalar:
      return true;
#if defined(ZVEC_TURBO_HAVE_SSE2)
    case Target::Sse2:
      return cpu.SSE2;
#endif
#if defined(ZVEC_TURBO_HAVE_AVX2)
    case Target::Avx2:
      return cpu.supports_avx2_target();
#endif
#if defined(ZVEC_TURBO_HAVE_AVX2_FMA)
    case Target::Avx2Fma:
      return cpu.supports_avx2_target() && cpu.FMA;
#endif
#if defined(ZVEC_TURBO_HAVE_AVX512)
    case Target::Avx512:
      return cpu.supports_avx512_target();
#endif
#if defined(ZVEC_TURBO_HAVE_NEON)
    case Target::Neon:
      return cpu.NEON;
#endif
    default:
      return false;
  }
}

}  // namespace zvec::turbo::simd
