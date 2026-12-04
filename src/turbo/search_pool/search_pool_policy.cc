// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "search_pool_policy.h"
#include <ailego/internal/cpu_features.h>
#include "beam_avx2.h"
#include "beam_avx512.h"
#include "beam_neon.h"

namespace zvec::turbo {

SearchPoolBackend select_search_pool([[maybe_unused]] size_t capacity) {
  [[maybe_unused]] const auto &cpu =
      ailego::internal::CpuFeatures::static_flags_;
#if defined(AILEGO_ARM64_GNU_LIKE)
  if (capacity && capacity <= BlockBeamNeon::kMaxCapacity && cpu.NEON) {
    return capacity <= FlatBeamNeon::kMaxCapacity
               ? SearchPoolBackend::FlatBeamNeon
               : SearchPoolBackend::BlockBeamNeon;
  }
#endif
#if defined(ZVEC_TURBO_HAVE_AVX512)
  if (capacity && capacity <= BlockBeam::kMaxCapacity &&
      cpu.supports_avx512_target()) {
    return capacity <= FlatBeam::kMaxCapacity
               ? SearchPoolBackend::FlatBeamAvx512
               : SearchPoolBackend::BlockBeamAvx512;
  }
#endif
#if defined(ZVEC_TURBO_HAVE_AVX2)
  if (cpu.supports_avx2_target()) {
    if (capacity && capacity <= BlockBeamAvx2::kMaxCapacity) {
      // Crossover measured on HNSW and Vamana queries.
      return capacity <= 64 ? SearchPoolBackend::FlatBeamAvx2
                            : SearchPoolBackend::BlockBeamAvx2;
    }
    return SearchPoolBackend::BlockHeapAvx2;
  }
#endif
  return SearchPoolBackend::LinearPool;
}

}  // namespace zvec::turbo
