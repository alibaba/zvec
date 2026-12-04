// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <zvec/ailego/internal/platform.h>
#include "turbo_simd_config.h"

namespace zvec::turbo {

enum class SearchPoolBackend {
  LinearPool,
#if defined(ZVEC_TURBO_HAVE_AVX2)
  BlockHeapAvx2,
  FlatBeamAvx2,
  BlockBeamAvx2,
#endif
#if defined(ZVEC_TURBO_HAVE_AVX512)
  FlatBeamAvx512,
  BlockBeamAvx512,
#endif
#if defined(AILEGO_ARM64_GNU_LIKE)
  FlatBeamNeon,
  BlockBeamNeon,
#endif
};

// Select once per query, before expanding any neighbors.
SearchPoolBackend select_search_pool(size_t capacity);

}  // namespace zvec::turbo
