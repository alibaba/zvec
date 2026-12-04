// Copyright 2026-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "graph_beam_policy.h"
#include <ailego/internal/cpu_features.h>
#include <turbo/graph_beam/graph_beam_avx2.h>
#include <turbo/graph_beam/graph_beam_avx512.h>
#include <turbo/graph_beam/graph_beam_neon.h>

namespace zvec::core {

GraphBeamBackend select_graph_beam([[maybe_unused]] size_t capacity) {
  using ailego::internal::CpuFeatures;
#if defined(ZVEC_GRAPH_BEAM_NEON)
  if (capacity && capacity <= turbo::BlockBeamNeon::kMaxCapacity &&
      CpuFeatures::static_flags_.NEON) {
    return capacity <= turbo::FlatBeamNeon::kMaxCapacity
               ? GraphBeamBackend::FlatNeon
               : GraphBeamBackend::BlockNeon;
  }
#endif
  const auto &cpu = CpuFeatures::static_flags_;
#if defined(ZVEC_TURBO_HAVE_AVX512)
  if (capacity && capacity <= turbo::BlockBeam::kMaxCapacity &&
      cpu.supports_avx512_target()) {
    return capacity <= turbo::FlatBeam::kMaxCapacity ? GraphBeamBackend::Flat
                                                     : GraphBeamBackend::Block;
  }
#endif
#if defined(ZVEC_TURBO_HAVE_AVX2)
  if (capacity && capacity <= turbo::BlockBeamAvx2::kMaxCapacity &&
      cpu.supports_avx2_target()) {
    // Crossover measured on HNSW and Vamana queries.
    return capacity <= 64 ? GraphBeamBackend::FlatAvx2
                          : GraphBeamBackend::BlockAvx2;
  }
#endif
  // The legacy BlockHeap remains available independently of the beam kernels.
  return cpu.supports_avx2_target() ? GraphBeamBackend::BlockHeap
                                    : GraphBeamBackend::LinearPool;
}

}  // namespace zvec::core
