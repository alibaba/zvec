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
#include <type_traits>
#include <utility>
#include <variant>
#include <ailego/internal/cpu_features.h>
#include "beam_avx512.h"
#include "beam_neon.h"
#include "block_heap.h"
#include "linear_pool.h"

namespace zvec::turbo {

// Own the selected pool across queries. Resolve the backend while resetting it
// and pass a concrete reference to the whole search, including all pushes and
// pops. Only operations on the retained results need to revisit the variant.
class SearchPool {
 public:
  template <typename Fn>
  decltype(auto) reset(size_t capacity, int32_t block_size, Fn &&search) {
    const auto &cpu = ailego::internal::CpuFeatures::static_flags_;
#if defined(ZVEC_BEAM_AVX512)
    if (capacity && capacity <= BlockBeam::kMaxCapacity &&
        cpu.supports_avx512_target()) {
      if (capacity <= FlatBeam::kMaxCapacity) {
        return search(prepare<FlatBeam>(capacity, block_size));
      }
      return search(prepare<BlockBeam>(capacity, block_size));
    }
#endif
#if defined(ZVEC_BEAM_NEON)
    if (capacity && capacity <= BlockBeamNeon::kMaxCapacity && cpu.NEON) {
      if (capacity <= FlatBeamNeon::kMaxCapacity) {
        return search(prepare<FlatBeamNeon>(capacity, block_size));
      }
      return search(prepare<BlockBeamNeon>(capacity, block_size));
    }
#endif
    if (cpu.AVX2) {
      return search(prepare<BlockHeap>(capacity, block_size));
    }
    return search(prepare<LinearPool<float>>(capacity, block_size));
  }

  template <typename Fn>
  decltype(auto) dispatch(Fn &&fn) {
    return std::visit(std::forward<Fn>(fn), pool_);
  }

  size_t size() const {
    return std::visit(
        [](const auto &pool) { return static_cast<size_t>(pool.size()); },
        pool_);
  }

 private:
  template <typename Pool>
  Pool &prepare(size_t capacity, int32_t block_size) {
    Pool *pool = std::get_if<Pool>(&pool_);
    if (!pool) pool = &pool_.emplace<Pool>();
    pool->reset(static_cast<int32_t>(capacity), block_size);
    return *pool;
  }

  std::variant<LinearPool<float>,
#if defined(ZVEC_BEAM_AVX512)
               FlatBeam, BlockBeam,
#endif
#if defined(ZVEC_BEAM_NEON)
               FlatBeamNeon, BlockBeamNeon,
#endif
               BlockHeap>
      pool_;
};

// Only scalar insertion exposes intermediate cursor rewinds. Batch kernels
// keep their native push path and prefetch the next candidate on pop.
template <typename Pool, typename Prefetch>
ailego_force_inline void push_block_with_prefetch(Pool &pool,
                                                  const float *distances,
                                                  const uint32_t *ids,
                                                  int32_t count,
                                                  Prefetch &&prefetch) {
  if constexpr (std::is_same_v<Pool, LinearPool<float>>) {
    for (int32_t i = 0; i < count; ++i) {
      bool rewound = false;
      if (pool.insert_with_rewind(static_cast<int>(ids[i]), distances[i],
                                  &rewound) &&
          rewound) {
        prefetch(ids[i]);
      }
    }
  } else {
    pool.push_block(distances, ids, count);
  }
}

}  // namespace zvec::turbo
