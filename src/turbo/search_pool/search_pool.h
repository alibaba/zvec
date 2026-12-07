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
#include <turbo/isa.h>
#include "beam_avx512.h"
#include "beam_neon.h"
#include "block_heap.h"
#include "linear_pool.h"

namespace zvec::turbo {

// Reset selects and prepares the backend for a query. Dispatch once around
// the search loop so each push and pop operates on the concrete pool.
class SearchPool {
 public:
  void reset(size_t capacity, int32_t block_size) {
    [[maybe_unused]] const auto &cpu =
        ailego::internal::CpuFeatures::static_flags_;
#if defined(ZVEC_TURBO_HAVE_BEAM_AVX512)
    if (capacity && capacity <= BlockBeam::kMaxCapacity &&
        isa_internal::supports_beam_avx512(cpu)) {
      if (capacity <= FlatBeam::kMaxCapacity) {
        return prepare<FlatBeam>(capacity, block_size);
      }
      return prepare<BlockBeam>(capacity, block_size);
    }
#endif
#if defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
    if (capacity && capacity <= BlockBeamNeon::kMaxCapacity &&
        isa_internal::supports_beam_neon(cpu)) {
      if (capacity <= FlatBeamNeon::kMaxCapacity) {
        return prepare<FlatBeamNeon>(capacity, block_size);
      }
      return prepare<BlockBeamNeon>(capacity, block_size);
    }
#endif
#if defined(ZVEC_TURBO_HAVE_BLOCK_HEAP_AVX2)
    if (isa_internal::supports_block_heap_avx2(cpu)) {
      return prepare<BlockHeap>(capacity, block_size);
    }
#endif
    prepare<LinearPool<float>>(capacity, block_size);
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
  void prepare(size_t capacity, int32_t block_size) {
    Pool *pool = std::get_if<Pool>(&pool_);
    if (!pool) pool = &pool_.emplace<Pool>();
    pool->reset(static_cast<int32_t>(capacity), block_size);
  }

  std::variant<
#if defined(ZVEC_TURBO_HAVE_BEAM_AVX512)
      FlatBeam, BlockBeam,
#endif
#if defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
      FlatBeamNeon, BlockBeamNeon,
#endif
#if defined(ZVEC_TURBO_HAVE_BLOCK_HEAP_AVX2)
      BlockHeap,
#endif
      LinearPool<float>>
      pool_{std::in_place_type<LinearPool<float>>};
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
