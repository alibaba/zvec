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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <variant>
#include <ailego/internal/cpu_features.h>
#include <turbo/search_pool/beam_avx2.h>
#include <turbo/search_pool/beam_avx512.h>
#include <turbo/search_pool/beam_neon.h>
#include <zvec/ailego/container/heap.h>
#include "block_heap.h"
#include "linear_pool.h"

// The variant below lists only the beams this build compiled, so every
// translation unit must see the same ZVEC_BEAM_* definitions. They come from
// linking zvec_turbo. A missing set would silently change SearchHeap's layout.
#if !defined(ZVEC_BEAM_CONFIGURED)
#error "search_heap.h requires the beam definitions exported by zvec_turbo"
#endif

namespace zvec {
namespace core {

// Owns the concrete result container selected for one graph search. Backend
// selection and variant dispatch happen outside the candidate-expansion loop.
class SearchHeap {
 public:
  using TopkHeap = ailego::KeyValueHeap<uint32_t, float>;

  template <typename Heap>
  Heap &select() {
    if (!std::holds_alternative<Heap>(heap_)) {
      heap_.emplace<Heap>();
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        apply_limit(std::get<TopkHeap>(heap_));
      }
    }
    return std::get<Heap>(heap_);
  }

  TopkHeap &topk() {
    return std::get<TopkHeap>(heap_);
  }

  template <typename Heap>
  Heap &reset(size_t capacity, int32_t block_size = 0) {
    limit_ = (std::max)(capacity, size_t{1});
    auto &heap = select<Heap>();
    if constexpr (std::is_same_v<Heap, TopkHeap>) {
      heap.clear();
      apply_limit(heap);
    } else {
      heap.reset(static_cast<int32_t>(capacity), block_size);
    }
    return heap;
  }

  // Keep the runtime feature check at the query boundary. Repeated queries
  // using the same backend retain that backend's allocated storage.
  ailego_force_inline void reset_pool(size_t capacity, int32_t block_size) {
    const auto &cpu = ailego::internal::CpuFeatures::static_flags_;
#if defined(ZVEC_BEAM_AVX512)
    if (capacity && capacity <= turbo::BlockBeam::kMaxCapacity &&
        cpu.supports_avx512_target()) {
      if (capacity <= turbo::FlatBeam::kMaxCapacity) {
        reset<turbo::FlatBeam>(capacity, block_size);
      } else {
        reset<turbo::BlockBeam>(capacity, block_size);
      }
      return;
    }
#endif
#if defined(ZVEC_BEAM_AVX2)
    if (capacity && capacity <= turbo::BlockBeamAvx2::kMaxCapacity &&
        cpu.supports_avx2_target()) {
      // BlockBeam overtakes FlatBeam above 64 on AVX2 graph queries.
      if (capacity <= 64) {
        reset<turbo::FlatBeamAvx2>(capacity, block_size);
      } else {
        reset<turbo::BlockBeamAvx2>(capacity, block_size);
      }
      return;
    }
#endif
#if defined(ZVEC_BEAM_NEON)
    if (capacity && capacity <= turbo::BlockBeamNeon::kMaxCapacity &&
        cpu.NEON) {
      if (capacity <= turbo::FlatBeamNeon::kMaxCapacity) {
        reset<turbo::FlatBeamNeon>(capacity, block_size);
      } else {
        reset<turbo::BlockBeamNeon>(capacity, block_size);
      }
      return;
    }
#endif
    if (cpu.AVX2) {
      reset<BlockHeap>(capacity, block_size);
    } else {
      reset<LinearPool<float>>(capacity, block_size);
    }
  }

  void limit(size_t capacity) {
    limit_ = (std::max)(capacity, size_t{1});
    if (auto *heap = std::get_if<TopkHeap>(&heap_)) {
      apply_limit(*heap);
    }
  }

  size_t size() const {
    return std::visit(
        [](const auto &heap) { return static_cast<size_t>(heap.size()); },
        heap_);
  }

  void clear() {
    dispatch([](auto &heap) {
      using Heap = std::decay_t<decltype(heap)>;
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        heap.clear();
      } else {
        heap.reset(0, 0);
      }
    });
  }

  template <typename Fn>
  ailego_force_inline void dispatch(Fn &&fn) {
    std::visit(std::forward<Fn>(fn), heap_);
  }

  template <typename Fn>
  void for_each(Fn &&fn) {
    dispatch([&](const auto &heap) { visit(heap, limit_, fn); });
  }

  // TopkHeap needs a terminal sort. The search pools retain distance order.
  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) {
    if (count == 0) {
      return;
    }
    dispatch([&](auto &heap) {
      using Heap = std::decay_t<decltype(heap)>;
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        heap.sort();
      }
      visit(heap, (std::min)(count, limit_), fn);
    });
  }

  template <typename Heap>
  static size_t capacity(const Heap &heap) {
    if constexpr (std::is_same_v<Heap, TopkHeap>) {
      return heap.limit();
    } else {
      return static_cast<size_t>(heap.capacity());
    }
  }

  template <typename Heap>
  static void emplace(Heap &heap, uint32_t id, float distance) {
    if constexpr (std::is_same_v<Heap, TopkHeap>) {
      heap.emplace(id, distance);
    } else {
      heap.push_block(&distance, &id, 1);
    }
  }

 private:
  void apply_limit(TopkHeap &heap) const {
    if (limit_ == std::numeric_limits<size_t>::max()) {
      heap.unlimit();
    } else {
      heap.limit(limit_);
    }
  }

  template <typename Heap, typename Fn>
  static void visit(const Heap &heap, size_t count, Fn &fn) {
    if constexpr (std::is_base_of_v<turbo::BeamOperations<Heap>, Heap>) {
      heap.for_each_sorted(count, fn);
    } else {
      count = (std::min)(count, static_cast<size_t>(heap.size()));
      for (size_t i = 0; i < count; ++i) {
        if constexpr (std::is_same_v<Heap, TopkHeap>) {
          if (!fn(heap[i].first, heap[i].second)) {
            break;
          }
        } else if (!fn(heap.id(static_cast<int32_t>(i)),
                       heap.dist(static_cast<int32_t>(i)))) {
          break;
        }
      }
    }
  }

  std::variant<TopkHeap, LinearPool<float>,
#if defined(ZVEC_BEAM_AVX512)
               turbo::FlatBeam, turbo::BlockBeam,
#endif
#if defined(ZVEC_BEAM_AVX2)
               turbo::FlatBeamAvx2, turbo::BlockBeamAvx2,
#endif
#if defined(ZVEC_BEAM_NEON)
               turbo::FlatBeamNeon, turbo::BlockBeamNeon,
#endif
               BlockHeap>
      heap_;
  size_t limit_{std::numeric_limits<size_t>::max()};
};

}  // namespace core
}  // namespace zvec
