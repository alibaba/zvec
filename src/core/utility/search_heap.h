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
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <ailego/internal/cpu_features.h>
#include <zvec/ailego/container/heap.h>
#include "block_heap.h"
#include "linear_pool.h"
#include "search_heap_detail.h"

namespace zvec {
namespace core {

// Owns the concrete result container selected for one graph search. Backend
// selection and variant dispatch happen outside the candidate-expansion loop.
//
// Distance contract
// -----------------
// reset_pool() selects a pool at run time, and callers cannot observe that
// choice. Every pool must therefore retain, expand and export the same nodes
// in the same order for the same pushes and pops. Distances are
// lower-is-better.
//
// 1. Ranking. A NaN distance ranks as +infinity. Other values keep their IEEE
//    order, so -0 and +0 are equal.
// 2. Admission. A pool that is still filling admits every candidate. A full
//    pool admits a candidate only when its distance is strictly below the
//    worst retained distance. That comparison also rejects NaN.
// 3. Ties. Equal ranked distances keep their insertion order. When one of
//    them must leave a full pool, the most recently inserted one leaves.
// 4. Expansion. pop() returns the first unexpanded entry in ranked order and
//    keeps it retained. Node ids must be below 2^31 because pools store the
//    expansion state in the high bit.
// 5. Hits. Only a ranked distance no greater than FLT_MAX is a hit. An entry
//    at +infinity, whether computed or ranked from NaN, can still be expanded
//    to reach other nodes. It is never exported and never creates a group.
//    Hits therefore form a prefix of the ranked order.
//
// Pools apply rules 1 to 4 in their own insertion paths, so a full pool keeps
// its single strict comparison. SearchHeap applies rule 5 when it exports
// results. TopkHeap and CandidateHeap, used by the dual-heap search, the
// brute-force fallbacks and rescoring, follow rules 1, 2 and 5. The
// SearchHeapContract tests compare every pool in Backends with a reference
// model.
//
// Known gap in rule 3: BlockHeap can keep a different tied id when it
// truncates a batch with std::nth_element or sorts more than 32 admitted
// candidates with std::sort.
class SearchHeap {
  using CandidateQueue =
      ailego::KeyValueHeap<uint32_t, float, std::greater<float>>;

 public:
  using TopkHeap = ailego::KeyValueHeap<uint32_t, float>;
  // Every container that SearchHeap can select. The contract tests check
  // each alternative other than TopkHeap.
  using Backends = std::variant<TopkHeap, LinearPool<float>, BlockHeap>;

  // Unbounded traversal queue of the dual-heap search. Every insertion ranks
  // its distance (rule 1).
  class CandidateHeap : private CandidateQueue {
   public:
    using CandidateQueue::begin;
    using CandidateQueue::clear;
    using CandidateQueue::empty;
    using CandidateQueue::limit;
    using CandidateQueue::pop;
    using CandidateQueue::size;

    void emplace(uint32_t id, float distance) {
      CandidateQueue::emplace(id, ranked_distance(distance));
    }

    // Queue a candidate that passes the admission cutoff of `results`
    // (rule 2) and return its ranked distance. The caller decides whether
    // the candidate also enters `results`, which this call never modifies.
    [[nodiscard]] std::optional<float> admit(uint32_t id, float distance,
                                             const TopkHeap &results) {
      const auto ranked = admission(results, distance);
      if (ranked) CandidateQueue::emplace(id, *ranked);
      return ranked;
    }
  };

  // Per-group result heaps of HNSW group-by search. A group is created only
  // by a hit (rule 5). An empty group would count toward the requested
  // number of groups and stop expansion too early.
  class GroupTopkHeaps {
   public:
    void reset(size_t group_topk) {
      groups_.clear();
      group_topk_ = group_topk;
    }

    size_t size() const {
      return groups_.size();
    }

    // Return whether `distance` is a hit. Only then is `group_by` called and
    // the group guaranteed to exist.
    template <typename GroupBy>
    bool emplace(uint32_t id, float distance, GroupBy &&group_by) {
      if (!is_hit(distance)) return false;
      auto it = groups_.try_emplace(group_by(id), group_topk_).first;
      it->second.emplace(id, distance);
      return true;
    }

    const auto &sorted_groups() {
      for (auto &group : groups_) group.second.sort();
      return groups_;
    }

   private:
    std::map<std::string, TopkHeap> groups_;
    size_t group_topk_{0};
  };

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
    if (ailego::internal::CpuFeatures::static_flags_.AVX2) {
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

  // Visit every retained entry in container order, including entries that
  // are not hits. Traversal and rescoring need them.
  template <typename Fn>
  void for_each(Fn &&fn) {
    dispatch([&](const auto &heap) { visit(heap, limit_, fn); });
  }

  // Export up to `count` hits in ranked order (rule 5). TopkHeap needs a
  // terminal sort; the pools are already sorted. Hits form a prefix, so the
  // export stops at the first entry that is not a hit.
  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) {
    if (count == 0) {
      return;
    }
    auto hits = [&](uint32_t id, float distance) {
      return is_hit(distance) && fn(id, distance);
    };
    dispatch([&](auto &heap) {
      using Heap = std::decay_t<decltype(heap)>;
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        heap.sort();
      }
      visit(heap, (std::min)(count, limit_), hits);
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

  // Rule 1 for entry points and other distances that are compared before
  // they enter a container.
  static float ranked_distance(float distance) {
    return search_heap_detail::rank_distance(distance);
  }

  // Insert into the selected container under rules 1 and 2.
  template <typename Heap>
  static void emplace(Heap &heap, uint32_t id, float distance) {
    if constexpr (std::is_same_v<Heap, TopkHeap>) {
      if (const auto ranked = admission(heap, distance)) {
        heap.emplace(id, *ranked);
      }
    } else {
      heap.push_block(&distance, &id, 1);
    }
  }

 private:
  // Rule 5. False for NaN and +infinity.
  static bool is_hit(float distance) {
    return distance <= std::numeric_limits<float>::max();
  }

  // Rule 2 against a bounded result heap. Return the ranked distance of an
  // admitted candidate. A full heap's strict comparison rejects NaN.
  static std::optional<float> admission(const TopkHeap &results,
                                        float distance) {
    if (!results.full()) return ranked_distance(distance);
    if (distance < results[0].second) return distance;
    return std::nullopt;
  }

  void apply_limit(TopkHeap &heap) const {
    if (limit_ == std::numeric_limits<size_t>::max()) {
      heap.unlimit();
    } else {
      heap.limit(limit_);
    }
  }

  template <typename Heap, typename Fn>
  static void visit(const Heap &heap, size_t count, Fn &fn) {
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

  Backends heap_;
  size_t limit_{std::numeric_limits<size_t>::max()};
};

}  // namespace core
}  // namespace zvec
