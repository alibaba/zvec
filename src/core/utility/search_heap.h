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
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <ailego/internal/cpu_features.h>
#include <zvec/ailego/container/heap.h>
#include "block_heap.h"
#include "graph_distance.h"
#include "linear_pool.h"

namespace zvec {
namespace core {

// Owns the concrete result container selected for one graph search. Backend
// selection and variant dispatch happen outside the candidate-expansion loop.
class SearchHeap {
  using CandidateQueue =
      ailego::KeyValueHeap<uint32_t, float, std::greater<float>>;

 public:
  using TopkHeap = ailego::KeyValueHeap<uint32_t, float>;

  // Only expose insertion paths that preserve the traversal order.
  class CandidateHeap : private CandidateQueue {
   public:
    using CandidateQueue::begin;
    using CandidateQueue::clear;
    using CandidateQueue::empty;
    using CandidateQueue::limit;
    using CandidateQueue::pop;
    using CandidateQueue::size;

    void emplace(uint32_t id, float distance) {
      CandidateQueue::emplace(id, traversal_distance(distance));
    }

    // Both heaps use the same distance. Filtered nodes can still be expanded.
    // A full result heap rejects unordered distances with its usual cutoff.
    template <typename Filter>
    bool try_emplace(uint32_t id, float distance, TopkHeap &results,
                     Filter &&filter) {
      if (!admit_candidate(results, distance)) return false;
      CandidateQueue::emplace(id, distance);
      if (!filter(id)) results.emplace(id, distance);
      return true;
    }
  };

  // Own group creation as well as insertion. An empty group would count
  // against the requested number of groups and stop expansion too early.
  class GroupTopkHeaps {
   public:
    void reset(size_t group_topk) {
      groups_.clear();
      group_topk_ = group_topk;
    }

    size_t size() const {
      return groups_.size();
    }

    template <typename GroupBy, typename Filter>
    bool emplace(uint32_t id, float distance, GroupBy &&group_by,
                 Filter &&filter) {
      if (!is_result(distance) || filter(id)) return false;
      auto it = groups_.try_emplace(group_by(id), group_topk_).first;
      it->second.emplace(id, distance);
      return true;
    }

    template <typename GroupBy>
    void emplace(uint32_t id, float distance, GroupBy &&group_by) {
      emplace(id, distance, group_by, [](uint32_t) { return false; });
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

  // Traversal and rescoring need all retained candidates, including nodes
  // that cannot be exported as hits.
  template <typename Fn>
  void for_each(Fn &&fn) {
    dispatch([&](const auto &heap) { visit(heap, limit_, fn); });
  }

  // TopkHeap needs a terminal sort; LinearPool and BlockHeap are already
  // sorted. Invalid hits form a suffix, so the common case only needs one
  // check at the end of the requested prefix.
  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) {
    if (count == 0) {
      return;
    }
    dispatch([&](auto &heap) {
      using Heap = std::decay_t<decltype(heap)>;
      size_t n = (std::min)({count, limit_, static_cast<size_t>(heap.size())});
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        heap.sort();
        while (n && !is_result(heap[n - 1].second)) --n;
      } else {
        while (n && !is_result(heap.dist(static_cast<int32_t>(n - 1)))) --n;
      }
      visit(heap, n, fn);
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

  // Entry points and traversal queues have no result cutoff.
  static float traversal_distance(float distance) {
    return canonical_graph_distance(distance);
  }

  template <typename Heap>
  static void emplace(Heap &heap, uint32_t id, float distance) {
    if constexpr (std::is_same_v<Heap, TopkHeap>) {
      if (admit_candidate(heap, distance)) heap.emplace(id, distance);
    } else {
      heap.push_block(&distance, &id, 1);
    }
  }

 private:
  static bool is_result(float distance) {
    return distance <= std::numeric_limits<float>::max();
  }

  static bool admit_candidate(const TopkHeap &topk, float &distance) {
    if (topk.full()) return distance < topk[0].second;
    distance = traversal_distance(distance);
    return true;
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

  std::variant<TopkHeap, LinearPool<float>, BlockHeap> heap_;
  size_t limit_{std::numeric_limits<size_t>::max()};
};

}  // namespace core
}  // namespace zvec
