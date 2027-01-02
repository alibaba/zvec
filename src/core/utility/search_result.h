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
#include <type_traits>
#include <utility>
#include <variant>
#include <turbo/search_pool/search_pool.h>
#include <zvec/ailego/container/heap.h>

namespace zvec::core {

using TopkHeap = ailego::KeyValueHeap<uint32_t, float>;
using CandidateHeap =
    ailego::KeyValueHeap<uint32_t, float, std::greater<float>>;

// A graph search retains its results in either the dual search's TopkHeap or
// the fast search's pool. Keep the current container for reuse and export its
// results directly, without copying between the two representations.
class SearchResult {
 public:
  TopkHeap &select_topk() {
    if (auto *heap = std::get_if<TopkHeap>(&result_)) return *heap;
    auto &heap = result_.emplace<TopkHeap>();
    apply_limit(heap);
    return heap;
  }

  TopkHeap &reset_topk(size_t capacity) {
    limit_ = (std::max)(capacity, size_t{1});
    auto *heap = std::get_if<TopkHeap>(&result_);
    if (!heap) heap = &result_.emplace<TopkHeap>();
    heap->clear();
    apply_limit(*heap);
    return *heap;
  }

  turbo::SearchPool &reset_pool(size_t capacity, int32_t block_size) {
    limit_ = (std::max)(capacity, size_t{1});
    auto *pool = std::get_if<turbo::SearchPool>(&result_);
    if (!pool) pool = &result_.emplace<turbo::SearchPool>();
    pool->reset(capacity, block_size);
    return *pool;
  }

  void limit(size_t capacity) {
    limit_ = (std::max)(capacity, size_t{1});
    if (auto *heap = std::get_if<TopkHeap>(&result_)) apply_limit(*heap);
  }

  size_t size() const {
    if (const auto *heap = std::get_if<TopkHeap>(&result_)) return heap->size();
    return std::get<turbo::SearchPool>(result_).size();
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

  // Post-search operations such as padding see the same concrete object.
  template <typename Fn>
  void dispatch(Fn &&fn) {
    if (auto *heap = std::get_if<TopkHeap>(&result_)) return fn(*heap);
    return std::get<turbo::SearchPool>(result_).dispatch(std::forward<Fn>(fn));
  }

  template <typename Fn>
  void for_each(Fn &&fn) {
    visit<false>(limit_, fn);
  }

  template <typename Fn>
  void for_each_sorted(size_t count, Fn &&fn) {
    if (count) visit<true>((std::min)(count, limit_), fn);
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

  template <bool Sorted, typename Fn>
  void visit(size_t count, Fn &fn) {
    dispatch([&](auto &heap) {
      using Heap = std::decay_t<decltype(heap)>;
      if constexpr (std::is_same_v<Heap, TopkHeap>) {
        if constexpr (Sorted) heap.sort();
        const size_t end = (std::min)(count, heap.size());
        for (size_t i = 0; i < end; ++i) {
          if (!fn(heap[i].first, heap[i].second)) break;
        }
      } else {
        heap.for_each_sorted(count, fn);
      }
    });
  }

  std::variant<TopkHeap, turbo::SearchPool> result_;
  size_t limit_{std::numeric_limits<size_t>::max()};
};

}  // namespace zvec::core
