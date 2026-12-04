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
#include "utility/search_heap.h"
#include <numeric>
#include <type_traits>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

using TopkHeap = SearchHeap::TopkHeap;
using Backend = turbo::SearchPoolBackend;
using turbo::select_search_pool;

TEST(SearchHeap, ReusesSelectedTopkAndExportsInDistanceOrder) {
  SearchHeap heap;
  auto &topk = heap.reset<TopkHeap>(3);
  topk.emplace(30, 3.0f);
  topk.emplace(10, 1.0f);
  topk.emplace(20, 2.0f);
  const void *storage = topk.container().data();

  std::vector<uint32_t> ids;
  heap.for_each_sorted(2, [&](uint32_t id, float) {
    ids.push_back(id);
    return true;
  });
  EXPECT_EQ((std::vector<uint32_t>{10, 20}), ids);

  auto &reset = heap.reset<TopkHeap>(2);
  EXPECT_EQ(&topk, &reset);
  EXPECT_EQ(storage, reset.container().data());
  EXPECT_TRUE(reset.empty());
  EXPECT_EQ(2U, reset.limit());
}

TEST(SearchHeap, ExportsLinearPoolWithoutMaterializingTopk) {
  SearchHeap heap;
  auto &pool = heap.reset<turbo::LinearPool<float>>(3, 4);
  const uint32_t input_ids[] = {30, 10, 20, 40};
  const float distances[] = {3.0f, 1.0f, 2.0f, 4.0f};
  pool.push_block(distances, input_ids, 4);

  std::vector<uint32_t> ids;
  heap.for_each_sorted(3, [&](uint32_t id, float) {
    ids.push_back(id);
    return true;
  });
  EXPECT_EQ((std::vector<uint32_t>{10, 20, 30}), ids);

  heap.dispatch([&](auto &active) {
    using Pool = std::decay_t<decltype(active)>;
    EXPECT_TRUE((std::is_same_v<Pool, turbo::LinearPool<float>>));
    EXPECT_EQ(static_cast<void *>(&pool), static_cast<void *>(&active));
  });
}

TEST(SearchHeap, SelectsSearchPoolAtWindowBoundaries) {
  SearchHeap heap;
  for (size_t capacity : {0, 4, 64, 65, 128, 129, 98304, 98305}) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 8);
    const auto backend = select_search_pool(capacity);
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      EXPECT_EQ(backend == Backend::LinearPool,
                (std::is_same_v<Heap, turbo::LinearPool<float>>));
#if defined(ZVEC_TURBO_HAVE_AVX512)
      EXPECT_EQ(backend == Backend::FlatBeamAvx512,
                (std::is_same_v<Heap, turbo::FlatBeam>));
      EXPECT_EQ(backend == Backend::BlockBeamAvx512,
                (std::is_same_v<Heap, turbo::BlockBeam>));
#endif
#if defined(ZVEC_TURBO_HAVE_AVX2)
      EXPECT_EQ(backend == Backend::BlockHeapAvx2,
                (std::is_same_v<Heap, turbo::BlockHeap>));
      EXPECT_EQ(backend == Backend::FlatBeamAvx2,
                (std::is_same_v<Heap, turbo::FlatBeamAvx2>));
      EXPECT_EQ(backend == Backend::BlockBeamAvx2,
                (std::is_same_v<Heap, turbo::BlockBeamAvx2>));
#endif
#if defined(AILEGO_ARM64_GNU_LIKE)
      EXPECT_EQ(backend == Backend::FlatBeamNeon,
                (std::is_same_v<Heap, turbo::FlatBeamNeon>));
      EXPECT_EQ(backend == Backend::BlockBeamNeon,
                (std::is_same_v<Heap, turbo::BlockBeamNeon>));
#endif
      EXPECT_EQ(capacity, SearchHeap::capacity(active));
      EXPECT_EQ(0U, static_cast<size_t>(active.size()));
    });
  }
}

TEST(SearchHeap, SimdPolicyUsesLayoutWithinItsWindow) {
  [[maybe_unused]] const auto &cpu =
      ailego::internal::CpuFeatures::static_flags_;
  Backend fallback = Backend::LinearPool;

  struct Layout {
    Backend flat;
    Backend block;
    size_t max_flat;
  };
  Layout expected{fallback, fallback, 128};
#if defined(ZVEC_TURBO_HAVE_AVX2)
  if (cpu.supports_avx2_target()) {
    fallback = Backend::BlockHeapAvx2;
    expected = {Backend::FlatBeamAvx2, Backend::BlockBeamAvx2, 64};
  }
#endif
#if defined(ZVEC_TURBO_HAVE_AVX512)
  if (cpu.supports_avx512_target()) {
    expected = {Backend::FlatBeamAvx512, Backend::BlockBeamAvx512, 128};
  }
#endif
#if defined(AILEGO_ARM64_GNU_LIKE)
  if (cpu.NEON) {
    expected = {Backend::FlatBeamNeon, Backend::BlockBeamNeon, 128};
  }
#endif
  EXPECT_EQ(fallback, select_search_pool(0));
  EXPECT_EQ(expected.flat, select_search_pool(1));
  EXPECT_EQ(expected.flat, select_search_pool(expected.max_flat));
  EXPECT_EQ(expected.block, select_search_pool(expected.max_flat + 1));
  EXPECT_EQ(expected.block, select_search_pool(98304));
  EXPECT_EQ(fallback, select_search_pool(98305));
}

TEST(SearchHeap, ExportsExpandedGraphCandidatesAndStopsAtCallbackLimit) {
  SearchHeap heap;
  for (size_t capacity : {4, 98304, 98305, 98304}) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 3);
    ASSERT_EQ(0U, heap.size());
    const uint32_t ids[] = {30, 10, 20};
    const float distances[] = {3.0f, 1.0f, 2.0f};
    heap.dispatch([&](auto &active) {
      using Heap = std::decay_t<decltype(active)>;
      if constexpr (!std::is_same_v<Heap, TopkHeap>) {
        active.push_block(distances, ids, 3);
        ASSERT_TRUE(active.has_next());
        EXPECT_EQ(10U, static_cast<uint32_t>(active.pop()));
        const uint32_t closer = 5;
        const float distance = 0.5f;
        active.push_block(&distance, &closer, 1);
        ASSERT_TRUE(active.has_next());
        uint32_t next = UINT32_MAX;
        EXPECT_EQ(closer, static_cast<uint32_t>(active.pop_with_next(&next)));
        EXPECT_EQ(20U, next);
      }
    });
    std::vector<uint32_t> visited;
    heap.for_each_sorted(3, [&](uint32_t id, float score) {
      visited.push_back(id);
      EXPECT_FLOAT_EQ(static_cast<float>(id) / 10, score);
      return visited.size() < 2;
    });
    EXPECT_EQ((std::vector<uint32_t>{5, 10}), visited);
  }
  heap.clear();
  EXPECT_EQ(0U, heap.size());
}

TEST(SearchHeap, WideFallbackRetainsBestCandidatesAfterExpansion) {
  constexpr uint32_t kEf = 100000;
  std::vector<uint32_t> ids(kEf);
  std::vector<float> scores(kEf);
  std::iota(ids.begin(), ids.end(), 0U);
  std::iota(scores.begin(), scores.end(), 0.0f);

  SearchHeap heap;
  heap.reset_pool(kEf, 8);
  heap.dispatch([&](auto &pool) {
    using Pool = std::decay_t<decltype(pool)>;
    constexpr bool is_wide_pool =
#if defined(ZVEC_TURBO_HAVE_AVX2)
        std::is_same_v<Pool, turbo::BlockHeap> ||
#endif
        std::is_same_v<Pool, turbo::LinearPool<float>>;
    if constexpr (is_wide_pool) {
      pool.push_block(scores.data(), ids.data(), kEf);
      ASSERT_EQ(kEf, static_cast<uint32_t>(pool.size()));
      EXPECT_EQ(0U, static_cast<uint32_t>(pool.pop()));

      const float updates[] = {-1, kEf, -2, kEf, -3, kEf, -4, kEf};
      uint32_t new_ids[8];
      std::iota(new_ids, new_ids + 8, kEf);
      pool.push_block(updates, new_ids, 8);
      ASSERT_TRUE(pool.has_next());
      uint32_t next = UINT32_MAX;
      EXPECT_EQ(kEf + 6, static_cast<uint32_t>(pool.pop_with_next(&next)));
      EXPECT_EQ(kEf + 4, next);
    } else {
      FAIL() << "Expected a wide-window fallback pool";
    }
  });

  ASSERT_EQ(kEf, heap.size());
  uint32_t rank = 0;
  heap.for_each_sorted(kEf, [&](uint32_t id, float score) {
    const uint32_t expected_id = rank < 4 ? kEf + 2 * (3 - rank) : rank - 4;
    if (id != expected_id || score != static_cast<float>(rank) - 4) {
      ADD_FAILURE() << "Unexpected candidate at rank " << rank << ": " << id
                    << ", " << score;
      return false;
    }
    ++rank;
    return true;
  });
  EXPECT_EQ(kEf, rank);
}

}  // namespace
}  // namespace zvec::core
