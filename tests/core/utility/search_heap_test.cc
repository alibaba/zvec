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
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

using TopkHeap = SearchHeap::TopkHeap;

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
  auto &pool = heap.reset<LinearPool<float>>(3, 4);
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
    EXPECT_TRUE(
        (std::is_same_v<std::decay_t<decltype(active)>, LinearPool<float>>));
    EXPECT_EQ(static_cast<void *>(&pool), static_cast<void *>(&active));
  });
}

TEST(SearchHeap, SelectsAndExecutesPoolAtWindowBoundaries) {
  const auto &cpu = ailego::internal::CpuFeatures::static_flags_;
  const auto &fallback =
      cpu.AVX2 ? typeid(BlockHeap) : typeid(LinearPool<float>);
  const std::type_info *flat = &fallback;
  const std::type_info *block = &fallback;
  // Both FlatBeam layouts cover windows up to 128. AVX2-only x86 CPUs keep
  // the fallback.
  constexpr size_t max_flat = 128;
#if defined(ZVEC_BEAM_AVX512)
  if (cpu.supports_avx512_target()) {
    flat = &typeid(turbo::FlatBeam);
    block = &typeid(turbo::BlockBeam);
  }
#endif
  // Other ARM targets must keep LinearPool even if a build accidentally
  // enables the NEON beams there.
#if defined(ZVEC_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
  if (cpu.NEON) {
    flat = &typeid(turbo::FlatBeamNeon);
    block = &typeid(turbo::BlockBeamNeon);
  }
#endif

  SearchHeap heap;
  auto check = [&](size_t capacity, const std::type_info &expected) {
    SCOPED_TRACE(capacity);
    heap.reset_pool(capacity, 8);
    ASSERT_EQ(0U, heap.size());
    heap.dispatch([&](auto &active) {
      EXPECT_EQ(expected, typeid(active));
      EXPECT_EQ(capacity, SearchHeap::capacity(active));
      if (capacity) {
        SearchHeap::emplace(active, 7, 1.0f);
        SearchHeap::emplace(active, 3, 0.5f);
      }
    });
    if (capacity) {
      unsigned count = 0;
      heap.for_each_sorted(1, [&](uint32_t id, float distance) {
        EXPECT_EQ(3U, id);
        EXPECT_EQ(0.5f, distance);
        ++count;
        return true;
      });
      EXPECT_EQ(1U, count);
    }
  };
  check(0, fallback);
  check(1, *flat);
  check(max_flat, *flat);
  check(max_flat + 1, *block);
  check(98304, *block);
  check(98305, fallback);
}

// Whether this build and CPU select a graph beam for the window.
bool SelectsBeam(size_t capacity) {
  SearchHeap heap;
  heap.reset_pool(capacity, 32);
  bool beam = false;
  heap.dispatch([&](auto &pool) {
    using Pool = std::decay_t<decltype(pool)>;
    beam = std::is_base_of_v<turbo::BeamOperations<Pool>, Pool>;
  });
  return beam;
}

// Equal distances must not change the expansion order or results relative to
// LinearPool. A NaN distance must behave as +infinity does in LinearPool.
TEST(SearchHeap, GraphPoolsMatchLinearPoolOnEqualDistances) {
  if (!SelectsBeam(1)) GTEST_SKIP() << "No graph beam on this build and CPU";
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  std::mt19937 rng(962);
  for (size_t capacity : {1, 2, 7, 16, 17, 64, 65, 128, 129, 1024, 4096}) {
    SCOPED_TRACE(capacity);
    ASSERT_TRUE(SelectsBeam(capacity));
    SearchHeap heap;
    heap.reset_pool(capacity, 32);

    LinearPool<float> expected;
    expected.reset(static_cast<int32_t>(capacity), 32);
    uint32_t next_id = 0;
    const size_t rounds = 64 + capacity / 4;
    for (size_t round = 0; round < rounds; ++round) {
      SCOPED_TRACE(round);
      // Few distinct values, both zeros and infinity produce many ties.
      const size_t count = 1 + rng() % 32;
      std::vector<float> scores(count), reference(count);
      std::vector<uint32_t> ids(count);
      for (size_t i = 0; i < count; ++i) {
        ids[i] = next_id++;
        const uint32_t pick = rng() % 40;
        scores[i] = pick == 0   ? -0.0f
                    : pick == 1 ? kInfinity
                    : pick == 2 ? std::numeric_limits<float>::quiet_NaN()
                                : static_cast<float>(pick % 24);
        reference[i] = std::isnan(scores[i]) ? kInfinity : scores[i];
      }
      expected.push_block(reference.data(), ids.data(),
                          static_cast<int32_t>(count));
      heap.dispatch([&](auto &pool) {
        using Pool = std::decay_t<decltype(pool)>;
        if constexpr (!std::is_same_v<Pool, SearchHeap::TopkHeap>) {
          pool.push_block(scores.data(), ids.data(),
                          static_cast<int32_t>(count));
          ASSERT_EQ(expected.size(), static_cast<int>(pool.size()));
          ASSERT_EQ(expected.has_next(), pool.has_next());
          if (round % 3 != 0 && pool.has_next()) {
            uint32_t want = 0, got = 0;
            EXPECT_EQ(static_cast<uint32_t>(expected.pop_with_next(&want)),
                      static_cast<uint32_t>(pool.pop_with_next(&got)));
            EXPECT_EQ(want, got);
          }
        }
      });
    }

    int rank = 0;
    heap.for_each_sorted(capacity, [&](uint32_t id, float score) {
      EXPECT_EQ(static_cast<uint32_t>(expected.id(rank)), id) << rank;
      EXPECT_EQ(expected.dist(rank), score) << rank;
      EXPECT_EQ(std::signbit(expected.dist(rank)), std::signbit(score)) << rank;
      ++rank;
      return true;
    });
    EXPECT_EQ(expected.size(), rank);
    heap.dispatch([&](auto &pool) {
      using Pool = std::decay_t<decltype(pool)>;
      if constexpr (!std::is_same_v<Pool, SearchHeap::TopkHeap>) {
        while (expected.has_next()) {
          ASSERT_TRUE(pool.has_next());
          EXPECT_EQ(static_cast<uint32_t>(expected.pop()),
                    static_cast<uint32_t>(pool.pop()));
        }
        EXPECT_FALSE(pool.has_next());
      }
    });
  }
}

// HNSW seeds layer 0 with only its entry point. A NaN entry distance must not
// leave the pool empty, or the search would return nothing.
TEST(SearchHeap, GraphPoolsExpandNaNEntryPoint) {
  if (!SelectsBeam(1)) GTEST_SKIP() << "No graph beam on this build and CPU";
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const uint32_t entry = 7;
  for (size_t capacity : {1, 64, 129}) {
    SCOPED_TRACE(capacity);
    SearchHeap heap;
    heap.reset_pool(capacity, 32);
    heap.dispatch([&](auto &pool) {
      using Pool = std::decay_t<decltype(pool)>;
      if constexpr (!std::is_same_v<Pool, SearchHeap::TopkHeap>) {
        pool.push_block(&nan, &entry, 1);
        ASSERT_TRUE(pool.has_next());
        EXPECT_EQ(entry, static_cast<uint32_t>(pool.pop()));
        // A neighbor closer than the NaN entry sorts before it.
        const uint32_t neighbor = 8;
        const float distance = 1.0f;
        pool.push_block(&distance, &neighbor, 1);
      }
    });
    std::vector<std::pair<uint32_t, float>> exported;
    heap.for_each_sorted(capacity, [&](uint32_t id, float score) {
      exported.emplace_back(id, score);
      return true;
    });
    if (capacity == 1) {
      // A full single-slot pool keeps the finite neighbor.
      ASSERT_EQ(1U, exported.size());
      EXPECT_EQ(8U, exported[0].first);
    } else {
      ASSERT_EQ(2U, exported.size());
      EXPECT_EQ(8U, exported[0].first);
      EXPECT_EQ(7U, exported[1].first);
      EXPECT_EQ(std::numeric_limits<float>::infinity(), exported[1].second);
    }
  }
}

}  // namespace
}  // namespace zvec::core
