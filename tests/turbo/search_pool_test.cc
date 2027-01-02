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
#include "turbo/search_pool/search_pool.h"
#include <cmath>
#include <limits>
#include <random>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

namespace zvec::turbo {
namespace {

TEST(SearchPool, SelectsAndExecutesPoolAtWindowBoundaries) {
  [[maybe_unused]] const auto &cpu =
      ailego::internal::CpuFeatures::static_flags_;
#if defined(ZVEC_TURBO_HAVE_BLOCK_HEAP_AVX2)
  const auto &fallback = isa_internal::supports_block_heap_avx2(cpu)
                             ? typeid(BlockHeap)
                             : typeid(LinearPool<float>);
#else
  const auto &fallback = typeid(LinearPool<float>);
#endif
  const std::type_info *flat = &fallback;
  const std::type_info *block = &fallback;
  // Both FlatBeam layouts cover windows up to 128. AVX2-only x86 CPUs keep
  // the fallback.
  constexpr size_t max_flat = 128;
#if defined(ZVEC_TURBO_HAVE_BEAM_AVX512)
  if (isa_internal::supports_beam_avx512(cpu)) {
    flat = &typeid(FlatBeam);
    block = &typeid(BlockBeam);
  }
#endif
  // Other ARM targets must keep LinearPool even if a build accidentally
  // enables the NEON beams there.
#if defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
  if (isa_internal::supports_beam_neon(cpu)) {
    flat = &typeid(FlatBeamNeon);
    block = &typeid(BlockBeamNeon);
  }
#endif

  SearchPool selected;
  auto check = [&](size_t capacity, const std::type_info &expected) {
    SCOPED_TRACE(capacity);
    unsigned calls = 0;
    selected.reset(capacity, 8);
    selected.dispatch([&](auto &active) {
      ++calls;
      EXPECT_EQ(expected, typeid(active));
      EXPECT_EQ(capacity, static_cast<size_t>(active.capacity()));
      ASSERT_EQ(0u, static_cast<size_t>(active.size()));
      if (!capacity) return;

      const float distances[] = {1.0f, 0.5f};
      const uint32_t ids[] = {7, 3};
      active.push_block(distances, ids, 2);
      ASSERT_TRUE(active.has_next());
      EXPECT_EQ(3u, static_cast<uint32_t>(active.pop()));
      unsigned count = 0;
      active.for_each_sorted(1, [&](uint32_t id, float distance) {
        EXPECT_EQ(3U, id);
        EXPECT_EQ(0.5f, distance);
        ++count;
        return true;
      });
      EXPECT_EQ(1U, count);
    });
    EXPECT_EQ(1u, calls);
  };
  check(0, fallback);
  check(1, *flat);
  check(max_flat, *flat);
  check(max_flat + 1, *block);
  check(98304, *block);
  check(98305, fallback);
}

TEST(SearchPool, ScalarPrefetchFollowsCursorRewinds) {
  LinearPool<float> pool;
  pool.reset(4, 4);
  const uint32_t ids[] = {10, 30, 20, 40, 5};
  const float scores[] = {1, 3, 2, 4, 0.5f};
  pool.push_block(scores, ids, 2);
  ASSERT_EQ(10, pool.pop());
  ASSERT_EQ(30, pool.pop());
  std::vector<uint32_t> prefetched;
  push_block_with_prefetch(pool, scores + 2, ids + 2, 3,
                           [&](uint32_t id) { prefetched.push_back(id); });
  EXPECT_EQ((std::vector<uint32_t>{20, 5}), prefetched);
  EXPECT_EQ(5, pool.pop());
  EXPECT_EQ(20, pool.pop());
  EXPECT_FALSE(pool.has_next());
}

bool SelectsBeam(size_t capacity) {
  SearchPool selected;
  selected.reset(capacity, 32);
  return selected.dispatch([](auto &pool) {
    using Pool = std::decay_t<decltype(pool)>;
    return !std::is_same_v<Pool, LinearPool<float>> &&
           !std::is_same_v<Pool, BlockHeap>;
  });
}

// Equal distances must not change the expansion order or results relative to
// LinearPool. A NaN distance must behave as +infinity does in LinearPool.
TEST(SearchPool, GraphPoolsMatchLinearPoolOnEqualDistances) {
  if (!SelectsBeam(1)) GTEST_SKIP() << "No graph beam on this build and CPU";
  constexpr float kInfinity = std::numeric_limits<float>::infinity();
  std::mt19937 rng(962);
  for (size_t capacity : {1, 2, 7, 16, 17, 64, 65, 128, 129, 1024, 4096}) {
    SCOPED_TRACE(capacity);
    ASSERT_TRUE(SelectsBeam(capacity));
    SearchPool selected;
    selected.reset(capacity, 32);
    selected.dispatch([&](auto &pool) {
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
        pool.push_block(scores.data(), ids.data(), static_cast<int32_t>(count));
        ASSERT_EQ(expected.size(), static_cast<int>(pool.size()));
        ASSERT_EQ(expected.has_next(), pool.has_next());
        if (round % 3 != 0 && pool.has_next()) {
          uint32_t want = 0, got = 0;
          EXPECT_EQ(static_cast<uint32_t>(expected.pop_with_next(&want)),
                    static_cast<uint32_t>(pool.pop_with_next(&got)));
          EXPECT_EQ(want, got);
        }
      }

      int rank = 0;
      pool.for_each_sorted(capacity, [&](uint32_t id, float score) {
        EXPECT_EQ(static_cast<uint32_t>(expected.id(rank)), id) << rank;
        EXPECT_EQ(expected.dist(rank), score) << rank;
        EXPECT_EQ(std::signbit(expected.dist(rank)), std::signbit(score))
            << rank;
        ++rank;
        return true;
      });
      EXPECT_EQ(expected.size(), rank);
      while (expected.has_next()) {
        ASSERT_TRUE(pool.has_next());
        EXPECT_EQ(static_cast<uint32_t>(expected.pop()),
                  static_cast<uint32_t>(pool.pop()));
      }
      EXPECT_FALSE(pool.has_next());
    });
  }
}

// HNSW seeds layer 0 with only its entry point. A NaN entry distance must not
// leave the pool empty, or the search would return nothing.
TEST(SearchPool, GraphPoolsExpandNaNEntryPoint) {
  if (!SelectsBeam(1)) GTEST_SKIP() << "No graph beam on this build and CPU";
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const uint32_t entry = 7;
  for (size_t capacity : {1, 64, 129}) {
    SCOPED_TRACE(capacity);
    SearchPool selected;
    selected.reset(capacity, 32);
    selected.dispatch([&](auto &pool) {
      pool.push_block(&nan, &entry, 1);
      ASSERT_TRUE(pool.has_next());
      EXPECT_EQ(entry, static_cast<uint32_t>(pool.pop()));
      // A neighbor closer than the NaN entry sorts before it.
      const uint32_t neighbor = 8;
      const float distance = 1.0f;
      pool.push_block(&distance, &neighbor, 1);
      std::vector<std::pair<uint32_t, float>> exported;
      pool.for_each_sorted(capacity, [&](uint32_t id, float score) {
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
    });
  }
}

}  // namespace
}  // namespace zvec::turbo
