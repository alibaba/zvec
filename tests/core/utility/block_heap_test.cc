// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "utility/block_heap.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

using zvec::core::BlockHeap;

namespace {

// Ids in the order a pool must keep them: ascending distance, equal distances
// in insertion order, truncated to `capacity`.
std::vector<uint32_t> StableOrder(const std::vector<float> &distances,
                                  const std::vector<uint32_t> &ids,
                                  size_t capacity) {
  std::vector<size_t> order(ids.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return distances[a] < distances[b];
  });
  order.resize(std::min(capacity, order.size()));
  std::vector<uint32_t> out;
  for (size_t i : order) out.push_back(ids[i]);
  return out;
}

std::vector<uint32_t> Ids(const BlockHeap &pool) {
  std::vector<uint32_t> out;
  for (int32_t i = 0; i < pool.size(); ++i) out.push_back(pool.id(i));
  return out;
}

}  // namespace

TEST(BlockHeap, NaNsAreWorstAcrossFillTruncationAndFullBatches) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const uint32_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  BlockHeap pool;
  pool.reset(3, 10);
  const float initial[] = {nan, 5.0f, -nan};
  pool.push_block(initial, ids, 3);
  ASSERT_EQ(3, pool.size());
  EXPECT_EQ(5.0f, pool.dist(0));
  EXPECT_EQ(inf, pool.dist(1));
  EXPECT_EQ(inf, pool.dist(2));

  // Exercise both the eight-lane comparison and the scalar tail on AVX2.
  const float batch[] = {nan, 4, 6, inf, nan, 8, 9, 3, nan, 2};
  pool.push_block(batch, ids, 10);
  EXPECT_EQ(2.0f, pool.dist(0));
  EXPECT_EQ(3.0f, pool.dist(1));
  EXPECT_EQ(4.0f, pool.dist(2));

  pool.reset(3, 10);
  pool.push_block(batch, ids, 10);
  EXPECT_EQ(2.0f, pool.dist(0));
  EXPECT_EQ(3.0f, pool.dist(1));
  EXPECT_EQ(4.0f, pool.dist(2));
}

// Equal distances keep their insertion order on every sorting path: the
// insertion sort, std::nth_element truncation and std::sort of more than 32
// candidates. -0 and +0 are equal but keep their own signs.
TEST(BlockHeap, EqualDistancesKeepInsertionOrderWithinABatch) {
  const float pattern[] = {1.0f, 0.0f, 2.0f, -0.0f, 1.0f};
  const std::pair<int32_t, int32_t> cases[] = {
      {64, 16}, {10, 30}, {64, 48}, {16, 64}};
  for (const auto &[capacity, count] : cases) {
    SCOPED_TRACE("capacity=" + std::to_string(capacity) +
                 " count=" + std::to_string(count));
    std::vector<float> distances(static_cast<size_t>(count));
    std::vector<uint32_t> ids(distances.size());
    for (size_t i = 0; i < distances.size(); ++i) {
      distances[i] = pattern[i % 5];
      ids[i] = static_cast<uint32_t>(i);
    }
    BlockHeap pool;
    pool.reset(capacity, count);
    pool.push_block(distances.data(), ids.data(), count);
    EXPECT_EQ(StableOrder(distances, ids, static_cast<size_t>(capacity)),
              Ids(pool));
    for (int32_t i = 0; i < pool.size(); ++i) {
      EXPECT_EQ(std::signbit(distances[pool.id(i)]),
                std::signbit(pool.dist(i)));
    }
  }
}

TEST(BlockHeap, EqualDistancesMergeAfterRetainedEntries) {
  BlockHeap pool;
  pool.reset(6, 8);
  const float first[] = {1.0f, 2.0f};
  const uint32_t first_ids[] = {0, 1};
  pool.push_block(first, first_ids, 2);
  // New entries land after retained entries at the same distance.
  const float second[] = {1.0f, 2.0f, 1.0f};
  const uint32_t second_ids[] = {2, 3, 4};
  pool.push_block(second, second_ids, 3);
  EXPECT_EQ((std::vector<uint32_t>{0, 2, 4, 1, 3}), Ids(pool));
  // Filling past the capacity drops the most recently inserted worst entry.
  const float third[] = {2.0f, 0.5f};
  const uint32_t third_ids[] = {5, 6};
  pool.push_block(third, third_ids, 2);
  EXPECT_EQ((std::vector<uint32_t>{6, 0, 2, 4, 1, 3}), Ids(pool));
  // A full pool rejects a distance equal to its worst and evicts the most
  // recently inserted worst entry.
  const float fourth[] = {2.0f, 1.0f};
  const uint32_t fourth_ids[] = {7, 8};
  pool.push_block(fourth, fourth_ids, 2);
  EXPECT_EQ((std::vector<uint32_t>{6, 0, 2, 4, 8, 1}), Ids(pool));
}

// A full pool filters a large batch with eight-lane comparisons on AVX2 and
// then truncates the admitted candidates with std::nth_element.
TEST(BlockHeap, EqualDistancesKeepInsertionOrderInAFullPool) {
  BlockHeap pool;
  pool.reset(8, 40);
  std::vector<float> retained(8, 5.0f);
  std::vector<uint32_t> retained_ids(retained.size());
  std::iota(retained_ids.begin(), retained_ids.end(), 0u);
  pool.push_block(retained.data(), retained_ids.data(), 8);
  const float pattern[] = {1.0f, 3.0f, 5.0f, 3.0f, 1.0f};
  std::vector<float> distances(40);
  std::vector<uint32_t> ids(distances.size());
  for (size_t i = 0; i < distances.size(); ++i) {
    distances[i] = pattern[i % 5];
    ids[i] = static_cast<uint32_t>(8 + i);
  }
  pool.push_block(distances.data(), ids.data(), 40);
  // Every admitted distance is below the retained 5.0, so the pool keeps the
  // first eight 1.0 entries of the batch in insertion order.
  EXPECT_EQ(StableOrder(distances, ids, 8), Ids(pool));
}

TEST(BlockHeap, PopExposesNextUnexpandedCandidate) {
  BlockHeap pool;
  pool.reset(4, 4);

  const float distances[] = {30.0f, 10.0f, 40.0f, 20.0f};
  const uint32_t ids[] = {30, 10, 40, 20};
  pool.push_block(distances, ids, 4);

  uint32_t next = UINT32_MAX;
  EXPECT_EQ(10u, pool.pop_with_next(&next));
  EXPECT_EQ(20u, next);
  EXPECT_EQ(20u, pool.pop_with_next(&next));
  EXPECT_EQ(30u, next);
  EXPECT_EQ(30u, pool.pop_with_next(&next));
  EXPECT_EQ(40u, next);
  EXPECT_EQ(40u, pool.pop_with_next(&next));
  EXPECT_EQ(UINT32_MAX, next);
  EXPECT_FALSE(pool.has_next());
}

TEST(BlockHeap, RewindIsVisibleThroughNextCandidate) {
  BlockHeap pool;
  pool.reset(4, 2);

  const float initial_distances[] = {10.0f, 20.0f};
  const uint32_t initial_ids[] = {10, 20};
  pool.push_block(initial_distances, initial_ids, 2);

  uint32_t next = UINT32_MAX;
  EXPECT_EQ(10u, pool.pop_with_next(&next));
  EXPECT_EQ(20u, next);

  const float new_distances[] = {5.0f, 30.0f};
  const uint32_t new_ids[] = {5, 30};
  pool.push_block(new_distances, new_ids, 2);

  EXPECT_EQ(5u, pool.pop_with_next(&next));
  EXPECT_EQ(20u, next);
}

TEST(BlockHeap, ExistingPopInterfaceIsPreserved) {
  BlockHeap pool;
  pool.reset(2, 2);

  const float distances[] = {2.0f, 1.0f};
  const uint32_t ids[] = {2, 1};
  pool.push_block(distances, ids, 2);

  EXPECT_EQ(1u, pool.pop());
  EXPECT_EQ(2u, pool.pop());
  EXPECT_FALSE(pool.has_next());
}

TEST(BlockHeap, MixedPopInterfacesSkipCheckedEntriesAfterRewind) {
  BlockHeap pool;
  pool.reset(5, 4);
  const float distances[] = {1.0f, 2.0f, 3.0f, 4.0f};
  const uint32_t ids[] = {1, 2, 3, 4};
  pool.push_block(distances, ids, 4);

  EXPECT_EQ(1u, pool.pop());
  uint32_t next = UINT32_MAX;
  EXPECT_EQ(2u, pool.pop_with_next(&next));
  EXPECT_EQ(3u, next);

  const float new_distances[] = {0.5f, 2.5f};
  const uint32_t new_ids[] = {0, 5};
  pool.push_block(new_distances, new_ids, 2);
  ASSERT_EQ(5, pool.size());  // The worst candidate (4) was truncated.
  EXPECT_EQ(0u, pool.pop_with_next(&next));
  EXPECT_EQ(5u, next);  // Skip the already popped entries 1 and 2.
  EXPECT_EQ(5u, pool.pop());
  EXPECT_EQ(3u, pool.pop_with_next(nullptr));
  EXPECT_FALSE(pool.has_next());
}

TEST(BlockHeap, NewPopMatchesLegacyAcrossTruncationRewindAndReset) {
  BlockHeap legacy, rich;
  std::mt19937 rng(701);
  for (int capacity : {1, 2, 7, 8, 16, 33}) {
    SCOPED_TRACE(capacity);
    legacy.reset(capacity, 2);
    rich.reset(capacity, 2);
    std::vector<std::pair<float, uint32_t>> reference;
    std::unordered_set<uint32_t> expanded;
    uint32_t id = 0;
    const auto pop = [&]() {
      const auto expected = std::find_if(
          reference.begin(), reference.end(),
          [&](const auto &item) { return expanded.count(item.second) == 0; });
      ASSERT_NE(reference.end(), expected);
      uint32_t next = 0;
      EXPECT_EQ(expected->second, legacy.pop());
      EXPECT_EQ(expected->second, rich.pop_with_next(&next));
      expanded.insert(expected->second);
      const auto following = std::find_if(
          reference.begin(), reference.end(),
          [&](const auto &item) { return expanded.count(item.second) == 0; });
      EXPECT_EQ(following == reference.end() ? UINT32_MAX : following->second,
                next);
    };
    for (int round = 0; round < 64; ++round) {
      const int count = round % 20;  // Includes empty blocks and > reset hint.
      std::vector<float> distances(count);
      std::vector<uint32_t> ids(count);
      for (int i = 0; i < count; ++i) {
        ids[i] = id++;
        distances[i] = static_cast<float>((rng() % 1024) * 10000 + ids[i]);
        reference.emplace_back(distances[i], ids[i]);
      }
      std::sort(reference.begin(), reference.end());
      if (reference.size() > static_cast<size_t>(capacity)) {
        reference.resize(capacity);
      }
      legacy.push_block(distances.data(), ids.data(), count);
      rich.push_block(distances.data(), ids.data(), count);
      ASSERT_EQ(reference.size(), static_cast<size_t>(rich.size()));
      ASSERT_EQ(legacy.size(), rich.size());
      for (int i = 0; i < rich.size(); ++i) {
        EXPECT_EQ(reference[i].second, rich.id(i));
        EXPECT_EQ(reference[i].first, rich.dist(i));
        EXPECT_EQ(legacy.id(i), rich.id(i));
        EXPECT_EQ(legacy.dist(i), rich.dist(i));
      }
      EXPECT_EQ(legacy.has_next(), rich.has_next());
      if (rich.has_next()) pop();
    }
    while (rich.has_next()) pop();
    EXPECT_FALSE(legacy.has_next());
    rich.reset(1, 1);
    const float score = 1.0f;
    const uint32_t node = 42;
    rich.push_block(&score, &node, 1);
    EXPECT_EQ(node, rich.pop_with_next(nullptr));
    EXPECT_FALSE(rich.has_next());
  }
}
