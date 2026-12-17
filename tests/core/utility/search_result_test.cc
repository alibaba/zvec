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
#include "utility/search_result.h"
#include <limits>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

TEST(SearchResult, ReusesSelectedTopkAndExportsInDistanceOrder) {
  SearchResult heap;
  auto &topk = heap.reset_topk(3);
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

  auto &reset = heap.reset_topk(2);
  EXPECT_EQ(&topk, &reset);
  EXPECT_EQ(storage, reset.container().data());
  EXPECT_TRUE(reset.empty());
  EXPECT_EQ(2U, reset.limit());
  heap.limit(std::numeric_limits<size_t>::max());
  EXPECT_EQ(std::numeric_limits<size_t>::max(), reset.limit());
  EXPECT_EQ(storage, reset.container().data());
}

TEST(SearchResult, DispatchesOnceAndExportsTheSamePool) {
  SearchResult result;
  const uint32_t ids[] = {30, 10, 20, 40};
  const float scores[] = {3.0f, 1.0f, 2.0f, 4.0f};
  for (size_t capacity : {3, 129, 129, 3}) {
    SCOPED_TRACE(capacity);
    const void *selected = nullptr;
    unsigned calls = 0;
    turbo::SearchPool &selected_pool = result.reset_pool(capacity, 4);
    EXPECT_EQ(0u, selected_pool.size());
    const bool ran = selected_pool.dispatch([&](auto &pool) {
      ++calls;
      selected = &pool;
      EXPECT_EQ(0U, static_cast<unsigned>(pool.size()));
      EXPECT_EQ(capacity, SearchResult::capacity(pool));
      pool.push_block(scores, ids, 4);
      EXPECT_EQ(10U, static_cast<uint32_t>(pool.pop()));
      return pool.has_next();
    });
    EXPECT_TRUE(ran);
    EXPECT_EQ(1U, calls);
    std::vector<uint32_t> retained;
    result.for_each_sorted(3, [&](uint32_t id, float) {
      retained.push_back(id);
      return true;
    });
    EXPECT_EQ((std::vector<uint32_t>{10, 20, 30}), retained);
    result.dispatch([&](auto &active) {
      using Active = std::decay_t<decltype(active)>;
      if constexpr (std::is_same_v<Active, TopkHeap>) {
        FAIL() << "Pool export materialized a TopkHeap";
      } else {
        EXPECT_EQ(selected, static_cast<const void *>(&active));
        EXPECT_EQ(20U, static_cast<uint32_t>(active.pop()));
      }
    });
  }
}

TEST(SearchResult, SwitchesModesAndReusesTheRequestedLimit) {
  SearchResult result;
  result.reset_topk(8).emplace(9, 7.0f);
  result.reset_pool(129, 8).dispatch([](auto &pool) {
    EXPECT_FALSE(pool.has_next());
    SearchResult::emplace(pool, 5, 3.0f);
    SearchResult::emplace(pool, 3, 2.0f);
  });
  EXPECT_EQ(2u, result.size());
  result.limit(1);
  std::vector<uint32_t> seen;
  result.for_each([&](uint32_t id, float) {
    seen.push_back(id);
    return true;
  });
  EXPECT_EQ((std::vector<uint32_t>{3}), seen);
  auto &topk = result.select_topk();
  EXPECT_EQ(1u, topk.limit());
  EXPECT_TRUE(topk.empty());
  topk.emplace(42, 1.0f);
  EXPECT_EQ(&topk, &result.select_topk());
  EXPECT_EQ(1u, result.size());
  result.clear();
  EXPECT_EQ(0u, result.size());
  result.reset_pool(3, 8).dispatch([](auto &pool) {
    EXPECT_FALSE(pool.has_next());
    SearchResult::emplace(pool, 7, 1.0f);
  });
  result.clear();
  EXPECT_EQ(0u, result.size());
}

}  // namespace
}  // namespace zvec::core
