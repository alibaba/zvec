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
#include <limits>
#include <type_traits>
#include <vector>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

using TopkHeap = SearchHeap::TopkHeap;

TEST(SearchHeap, TopkKeepsOrderedDistancesWhileFillingAndReplacing) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const float max = std::numeric_limits<float>::max();
  SearchHeap heap;
  auto &topk = heap.reset<TopkHeap>(2);
  SearchHeap::emplace(topk, 0, nan);
  SearchHeap::emplace(topk, 1, -inf);
  EXPECT_EQ(inf, topk[0].second);
  SearchHeap::emplace(topk, 2, max);
  SearchHeap::emplace(topk, 3, nan);
  SearchHeap::emplace(topk, 4, inf);
  ASSERT_EQ(2u, topk.size());
  EXPECT_EQ(max, topk[0].second);
  EXPECT_EQ(-inf, topk[1].second);
}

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

TEST(SearchHeap, TraversalRetainsNodesThatResultExportSkips) {
  const float inf = std::numeric_limits<float>::infinity();
  const float max = std::numeric_limits<float>::max();
  SearchHeap heap;
  auto check = [&](auto &pool) {
    SearchHeap::emplace(pool, 0, std::numeric_limits<float>::quiet_NaN());
    SearchHeap::emplace(pool, 1, inf);
    SearchHeap::emplace(pool, 2, max);
    SearchHeap::emplace(pool, 3, 1.0f);
    SearchHeap::emplace(pool, 4, -inf);

    size_t traversal_only = 0;
    heap.for_each([&](uint32_t, float score) {
      if (score == inf) ++traversal_only;
      return true;
    });
    EXPECT_EQ(2u, traversal_only);

    std::vector<uint32_t> ids;
    heap.for_each_sorted(5, [&](uint32_t id, float) {
      ids.push_back(id);
      return true;
    });
    EXPECT_EQ((std::vector<uint32_t>{4, 3, 2}), ids);
    ids.clear();
    heap.for_each_sorted(4, [&](uint32_t id, float score) {
      if (score > 1.0f) return false;
      ids.push_back(id);
      return true;
    });
    EXPECT_EQ((std::vector<uint32_t>{4, 3}), ids);
  };
  check(heap.reset<LinearPool<float>>(5));
  check(heap.reset<BlockHeap>(5, 1));
  check(heap.reset<TopkHeap>(5));
}

TEST(SearchHeap, UnboundedTraversalExpandsNaNLast) {
  SearchHeap::CandidateHeap candidates;
  candidates.emplace(0, std::numeric_limits<float>::quiet_NaN());
  candidates.emplace(1, 2.0f);
  ASSERT_EQ(2u, candidates.size());
  EXPECT_EQ(1u, candidates.begin()->first);
  candidates.pop();
  EXPECT_EQ(0u, candidates.begin()->first);
  EXPECT_EQ(std::numeric_limits<float>::infinity(), candidates.begin()->second);
}

TEST(SearchHeap, DualHeapAdmitsFilteredNodesOnlyForTraversal) {
  SearchHeap::CandidateHeap candidates;
  TopkHeap results(1);
  auto filter = [](uint32_t id) { return id == 0; };
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_TRUE(candidates.try_emplace(0, nan, results, filter));
  EXPECT_TRUE(results.empty());
  EXPECT_TRUE(candidates.try_emplace(1, nan, results, filter));
  EXPECT_EQ(std::numeric_limits<float>::infinity(), results[0].second);
  EXPECT_TRUE(candidates.try_emplace(2, 1.0f, results, filter));
  EXPECT_FALSE(candidates.try_emplace(3, nan, results, filter));
  EXPECT_FALSE(candidates.try_emplace(4, 1.0f, results, filter));
  EXPECT_EQ(3u, candidates.size());
  EXPECT_EQ(2u, results[0].first);
}

TEST(SearchHeap, GroupCreationRequiresAnEligibleHit) {
  SearchHeap::GroupTopkHeaps groups;
  groups.reset(1);
  auto group_by = [](uint32_t id) {
    EXPECT_GE(id, 3u);
    return "group";
  };
  auto filter = [](uint32_t id) {
    EXPECT_GE(id, 2u);
    return id == 2;
  };
  groups.emplace(0, std::numeric_limits<float>::quiet_NaN(), group_by);
  groups.emplace(1, std::numeric_limits<float>::infinity(), group_by, filter);
  groups.emplace(2, 1.0f, group_by, filter);
  EXPECT_EQ(0u, groups.size());
  groups.emplace(3, 2.0f, group_by);
  groups.emplace(4, 1.0f, group_by);
  ASSERT_EQ(1u, groups.size());
  const auto &heap = groups.sorted_groups().at("group");
  ASSERT_EQ(1u, heap.size());
  EXPECT_EQ(4u, heap[0].first);
}

TEST(SearchHeap, SelectsPoolBackendFromCpuFeatures) {
  SearchHeap heap;
  heap.reset_pool(4, 8);
  const bool expect_block = ailego::internal::CpuFeatures::static_flags_.AVX2;

  heap.dispatch([&](auto &active) {
    using Heap = std::decay_t<decltype(active)>;
    EXPECT_EQ(expect_block, (std::is_same_v<Heap, BlockHeap>));
    EXPECT_EQ(!expect_block, (std::is_same_v<Heap, LinearPool<float>>));
    EXPECT_EQ(0, active.size());
  });

  heap.reset_pool(2, 8);
  EXPECT_EQ(0U, heap.size());
}

}  // namespace
}  // namespace zvec::core
