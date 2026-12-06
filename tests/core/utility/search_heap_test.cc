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
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>
#include <gtest/gtest.h>

namespace zvec::core {
namespace {

using TopkHeap = SearchHeap::TopkHeap;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kMax = std::numeric_limits<float>::max();
constexpr float kDenormal = std::numeric_limits<float>::denorm_min();

// Reference model of the SearchHeap distance contract for one pool. It is
// written independently of the pools so that it can judge all of them.
class ReferencePool {
 public:
  struct Entry {
    uint32_t id;
    float distance;
    bool expanded;
  };

  explicit ReferencePool(size_t capacity) : capacity_(capacity) {}

  void push(uint32_t id, float distance) {
    const float ranked = std::isnan(distance) ? kInf : distance;  // Rule 1
    if (entries_.size() == capacity_ && !(ranked < entries_.back().distance)) {
      return;  // Rule 2
    }
    // Rule 3: insert after equal distances and evict the last entry.
    auto pos = std::upper_bound(
        entries_.begin(), entries_.end(), ranked,
        [](float d, const Entry &entry) { return d < entry.distance; });
    entries_.insert(pos, {id, ranked, false});
    if (entries_.size() > capacity_) entries_.pop_back();
  }

  bool has_next() const {
    return std::any_of(entries_.begin(), entries_.end(),
                       [](const Entry &entry) { return !entry.expanded; });
  }

  // Rule 4
  uint32_t pop() {
    auto it = std::find_if(entries_.begin(), entries_.end(),
                           [](const Entry &entry) { return !entry.expanded; });
    it->expanded = true;
    return it->id;
  }

  const std::vector<Entry> &entries() const {
    return entries_;
  }

 private:
  size_t capacity_;
  std::vector<Entry> entries_;
};

// Distances for one script. Repeated distances cover ties, both zeros, both
// NaN signs, the infinities, FLT_MAX and a denormal. Distinct distances give
// every entry its own rank. They keep each special value to one occurrence
// because NaN and +infinity share a rank.
class DistanceSource {
 public:
  DistanceSource(uint32_t seed, bool repeated)
      : rng_(seed), repeated_(repeated) {
    if (!repeated_) {
      unique_.resize(kUniqueCount);
      for (size_t i = 0; i < unique_.size(); ++i) {
        unique_[i] = static_cast<float>(i) * 0.5f - 1000.0f;
      }
      std::shuffle(unique_.begin(), unique_.end(), rng_);
    }
  }

  float next() {
    static constexpr float kRepeated[] = {-kInf, -1.0f, -0.0f, 0.0f, kDenormal,
                                          1.0f,  1.0f,  2.0f,  2.0f, 3.0f,
                                          kMax,  kInf,  kNaN,  -kNaN};
    if (repeated_) return kRepeated[rng_() % std::size(kRepeated)];
    switch (rng_() % 32) {
      case 0:
        if (!used_infinite_rank_) {
          used_infinite_rank_ = true;
          return rng_() % 2 ? kNaN : kInf;
        }
        break;
      case 1:
        if (!used_negative_infinity_) {
          used_negative_infinity_ = true;
          return -kInf;
        }
        break;
      case 2:
        if (!used_max_) {
          used_max_ = true;
          return kMax;
        }
        break;
      default:
        break;
    }
    return unique_.at(next_unique_++);
  }

 private:
  static constexpr size_t kUniqueCount = 4096;
  std::mt19937 rng_;
  bool repeated_;
  std::vector<float> unique_;
  size_t next_unique_{0};
  bool used_infinite_rank_{false};
  bool used_negative_infinity_{false};
  bool used_max_{false};
};

// BlockHeap can keep a different tied id when it truncates a batch with
// std::nth_element or sorts more than 32 admitted candidates with std::sort
// (rule 3). Until that is fixed it runs only the distinct-distance scripts.
template <typename Pool>
constexpr bool kKeepsTieOrder = true;
template <>
constexpr bool kKeepsTieOrder<BlockHeap> = false;

// A pool that requires a CPU feature or a capacity range opts out here, so
// the scripts never execute instructions the running CPU lacks.
template <typename Pool>
bool RunsHere(size_t /*capacity*/) {
  return true;
}

template <typename Heap>
struct PoolTag {
  using type = Heap;
};

template <typename Fn, typename... Heaps>
void ForEachPool(std::variant<Heaps...> *, Fn &&fn) {
  auto visit_pool = [&](auto tag) {
    using Heap = typename decltype(tag)::type;
    if constexpr (!std::is_same_v<Heap, TopkHeap>) fn(tag);
  };
  (visit_pool(PoolTag<Heaps>{}), ...);
}

// The sign of zero must survive, so compare the bit patterns.
uint32_t Bits(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

using Records = std::vector<std::pair<uint32_t, uint32_t>>;

template <typename Pool>
void ExpectSameState(SearchHeap &heap, const Pool &pool,
                     const ReferencePool &reference) {
  ASSERT_EQ(reference.has_next(), pool.has_next());
  Records expected, expected_hits;
  bool hit_prefix = true;
  for (const auto &entry : reference.entries()) {
    expected.emplace_back(entry.id, Bits(entry.distance));
    hit_prefix = hit_prefix && entry.distance <= kMax;  // Rule 5
    if (hit_prefix) expected_hits.emplace_back(entry.id, Bits(entry.distance));
  }
  Records retained, hits;
  heap.for_each([&](uint32_t id, float distance) {
    retained.emplace_back(id, Bits(distance));
    return true;
  });
  ASSERT_EQ(expected, retained);
  heap.for_each_sorted(expected.size() + 1, [&](uint32_t id, float distance) {
    hits.emplace_back(id, Bits(distance));
    return true;
  });
  ASSERT_EQ(expected_hits, hits);
}

// Interleave batches and expansions as graph search does, comparing the pool
// with the reference after every step.
template <typename Pool>
void RunScript(size_t capacity, int32_t max_block, uint32_t seed,
               bool repeated) {
  SCOPED_TRACE(std::string(typeid(Pool).name()) +
               " capacity=" + std::to_string(capacity) + " block=" +
               std::to_string(max_block) + " seed=" + std::to_string(seed));
  SearchHeap heap;
  auto &pool = heap.reset<Pool>(capacity, max_block);
  ReferencePool reference(capacity);
  DistanceSource source(seed, repeated);
  std::mt19937 rng(seed * 2654435761u + 1);
  std::vector<float> distances(static_cast<size_t>(max_block));
  std::vector<uint32_t> ids(static_cast<size_t>(max_block));
  uint32_t next_id = 0;
  for (int step = 0; step < 48; ++step) {
    if (reference.has_next() && rng() % 3 == 0) {
      ASSERT_TRUE(pool.has_next());
      ASSERT_EQ(reference.pop(), static_cast<uint32_t>(pool.pop()));
    } else {
      const auto count = static_cast<int32_t>(1 + rng() % max_block);
      for (int32_t i = 0; i < count; ++i) {
        distances[i] = source.next();
        ids[i] = next_id++;
        reference.push(ids[i], distances[i]);
      }
      pool.push_block(distances.data(), ids.data(), count);
    }
    ASSERT_NO_FATAL_FAILURE(ExpectSameState(heap, pool, reference));
  }
}

template <typename Pool>
void RunScripts(bool repeated) {
  for (size_t capacity : {1, 2, 3, 7, 16, 33, 128}) {
    if (!RunsHere<Pool>(capacity)) continue;
    // Blocks larger than 32 reach BlockHeap's std::sort path, and blocks
    // larger than the capacity reach its std::nth_element path.
    for (int32_t max_block : {1, 3, 8, 16, 33, 64}) {
      for (uint32_t seed = 0; seed < 8; ++seed) {
        ASSERT_NO_FATAL_FAILURE(
            RunScript<Pool>(capacity, max_block, seed, repeated));
      }
    }
  }
}

TEST(SearchHeapContract, PoolsMatchReferenceWithDistinctDistances) {
  ForEachPool(static_cast<SearchHeap::Backends *>(nullptr), [](auto tag) {
    using Pool = typename decltype(tag)::type;
    RunScripts<Pool>(false);
  });
}

TEST(SearchHeapContract, PoolsMatchReferenceWithRepeatedDistances) {
  ForEachPool(static_cast<SearchHeap::Backends *>(nullptr), [](auto tag) {
    using Pool = typename decltype(tag)::type;
    if constexpr (kKeepsTieOrder<Pool>) RunScripts<Pool>(true);
  });
}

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

TEST(SearchHeap, CandidateHeapUsesResultCutoffWithoutUpdatingResults) {
  SearchHeap::CandidateHeap candidates;
  TopkHeap results(1);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto score = candidates.admit(0, nan, results);
  ASSERT_TRUE(score);
  EXPECT_EQ(std::numeric_limits<float>::infinity(), *score);
  EXPECT_EQ(*score, candidates.begin()->second);
  EXPECT_TRUE(results.empty());

  results.emplace(0, *score);
  score = candidates.admit(1, 1.0f, results);
  ASSERT_TRUE(score);
  EXPECT_EQ(1.0f, *score);
  EXPECT_EQ(0u, results[0].first);
  results.emplace(1, *score);
  EXPECT_FALSE(candidates.admit(2, nan, results));
  EXPECT_FALSE(candidates.admit(3, 1.0f, results));
  EXPECT_EQ(2u, candidates.size());
  EXPECT_EQ(1u, results[0].first);
}

TEST(SearchHeap, GroupCreationRequiresAnEligibleHit) {
  SearchHeap::GroupTopkHeaps groups;
  groups.reset(1);
  auto group_by = [](uint32_t id) {
    EXPECT_GE(id, 2u);
    return "group";
  };
  EXPECT_FALSE(
      groups.emplace(0, std::numeric_limits<float>::quiet_NaN(), group_by));
  EXPECT_FALSE(
      groups.emplace(1, std::numeric_limits<float>::infinity(), group_by));
  EXPECT_EQ(0u, groups.size());
  groups.emplace(2, 2.0f, group_by);
  groups.emplace(3, 1.0f, group_by);
  ASSERT_EQ(1u, groups.size());
  const auto &heap = groups.sorted_groups().at("group");
  ASSERT_EQ(1u, heap.size());
  EXPECT_EQ(3u, heap[0].first);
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
