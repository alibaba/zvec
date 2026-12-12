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

#include "turbo/search_pool/beam.h"
#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>
#include "turbo/search_pool/beam_avx512.h"
#include "turbo/search_pool/beam_neon.h"

#if defined(ZVEC_TURBO_HAVE_BEAM_AVX512) || \
    (defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX)
namespace zvec {
namespace turbo {
namespace {

using ailego::internal::CpuFeatures;

struct Candidate {
  uint32_t id;
  float score;
  bool expanded;
};

class ReferencePool {
 public:
  explicit ReferencePool(size_t capacity) : capacity_(capacity) {}

  // Matches LinearPool: equal scores keep their insertion order, so a full
  // pool drops a score equal to its worst. A NaN score counts as +infinity.
  void insert(uint32_t id, float score) {
    if (std::isnan(score)) score = std::numeric_limits<float>::infinity();
    auto pos = std::upper_bound(
        rows_.begin(), rows_.end(), score,
        [](float key, const Candidate &row) { return key < row.score; });
    rows_.insert(pos, {id, score, false});
    if (rows_.size() > capacity_) rows_.pop_back();
  }

  uint32_t next() const {
    for (const auto &row : rows_) {
      if (!row.expanded) return row.id;
    }
    return UINT32_MAX;
  }

  uint32_t pop() {
    for (auto &row : rows_) {
      if (!row.expanded) {
        row.expanded = true;
        return row.id;
      }
    }
    return UINT32_MAX;
  }

  const std::vector<Candidate> &rows() const {
    return rows_;
  }

 private:
  size_t capacity_;
  std::vector<Candidate> rows_;
};

template <typename Pool>
void check_results(const Pool &pool, const ReferencePool &ref, size_t count) {
  size_t seen = 0;
  pool.for_each_sorted(count, [&](uint32_t id, float score) {
    if (seen >= ref.rows().size()) {
      ADD_FAILURE() << "sorted traversal exceeded the retained size";
      return false;
    }
    const auto &expected = ref.rows()[seen++];
    EXPECT_EQ(expected.id, id);
    EXPECT_EQ(expected.score, score);
    EXPECT_EQ(std::signbit(expected.score), std::signbit(score));
    return true;
  });
  EXPECT_EQ(std::min(count, ref.rows().size()), seen);
}

template <typename Pool, typename Push>
void check_pool(Pool &pool, std::initializer_list<int> capacities, Push push) {
  constexpr auto infinity = std::numeric_limits<float>::infinity();
  std::mt19937 rng(934);
  for (int capacity : capacities) {
    SCOPED_TRACE(capacity);
    pool.reset(capacity, 8);
    EXPECT_EQ(capacity, pool.capacity());
    ReferencePool ref(capacity);
    // Larger windows fill across many leaf splits. Other rounds exercise
    // rewinding after pop and blocks larger than the allocation hint.
    const int rounds = 20 + capacity / 8;
    for (int round = 0; round < rounds; ++round) {
      SCOPED_TRACE(round);
      // After some pops, exercise input-window boundaries, the scalar
      // single-candidate entry point and tails on 4- and 16-lane SIMD.
      constexpr size_t batch_sizes[] = {129, 256, 257, 1, 3, 4, 5, 7, 8, 9};
      const size_t count = round >= 8 && round < 18
                               ? batch_sizes[round - 8]
                               : static_cast<size_t>((round * 17) % 71);
      std::vector<float> scores;
      std::vector<uint32_t> ids;
      for (size_t i = 0; i < count; ++i) {
        const uint32_t id = i == 0 ? uint32_t{0x7fffffff} : rng() % 211;
        // Starting at +infinity distinguishes an empty slot from a real
        // maximum and tests equal scores spanning block boundaries.
        float score =
            round < 4 ? infinity : static_cast<int>(rng() % 257) - 128;
        if (round >= 4) {
          switch (rng() % 31) {
            case 0:
              score = std::numeric_limits<float>::quiet_NaN();
              break;
            case 1:
              score = infinity;
              break;
            case 2:
              score = -infinity;
              break;
            case 3:
              score = std::numeric_limits<float>::max();
              break;
            case 4:
              score = -0.0f;
              break;
            case 5:
              score = 0.0f;
              break;
          }
        }
        scores.push_back(score);
        ids.push_back(id);
        ref.insert(id, score);
      }
      push(pool, scores.data(), ids.data(), static_cast<int>(count));
      ASSERT_EQ(ref.rows().size(), static_cast<size_t>(pool.size()));
      check_results(pool, ref, 9);
      for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(ref.next() != UINT32_MAX, pool.has_next());
        if (!pool.has_next()) break;
        const uint32_t expected = ref.pop();
        if (i == 0) {
          uint32_t next = 42;
          EXPECT_EQ(expected, pool.pop_with_next(&next));
          EXPECT_EQ(ref.next(), next);
        } else if (i == 1) {
          EXPECT_EQ(expected, pool.pop_with_next(nullptr));
        } else {
          EXPECT_EQ(expected, pool.pop());
        }
      }
    }
    check_results(pool, ref, static_cast<size_t>(capacity) + 1);
    size_t seen = 0;
    pool.for_each_sorted(pool.size(),
                         [&](uint32_t, float) { return ++seen < 2; });
    EXPECT_EQ(std::min<size_t>(2, ref.rows().size()), seen);
    while (ref.next() != UINT32_MAX) {
      ASSERT_TRUE(pool.has_next());
      EXPECT_EQ(ref.pop(), pool.pop());
    }
    EXPECT_FALSE(pool.has_next());
  }
}

const auto push_batch = [](auto &pool, const float *scores, const uint32_t *ids,
                           int count) { pool.push_block(scores, ids, count); };

template <typename Pool>
void check_simd_pool(std::initializer_list<int> capacities) {
  Pool pool;
#if defined(FE_INVALID)
  // Inserting into an empty pool compares finite scores with SIMD padding.
  for (int count : {1, 4}) {
    pool.reset(std::min(129u, Pool::kMaxCapacity), 32);
    const float scores[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint32_t ids[] = {1, 2, 3, 4};
    std::fenv_t saved;
    ASSERT_EQ(0, std::feholdexcept(&saved));
    pool.push_block(scores, ids, count);
    const int invalid = std::fetestexcept(FE_INVALID);
    ASSERT_EQ(0, std::fesetenv(&saved));
    EXPECT_EQ(0, invalid) << "count=" << count;
    EXPECT_EQ(static_cast<unsigned>(count), pool.size());
  }
#endif
  check_pool(pool, capacities, push_batch);
  check_pool(pool, capacities,
             [](auto &p, const float *scores, const uint32_t *ids, int count) {
               p.push_filtered_block(scores, ids, count);
             });
}

constexpr std::initializer_list<int> kFlatCapacities = {
    0,  1,  3,  4,  5,  7,  8,  9,  15,  16,  17,  31,
    32, 33, 47, 48, 49, 63, 64, 65, 100, 127, 128, 2};
constexpr std::initializer_list<int> kBlockCapacities = {0,    16,   65,   129,
                                                         1023, 1024, 4096, 2};
#if defined(ZVEC_TURBO_HAVE_BEAM_AVX512)
TEST(Beam, Flat) {
  if (!isa_internal::supports_beam_avx512(CpuFeatures::static_flags_)) GTEST_SKIP();
  check_simd_pool<FlatBeam>(kFlatCapacities);
}

TEST(Beam, Block) {
  if (!isa_internal::supports_beam_avx512(CpuFeatures::static_flags_)) GTEST_SKIP();
  check_simd_pool<BlockBeam>(kBlockCapacities);
}
#endif


#if defined(ZVEC_TURBO_HAVE_BEAM_NEON) && defined(__APPLE__) && TARGET_OS_OSX
TEST(Beam, FlatNeon) {
  if (!isa_internal::supports_beam_neon(CpuFeatures::static_flags_)) GTEST_SKIP();
  check_simd_pool<FlatBeamNeon>(kFlatCapacities);
}

TEST(Beam, BlockNeon) {
  if (!isa_internal::supports_beam_neon(CpuFeatures::static_flags_)) GTEST_SKIP();
  check_simd_pool<BlockBeamNeon>(kBlockCapacities);
}
#endif

}  // namespace
}  // namespace turbo
}  // namespace zvec
#endif
