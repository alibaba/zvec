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

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "db/index/column/fts_column/iterator/fts_conjunction_iterator.h"
#include "db/index/column/fts_column/iterator/fts_disjunction_iterator.h"
#include "db/index/column/fts_column/iterator/fts_doc_iterator.h"

using zvec::fts::ConjunctionIterator;
using zvec::fts::DisjunctionIterator;
using zvec::fts::DocIterator;
using zvec::fts::DocIteratorPtr;

namespace {

constexpr uint32_t kNoMore = DocIterator::NO_MORE_DOCS;

// ---------------------------------------------------------------------------
// FakeDocIterator: controllable posting list with per-doc scores and
//                  per-block max score metadata.
// ---------------------------------------------------------------------------
class FakeDocIterator : public DocIterator {
 public:
  // Each entry: {doc_id, score}
  // block_maxes: {block_last_doc -> block_max_score}
  FakeDocIterator(std::vector<std::pair<uint32_t, float>> entries,
                  float max_score_val,
                  std::map<uint32_t, float> block_maxes = {})
      : entries_(std::move(entries)),
        max_score_val_(max_score_val),
        block_maxes_(std::move(block_maxes)) {
    cached_max_score_ = max_score_val_;
  }

  uint32_t next_doc() override {
    ++pos_;
    if (pos_ >= entries_.size()) {
      cached_doc_id_ = kNoMore;
      return kNoMore;
    }
    cached_doc_id_ = entries_[pos_].first;
    return cached_doc_id_;
  }

  uint32_t advance(uint32_t target) override {
    while (pos_ + 1 < entries_.size() && entries_[pos_ + 1].first < target) {
      ++pos_;
    }
    return next_doc();
  }

  float score() override {
    ++score_call_count_;
    if (pos_ < entries_.size()) {
      return entries_[pos_].second;
    }
    return 0.0f;
  }

  uint64_t cost() const override {
    return entries_.size();
  }

  float max_score() const override {
    return max_score_val_;
  }

  BlockMaxInfo block_max_info_for(uint32_t target) const override {
    if (block_maxes_.empty()) {
      return {max_score_val_, kNoMore};
    }
    // Find the first block whose last_doc >= target
    for (const auto &[last_doc, bm_score] : block_maxes_) {
      if (last_doc >= target) {
        return {bm_score, last_doc};
      }
    }
    return {0.0f, kNoMore};
  }

  int score_call_count() const {
    return score_call_count_;
  }

 private:
  std::vector<std::pair<uint32_t, float>> entries_;
  float max_score_val_;
  std::map<uint32_t, float> block_maxes_;
  size_t pos_{SIZE_MAX};  // before first element
  int score_call_count_{0};
};

// Collect all doc_ids from an iterator
std::vector<uint32_t> collect_docs(DocIterator *iter) {
  std::vector<uint32_t> docs;
  uint32_t doc = iter->next_doc();
  while (doc != kNoMore) {
    if (iter->matches()) {
      docs.push_back(doc);
    }
    doc = iter->next_doc();
  }
  return docs;
}

}  // namespace

TEST(DisjunctionOptTest, ScoreDoesNotDependOnTraversalHistory) {
  auto make = [](bool bounded = true) {
    const float infinity = std::numeric_limits<float>::infinity();
    std::vector<DocIteratorPtr> terms;
    terms.push_back(std::make_unique<FakeDocIterator>(
        std::vector<std::pair<uint32_t, float>>{{0, 0}, {2, 100000000.0f}},
        bounded ? 100000000.0f : infinity));
    for (int i = 0; i < 2; ++i) {
      terms.push_back(std::make_unique<FakeDocIterator>(
          std::vector<std::pair<uint32_t, float>>{{1, 0}, {2, 4.0f}},
          bounded ? 4.0f : infinity));
    }
    return std::make_unique<DisjunctionIterator>(std::move(terms));
  };
  auto sequential = make();
  ASSERT_EQ(0u, sequential->next_doc());
  ASSERT_EQ(1u, sequential->next_doc());
  ASSERT_EQ(2u, sequential->next_doc());
  auto seek = make();
  ASSERT_EQ(2u, seek->advance(2));
  // FP32 addition in clause order: (100000000 + 4) + 4 == 100000000.
  // Visiting an earlier candidate must not reorder the score contributions.
  EXPECT_EQ(100000000.0f, seek->score());
  EXPECT_EQ(seek->score(), sequential->score());
  for (bool bounded : {false, true}) {
    auto wand = make(bounded);
    ASSERT_EQ(0u, wand->next_doc());
    wand->set_min_competitive_score(10.0f);
    auto doc = wand->next_doc();
    if (!bounded) {
      ASSERT_EQ(1u, doc);
      doc = wand->next_doc();
    }
    ASSERT_EQ(2u, doc);
    EXPECT_EQ(seek->score(), wand->score());
  }
}

TEST(ConjunctionOptTest, SmallRemainingScoresSurviveCancellation) {
  std::vector<DocIteratorPtr> terms;
  terms.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{0, 0}}, 100000000.0f));
  for (int i = 0; i < 2; ++i) {
    terms.push_back(std::make_unique<FakeDocIterator>(
        std::vector<std::pair<uint32_t, float>>{{0, 4}, {1, 4}}, 4));
  }
  ConjunctionIterator query(std::move(terms), {});
  query.set_min_competitive_score(6);
  ASSERT_EQ(0u, query.next_doc());
  EXPECT_FLOAT_EQ(8, query.score());
}

TEST(ConjunctionOptTest, UnboundedScoresNeverSubtractInfinity) {
  std::vector<DocIteratorPtr> musts;
  musts.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{0, 2.0f}},
      std::numeric_limits<float>::infinity()));
  musts.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{0, 3.0f}}, 3.0f));
  ConjunctionIterator iterator(std::move(musts), {});
  iterator.set_min_competitive_score(4.0f);
  ASSERT_EQ(iterator.next_doc(), 0u);
  std::feclearexcept(FE_ALL_EXCEPT);
  EXPECT_FLOAT_EQ(iterator.score(), 5.0f);
  EXPECT_EQ(std::fetestexcept(FE_INVALID), 0);
}

// ============================================================
// Optimization 1: Block-Max skip
// ============================================================

// Block 0 [0..127] block_max sum = 1.0 < threshold 2.0 → skipped
// Block 1 [128..255] block_max sum = 10.0 >= 2.0 → kept
TEST(ConjunctionOptTest, BlockMaxSkipNonCompetitiveBlocks) {
  std::vector<std::pair<uint32_t, float>> list1 = {
      {10, 0.3f}, {50, 0.4f}, {130, 4.0f}, {200, 3.5f}};
  std::vector<std::pair<uint32_t, float>> list2 = {
      {10, 0.2f}, {50, 0.3f}, {130, 5.0f}, {200, 4.0f}};

  std::map<uint32_t, float> bm1 = {{127, 0.5f}, {255, 5.0f}};
  std::map<uint32_t, float> bm2 = {{127, 0.5f}, {255, 5.0f}};

  std::vector<DocIteratorPtr> musts;
  musts.push_back(std::make_unique<FakeDocIterator>(list1, 5.0f, bm1));
  musts.push_back(std::make_unique<FakeDocIterator>(list2, 5.0f, bm2));

  ConjunctionIterator conj(std::move(musts), std::vector<DocIteratorPtr>{});
  conj.set_min_competitive_score(2.0f);

  auto docs = collect_docs(&conj);
  ASSERT_EQ(docs.size(), 2u);
  EXPECT_EQ(docs[0], 130u);
  EXPECT_EQ(docs[1], 200u);
}

// 3 blocks, threshold skips block 0 and block 1, only block 2 survives
TEST(ConjunctionOptTest, BlockMaxSkipMultipleBlocks) {
  std::vector<std::pair<uint32_t, float>> list1 = {
      {10, 0.1f}, {130, 1.5f}, {260, 4.0f}};
  std::vector<std::pair<uint32_t, float>> list2 = {
      {10, 0.1f}, {130, 1.0f}, {260, 4.5f}};

  std::map<uint32_t, float> bm1 = {{127, 0.5f}, {255, 2.0f}, {383, 5.0f}};
  std::map<uint32_t, float> bm2 = {{127, 0.5f}, {255, 2.0f}, {383, 5.0f}};

  std::vector<DocIteratorPtr> musts;
  musts.push_back(std::make_unique<FakeDocIterator>(list1, 5.0f, bm1));
  musts.push_back(std::make_unique<FakeDocIterator>(list2, 5.0f, bm2));

  ConjunctionIterator conj(std::move(musts), std::vector<DocIteratorPtr>{});
  // block 0 sum=1.0, block 1 sum=4.0, block 2 sum=10.0; threshold=5.0
  conj.set_min_competitive_score(5.0f);

  auto docs = collect_docs(&conj);
  ASSERT_EQ(docs.size(), 1u);
  EXPECT_EQ(docs[0], 260u);
}

// ============================================================
// Optimization 3: Score early-exit
// ============================================================

// 3 must iterators sorted by cost (ascending). After scoring the first
// (lowest-cost) iterator, accumulated + remaining_max < threshold →
// score() exits early, skipping the remaining two score() calls.
TEST(ConjunctionOptTest, ScoreEarlyExitReducesScoreCalls) {
  // iter0: cost=1, max_score=2.0, actual_score=0.1
  // iter1: cost=2, max_score=2.0, actual_score=1.0
  // iter2: cost=3, max_score=2.0, actual_score=1.5
  // cached_max_score_ = 6.0, threshold = 5.5
  // After iter0: remaining_max=4.0, total=0.1. 0.1+4.0=4.1 < 5.5 → exit
  auto *raw0 = new FakeDocIterator({{1, 0.1f}}, 2.0f);
  auto *raw1 = new FakeDocIterator({{1, 1.0f}}, 2.0f);
  auto *raw2 = new FakeDocIterator({{1, 1.5f}}, 2.0f);

  std::vector<DocIteratorPtr> musts;
  musts.emplace_back(raw0);
  musts.emplace_back(raw1);
  musts.emplace_back(raw2);

  ConjunctionIterator conj(std::move(musts), std::vector<DocIteratorPtr>{});
  conj.set_min_competitive_score(5.5f);

  uint32_t doc = conj.next_doc();
  ASSERT_EQ(doc, 1u);
  conj.score();

  // Only the first iterator's score() should have been called;
  // the other two were skipped by early-exit.
  EXPECT_EQ(raw0->score_call_count(), 1);
  EXPECT_EQ(raw1->score_call_count(), 0);
  EXPECT_EQ(raw2->score_call_count(), 0);
}

// When scores are competitive, all iterators' score() are called
TEST(ConjunctionOptTest, ScoreNoEarlyExitCallsAll) {
  auto *raw0 = new FakeDocIterator({{1, 3.0f}}, 3.0f);
  auto *raw1 = new FakeDocIterator({{1, 3.0f}}, 3.0f);

  std::vector<DocIteratorPtr> musts;
  musts.emplace_back(raw0);
  musts.emplace_back(raw1);

  ConjunctionIterator conj(std::move(musts), std::vector<DocIteratorPtr>{});
  conj.set_min_competitive_score(5.0f);

  uint32_t doc = conj.next_doc();
  ASSERT_EQ(doc, 1u);
  float s = conj.score();

  EXPECT_FLOAT_EQ(s, 6.0f);
  EXPECT_EQ(raw0->score_call_count(), 1);
  EXPECT_EQ(raw1->score_call_count(), 1);
}

// ============================================================
// Optimization 4: Phrase threshold forwarding
// ============================================================

// set_min_competitive_score propagated into inner conjunction triggers
// block-max skip; without forwarding all docs would be returned.
TEST(ConjunctionOptTest, PhraseForwardingBlockMaxSkip) {
  std::vector<std::pair<uint32_t, float>> list1 = {{10, 0.2f}, {130, 4.0f}};
  std::vector<std::pair<uint32_t, float>> list2 = {{10, 0.2f}, {130, 5.0f}};

  std::map<uint32_t, float> bm1 = {{127, 0.3f}, {255, 5.0f}};
  std::map<uint32_t, float> bm2 = {{127, 0.3f}, {255, 5.0f}};

  std::vector<DocIteratorPtr> musts;
  musts.push_back(std::make_unique<FakeDocIterator>(list1, 5.0f, bm1));
  musts.push_back(std::make_unique<FakeDocIterator>(list2, 5.0f, bm2));

  auto inner = std::make_unique<ConjunctionIterator>(
      std::move(musts), std::vector<DocIteratorPtr>{});

  // Forward threshold as PhraseDocIterator would
  inner->set_min_competitive_score(2.0f);

  auto docs = collect_docs(inner.get());
  // Block 0 (sum 0.6 < 2.0) skipped
  ASSERT_EQ(docs.size(), 1u);
  EXPECT_EQ(docs[0], 130u);
}

// ============================================================
// DisjunctionIterator::advance() bypass WAND fix
// ============================================================

// advance() must faithfully return target even with high min_competitive_score.
// Without the fix, advance() delegates to next_doc() which triggers WAND
// pruning and returns NO_MORE_DOCS.
TEST(ConjunctionOptTest, DisjunctionAdvanceBypassesWand) {
  std::vector<DocIteratorPtr> sub_iters;
  sub_iters.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{1, 0.1f}, {5, 0.1f}, {10, 0.1f}},
      1.0f));
  sub_iters.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{3, 0.2f}, {5, 0.2f}, {20, 0.2f}},
      1.0f));

  DisjunctionIterator disj(std::move(sub_iters));
  disj.set_min_competitive_score(100.0f);

  uint32_t doc = disj.advance(5);
  EXPECT_EQ(doc, 5u);
  EXPECT_TRUE(disj.matches());

  doc = disj.advance(10);
  EXPECT_EQ(doc, 10u);
}

TEST(ConjunctionOptTest, ConjunctionAdvanceBypassesCompetitivePruning) {
  std::vector<std::pair<uint32_t, float>> list1 = {{5, 0.1f}, {130, 5.0f}};
  std::vector<std::pair<uint32_t, float>> list2 = {{5, 0.1f}, {130, 5.0f}};

  std::map<uint32_t, float> bm1 = {{127, 0.5f}, {255, 5.0f}};
  std::map<uint32_t, float> bm2 = {{127, 0.5f}, {255, 5.0f}};

  std::vector<DocIteratorPtr> musts;
  musts.push_back(std::make_unique<FakeDocIterator>(list1, 5.0f, bm1));
  musts.push_back(std::make_unique<FakeDocIterator>(list2, 5.0f, bm2));

  ConjunctionIterator conj(std::move(musts), std::vector<DocIteratorPtr>{});
  conj.set_min_competitive_score(2.0f);

  uint32_t doc = conj.advance(5);
  EXPECT_EQ(doc, 5u);
  EXPECT_TRUE(conj.matches());
}

TEST(ScoreUpperBoundTest, ExactSingleAndSoundMultiTermBounds) {
  using zvec::fts::ScaledCompetitiveThreshold;
  using zvec::fts::ScoreUpperBound;

  // Single finite bound is returned without inflation.
  {
    ScoreUpperBound b;
    b.add(1.25f);
    EXPECT_EQ(1.25f, b.value());
  }

  // Repeated upward-rounding FP32 additions: 1.0f + 1024 * (0.5 ulp + eps).
  // Adding the tiny value 1024 times in FP32 rounds up on every step.
  {
    const float base = 1.0f;
    const float tiny =
        std::nextafter(std::numeric_limits<float>::epsilon() * 0.5f, 1.0f);
    float fp32_sum = base;
    ScoreUpperBound bound;
    bound.add(base);
    double raw_sum = static_cast<double>(base);
    constexpr size_t kExtras = 1024;
    for (size_t i = 0; i < kExtras; ++i) {
      fp32_sum += tiny;
      bound.add(tiny);
      raw_sum += static_cast<double>(tiny);
    }
    EXPECT_GE(bound.value(), fp32_sum);
    // Pre-scaled threshold at exact fp32_sum must NEVER prune raw_sum.
    const double scaled = ScaledCompetitiveThreshold(fp32_sum, kExtras + 1);
    EXPECT_GT(scaled, 0.0);
    EXPECT_FALSE(raw_sum < scaled);
  }

  // Subnormal threshold still stays strictly positive and does not prune
  // subnormal scores.
  {
    const float sub = std::numeric_limits<float>::denorm_min();
    const double scaled = ScaledCompetitiveThreshold(sub, 4);
    EXPECT_GT(scaled, 0.0);
    EXPECT_LT(0.0, scaled);
    EXPECT_FALSE(static_cast<double>(sub) < scaled);
  }

  // Overflow and invalid inputs degrade safely.
  {
    ScoreUpperBound overflow;
    overflow.add(std::numeric_limits<float>::max());
    overflow.add(std::numeric_limits<float>::max());
    EXPECT_TRUE(std::isinf(overflow.value()));
    EXPECT_EQ(0.0, ScaledCompetitiveThreshold(
                       std::numeric_limits<float>::infinity(), 2));
    EXPECT_EQ(0.0, ScaledCompetitiveThreshold(0.0f, 2));
    EXPECT_EQ(0.0, ScaledCompetitiveThreshold(-1.0f, 2));
    EXPECT_EQ(0.0, ScaledCompetitiveThreshold(1.0f, 0));
  }
}

TEST(ScoreUpperBoundTest, NonDefaultRoundingModeDisablesPruning) {
  const int saved = std::fegetround();
  struct Restore {
    int mode;
    ~Restore() {
      std::fesetround(mode);
    }
  } guard{saved};

  for (int mode : {FE_UPWARD, FE_DOWNWARD}) {
    ASSERT_EQ(0, std::fesetround(mode));
    zvec::fts::ScoreUpperBound b;
    b.add(1.0f);
    b.add(2.0f);
    EXPECT_TRUE(std::isinf(b.value()));
    EXPECT_EQ(0.0, zvec::fts::ScaledCompetitiveThreshold(1.0f, 2));

    // DisjunctionIterator must not prune when rounding mode is non-default.
    std::vector<DocIteratorPtr> sub;
    sub.push_back(std::make_unique<FakeDocIterator>(
        std::vector<std::pair<uint32_t, float>>{{1, 0.5f}, {200, 5.0f}}, 5.0f,
        std::map<uint32_t, float>{{127, 0.5f}, {255, 5.0f}}));
    sub.push_back(std::make_unique<FakeDocIterator>(
        std::vector<std::pair<uint32_t, float>>{{2, 0.5f}, {200, 5.0f}}, 5.0f,
        std::map<uint32_t, float>{{127, 0.5f}, {255, 5.0f}}));
    DisjunctionIterator disj(std::move(sub));
    EXPECT_TRUE(std::isinf(disj.max_score()));
    disj.set_min_competitive_score(4.0f);
    auto docs = collect_docs(&disj);
    ASSERT_EQ(3u, docs.size());
    EXPECT_EQ(1u, docs[0]);
    EXPECT_EQ(2u, docs[1]);
    EXPECT_EQ(200u, docs[2]);
  }
}

TEST(DisjunctionOptTest, SingleClauseFastPathMatchesQueryOrder) {
  std::vector<DocIteratorPtr> sub;
  sub.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{1, 1.5f}, {3, 2.0f}}, 2.0f));
  sub.push_back(std::make_unique<FakeDocIterator>(
      std::vector<std::pair<uint32_t, float>>{{2, 3.25f}, {3, 4.0f}}, 4.0f));
  DisjunctionIterator disj(std::move(sub));

  ASSERT_EQ(1u, disj.next_doc());
  EXPECT_EQ(1.5f, disj.score());
  ASSERT_EQ(2u, disj.next_doc());
  EXPECT_EQ(3.25f, disj.score());
  ASSERT_EQ(3u, disj.next_doc());
  EXPECT_EQ(6.0f, disj.score());
  EXPECT_EQ(kNoMore, disj.next_doc());
}
