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

#include "fts_batch_disjunction_iterator.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <zvec/ailego/internal/platform.h>
#include "fts_score_bound.h"
#include "../fts_types.h"

namespace zvec::fts {
namespace {

class BatchDisjunction final : public DocIterator {
 public:
  explicit BatchDisjunction(BM25ScorerPtr scorer)
      : scorer_(std::move(scorer)) {}

  Status open(const std::vector<std::pair<FtsReadTerm::Ptr, float>> &terms) {
    clauses_.reserve(terms.size());
    ScoreUpperBound total;
    for (const auto &[term, boost] : terms) {
      if (!term || !std::isfinite(boost) || boost < 0) {
        return Status::InvalidArgument("Invalid batched FTS term");
      }
      auto posting = term->postings();
      if (!posting) {
        return posting.error();
      }
      Clause clause;
      clause.posting = std::move(*posting);
      clause.idf = scorer_->idf(term->df());
      clause.boost = boost;
      auto status = refill(clause);
      if (!status.ok()) {
        return status;
      }
      clause.max_score = term->max_score(boost);
      total.add(clause.max_score);
      cost_ += std::min(term->df(), UINT64_MAX - cost_);
      clauses_.push_back(std::move(clause));
    }
    cached_max_score_ = total.value();
    if (terms.size() > 1) {
      const auto rarest = std::min_element(
          terms.begin(), terms.end(), [](const auto &left, const auto &right) {
            return left.first->df() < right.first->df();
          });
      // Point seeks are useful when the driver is sparse relative to its
      // siblings. Dense ORs keep the contiguous batched scoring path.
      if (rarest->first->df() <= cost_ / (terms.size() * 8)) {
        essential_ = static_cast<size_t>(rarest - terms.begin());
        float upper = 0;
        for (size_t i = 0; i < clauses_.size(); ++i) {
          if (i != essential_) {
            upper += clauses_[i].max_score;
          }
        }
        // Same FP32 addition order as the score without the driving term.
        other_max_ = upper;
      }
    }
    return Status::OK();
  }

  uint32_t next_doc() override {
    return next(true);
  }

  uint32_t advance(uint32_t target) override {
    if (started_ && cached_doc_id_ >= target) {
      return cached_doc_id_;
    }
    if (position_ < kWindowSize && target >= base_ &&
        target - base_ < kWindowSize) {
      position_ = std::max(position_, target - base_);
    } else if (!eof_ && status_.ok()) {
      position_ = kWindowSize;
      seek_clauses(target);
    }
    return next(false);
  }

  float score() override {
    return score_;
  }

  uint64_t cost() const override {
    return cost_;
  }

  float max_score() const override {
    return cached_max_score_;
  }

  Status status() const override {
    return status_;
  }

  void set_min_competitive_score(float value) override {
    threshold_ = std::max(0.0f, value);
    competitive_ = true;
  }

 private:
  static constexpr uint32_t kWindowSize = 4096;

  struct Clause {
    FtsReadPosting::Ptr posting;
    FtsPostingBatch batch;
    std::array<float, FtsPostingBatch::kCapacity> scores{};
    float idf{0}, boost{1}, max_score{0};
    uint32_t offset{0}, seek_doc{0};
    bool eof{false};
  };

  void seek_clauses(uint32_t target) {
    for (auto &clause : clauses_) {
      if (clause.eof || clause.batch.docs[clause.offset] >= target) {
        continue;
      }
      const auto end = clause.batch.docs + clause.batch.count;
      const auto found =
          std::lower_bound(clause.batch.docs + clause.offset, end, target);
      if (found != end) {
        clause.offset = static_cast<uint32_t>(found - clause.batch.docs);
        continue;
      }
      auto doc = clause.posting->advance(target);
      if (!doc) {
        status_ = doc.error();
        break;
      }
      if (*doc == NO_MORE_DOCS) {
        clause.eof = true;
        continue;
      }
      auto payload = clause.posting->payload();
      if (!payload) {
        status_ = payload.error();
        break;
      }
      // next_batch starts strictly after the posting returned by advance.
      clause.seek_doc = *doc;
      clause.batch = {1, &clause.seek_doc, nullptr, nullptr};
      clause.offset = 0;
      clause.scores[0] = scorer_->score_with_idf(clause.idf, payload->tf,
                                                 payload->length, clause.boost);
    }
  }

  Status refill(Clause &clause) {
    auto batch = clause.posting->next_batch();
    if (!batch) {
      return batch.error();
    }
    clause.batch = *batch;
    clause.offset = 0;
    if (batch->count == 0) {
      clause.eof = true;
      return Status::OK();
    }
    if (batch->count > FtsPostingBatch::kCapacity || !batch->docs ||
        !batch->tfs || !batch->lengths) {
      return Status::InternalError("Invalid FTS posting batch");
    }
    scorer_->score_batch(clause.idf, batch->tfs, batch->lengths, batch->count,
                         clause.boost, clause.scores.data());
    return Status::OK();
  }

  bool load_window(bool prune) {
    uint64_t end;
    while (true) {
      uint32_t first = NO_MORE_DOCS;
      for (const auto &clause : clauses_) {
        if (!clause.eof) {
          first = std::min(first, clause.batch.docs[clause.offset]);
        }
      }
      if (first == NO_MORE_DOCS) {
        return false;
      }
      base_ = first & ~(kWindowSize - 1);
      end = uint64_t{base_} + kWindowSize;
      if (!prune || !competitive_) {
        break;
      }
      // Until another clause starts, only terms already in this window can
      // score. Add their parent-segment bounds in the same FP32 order as the
      // actual scores. A competitive tie cannot displace an earlier DocID.
      float upper = 0;
      uint32_t next_clause = NO_MORE_DOCS;
      for (const auto &clause : clauses_) {
        if (clause.eof) {
          continue;
        }
        const auto doc = clause.batch.docs[clause.offset];
        if (doc >= end) {
          next_clause = std::min(next_clause, doc);
        } else {
          upper += clause.max_score;
          if (upper > threshold_) {
            break;
          }
        }
      }
      // Only seek to an actual posting. Let the regular iterator exhaust the
      // tail so errors from its final batches still propagate to the caller.
      if (next_clause == NO_MORE_DOCS || !(upper <= threshold_)) {
        break;
      }
      seek_clauses(next_clause);
      if (!status_.ok()) {
        return false;
      }
    }
    scores_.fill(0);
    present_.fill(0);
    uint32_t postings = 0;
    // Always add clauses in their original order. Sorting clauses by cost,
    // batching by arrival, or changing the FP32 sum would alter tied TopK.
    for (auto &clause : clauses_) {
      while (!clause.eof && clause.batch.docs[clause.offset] < end) {
        const uint32_t start = clause.offset;
        while (clause.offset < clause.batch.count &&
               clause.batch.docs[clause.offset] < end) {
          const uint32_t index = clause.batch.docs[clause.offset] - base_;
          scores_[index] += clause.scores[clause.offset];
          present_[index / 32] |= uint32_t{1} << (index % 32);
          ++clause.offset;
        }
        postings += clause.offset - start;
        if (clause.offset == clause.batch.count) {
          status_ = refill(clause);
          if (!status_.ok()) {
            return false;
          }
        }
      }
    }
    // Fewer posting visits than bitmap words guarantees a mostly empty window,
    // even when multiple clauses hit the same row.
    sparse_ = postings < present_.size();
    position_ = 0;
    return true;
  }

  void find_candidate(bool prune) {
    const bool competitive = prune && competitive_;
    if (competitive && !sparse_) {
      // In a dense window, a contiguous score scan avoids a bit search for
      // every hit. Absent rows have zero score and the threshold is
      // nonnegative.
      while (position_ < kWindowSize && !(scores_[position_] > threshold_)) {
        ++position_;
      }
      return;
    }
    while (position_ < kWindowSize) {
      const uint32_t word = position_ / 32;
      const uint32_t remaining = present_[word] >> (position_ % 32);
      if (remaining == 0) {
        position_ = (word + 1) * 32;
        continue;
      }
      position_ += ailego_ctz32(remaining);
      // Unpruned positioning includes matching rows with zero score.
      if (!competitive || scores_[position_] > threshold_) {
        return;
      }
      ++position_;
    }
  }

  uint32_t next(bool prune) {
    if (!status_.ok() || eof_) {
      return cached_doc_id_ = NO_MORE_DOCS;
    }
    while (true) {
      find_candidate(prune);
      if (position_ < kWindowSize) {
        score_ = scores_[position_];
        started_ = true;
        return cached_doc_id_ = base_ + position_++;
      }
      // If the other terms cannot beat the heap threshold on their own,
      // only postings of the sparse term can win, even inside a busy window.
      if (prune && competitive_ && essential_ < clauses_.size() &&
          other_max_ <= threshold_ && !clauses_[essential_].eof) {
        const auto &driver = clauses_[essential_];
        const uint32_t target = driver.batch.docs[driver.offset];
        seek_clauses(target);
        if (!status_.ok()) {
          return cached_doc_id_ = NO_MORE_DOCS;
        }
        float score = 0;
        for (auto &clause : clauses_) {
          if (!clause.eof && clause.batch.docs[clause.offset] == target) {
            score += clause.scores[clause.offset++];
            if (clause.offset == clause.batch.count) {
              status_ = refill(clause);
              if (!status_.ok()) {
                return cached_doc_id_ = NO_MORE_DOCS;
              }
            }
          }
        }
        if (score > threshold_) {
          score_ = score;
          started_ = true;
          return cached_doc_id_ = target;
        }
        continue;
      }
      if (!load_window(prune)) {
        eof_ = true;
        score_ = 0;
        return cached_doc_id_ = NO_MORE_DOCS;
      }
    }
  }

  BM25ScorerPtr scorer_;
  std::vector<Clause> clauses_;
  std::array<float, kWindowSize> scores_{};
  std::array<uint32_t, kWindowSize / 32> present_{};
  uint32_t base_{0}, position_{kWindowSize};
  size_t essential_{SIZE_MAX};
  float other_max_{std::numeric_limits<float>::infinity()};
  float threshold_{0}, score_{0};
  uint64_t cost_{0};
  bool sparse_{false}, competitive_{false}, started_{false}, eof_{false};
  Status status_;
};

}  // namespace

Result<DocIteratorPtr> CreateBatchDisjunction(
    std::vector<std::pair<FtsReadTerm::Ptr, float>> terms,
    BM25ScorerPtr scorer) {
  if (!scorer) {
    return tl::make_unexpected(Status::InvalidArgument("Missing FTS scorer"));
  }
  if (terms.size() > kMaxQueryTerms) {
    return tl::make_unexpected(Status{StatusCode::RESOURCE_EXHAUSTED,
                                      "FTS batch query term budget exceeded"});
  }
  if (terms.empty()) {
    return DocIteratorPtr{};
  }
  auto iterator = std::make_unique<BatchDisjunction>(std::move(scorer));
  auto status = iterator->open(terms);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return iterator;
}

}  // namespace zvec::fts
