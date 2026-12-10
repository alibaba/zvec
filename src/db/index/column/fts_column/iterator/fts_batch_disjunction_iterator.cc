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
      // Even the union of all sparse drivers visits at most 1/8 of the
      // posting work. Dense ORs keep the contiguous batched scoring path.
      const auto limit = cost_ / (terms.size() * 8);
      float other_max = 0;
      for (size_t i = 0; i < terms.size(); ++i) {
        const auto df = terms[i].first->df();
        if (clauses_[i].boost > 0 && clauses_[i].max_score > 0 && df <= limit) {
          if (rarest_ == SIZE_MAX || df < terms[rarest_].first->df()) {
            rarest_ = i;
          }
          clauses_[i].driver = true;
          ++driver_count_;
        } else {
          other_max += clauses_[i].max_score;
        }
      }
      // Add bounds in the same FP32 order as a row without these drivers.
      other_max_ = other_max;
      without_rarest_max_ = other_max_;
      if (driver_count_ > 1) {
        without_rarest_max_ = 0;
        for (size_t i = 0; i < terms.size(); ++i) {
          if (i != rarest_) {
            without_rarest_max_ += clauses_[i].max_score;
          }
        }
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
    bool eof{false}, driver{false};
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

  Status refill(Clause &clause, bool score = true) {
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
    if (score) {
      scorer_->score_batch(clause.idf, batch->tfs, batch->lengths, batch->count,
                           clause.boost, clause.scores.data());
    }
    return Status::OK();
  }

  void drain_tail() {
    // Decode the remaining batches so a bad tail still fails the query.
    // No score or window bitmap can contribute once the bound is exhausted.
    for (auto &clause : clauses_) {
      while (!clause.eof) {
        status_ = refill(clause, false);
        if (!status_.ok()) {
          return;
        }
      }
    }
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
      if (!(upper <= threshold_)) {
        break;
      }
      // Only seek to an actual posting. Preserve errors even past the final
      // competitive window.
      if (next_clause == NO_MORE_DOCS) {
        drain_tail();
        return false;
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
      // If only rows with a sparse term can compete, visit their union.
      // A higher threshold can narrow the union to the rarest term alone.
      if (prune && competitive_ && driver_count_ > 0 &&
          other_max_ <= threshold_) {
        uint32_t target = NO_MORE_DOCS;
        if (without_rarest_max_ <= threshold_) {
          const auto &driver = clauses_[rarest_];
          if (!driver.eof) {
            target = driver.batch.docs[driver.offset];
          }
        } else {
          for (const auto &clause : clauses_) {
            if (clause.driver && !clause.eof) {
              target = std::min(target, clause.batch.docs[clause.offset]);
            }
          }
        }
        if (target == NO_MORE_DOCS) {
          drain_tail();
          break;
        }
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
        break;
      }
    }
    eof_ = true;
    score_ = 0;
    return cached_doc_id_ = NO_MORE_DOCS;
  }

  BM25ScorerPtr scorer_;
  std::vector<Clause> clauses_;
  std::array<float, kWindowSize> scores_{};
  std::array<uint32_t, kWindowSize / 32> present_{};
  uint32_t base_{0}, position_{kWindowSize};
  size_t rarest_{SIZE_MAX}, driver_count_{0};
  float other_max_{0}, without_rarest_max_{0};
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
