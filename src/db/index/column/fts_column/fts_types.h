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

#pragma once

#include <cstdint>
#include <optional>
#include <queue>
#include <string>
#include <vector>
#include "db/index/common/index_filter.h"

namespace zvec::fts {

// Cap single tokens so every term fits inside one 4 KiB dictionary block.
inline constexpr uint32_t kMaxTokenBytes = 4000;
inline constexpr size_t kMaxQueryTerms = 1024;

/*! Single document in FTS query results.
 *
 *  Note: `doc_id` here is the GLOBAL doc_id */
struct FtsResult {
  uint64_t doc_id{0};
  float score{0.0f};

  bool operator>(const FtsResult &other) const {
    return score != other.score ? score > other.score : doc_id < other.doc_id;
  }
};

// All query paths visit ascending document IDs. Use the same heap and strict
// threshold for equal scores so they retain and return the same hits.
class FtsTopK {
 public:
  explicit FtsTopK(uint32_t limit, const IndexFilter *filter = nullptr)
      : limit_(limit), heap_(limit), filter_(filter) {}

  bool add(uint32_t doc, float score) {
    if (limit_ == 0 || !(score > 0.0f)) {
      return false;
    }
    if (heap_.size() == limit_ && score <= heap_.top().score) {
      return false;
    }
    // Only competitive candidates need a bitmap lookup. A rejected document
    // must never evict a live hit or raise the block pruning threshold.
    if (filter_ && filter_->is_filtered(doc)) {
      return false;
    }
    if (heap_.size() == limit_) {
      heap_.replace_top({doc, score});
    } else {
      heap_.push({doc, score});
    }
    return heap_.size() == limit_;
  }

  float threshold() const {
    return limit_ && heap_.size() == limit_ ? heap_.top().score : 0.0f;
  }

  const IndexFilter *filter() const {
    return filter_;
  }

  std::vector<FtsResult> drain() {
    std::vector<FtsResult> result(heap_.size());
    for (auto it = result.rbegin(); it != result.rend(); ++it) {
      *it = heap_.top();
      heap_.pop();
    }
    return result;
  }

 private:
  struct ResultHeap : std::priority_queue<FtsResult, std::vector<FtsResult>,
                                          std::greater<FtsResult>> {
    explicit ResultHeap(uint32_t limit) {
      c.reserve(limit < 256u ? limit : 256u);
    }

    void replace_top(const FtsResult &item) {
      const size_t n = c.size();
      size_t i = 0;
      while (true) {
        size_t child = i * 2 + 1;
        if (child >= n) {
          break;
        }
        if (child + 1 < n && comp(c[child], c[child + 1])) {
          ++child;
        }
        if (!comp(item, c[child])) {
          break;
        }
        c[i] = c[child];
        i = child;
      }
      c[i] = item;
    }
  };

  uint32_t limit_;
  ResultHeap heap_;
  const IndexFilter *filter_;
};

/*! FTS query parameters passed to FtsColumnIndexer::search(). */
struct FtsQueryParams {
  uint32_t topk{10};
  // Optional filter: returns true if a doc should be EXCLUDED.
  // Wraps zvec::IndexFilter for push-down filtering inside the search loop.
  IndexFilter::Ptr filter{nullptr};
  // Candidate-driven (brute-force) mode: ascending segment-local doc_ids;
  // nullopt means no candidate restriction, while a present empty vector
  // means no document can match. Filled by the planner via
  // DocFilter::get_bf_by_keys_and_update when an invert result is highly
  // selective.
  std::optional<std::vector<uint64_t>> candidate_ids;
  // Stable bitmap membership may be checked at TopK admission. Other
  // predicates are evaluated by the iterator before scoring.
  bool bitmap_filter{false};
  // The planner validates its shared AST before dispatching to segments.
  bool budget_checked{false};
};

/*! Per-segment statistics needed by the FTS reducer for doc_id remapping.
 *  - min_doc_id / max_doc_id: GLOBAL doc_id range used to order segments and
 *    reject overlapping inputs.  Gaps are valid after compaction deletes.
 *  - doc_count: number of FTS LOCAL doc_ids in the source segment; the posting
 *    list domain is [0, doc_count).  For fresh (non-merged) segments this
 *    equals max_doc_id - min_doc_id + 1, and the local-to-global mapping is
 *    `global = min_doc_id + local`.
 */
struct FtsSegmentStats {
  uint64_t min_doc_id{0};
  uint64_t max_doc_id{0};
  uint64_t doc_count{0};
};

struct FtsIndexParams {
  // Supported tokenizers: standard, ngram, jieba, whitespace.
  std::string tokenizer_name{"standard"};
  // Supported filters: code, lowercase, ascii_folding, stemmer.
  std::vector<std::string> filters{"lowercase"};
  std::string extra_params;
};

}  // namespace zvec::fts
