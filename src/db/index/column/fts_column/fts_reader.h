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

#include <optional>
#include <string_view>
#include <vector>
#include "bm25_scorer.h"
#include "fts_field.h"
#include "fts_types.h"

namespace zvec::fts {

struct FtsReadPayload {
  uint32_t tf;
  uint32_t length;
};

class FtsReadPosition {
 public:
  using Ptr = std::unique_ptr<FtsReadPosition>;
  virtual ~FtsReadPosition() = default;
  // Empty optional is EOF; UINT32_MAX is a valid position.
  virtual Result<std::optional<uint32_t>> next() = 0;
  virtual Result<std::optional<uint32_t>> seek_ge(uint32_t target) = 0;
};

class FtsReadTerm;

class FtsReadPosting {
 public:
  using Ptr = std::unique_ptr<FtsReadPosting>;
  virtual ~FtsReadPosting() = default;
  // UINT32_MAX is reserved as document EOF. Errors must remain distinguishable.
  virtual Result<uint32_t> next() = 0;
  virtual Result<uint32_t> advance(uint32_t target) = 0;
  virtual Result<FtsReadPayload> payload() = 0;
  struct MergePayload {
    uint32_t tf;
    // A separately stored posting length can be checked against the output
    // row table. Custom postings refer to the same lengths already copied.
    std::optional<uint32_t> expected_length;
  };
  virtual Result<MergePayload> merge_payload();
  // Merge has already located doc on this cursor. Storage adapters can reuse
  // its decoded block to open positions without seeking the term again.
  virtual Result<FtsReadPosition::Ptr> current_positions(
      const FtsReadTerm &term, uint32_t doc, bool retain_windows);
  struct RawPositions {
    bool supported{false};
    std::string_view encoded;
    uint32_t single_position{0};
  };
  // Borrow validated canonical varint bytes for tf <= 128 on custom cursors.
  virtual Result<RawPositions> current_raw_positions(const FtsReadTerm &,
                                                     uint32_t, bool) {
    return RawPositions{};
  }
  // Consume postings strictly after the current position, leaving the cursor
  // at the last returned posting. The borrowed view has cursor-local lifetime.
  virtual Result<FtsPostingBatch> next_batch() {
    return tl::make_unexpected(
        Status::NotSupported("FTS reader has no posting batches"));
  }
  using Bound = FtsPostingBound;
  virtual Result<Bound> bound(uint32_t target, float boost) = 0;
};

// Child runs use the parent segment's IDF and average length. Only
// readers with immutable query statistics opt into this scoring path.
struct FtsTermTopK {
  FtsTopK &topk;
  const IndexFilter *filter;
  float weight;
  BM25Params params;
  float avg_dl;

  void add(uint32_t doc, uint32_t tf, uint32_t length) const {
    topk.add(doc,
             BM25Scorer::score_payload(weight, tf, length, params, avg_dl));
  }
};

// A term handle binds its exact term identity and the owning generation.
// Opening independent cursors does not require callers to reconstruct keys.
class FtsReadTerm {
 public:
  using Ptr = std::shared_ptr<FtsReadTerm>;
  virtual ~FtsReadTerm() = default;
  virtual uint64_t df() const = 0;
  virtual Status collect_topk(const FtsTermTopK &out, uint32_t begin,
                              uint32_t end) const;
  virtual float max_score(float boost) const = 0;
  virtual Result<FtsReadPosting::Ptr> postings() const = 0;
  virtual Result<FtsReadPosition::Ptr> positions(uint32_t doc) const = 0;
};

struct FtsPhraseTerm {
  FtsReadTerm::Ptr term;
  FtsReadPosting *posting;  // Owned by the phrase conjunction.
};

// Query-facing storage seam. Adapters own storage resources and hide CFs,
// encoded values, ordinal lookup, range pins and position directory details.
class FtsSegmentReader {
 public:
  using Ptr = std::shared_ptr<FtsSegmentReader>;
  virtual ~FtsSegmentReader() = default;
  virtual BM25ScorerPtr scorer() const = 0;
  // Select batched term OR only when every cursor supports next_batch() and
  // the scoring statistics are stable. A reader can prefer filter pushdown
  // through its scalar iterator when it has usable block-max bounds.
  virtual bool supports_batches(bool /*filtered*/ = false) const {
    return false;
  }
  virtual bool supports_term_scan(bool /*filtered*/) const {
    return false;
  }
  virtual bool supports_or_topk(bool /*filtered*/) const {
    return false;
  }
  virtual Status collect_or_topk(
      const std::vector<std::pair<FtsReadTerm::Ptr, float>> & /*terms*/,
      FtsTopK & /*topk*/) const {
    return Status::NotSupported("FTS reader has no direct OR TopK scan");
  }
  virtual Result<FtsReadTerm::Ptr> lookup(std::string_view term) const = 0;
  virtual Result<std::vector<FtsReadTerm::Ptr>> lookup_many(
      const std::vector<std::string_view> &terms) const;
  virtual Result<std::vector<FtsReadPosition::Ptr>> positions(
      const std::vector<FtsPhraseTerm> &terms, uint32_t doc) const;
};

Result<FtsSegmentReader::Ptr> OpenCustomFtsReader(
    FtsFieldReader::Pointer field);

// Bind an ordinal dictionary entry without materializing its key. Used by
// streaming rewrite/merge; cursor creation verifies the entry's generation.
Result<FtsReadTerm::Ptr> OpenCustomFtsTerm(
    FtsFieldReader::Pointer field, FtsDictionaryEntry term,
    std::shared_ptr<const FtsDictionaryEntry> *key = nullptr);

}  // namespace zvec::fts
