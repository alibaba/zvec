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

#include "db/common/rocksdb_context.h"
#include "iterator/fts_doc_iterator.h"
#include "fts_reader.h"

namespace zvec::fts {

constexpr uint64_t kFtsLegacyValueBudget = 64u << 20;

struct LegacyFtsSource {
  RocksdbContext *context{nullptr};
  std::shared_ptr<RocksdbContext> owner;
  rocksdb::ColumnFamilyHandle *postings{nullptr};
  rocksdb::ColumnFamilyHandle *positions{nullptr};
  rocksdb::ColumnFamilyHandle *frequencies{nullptr};
  rocksdb::ColumnFamilyHandle *max_tf{nullptr};
  rocksdb::ColumnFamilyHandle *lengths{nullptr};
};

// The legacy adapter retains complete RocksDB values. Its budget limits
// retained values and composite lookup keys. RocksDB manages its own
// temporary allocations during Get/MultiGet.
class LegacyFtsReader final
    : public FtsSegmentReader,
      public std::enable_shared_from_this<LegacyFtsReader> {
 public:
  using Ptr = std::shared_ptr<LegacyFtsReader>;
  static Result<Ptr> Create(LegacyFtsSource source, BM25ScorerPtr scorer);
  BM25ScorerPtr scorer() const override;
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override;
  Result<std::vector<FtsReadTerm::Ptr>> lookup_many(
      const std::vector<std::string_view> &terms) const override;
  Result<std::vector<FtsReadPosition::Ptr>> positions(
      const std::vector<FtsPhraseTerm> &terms, uint32_t doc) const override;
  // Decode an existing pin from a lookup or an immutable migration iterator.
  Result<FtsReadTerm::Ptr> decode(
      std::string_view term,
      std::shared_ptr<rocksdb::PinnableSlice> value) const;
  // Direct DocIterator fast path for validated BitPacked terms owned by this
  // reader, avoiding the FtsReadPosting virtual layer and Result<T> return
  // overhead in WAND / Block-Max loops. Returns nullptr when fallback is
  // required (Roaring terms, foreign handles, or open errors).
  DocIteratorPtr try_create_packed_iterator(const FtsReadTerm::Ptr &term,
                                            BM25ScorerPtr scorer,
                                            float boost) const;
  void observe_length(uint32_t length);
  // Stops admitting side-CF users and drains existing term handles before
  // callers drop the CFs. New Roaring handles retain the legacy null-CF mode.
  void reset_side_cfs();

 private:
  class Term;
  class Posting;
  class PackedDocIterator;
  class Position;
  struct SideLease;
  LegacyFtsReader(LegacyFtsSource source, BM25ScorerPtr scorer);
  LegacyFtsSource source_;
  BM25ScorerPtr scorer_;
  mutable std::atomic<uint64_t> side_users_{0};
  std::atomic<bool> side_dropped_{false};
  std::atomic<uint32_t> min_length_{UINT32_MAX};
};

}  // namespace zvec::fts
