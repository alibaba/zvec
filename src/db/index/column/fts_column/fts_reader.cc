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

#include "fts_reader.h"

namespace zvec::fts {
namespace {

class CustomPosition final : public FtsReadPosition {
 public:
  explicit CustomPosition(std::unique_ptr<FtsPositionCursor> cursor)
      : cursor_(std::move(cursor)) {}
  Result<std::optional<uint32_t>> next() override {
    return cursor_->next();
  }
  Result<std::optional<uint32_t>> seek_ge(uint32_t target) override {
    return cursor_->seek_ge(target);
  }

 private:
  std::unique_ptr<FtsPositionCursor> cursor_;
};

class CustomPosting final : public FtsReadPosting {
 public:
  explicit CustomPosting(std::unique_ptr<FtsPostingCursor> cursor)
      : cursor_(std::move(cursor)) {}
  Result<uint32_t> next() override {
    return accept(cursor_->next());
  }
  Result<uint32_t> advance(uint32_t target) override {
    return accept(cursor_->advance(target));
  }
  Result<FtsReadPayload> payload() override {
    auto length = cursor_->doc_length();
    if (!length) {
      return tl::make_unexpected(length.error());
    }
    return FtsReadPayload{tf_, *length};
  }
  Result<MergePayload> merge_payload() override {
    // The writer already copied and checked the source document table. It
    // validates TF against that length when appending this posting.
    return MergePayload{tf_, std::nullopt};
  }
  Result<Bound> bound(uint32_t target, float boost) override {
    return cursor_->bound(target, boost);
  }
  Result<FtsReadPosition::Ptr> current_positions(const FtsReadTerm &, uint32_t,
                                                 bool retain_windows) override {
    auto positions = cursor_->positions(retain_windows);
    if (!retain_windows) {
      cursor_->release_position_windows();
    }
    if (!positions) {
      return tl::make_unexpected(positions.error());
    }
    return std::make_unique<CustomPosition>(std::move(*positions));
  }
  Result<RawPositions> current_raw_positions(const FtsReadTerm &, uint32_t,
                                             bool retain_windows) override {
    if (tf_ > 128) {
      return RawPositions{};
    }
    RawPositions result;
    result.supported = true;
    auto status = cursor_->raw_positions(retain_windows, &result.encoded,
                                         &result.single_position);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    return result;
  }
  Result<FtsPostingBatch> next_batch() override {
    auto batch = cursor_->next_batch();
    if (batch && batch->count != 0) {
      tf_ = batch->tfs[batch->count - 1];
    }
    return batch;
  }

 private:
  Result<uint32_t> accept(Result<std::optional<FtsPosting>> result) {
    if (!result) {
      return tl::make_unexpected(result.error());
    }
    if (!result->has_value()) {
      return UINT32_MAX;
    }
    tf_ = (**result).tf;
    return (**result).doc;
  }
  std::unique_ptr<FtsPostingCursor> cursor_;
  uint32_t tf_{0};
};

class CustomTerm final : public FtsReadTerm {
 public:
  CustomTerm(FtsFieldReader::Pointer field, FtsDictionaryEntry term)
      : field_(std::move(field)), term_(std::move(term)) {}
  const FtsDictionaryEntry &key() const {
    return term_;
  }
  uint64_t df() const override {
    return term_.metadata().document_frequency;
  }
  float max_score(float boost) const override {
    return field_->max_score(term_, boost);
  }
  Status collect_topk(const FtsTermTopK &out, uint32_t begin,
                      uint32_t end) const override {
    if (out.filter) {
      // A joined reader can push a filter into one of its runs. Inspect only
      // surviving payloads, as for a filtered scalar posting walk.
      return FtsReadTerm::collect_topk(out, begin, end);
    }
    return field_->collect_topk(term_, out, begin, end);
  }
  Result<FtsReadPosting::Ptr> postings() const override {
    auto cursor = field_->postings(term_);
    if (!cursor) {
      return tl::make_unexpected(cursor.error());
    }
    return std::make_unique<CustomPosting>(std::move(*cursor));
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    auto cursor = field_->postings(term_);
    if (!cursor) {
      return tl::make_unexpected(cursor.error());
    }
    auto posting = (*cursor)->advance(doc);
    if (!posting) {
      return tl::make_unexpected(posting.error());
    }
    if (!posting->has_value() || (**posting).doc != doc) {
      return tl::make_unexpected(
          Status::InternalError("FTS phrase document has no posting"));
    }
    auto positions = (*cursor)->positions();
    if (!positions) {
      return tl::make_unexpected(positions.error());
    }
    return std::make_unique<CustomPosition>(std::move(*positions));
  }

 private:
  FtsFieldReader::Pointer field_;
  FtsDictionaryEntry term_;
};

class CustomReader final : public FtsSegmentReader {
 public:
  explicit CustomReader(FtsFieldReader::Pointer field)
      : field_(std::move(field)),
        scorer_(std::make_shared<BM25Scorer>(field_->scoring_params())) {
    scorer_->update_stats(field_->metadata().scoring_document_count,
                          field_->metadata().total_tokens);
  }
  BM25ScorerPtr scorer() const override {
    return scorer_;
  }
  bool supports_batches(bool filtered) const override {
    return !filtered;
  }
  bool supports_term_scan(bool filtered) const override {
    return !filtered;
  }
  bool supports_or_topk(bool filtered) const override {
    return !filtered;
  }
  Status collect_or_topk(
      const std::vector<std::pair<FtsReadTerm::Ptr, float>> &terms,
      FtsTopK &topk) const override {
    std::vector<std::pair<const FtsDictionaryEntry *, float>> entries;
    entries.reserve(terms.size());
    for (const auto &[term, boost] : terms) {
      const auto *custom = dynamic_cast<const CustomTerm *>(term.get());
      if (!custom) {
        return Status::InvalidArgument("Mismatched FTS term handle");
      }
      entries.emplace_back(&custom->key(), boost);
    }
    return field_->collect_or_topk(entries, scorer_->stats(), scorer_->params(),
                                   topk);
  }
  Result<FtsReadTerm::Ptr> lookup(std::string_view term) const override {
    auto found = field_->lookup(term);
    if (!found) {
      if (found.error().code() == StatusCode::NOT_FOUND) {
        return FtsReadTerm::Ptr{};
      }
      return tl::make_unexpected(found.error());
    }
    return OpenCustomFtsTerm(field_, std::move(*found));
  }

 private:
  FtsFieldReader::Pointer field_;
  BM25ScorerPtr scorer_;
};

}  // namespace

Status FtsReadTerm::collect_topk(const FtsTermTopK &out, uint32_t begin,
                                 uint32_t end) const {
  auto cursor = postings();
  if (!cursor) {
    return cursor.error();
  }
  uint32_t next_row = 0;
  for (;;) {
    auto row = (*cursor)->next();
    if (!row) {
      return row.error();
    }
    if (*row == UINT32_MAX) {
      return Status::OK();
    }
    if (*row < next_row || *row >= end - begin) {
      return Status::InternalError("Writing posting outside its row domain");
    }
    next_row = *row + 1;
    const uint32_t doc = begin + *row;
    if (out.filter && out.filter->is_filtered(doc)) {
      continue;
    }
    auto payload = (*cursor)->payload();
    if (!payload) {
      return payload.error();
    }
    out.add(doc, payload->tf, payload->length);
  }
}

Result<FtsReadPosting::MergePayload> FtsReadPosting::merge_payload() {
  auto value = payload();
  if (!value) {
    return tl::make_unexpected(value.error());
  }
  return MergePayload{value->tf, value->length};
}

Result<FtsReadPosition::Ptr> FtsReadPosting::current_positions(
    const FtsReadTerm &term, uint32_t doc, bool) {
  return term.positions(doc);
}

Result<std::vector<FtsReadTerm::Ptr>> FtsSegmentReader::lookup_many(
    const std::vector<std::string_view> &terms) const {
  std::vector<FtsReadTerm::Ptr> result;
  result.reserve(terms.size());
  for (auto term : terms) {
    auto found = lookup(term);
    if (!found) {
      return tl::make_unexpected(found.error());
    }
    result.push_back(std::move(*found));
  }
  return result;
}

Result<std::vector<FtsReadPosition::Ptr>> FtsSegmentReader::positions(
    const std::vector<FtsPhraseTerm> &terms, uint32_t doc) const {
  std::vector<FtsReadPosition::Ptr> result;
  result.reserve(terms.size());
  for (const auto &term : terms) {
    auto positions = term.posting->current_positions(*term.term, doc,
                                                     /*retain_windows=*/false);
    if (!positions) {
      return tl::make_unexpected(positions.error());
    }
    result.push_back(std::move(*positions));
  }
  return result;
}

Result<FtsSegmentReader::Ptr> OpenCustomFtsReader(
    FtsFieldReader::Pointer field) {
  if (!field) {
    return tl::make_unexpected(Status::InvalidArgument("Missing FTS field"));
  }
  return std::make_shared<CustomReader>(std::move(field));
}

Result<FtsReadTerm::Ptr> OpenCustomFtsTerm(
    FtsFieldReader::Pointer field, FtsDictionaryEntry term,
    std::shared_ptr<const FtsDictionaryEntry> *key) {
  if (!field) {
    return tl::make_unexpected(Status::InvalidArgument("Missing FTS field"));
  }
  auto reader = std::make_shared<CustomTerm>(std::move(field), std::move(term));
  if (key) {
    *key = std::shared_ptr<const FtsDictionaryEntry>(reader, &reader->key());
  }
  return reader;
}

}  // namespace zvec::fts
