// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "fts_document_spill.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "db/common/typedef.h"
#include "fts_format.h"
#include "fts_types.h"

namespace zvec::fts {
namespace {

struct TermEntry {
  std::string key;
  std::vector<uint32_t> positions;
  uint32_t auxiliary{0};
};

struct FieldData {
  std::vector<TermEntry> terms;
  uint32_t length{0};
};

class Positions final : public FtsReadPosition {
 public:
  Positions(std::shared_ptr<const FieldData> data, size_t term_idx)
      : data_(std::move(data)), positions_(data_->terms[term_idx].positions) {}
  Result<std::optional<uint32_t>> next() override {
    if (at_ >= positions_.size()) {
      current_.reset();
    } else {
      current_ = positions_[at_++];
    }
    return current_;
  }
  Result<std::optional<uint32_t>> seek_ge(uint32_t target) override {
    if (current_ && *current_ >= target) {
      return current_;
    }
    auto it =
        std::lower_bound(positions_.begin() + at_, positions_.end(), target);
    if (it == positions_.end()) {
      at_ = positions_.size();
      current_.reset();
    } else {
      at_ = static_cast<size_t>(it - positions_.begin()) + 1;
      current_ = *it;
    }
    return current_;
  }

 private:
  std::shared_ptr<const FieldData> data_;
  const std::vector<uint32_t> &positions_;
  size_t at_{0};
  std::optional<uint32_t> current_;
};

class Posting final : public FtsReadPosting {
 public:
  explicit Posting(FtsReadPayload payload) : payload_(payload) {}
  Result<uint32_t> next() override {
    if (started_) {
      eof_ = true;
    }
    started_ = true;
    return eof_ ? UINT32_MAX : 0;
  }
  Result<uint32_t> advance(uint32_t target) override {
    eof_ = eof_ || target != 0;
    started_ = true;
    return eof_ ? UINT32_MAX : 0;
  }
  Result<FtsReadPayload> payload() override {
    if (!started_ || eof_) {
      return tl::make_unexpected(
          Status::InvalidArgument("No current spilled posting"));
    }
    return payload_;
  }
  Result<Bound> bound(uint32_t, float) override {
    return Bound{std::numeric_limits<float>::infinity(), UINT32_MAX};
  }

 private:
  FtsReadPayload payload_;
  bool started_{false}, eof_{false};
};

class Term final : public FtsReadTerm {
 public:
  Term(std::shared_ptr<const FieldData> data, size_t term_idx)
      : data_(std::move(data)),
        term_idx_(term_idx),
        payload_{static_cast<uint32_t>(data_->terms[term_idx].positions.size()),
                 data_->length} {}
  uint64_t df() const override {
    return 1;
  }
  float max_score(float) const override {
    return std::numeric_limits<float>::infinity();
  }
  Result<FtsReadPosting::Ptr> postings() const override {
    return std::make_unique<Posting>(payload_);
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    if (doc != 0) {
      return tl::make_unexpected(
          Status::InvalidArgument("Spill row must be zero"));
    }
    return std::make_unique<Positions>(data_, term_idx_);
  }

 private:
  std::shared_ptr<const FieldData> data_;
  size_t term_idx_;
  FtsReadPayload payload_;
};

class Terms final : public FtsSourceTerms {
 public:
  explicit Terms(std::shared_ptr<const FieldData> data)
      : data_(std::move(data)) {}
  Result<std::optional<FtsSourceTerm>> next() override {
    if (at_ >= data_->terms.size()) {
      return std::optional<FtsSourceTerm>{};
    }
    const size_t idx = at_++;
    FtsSourceTerm term;
    term.key = data_->terms[idx].key;
    term.reader = std::make_shared<Term>(data_, idx);
    return std::optional<FtsSourceTerm>{std::move(term)};
  }

 private:
  std::shared_ptr<const FieldData> data_;
  size_t at_{0};
};

class FieldSource final : public FtsFieldSource {
 public:
  FieldSource(std::shared_ptr<const FieldData> data, bool present,
              const FtsWritingSchema::Field &field)
      : data_(std::move(data)), stats_{1, present, data_->length, present} {
    metadata_.name = field.name;
    metadata_.analysis_identity = field.analyzer->identity;
    metadata_.total_tokens = data_->length;
    metadata_.present_count = metadata_.scoring_document_count = present;
  }
  const format::FieldMetadata &metadata() const override {
    return metadata_;
  }
  const FtsSourceStatistics &statistics() const override {
    return stats_;
  }
  uint64_t term_workspace_limit() const override {
    return 32768;
  }
  Result<FtsDocumentLength> document(uint32_t doc) override {
    if (doc != 0) {
      return tl::make_unexpected(
          Status::InvalidArgument("Spill row must be zero"));
    }
    return FtsDocumentLength{stats_.present != 0,
                             static_cast<uint32_t>(stats_.total_tokens)};
  }
  Result<FtsSourceTerms::Ptr> terms() const override {
    return std::make_unique<Terms>(data_);
  }

 private:
  std::shared_ptr<const FieldData> data_;
  FtsSourceStatistics stats_;
  format::FieldMetadata metadata_;
};

}  // namespace

Result<std::vector<std::vector<FtsFieldSource::Ptr>>> PrepareSpilledFtsDocument(
    const FtsWritingSchema &schema,
    const std::vector<std::optional<std::string_view>> &text,
    size_t budget_bytes) {
  try {
    const auto &fields = schema.fields();
    if (fields.size() != text.size() || fields.empty() ||
        fields.size() > format::kMaxFields) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid FTS document spill configuration"));
    }
    uint64_t used_bytes = 0;
    auto charge = [&](uint64_t bytes) -> Status {
      if (bytes > budget_bytes || used_bytes > budget_bytes - bytes) {
        return {StatusCode::RESOURCE_EXHAUSTED,
                "FTS spilled document budget exceeded"};
      }
      used_bytes += bytes;
      return Status::OK();
    };
    auto status =
        charge(schema.identity_bytes() +
               fields.size() * (sizeof(FieldSource) + sizeof(FieldData) + 128));
    CHECK_RETURN_STATUS_EXPECTED(status);
    std::vector<std::vector<FtsFieldSource::Ptr>> sources(fields.size());
    for (size_t i = 0; i < fields.size(); ++i) {
      auto data = std::make_shared<FieldData>();
      if (text[i]) {
        auto tokens =
            fields[i].analyzer->analyze(*text[i], budget_bytes - used_bytes);
        if (!tokens) {
          return tl::make_unexpected(tokens.error());
        }
        if (tokens->size() > UINT32_MAX) {
          return tl::make_unexpected(
              Status{StatusCode::RESOURCE_EXHAUSTED,
                     "FTS document token count exceeds uint32"});
        }
        // The token vector stays alive until this field is complete. Borrow
        // its keys for the lookup table and copy only distinct keys into data.
        std::unordered_map<std::string_view, size_t> index;
        uint64_t scratch = tokens->capacity() * sizeof(Token);
        status = charge(scratch);
        CHECK_RETURN_STATUS_EXPECTED(status);
        for (const auto &token : *tokens) {
          if (token.text.size() > kMaxTokenBytes) {
            return tl::make_unexpected(Status::InvalidArgument(
                "FTS token exceeds maximum supported length"));
          }
          status = charge(token.text.size() + 3 * sizeof(uint32_t));
          CHECK_RETURN_STATUS_EXPECTED(status);
          scratch += token.text.size();
          auto it = index.find(token.text);
          if (it == index.end()) {
            // Include hash node links and buckets, and overlapping old/new
            // vector allocations during geometric growth.
            constexpr size_t node = sizeof(decltype(index)::value_type) + 48;
            status = charge(node + token.text.size() + 3 * sizeof(TermEntry));
            CHECK_RETURN_STATUS_EXPECTED(status);
            scratch += node;
            it = index.emplace(token.text, data->terms.size()).first;
            data->terms.push_back({token.text, {}});
          }
          auto &entry = data->terms[it->second];
          // Match AppendPosition: preserve primary order and emit auxiliary
          // occurrences after all primary positions for the same term.
          if (token.position == UINT32_MAX) {
            ++entry.auxiliary;
          } else {
            if (!entry.positions.empty() &&
                token.position < entry.positions.back()) {
              return tl::make_unexpected(Status::InvalidArgument(
                  "FTS term positions must be nondecreasing"));
            }
            entry.positions.push_back(token.position);
          }
        }
        used_bytes -= scratch;
        data->length = static_cast<uint32_t>(tokens->size());
        std::sort(data->terms.begin(), data->terms.end(),
                  [](const TermEntry &a, const TermEntry &b) {
                    return format::CompareTerms(a.key, b.key) < 0;
                  });
        for (auto &entry : data->terms) {
          entry.positions.insert(entry.positions.end(), entry.auxiliary,
                                 UINT32_MAX);
        }
      }
      sources[i].push_back(std::make_shared<FieldSource>(
          std::move(data), text[i].has_value(), fields[i]));
    }
    return sources;
  } catch (const std::bad_alloc &) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED, "FTS spilled document OOM"});
  }
}

}  // namespace zvec::fts
