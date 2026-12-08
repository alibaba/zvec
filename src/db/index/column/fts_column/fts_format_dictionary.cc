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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include "fts_format.h"

namespace zvec::fts::format {
namespace {

Status Corrupt() {
  return Status::InternalError("Malformed FTS dictionary or term metadata");
}

Status BudgetExceeded() {
  return {StatusCode::RESOURCE_EXHAUSTED,
          "FTS dictionary block budget exceeded"};
}

bool ValidReference(const ByteRange &range) {
  return ValidRange(range.offset, range.length, UINT64_MAX);
}

bool ValidPostingSkip(const PostingSkipEnd &skip) {
  return skip.last_doc != UINT32_MAX && std::isfinite(skip.max_score) &&
         skip.max_score >= 0 && skip.postings_end != 0 &&
         skip.positions_end != 0;
}

bool EmptyReference(const ByteRange &range) {
  return range.offset == 0 && range.length == 0;
}

Status ValidateTerm(const TermMetadata &term) {
  if (term.posting_tag != PostingTag::kInline &&
      term.posting_tag != PostingTag::kVarint &&
      term.posting_tag != PostingTag::kPacked) {
    return Status::NotSupported("Unknown FTS posting tag");
  }
  if (term.position_tag != PositionTag::kInline &&
      term.position_tag != PositionTag::kExternal) {
    return Status::NotSupported("Unknown FTS position tag");
  }
  if (term.document_frequency == 0 || term.document_frequency > UINT32_MAX ||
      term.total_frequency < term.document_frequency ||
      term.total_frequency > term.document_frequency * UINT32_MAX ||
      !std::isfinite(term.max_score) || term.max_score < 0 ||
      !ValidReference(term.postings) || !ValidReference(term.skips) ||
      !ValidReference(term.positions) ||
      !ValidReference(PositionCheckpointRange(term))) {
    return Status::InvalidArgument("Invalid FTS term statistics or ranges");
  }
  if (term.posting_tag == PostingTag::kInline) {
    if (term.document_frequency != 1 || term.inline_doc == UINT32_MAX ||
        term.inline_tf == 0 || term.total_frequency != term.inline_tf ||
        !EmptyReference(term.postings) || !EmptyReference(term.skips)) {
      return Status::InvalidArgument("Invalid FTS inline posting");
    }
  } else {
    if (term.inline_doc != 0 || term.inline_tf != 0 ||
        term.postings.length == 0 ||
        (term.posting_tag == PostingTag::kVarint &&
         (term.document_frequency < 2 || term.document_frequency >= 128 ||
          !EmptyReference(term.skips))) ||
        (term.posting_tag == PostingTag::kPacked &&
         (term.document_frequency < 128 || term.skips.length == 0))) {
      return Status::InvalidArgument("Invalid FTS external posting");
    }
  }
  if (term.position_tag == PositionTag::kInline) {
    if (term.document_frequency != 1 || term.total_frequency != 1 ||
        !EmptyReference(term.positions) || term.position_checkpoints) {
      return Status::InvalidArgument("Invalid FTS inline position");
    }
  } else if (term.inline_position != 0 || term.positions.length == 0 ||
             (term.position_checkpoints &&
              !PositionCheckpointCount(term.document_frequency, term))) {
    return Status::InvalidArgument("Invalid FTS external positions");
  }
  return Status::OK();
}

}  // namespace

int CompareTerms(std::string_view left, std::string_view right) {
  const size_t length = std::min(left.size(), right.size());
  const int compared =
      length == 0 ? 0 : std::memcmp(left.data(), right.data(), length);
  if (compared != 0) {
    return compared;
  }
  return left.size() < right.size() ? -1 : (left.size() > right.size() ? 1 : 0);
}

namespace {
size_t SharedPrefix(std::string_view previous, std::string_view term) {
  size_t prefix = 0;
  while (prefix < previous.size() && prefix < term.size() &&
         previous[prefix] == term[prefix]) {
    ++prefix;
  }
  return prefix;
}
}  // namespace

size_t DictionaryEntryBytes(std::string_view previous, std::string_view term) {
  const auto prefix = SharedPrefix(previous, term);
  const auto suffix = term.size() - prefix;
  // Both lengths fit in at most two base-128 varint bytes in an ordinary block.
  return 2 + (prefix >= 128) + (suffix >= 128) + suffix;
}

Result<std::string> EncodeDictionary(const DictionaryBlock &block) {
  const size_t count = block.oversized ? 1 : block.terms.size();
  if (count == 0 || count > kDictionaryBlockTerms ||
      count > UINT64_MAX - block.first_ordinal ||
      (block.oversized && !block.terms.empty())) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS dictionary block"));
  }
  std::string out;
  AppendU64(block.first_ordinal, &out);
  AppendU32(static_cast<uint32_t>(count), &out);
  AppendU32(block.oversized ? 1 : 0, &out);
  if (block.oversized) {
    if (block.oversized->length == 0 || !ValidReference(*block.oversized)) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid oversized FTS term"));
    }
    AppendU64(block.oversized->offset, &out);
    AppendU64(block.oversized->length, &out);
    return out;
  }
  std::string_view previous;
  bool first = true;
  for (const auto &term : block.terms) {
    if (term.size() > kDictionaryBlockBytes) {
      return tl::make_unexpected(BudgetExceeded());
    }
    if (!first && CompareTerms(previous, term) >= 0) {
      return tl::make_unexpected(
          Status::InvalidArgument("Unsorted FTS dictionary"));
    }
    const size_t prefix = SharedPrefix(previous, term);
    std::string header;
    AppendVarint(prefix, &header);
    AppendVarint(term.size() - prefix, &header);
    const size_t extra = header.size() + term.size() - prefix;
    if (extra > kDictionaryBlockBytes - out.size()) {
      return tl::make_unexpected(BudgetExceeded());
    }
    out.append(header);
    out.append(term.data() + prefix, term.size() - prefix);
    previous = term;
    first = false;
  }
  return out;
}

namespace {

// Reuse one ordinary term's storage. The encoded prefix is identical in the
// old and new keys, so ordering depends only on the two remaining suffixes.
template <typename Visitor>
Status VisitDictionary(std::string_view bytes, size_t budget, uint64_t *first,
                       size_t *count, std::optional<ByteRange> *oversized,
                       Visitor visit) {
  if (bytes.size() > kDictionaryBlockBytes) {
    return Corrupt();
  }
  Decoder decoder(bytes);
  *first = decoder.u64();
  *count = decoder.u32();
  const auto flags = decoder.u32();
  if (!decoder.ok() || *count == 0 || *count > kDictionaryBlockTerms ||
      *count > UINT64_MAX - *first) {
    return Corrupt();
  }
  if (flags == 1) {
    const ByteRange range{decoder.u64(), decoder.u64()};
    if (*count != 1 || range.length == 0 || !ValidReference(range) ||
        !decoder.done()) {
      return Corrupt();
    }
    *oversized = range;
    return Status::OK();
  }
  if (flags != 0) {
    return Status::NotSupported("Unknown FTS dictionary flags");
  }
  std::array<char, kDictionaryBlockBytes> key;
  size_t previous_size = 0;
  for (size_t i = 0; i < *count; ++i) {
    const auto prefix_length = decoder.varint();
    const auto suffix = decoder.take(decoder.varint());
    if (!decoder.ok() || prefix_length > previous_size ||
        suffix.size() > key.size() - prefix_length) {
      return Corrupt();
    }
    const auto prefix = static_cast<size_t>(prefix_length);
    const size_t length = prefix + suffix.size();
    if (length > budget) {
      return BudgetExceeded();
    }
    budget -= length;
    if (i != 0 && CompareTerms({key.data() + prefix, previous_size - prefix},
                               suffix) >= 0) {
      return Corrupt();
    }
    if (!suffix.empty()) {
      std::memcpy(key.data() + prefix, suffix.data(), suffix.size());
    }
    previous_size = length;
    visit(i, std::string_view(key.data(), length));
  }
  return decoder.done() ? Status::OK() : Corrupt();
}
}  // namespace

Result<DictionaryBlock> DecodeDictionary(std::string_view bytes,
                                         size_t budget) {
  DictionaryBlock block;
  size_t count = 0;
  const auto status =
      VisitDictionary(bytes, budget, &block.first_ordinal, &count,
                      &block.oversized, [&](size_t i, std::string_view key) {
                        if (i == 0) {
                          block.terms.reserve(count);
                        }
                        block.terms.emplace_back(key);
                      });
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return block;
}

Result<DictionarySelection> SelectDictionaryTerm(std::string_view bytes,
                                                 DictionaryTarget target) {
  DictionarySelection result;
  const auto *lower = std::get_if<std::string_view>(&target);
  const size_t index = lower ? SIZE_MAX : std::get<size_t>(target);
  result.index = SIZE_MAX;
  const auto status = VisitDictionary(
      bytes, kDictionaryDecodeBudget, &result.first_ordinal, &result.count,
      &result.oversized, [&](size_t i, std::string_view key) {
        if (result.index == SIZE_MAX &&
            (i == index || (lower && CompareTerms(key, *lower) >= 0))) {
          result.index = i;
          result.term.assign(key);
        }
      });
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  if (result.oversized && (lower || index == 0)) {
    result.index = 0;
  } else if (result.index == SIZE_MAX) {
    result.index = result.count;
  }
  return result;
}

Result<std::string> EncodeTermMetadata(const TermMetadata &term) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                "FTS requires IEEE-754 binary32");
  const auto status = ValidateTerm(term);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  std::string out;
  const bool external = term.position_tag == PositionTag::kExternal;
  out.push_back(static_cast<char>(static_cast<unsigned>(term.posting_tag) |
                                  (external ? 4 : 0) |
                                  (term.position_checkpoints ? 8 : 0)));
  uint32_t score_bits;
  std::memcpy(&score_bits, &term.max_score, sizeof(score_bits));
  AppendU32(score_bits, &out);
  auto range = [&](ByteRange value) {
    AppendVarint(value.offset, &out);
    AppendVarint(value.length, &out);
  };
  if (term.posting_tag == PostingTag::kInline) {
    AppendVarint(term.inline_doc, &out);
    if (!external) {
      AppendVarint(term.inline_position, &out);
      return out;
    }
    AppendVarint(term.inline_tf, &out);
  } else {
    AppendVarint(term.document_frequency, &out);
    AppendVarint(term.total_frequency, &out);
    range(term.postings);
    if (term.posting_tag == PostingTag::kPacked) {
      range(term.skips);
    }
  }
  range(term.positions);
  if (term.position_checkpoints) {
    AppendVarint(*term.position_checkpoints, &out);
  }
  return out;
}

Result<TermMetadata> DecodeTermMetadata(std::string_view bytes) {
  if (bytes.empty() || bytes.size() > kMaxTermMetadataBytes) {
    return tl::make_unexpected(Corrupt());
  }
  const unsigned tag = static_cast<uint8_t>(bytes.front());
  if (tag != 1 && tag != 5 && tag != 6 && tag != 7 && tag != 14 && tag != 15) {
    return tl::make_unexpected(Status::NotSupported("Unknown FTS term tag"));
  }
  Decoder decoder(bytes.substr(1));
  TermMetadata term;
  term.posting_tag = static_cast<PostingTag>(tag & 3);
  term.position_tag = (tag & 4) ? PositionTag::kExternal : PositionTag::kInline;
  const uint32_t score_bits = decoder.u32();
  std::memcpy(&term.max_score, &score_bits, sizeof(score_bits));
  auto range = [&]() -> ByteRange {
    return {decoder.varint(), decoder.varint()};
  };
  if (term.posting_tag == PostingTag::kInline) {
    const uint64_t doc = decoder.varint();
    const uint64_t value = decoder.varint();
    if (doc >= UINT32_MAX || value > UINT32_MAX) {
      return tl::make_unexpected(Corrupt());
    }
    term.inline_doc = static_cast<uint32_t>(doc);
    term.document_frequency = 1;
    if (term.position_tag == PositionTag::kInline) {
      term.inline_position = static_cast<uint32_t>(value);
      term.inline_tf = 1;
    } else {
      term.inline_tf = static_cast<uint32_t>(value);
    }
    term.total_frequency = term.inline_tf;
  } else {
    term.document_frequency = decoder.varint();
    term.total_frequency = decoder.varint();
    term.postings = range();
    if (term.posting_tag == PostingTag::kPacked) {
      term.skips = range();
    }
  }
  if (term.position_tag == PositionTag::kExternal) {
    term.positions = range();
    if (tag & 8) {
      term.position_checkpoints = decoder.varint();
    }
  }
  if (!decoder.done()) {
    return tl::make_unexpected(Corrupt());
  }
  const auto status = ValidateTerm(term);
  if (!status.ok()) {
    return tl::make_unexpected(
        status.code() == StatusCode::INVALID_ARGUMENT ? Corrupt() : status);
  }
  return term;
}

Result<std::string> EncodePostingSkip(const PostingSkipEnd &skip, bool wide) {
  if (!ValidPostingSkip(skip) || (!wide && (skip.postings_end > UINT32_MAX ||
                                            skip.positions_end > UINT32_MAX))) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS posting skip"));
  }
  std::string bytes;
  AppendU32(skip.last_doc, &bytes);
  uint32_t score;
  std::memcpy(&score, &skip.max_score, sizeof(score));
  AppendU32(score, &bytes);
  if (wide) {
    AppendU64(skip.postings_end, &bytes);
    AppendU64(skip.positions_end, &bytes);
  } else {
    AppendU32(static_cast<uint32_t>(skip.postings_end), &bytes);
    AppendU32(static_cast<uint32_t>(skip.positions_end), &bytes);
  }
  return bytes;
}

Result<PostingSkipEnd> DecodePostingSkip(std::string_view bytes, bool wide) {
  if (bytes.size() != (wide ? kWidePostingSkipBytes : kPostingSkipBytes)) {
    return tl::make_unexpected(Corrupt());
  }
  Decoder decoder(bytes);
  PostingSkipEnd skip;
  skip.last_doc = decoder.u32();
  const auto score = decoder.u32();
  std::memcpy(&skip.max_score, &score, sizeof(score));
  skip.postings_end = wide ? decoder.u64() : decoder.u32();
  skip.positions_end = wide ? decoder.u64() : decoder.u32();
  if (!decoder.done() || !ValidPostingSkip(skip)) {
    return tl::make_unexpected(Corrupt());
  }
  return skip;
}

}  // namespace zvec::fts::format
