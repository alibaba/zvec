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

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <zvec/db/status.h>
#include "db/common/constants.h"

namespace zvec::fts::format {

using Digest = std::array<uint8_t, 32>;

// Wire primitives deliberately do not serialize host structs. Decode failures
// are sticky. A caller must check done() after decoding an entire record.
inline void AppendU16(uint16_t value, std::string *out) {
  out->push_back(static_cast<char>(value & 0xffu));
  out->push_back(static_cast<char>((value >> 8) & 0xffu));
}
void AppendU32(uint32_t value, std::string *out);
void AppendU64(uint64_t value, std::string *out);
void AppendVarint(uint64_t value, std::string *out);
inline bool ValidRange(uint64_t offset, uint64_t length, uint64_t size) {
  return offset <= size && length <= size - offset;
}

class Decoder {
 public:
  explicit Decoder(std::string_view bytes) : bytes_(bytes) {}
  inline std::string_view take(uint64_t length) {
    if (!ok_ || length > bytes_.size()) {
      ok_ = false;
      return {};
    }
    auto result = bytes_.substr(0, static_cast<size_t>(length));
    bytes_.remove_prefix(static_cast<size_t>(length));
    return result;
  }
  inline uint16_t u16() {
    if (!ok_ || bytes_.size() < 2) {
      ok_ = false;
      return 0;
    }
    const uint16_t value = static_cast<uint16_t>(
        static_cast<uint8_t>(bytes_[0]) |
        (static_cast<uint32_t>(static_cast<uint8_t>(bytes_[1])) << 8));
    bytes_.remove_prefix(2);
    return value;
  }
  inline uint32_t u32() {
    if (!ok_ || bytes_.size() < 4) {
      ok_ = false;
      return 0;
    }
    uint32_t value = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    std::memcpy(&value, bytes_.data(), 4);
#else
    for (size_t i = 0; i < 4; ++i) {
      value |= uint32_t{static_cast<uint8_t>(bytes_[i])} << (8 * i);
    }
#endif
    bytes_.remove_prefix(4);
    return value;
  }
  inline uint64_t u64() {
    if (!ok_ || bytes_.size() < 8) {
      ok_ = false;
      return 0;
    }
    uint64_t value = 0;
#if defined(_WIN32) || \
    (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    std::memcpy(&value, bytes_.data(), 8);
#else
    for (size_t i = 0; i < 8; ++i) {
      value |= uint64_t{static_cast<uint8_t>(bytes_[i])} << (8 * i);
    }
#endif
    bytes_.remove_prefix(8);
    return value;
  }
  inline uint64_t varint() {
    if (!ok_ || bytes_.empty()) {
      ok_ = false;
      return 0;
    }
    const uint8_t first = static_cast<uint8_t>(bytes_[0]);
    if (first < 128) {
      bytes_.remove_prefix(1);
      return first;
    }
    uint64_t value = first & 127u;
    size_t i = 1;
    const size_t limit = bytes_.size() < 10 ? bytes_.size() : 10;
    for (; i < limit; ++i) {
      const uint8_t b = static_cast<uint8_t>(bytes_[i]);
      if ((i == 9 && b > 1) || b == 0) {
        ok_ = false;
        return 0;
      }
      value |= uint64_t{b & 127u} << (7 * i);
      if (b < 128) {
        bytes_.remove_prefix(i + 1);
        return value;
      }
    }
    ok_ = false;
    return 0;
  }
  bool ok() const {
    return ok_;
  }
  bool done() const {
    return ok_ && bytes_.empty();
  }
  size_t remaining() const {
    return bytes_.size();
  }

 private:
  std::string_view bytes_;
  bool ok_{true};
};

// FIPS 180-4 SHA-256, shared by dictionary fingerprints and range integrity.
// Fixed workspace; digest() is non-destructive. No platform crypto dependency.
class Sha256 {
 public:
  Status update(std::string_view bytes);
  Digest digest() const;

 private:
  void transform(const uint8_t *block);

  std::array<uint32_t, 8> state_{{0x6a09e667, 0xbb67ae85, 0x3c6ef372,
                                  0xa54ff53a, 0x510e527f, 0x9b05688c,
                                  0x1f83d9ab, 0x5be0cd19}};
  std::array<uint8_t, 64> block_{};
  uint64_t bytes_{0};
  size_t used_{0};
};

using Identity = std::array<uint8_t, 16>;

struct FieldMetadata {
  Identity id{};
  Identity incarnation{};
  std::string name;
  uint64_t present_count{0};
  uint64_t scoring_document_count{0};
  uint64_t total_tokens{0};
  uint64_t dictionary_generation{0};
  uint64_t term_count{0};
  // Persisted tokenizer/filter configuration identity; never re-tokenized.
  std::string analysis_identity;
  Digest scoring_identity{};
  Digest bound_statistics_identity{};
  uint32_t bound_version{1};
};

struct SectionMetadata {
  std::string name;
  uint64_t length{0};
  uint64_t first_checksum{0};
};

constexpr uint64_t kRunLocalDocids = 1;
// Container v1 caps token lengths to fit dictionary blocks and uses a flat
// single-level dictionary index without per-term SHA-256 fingerprinting.
constexpr uint32_t kContainerVersion = 1;

// Container-local metadata, NOT a collection manifest or commit marker.
// Sealed fields use parent-segment-local DocIDs, legacy_compatible statistics,
// unsigned byte term ordering, SHA-256 metadata and CRC32C data checksums.
// These identities are encoded explicitly and rejected when unsupported rather
// than silently defaulted.
struct Metadata {
  uint32_t minor_version{0};
  uint64_t required_features{0};
  uint64_t optional_features{0};
  Identity base_id{};
  uint64_t base_generation{0};
  uint32_t block_id{0};
  uint64_t source_segment_id{0};
  uint64_t row_count{0};
  // Present only for a writing run. Its local rows start at zero.
  std::optional<uint64_t> parent_row_begin;
  uint32_t layout_granule{4096};
  std::vector<FieldMetadata> fields;
  std::vector<SectionMetadata> sections;
};

constexpr size_t kMetadataBudget = 1024 * 1024;
constexpr size_t kMaxFields = kMaxScalarFieldSize;
inline constexpr std::array<std::string_view, 7> kFieldSections{
    "doclen",         "postings", "skips",     "positions",
    "position_index", "terms",    "term_index"};
constexpr size_t kMaxSections = kMaxFields * kFieldSections.size();

// Metadata carries its own SHA-256. Unknown optional records are skipped by
// length; unknown required records/features/codec versions fail closed.
Result<std::string> EncodeMetadata(const Metadata &metadata,
                                   size_t budget = kMetadataBudget);
Result<Metadata> DecodeMetadata(std::string_view bytes,
                                size_t budget = kMetadataBudget);

constexpr size_t kBlockDocs = 128;
// Packed header and two arrays of up to 32 bits per document.
constexpr size_t kMaxPackedPostingBytes = 8 + 2 * kBlockDocs * 4;

enum class PostingEncoding : uint8_t { kVarint = 1, kPacked = 2 };

struct PostingBlock {
  uint32_t count{0};
  alignas(64) std::array<uint32_t, kBlockDocs> docs{};
  alignas(64) std::array<uint32_t, kBlockDocs> tfs{};
};

struct PositionBlock {
  uint32_t count{0};
  std::array<uint32_t, 128> values{};
};

// Each field chooses the smallest fixed-width length column. Narrow columns
// reserve zero for missing and the maximum code for a sorted overflow record.
// Wide columns retain all uint32 lengths and carry their own presence bitmap.
struct DocLengthLayout {
  static constexpr uint64_t kHeaderBytes = 8;
  uint32_t width{1};
  uint32_t overflows{0};
  uint64_t rows{0};

  static DocLengthLayout Choose(uint64_t rows, uint32_t overflow8,
                                uint32_t overflow16);
  static Result<DocLengthLayout> Open(std::string_view header, uint64_t rows,
                                      uint64_t extent);
  uint64_t aux_offset() const {
    return kHeaderBytes + rows * width;
  }
  uint64_t size() const {
    return aux_offset() +
           (width == 4 ? (rows + 7) / 8 : uint64_t{overflows} * 8);
  }
  uint32_t escape() const {
    return width == 1 ? UINT8_MAX : UINT16_MAX;
  }
  // Append consecutive rows. Each auxiliary chunk starts at a byte boundary
  // in the presence bitmap, so the writer can stream it independently.
  void append(uint32_t row, bool present, uint32_t length, std::string *values,
              std::string *aux) const;
};

// Fixed-size codec workspace; callers stream successive blocks. DF=1 is a
// TermMeta concern. These functions also handle the final tail of a long term.
Result<std::string> EncodePostings(const PostingBlock &block,
                                   PostingEncoding encoding);
Status DecodePostingsInto(std::string_view bytes, PostingEncoding encoding,
                          PostingBlock *block, uint8_t *tf_width_out = nullptr);
// Decodes only document IDs for packed blocks while validating the TF slice
// framing and padding. For kPacked, *tfs_decoded_out is false when tf_width > 0
// and the caller can later invoke DecodePostingTfsInto on the TF subslice.
// For kVarint (or kPacked with tf_width == 0), *tfs_decoded_out is true when
// kVarint filled block->tfs, or false with *tf_width_out == 0 (all TFs are 1).
Status DecodePostingDocsInto(std::string_view bytes, PostingEncoding encoding,
                             PostingBlock *block, uint8_t *tf_width_out,
                             size_t *tf_byte_offset_out,
                             size_t *tf_byte_len_out, bool *tfs_decoded_out);
Status DecodePostingTfsInto(std::string_view tf_bytes, uint32_t count,
                            uint8_t tf_width, uint32_t *tfs);
Result<PostingBlock> DecodePostings(std::string_view bytes,
                                    PostingEncoding encoding);
Result<std::string> EncodePositions(const PositionBlock &block);
// Position counts come from the posting TF or long-document subblock record.
Result<PositionBlock> DecodePositions(std::string_view bytes, uint32_t count);

struct ByteRange {
  uint64_t offset{0};
  uint64_t length{0};
};

struct PostingSkip {
  uint32_t last_doc{0};
  uint32_t count{0};
  float max_score{0};
  ByteRange postings;
  ByteRange positions;
};

// Exclusive ends are relative to the term. The previous entry supplies the
// start of each contiguous block, including after a random seek.
struct PostingSkipEnd {
  uint32_t last_doc{0};
  float max_score{0};
  uint64_t postings_end{0};
  uint64_t positions_end{0};
};
constexpr size_t kPostingSkipBytes = 20;
inline bool ValidPostingSkip(const PostingSkipEnd &skip) {
  return skip.last_doc != UINT32_MAX && std::isfinite(skip.max_score) &&
         skip.max_score >= 0 && skip.postings_end != 0 &&
         skip.positions_end != 0;
}
Result<std::string> EncodePostingSkip(const PostingSkipEnd &skip);
Result<PostingSkipEnd> DecodePostingSkip(std::string_view bytes);

struct DictionaryBlock {
  uint64_t first_ordinal{0};
  std::vector<std::string> terms;
};

constexpr size_t kDictionaryBlockBytes = 4096;
constexpr size_t kDictionaryBlockTerms = 64;
constexpr size_t kDictionaryHeaderBytes = 16;
// Encoded bytes of one prefix-compressed entry (term <= kMaxTokenBytes).
size_t DictionaryEntryBytes(std::string_view previous, std::string_view term);
// The worst prefix expansion of a block is explicitly bounded.
constexpr size_t kDictionaryDecodeBudget = 64 * 4096;
int CompareTerms(std::string_view left, std::string_view right);
Result<std::string> EncodeDictionary(const DictionaryBlock &block);
Result<DictionaryBlock> DecodeDictionary(
    std::string_view bytes, size_t budget = kDictionaryDecodeBudget);

// Select a local ordinal or the first term at least as large as the search key.
// The whole leaf is validated, even after a match. An index equal to count
// means the search key follows this leaf.
using DictionaryTarget = std::variant<size_t, std::string_view>;
struct DictionarySelection {
  uint64_t first_ordinal{0};
  size_t count{0}, index{0};
  std::string term;
};
Result<DictionarySelection> SelectDictionaryTerm(std::string_view bytes,
                                                 DictionaryTarget target);

enum class PostingTag : uint32_t { kInline = 1, kVarint = 2, kPacked = 3 };
enum class PositionTag : uint32_t { kInline = 1, kExternal = 2 };

struct TermMetadata {
  PostingTag posting_tag{PostingTag::kInline};
  PositionTag position_tag{PositionTag::kInline};
  uint64_t document_frequency{0};
  uint64_t total_frequency{0};
  float max_score{0};
  uint32_t inline_doc{0};
  uint32_t inline_tf{0};
  uint32_t inline_position{0};
  ByteRange postings;
  ByteRange skips;
  ByteRange positions;
  // Start of the optional per-block checkpoints in the position_index section.
  std::optional<uint64_t> position_checkpoints;
};

// Fixed 32-doc checkpoint stride within each 128-doc block, omitting the
// implicit block start and storing 32-bit block-relative byte offsets.
constexpr uint32_t kPositionCheckpointInterval = 32;
constexpr size_t kPositionCheckpointBytes = 4;
constexpr uint64_t PositionCheckpointCount(uint64_t docs) {
  if (docs == 0) {
    return 0;
  }
  const auto last = docs - 1;
  return last / kPositionCheckpointInterval - last / kBlockDocs;
}

inline ByteRange PositionCheckpointRange(const TermMetadata &term) {
  if (!term.position_checkpoints) {
    return {};
  }
  return {*term.position_checkpoints,
          PositionCheckpointCount(term.document_frequency) *
              kPositionCheckpointBytes};
}

// One tag, binary32 score, and at most nine unsigned 64-bit varints.
// External references still require section-bound validation.
constexpr size_t kMaxTermMetadataBytes = 95;
Result<std::string> EncodeTermMetadata(const TermMetadata &term);
Result<TermMetadata> DecodeTermMetadata(std::string_view bytes);

}  // namespace zvec::fts::format
