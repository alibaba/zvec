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
#include "fts_field.h"

namespace zvec::fts {
namespace {

Status Invalid() {
  return Status::InvalidArgument(
      "Inconsistent FTS field input/statistics/state");
}

}  // namespace

format::Digest FtsScoringIdentity(BM25Params params) {
  std::string bytes("ZVEC_FTS_BM25_V1");
  for (float value : {params.k1, params.b}) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    format::AppendU32(bits, &bytes);
  }
  format::Sha256 hash;
  (void)hash.update(bytes);
  return hash.digest();
}

format::Digest FtsBoundStatisticsIdentity(BM25Params params, uint64_t documents,
                                          uint64_t tokens) {
  const auto scoring = FtsScoringIdentity(params);
  std::string bytes(reinterpret_cast<const char *>(scoring.data()),
                    scoring.size());
  format::AppendU64(documents, &bytes);
  format::AppendU64(tokens, &bytes);
  format::AppendU32(1, &bytes);
  format::Sha256 hash;
  (void)hash.update(bytes);
  return hash.digest();
}

FtsFieldWriter::FtsFieldWriter(uint64_t rows, format::FieldMetadata metadata,
                               BM25Params params)
    : rows_(rows), metadata_(std::move(metadata)), scorer_(params) {
  scorer_.update_stats(metadata_.scoring_document_count,
                       metadata_.total_tokens);
  metadata_.scoring_identity = FtsScoringIdentity(params);
  metadata_.bound_statistics_identity = FtsBoundStatisticsIdentity(
      params, metadata_.scoring_document_count, metadata_.total_tokens);
  document_blocks_.resize(
      std::min<uint64_t>(kDocumentCacheBlocks,
                         (rows * kDocumentRowBytes + kDocumentBlockBytes - 1) /
                             kDocumentBlockBytes));
}

Result<std::unique_ptr<FtsFieldWriter>> FtsFieldWriter::Create(
    uint64_t rows, format::FieldMetadata metadata, BM25Params params,
    const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
  if (rows > UINT32_MAX || metadata.present_count > rows ||
      metadata.scoring_document_count > rows ||
      (metadata.scoring_document_count == 0 && metadata.total_tokens != 0) ||
      !std::isfinite(params.k1) || params.k1 < 0 || !std::isfinite(params.b) ||
      params.b < 0 || params.b > 1 || metadata.bound_version != 1) {
    return tl::make_unexpected(Invalid());
  }
  std::unique_ptr<FtsFieldWriter> writer(
      new FtsFieldWriter(rows, std::move(metadata), params));
  for (auto *spool : {&writer->documents_, &writer->raw_, &writer->postings_,
                      &writer->skips_, &writer->lengths_}) {
    auto created = FtsSpool::Create(workspace);
    if (!created) {
      return tl::make_unexpected(created.error());
    }
    *spool = std::move(*created);
  }
  // Every term replays its staging blocks from offset zero. Keep the hot
  // prefix resident even when a single long list spills the remaining blocks.
  const auto max_df =
      std::min(writer->metadata_.present_count, writer->metadata_.total_tokens);
  if (max_df > format::kBlockDocs) {
    auto prefix = FtsSpool::Create(workspace);
    if (!prefix) {
      return tl::make_unexpected(prefix.error());
    }
    writer->raw_prefix_bytes_ = (*prefix)->reserve_reusable_prefix(
        sizeof(writer->raw_block_), (max_df - 1) / format::kBlockDocs);
    if (writer->raw_prefix_bytes_) {
      writer->raw_prefix_ = std::move(*prefix);
    }
  }
  auto dictionary = FtsDictionaryWriter::Create(workspace);
  if (!dictionary) {
    return tl::make_unexpected(dictionary.error());
  }
  auto positions = FtsPositionsWriter::Create(workspace);
  if (!positions) {
    return tl::make_unexpected(positions.error());
  }
  writer->dictionary_ = std::move(*dictionary);
  writer->positions_ = std::move(*positions);
  return writer;
}

Status FtsFieldWriter::append_row(bool present, uint32_t length) {
  std::string bytes;
  format::AppendU32(length, &bytes);
  format::AppendU32(present ? 0 : UINT32_MAX, &bytes);
  auto status = documents_->append(bytes);
  if (status.ok()) {
    ++next_row_;
    overflow8_ += length >= UINT8_MAX - 1;
    overflow16_ += length >= UINT16_MAX - 1;
    present_ += present ? 1 : 0;
    tokens_ += length;  // At most UINT32_MAX rows of uint32 lengths.
  }
  return status;
}

Status FtsFieldWriter::add_document(uint32_t row, bool present,
                                    uint32_t length) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || documents_finished_ || row < next_row_ || row >= rows_ ||
      (!present && length != 0)) {
    return Invalid();
  }
  while (next_row_ < row && status_.ok()) {
    status_ = append_row(false, 0);
  }
  if (status_.ok()) {
    status_ = append_row(present, length);
  }
  return status_;
}

Status FtsFieldWriter::finish_documents() {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || documents_finished_) {
    return Invalid();
  }
  while (next_row_ < rows_ && status_.ok()) {
    status_ = append_row(false, 0);
  }
  if (status_.ok() && (present_ != metadata_.present_count ||
                       tokens_ != metadata_.total_tokens)) {
    status_ = Invalid();
  }
  documents_finished_ = status_.ok();
  return status_;
}

Status FtsFieldWriter::begin_term(std::string_view term) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || !documents_finished_ || in_term_) {
    return Invalid();
  }
  if (term.size() > 1024 * 1024) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "FTS input term exceeds writer key workspace"};
  }
  term_.assign(term);
  term_source_ = {};
  in_term_ = true;
  df_ = tf_ = 0;
  raw_bytes_ = 0;
  first_deferred_ = false;
  first_ = {};
  return Status::OK();
}

Status FtsFieldWriter::begin_term(uint64_t length, FtsTermSource source) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || !documents_finished_ || in_term_ || !source) {
    return Invalid();
  }
  if (length > INT64_MAX) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            "FTS term exceeds platform offset limit"};
  }
  term_.clear();
  term_size_ = length;
  term_source_ = std::move(source);
  in_term_ = true;
  df_ = tf_ = 0;
  raw_bytes_ = 0;
  first_deferred_ = false;
  first_ = {};
  return Status::OK();
}

FtsSpool *FtsFieldWriter::raw_block_spool(uint64_t *offset) const {
  if (*offset < raw_prefix_bytes_) {
    return raw_prefix_.get();
  }
  *offset -= raw_prefix_bytes_;
  return raw_.get();
}

Status FtsFieldWriter::store_raw(const RawPosting &posting) {
  static_assert(std::is_trivially_copyable_v<RawPosting>);
  if (raw_count_ == raw_block_.size()) {
    // Reuse the scratch blocks of the previous term. Only the longest
    // posting list sets the temporary space high-water mark.
    std::string_view bytes(reinterpret_cast<const char *>(raw_block_.data()),
                           sizeof(raw_block_));
    auto offset = raw_bytes_;
    auto *spool = raw_block_spool(&offset);
    auto status = offset < spool->size() ? spool->overwrite(offset, bytes)
                                         : spool->append(bytes);
    raw_bytes_ += bytes.size();
    if (!status.ok()) {
      return status;
    }
    raw_count_ = 0;
  }
  raw_block_[raw_count_++] = posting;
  return Status::OK();
}

Status FtsFieldWriter::flush_first() {
  if (first_deferred_) {
    auto range = positions_->append_document(1, &first_position_);
    if (!range) {
      return range.error();
    }
    first_.positions = *range;
    first_deferred_ = false;
  }
  return store_raw(first_);
}

Status FtsFieldWriter::flush_document_block(DocumentBlock &block) {
  if (block.dirty) {
    auto status = documents_->overwrite(block.start, block.bytes);
    if (!status.ok()) {
      return status;
    }
    block.dirty = false;
  }
  return Status::OK();
}

Result<FtsFieldWriter::DocumentBlock *> FtsFieldWriter::load_document_block(
    uint32_t doc) {
  const uint64_t ordinal =
      uint64_t{doc} * kDocumentRowBytes / kDocumentBlockBytes;
  const uint64_t start = ordinal * kDocumentBlockBytes;
  auto &block = document_blocks_[ordinal % document_blocks_.size()];
  if (start == block.start) {
    return &block;
  }
  auto status = flush_document_block(block);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  auto bytes = documents_->read(
      start,
      std::min<uint64_t>(kDocumentBlockBytes, documents_->size() - start));
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  block.bytes = std::move(*bytes);
  block.start = start;
  return &block;
}

Status FtsFieldWriter::add_posting(uint32_t doc, uint32_t tf,
                                   const FtsPositionSource &source,
                                   std::optional<uint32_t> expected_length) {
  return add_posting_impl(doc, tf, source, nullptr, expected_length);
}

Status FtsFieldWriter::add_posting(uint32_t doc, const uint32_t *positions,
                                   uint32_t tf,
                                   std::optional<uint32_t> expected_length) {
  return add_posting_impl(doc, tf, {}, positions, expected_length);
}

Status FtsFieldWriter::add_posting_impl(
    uint32_t doc, uint32_t tf, const FtsPositionSource &source,
    const uint32_t *values, std::optional<uint32_t> expected_length) {
  if (!status_.ok()) {
    return status_;
  }
  if (!in_term_ || finished_ || doc >= rows_ || tf == 0 ||
      (!source && !values) || (df_ != 0 && doc <= last_doc_)) {
    return Invalid();
  }
  auto block = load_document_block(doc);
  if (!block) {
    return status_ = block.error();
  }
  const size_t offset = uint64_t{doc} * kDocumentRowBytes - (*block)->start;
  format::Decoder decoder(
      std::string_view((*block)->bytes).substr(offset, kDocumentRowBytes));
  FtsBuildDocumentState document{decoder.u32(), decoder.u32()};
  if (!decoder.done() ||
      (expected_length && *expected_length != document.length) ||
      !document.add_tf(tf)) {
    return status_ = Invalid();
  }
  if (df_ == 1) {
    status_ = flush_first();
    if (!status_.ok()) {
      return status_;
    }
  }
  RawPosting posting{doc, tf, document.length, 0, {}};
  if (df_ == 0 && tf == 1) {
    if (values) {
      first_position_ = *values;
    } else {
      auto value = source();
      if (!value) {
        return status_ = value.error();
      }
      if (!value->has_value()) {
        return status_ = Invalid();
      }
      first_position_ = **value;
      auto end = source();
      if (!end) {
        return status_ = end.error();
      }
      if (end->has_value()) {
        return status_ = Invalid();
      }
    }
    first_deferred_ = true;
  } else {
    auto positions = values ? positions_->append_document(tf, values)
                            : positions_->append_document(tf, source);
    if (!positions) {
      return status_ = positions.error();
    }
    posting.positions = *positions;
  }
  if (df_ == 0) {
    first_ = posting;
  } else {
    status_ = store_raw(posting);
  }
  if (!status_.ok()) {
    return status_;
  }
  for (size_t i = 0; i < sizeof(uint32_t); ++i) {
    (*block)->bytes[offset + 4 + i] =
        static_cast<char>(document.accumulated >> (8 * i));
  }
  (*block)->dirty = true;
  ++df_;
  tf_ += tf;
  last_doc_ = doc;
  return status_;
}

Status FtsFieldWriter::end_term() {
  if (!status_.ok()) {
    return status_;
  }
  if (!in_term_ || df_ == 0 || finished_) {
    return Invalid();
  }
  format::TermMetadata term;
  term.document_frequency = df_;
  term.total_frequency = tf_;
  const float idf = scorer_.idf(df_);
  if (df_ == 1) {
    term.inline_doc = first_.doc;
    term.inline_tf = first_.tf;
    term.max_score = scorer_.score_with_idf(idf, first_.tf, first_.length);
    if (first_deferred_) {
      term.inline_position = first_position_;
    } else {
      term.position_tag = format::PositionTag::kExternal;
      term.positions = first_.positions;
    }
  } else {
    term.posting_tag =
        df_ < 128 ? format::PostingTag::kVarint : format::PostingTag::kPacked;
    term.position_tag = format::PositionTag::kExternal;
    term.postings.offset = postings_->size();
    term.positions = {first_.positions.offset,
                      positions_->data_size() - first_.positions.offset};
    // Choose one record width before streaming the term, even when either
    // section exceeds 4 GiB. Posting bytes have a strict per-block bound.
    const bool wide_skips =
        (df_ + 127) / 128 > UINT32_MAX / format::kMaxPackedPostingBytes ||
        term.positions.length > UINT32_MAX;
    if (df_ >= 128) {
      // An odd number of 24-byte records leaves the next array 8 bytes short
      // of a 16-byte boundary. Narrow records must never straddle a page.
      if (skips_->size() % format::kPostingSkipBytes != 0) {
        status_ = skips_->append(std::string_view("\0\0\0\0\0\0\0\0", 8));
        if (!status_.ok()) {
          return status_;
        }
      }
      term.skips.offset = skips_->size();
    }
    const uint32_t checkpoint_interval =
        format::PositionCheckpointInterval(term);
    if (format::PositionCheckpointCount(df_, term) != 0) {
      term.position_checkpoints = positions_->index_size();
    }
    for (uint64_t done = 0; done < df_;) {
      format::PostingBlock block;
      block.count = static_cast<uint32_t>(std::min<uint64_t>(128, df_ - done));
      // Staged blocks and the in-memory tail belong to this process and use
      // the same native layout. Index sections below use the portable codec.
      std::array<RawPosting, format::kBlockDocs> staged;
      const RawPosting *raw = raw_block_.data();
      if (done < df_ - raw_count_) {
        uint64_t offset = done * sizeof(RawPosting);
        auto *spool = raw_block_spool(&offset);
        auto bytes = spool->read(offset, block.count * sizeof(RawPosting));
        if (!bytes) {
          return status_ = bytes.error();
        }
        std::memcpy(staged.data(), bytes->data(), bytes->size());
        raw = staged.data();
      }
      std::string checkpoints;
      float bound = 0;
      uint64_t end = raw[0].positions.offset;
      for (uint32_t i = 0; i < block.count; ++i) {
        block.docs[i] = raw[i].doc;
        block.tfs[i] = raw[i].tf;
        const uint32_t length = raw[i].length;
        const uint64_t offset = raw[i].positions.offset;
        if (end != offset) {
          return status_ = Invalid();
        }
        if (term.position_checkpoints && i &&
            (i & (checkpoint_interval - 1)) == 0) {
          const uint64_t relative = offset - raw[0].positions.offset;
          if (format::PositionCheckpointWidth(term) == 4) {
            format::AppendU32(static_cast<uint32_t>(relative), &checkpoints);
          } else {
            format::AppendU64(relative, &checkpoints);
          }
        }
        end = offset + raw[i].positions.length;
        const float score = scorer_.score_with_idf(idf, block.tfs[i], length);
        if (!std::isfinite(score) || score < 0) {
          return status_ = Invalid();
        }
        bound = std::max(bound, score);
      }
      if (!checkpoints.empty()) {
        status_ = positions_->append_checkpoints(checkpoints);
        if (!status_.ok()) {
          return status_;
        }
      }
      auto encoded = format::EncodePostings(
          block, df_ < 128 ? format::PostingEncoding::kVarint
                           : format::PostingEncoding::kPacked);
      if (!encoded) {
        return status_ = encoded.error();
      }
      status_ = postings_->append(*encoded);
      if (status_.ok() && df_ >= 128) {
        auto encoded_skip =
            format::EncodePostingSkip({block.docs[block.count - 1], bound,
                                       postings_->size() - term.postings.offset,
                                       end - term.positions.offset},
                                      wide_skips);
        if (!encoded_skip) {
          return status_ = encoded_skip.error();
        }
        status_ = skips_->append(*encoded_skip);
      }
      if (!status_.ok()) {
        return status_;
      }
      term.max_score = std::max(term.max_score, bound);
      done += block.count;
    }
    term.postings.length = postings_->size() - term.postings.offset;
    if (df_ >= 128) {
      term.skips.length = skips_->size() - term.skips.offset;
    }
  }
  status_ = term_source_ ? dictionary_->add(term_size_, term_source_, term)
                         : dictionary_->add(term_, term);
  if (status_.ok()) {
    raw_count_ = 0;
    in_term_ = false;
    term_.clear();
    term_source_ = {};
  }
  return status_;
}

Result<format::FieldMetadata> FtsFieldWriter::finish(
    FtsContainerWriter *container, uint32_t ordinal) {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (!container || ordinal >= format::kMaxFields || in_term_ || finished_ ||
      !documents_finished_) {
    return tl::make_unexpected(Invalid());
  }
  for (auto &block : document_blocks_) {
    status_ = flush_document_block(block);
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
  }
  const auto prefix = "field." + std::to_string(ordinal) + ".";
  const auto layout =
      format::DocLengthLayout::Choose(rows_, overflow8_, overflow16_);
  std::string header;
  format::AppendU32(layout.width, &header);
  format::AppendU32(layout.overflows, &header);
  status_ = container->begin_section(prefix + "doclen");
  if (status_.ok()) {
    status_ = container->append(header);
  }
  std::string values, aux;
  for (uint64_t row = 0; status_.ok() && row < rows_;) {
    const auto count = std::min<uint64_t>(512, rows_ - row);
    auto bytes =
        documents_->read(row * kDocumentRowBytes, count * kDocumentRowBytes);
    if (!bytes) {
      return tl::make_unexpected(status_ = bytes.error());
    }
    format::Decoder decoder(*bytes);
    values.clear();
    aux.clear();
    for (uint32_t i = 0; i < count; ++i) {
      FtsBuildDocumentState document{decoder.u32(), decoder.u32()};
      if (!document.complete()) {
        return tl::make_unexpected(status_ = Invalid());
      }
      layout.append(static_cast<uint32_t>(row + i), document.present(),
                    document.length, &values, &aux);
    }
    status_ = container->append(values);
    if (status_.ok() && !aux.empty()) {
      status_ = lengths_->append(aux);
    }
    row += count;
  }
  if (status_.ok()) {
    status_ = lengths_->append_to(container);
  }
  if (status_.ok()) {
    status_ = container->end_section();
  }
  if (status_.ok()) {
    status_ = postings_->copy_to(container, prefix + "postings");
  }
  if (status_.ok()) {
    status_ = skips_->copy_to(container, prefix + "skips");
  }
  if (status_.ok()) {
    status_ = positions_->finish(container, ordinal);
  }
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  auto dictionary = dictionary_->finish(container, ordinal);
  if (!dictionary) {
    return tl::make_unexpected(status_ = dictionary.error());
  }
  metadata_.term_count = dictionary->term_count;
  metadata_.dictionary_fingerprint = dictionary->fingerprint;
  finished_ = true;
  return metadata_;
}

}  // namespace zvec::fts
