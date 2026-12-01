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

#include "fts_source.h"
#include <algorithm>
#include <mutex>
#include <rocksdb/table_properties.h>
#include "db/index/common/manifest_codec.h"
#include "posting/bitpacked_posting_list.h"
#include "fts_column_indexer.h"
#include "fts_legacy_reader.h"
#include "fts_stream.h"

namespace zvec::fts {
namespace {

constexpr uint64_t kRowBytes = 14;

Status Corrupt() {
  return Status::InternalError(
      "Inconsistent legacy FTS source rows/statistics");
}

uint64_t LegacyHeadWorkspace(uint64_t key, uint64_t value) {
  constexpr uint64_t suffix = 1 + sizeof(uint32_t);
  if (key > kFtsLegacyValueBudget - suffix ||
      value > kFtsLegacyValueBudget - suffix - key) {
    return FtsSourceWorkspaceBound(false);
  }
  return kFtsLegacyCursorWorkspace + 2 * key + suffix + value;
}

Status ReadStatus(const rocksdb::Status &status) {
  if (status.ok()) {
    return Status::OK();
  }
  return status.IsCorruption()
             ? Corrupt()
             : Status{StatusCode::UNAVAILABLE,
                      "Legacy FTS source read failed: " + status.ToString()};
}

class LegacyFieldSource;

class LegacyTerms final : public FtsSourceTerms {
 public:
  explicit LegacyTerms(std::shared_ptr<const LegacyFieldSource> source);
  Result<std::optional<FtsSourceTerm>> next() override;
  uint64_t workspace_limit() const {
    return workspace_limit_;
  }

 private:
  std::shared_ptr<const LegacyFieldSource> source_;
  struct PinnedValue {
    std::shared_ptr<RocksdbContext> context;
    std::unique_ptr<rocksdb::Iterator> iterator;
    rocksdb::PinnableSlice value;
  };
  std::shared_ptr<PinnedValue> new_pin() const;
  std::shared_ptr<PinnedValue> pin_;
  bool started_{false};
  uint64_t workspace_limit_{kFtsLegacyCursorWorkspace};
  Status status_;
};

class LegacyFieldSource final
    : public FtsFieldSource,
      public std::enable_shared_from_this<LegacyFieldSource> {
 public:
  const FtsSourceStatistics &statistics() const override {
    return statistics_;
  }
  const format::FieldMetadata &metadata() const override {
    return metadata_;
  }
  uint64_t term_workspace_limit() const override {
    return term_workspace_limit_;
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    if (row >= statistics_.rows) {
      return tl::make_unexpected(
          Status::InvalidArgument("FTS source row out of range"));
    }
    auto bytes = documents_->read(uint64_t{row} * kRowBytes, kRowBytes);
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    format::Decoder decoder(*bytes);
    const uint32_t length = decoder.u32();
    return FtsDocumentLength{(*bytes)[4] != 0, length};
  }
  Result<FtsSourceTerms::Ptr> terms() const override {
    return std::make_unique<LegacyTerms>(shared_from_this());
  }
  Status prepare(const FtsPresenceSource &presence,
                 const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
    auto spool = FtsSpool::Create(workspace);
    if (!spool) {
      return spool.error();
    }
    documents_ = std::move(*spool);
    for (uint64_t row = 0; row < statistics_.rows; ++row) {
      auto present = presence();
      if (!present) {
        return present.error();
      }
      if (!present->has_value()) {
        return Corrupt();
      }
      std::string bytes(kRowBytes, '\0');
      bytes[4] = **present ? 1 : 0;
      statistics_.present += **present ? 1 : 0;
      auto status = documents_->append(bytes);
      if (!status.ok()) {
        return status;
      }
    }
    auto end = presence();
    if (!end) {
      return end.error();
    }
    if (end->has_value()) {
      return Corrupt();
    }
    // Postings visit rows in order within each term. Keep one dirty page
    // across terms and reuse it in the final statistics scan.
    constexpr uint64_t page_rows = 256;
    std::string page;
    uint64_t first_row = UINT64_MAX;
    bool dirty = false;
    auto read_row = [&](uint64_t row) -> Result<std::string_view> {
      const auto first = row - row % page_rows;
      if (first != first_row) {
        if (dirty) {
          auto status = documents_->overwrite(first_row * kRowBytes, page);
          if (!status.ok()) {
            return tl::make_unexpected(status);
          }
          dirty = false;
        }
        const auto count =
            std::min<uint64_t>(page_rows, statistics_.rows - first);
        auto bytes = documents_->read(first * kRowBytes, count * kRowBytes);
        if (!bytes) {
          return tl::make_unexpected(bytes.error());
        }
        page = std::move(*bytes);
        first_row = first;
      }
      return std::string_view(page).substr((row - first_row) * kRowBytes,
                                           kRowBytes);
    };
    LegacyTerms cursor(shared_from_this());
    for (;;) {
      auto term = cursor.next();
      if (!term) {
        return term.error();
      }
      if (!term->has_value()) {
        break;
      }
      auto postings = (**term).reader->postings();
      if (!postings) {
        return postings.error();
      }
      for (;;) {
        auto row = (*postings)->next();
        if (!row) {
          return row.error();
        }
        if (*row == UINT32_MAX) {
          break;
        }
        if (*row >= statistics_.rows) {
          return Corrupt();
        }
        auto payload = (*postings)->payload();
        if (!payload) {
          return payload.error();
        }
        auto old = read_row(*row);
        if (!old) {
          return old.error();
        }
        format::Decoder decoder(*old);
        const uint32_t length = decoder.u32();
        const bool present = decoder.take(1)[0] != 0;
        const bool seen = decoder.take(1)[0] != 0;
        const uint64_t sum = decoder.u64();
        if (!present || payload->tf == 0 ||
            (seen && length != payload->length) ||
            !format::ValidRange(sum, payload->tf, payload->length)) {
          return Corrupt();
        }
        std::string bytes;
        format::AppendU32(payload->length, &bytes);
        bytes.append(2, '\1');
        format::AppendU64(sum + payload->tf, &bytes);
        page.replace((*row - first_row) * kRowBytes, kRowBytes, bytes);
        dirty = true;
      }
    }
    // The sealed source cannot change. Reuse the validation pass to bound
    // its actual largest retained head, rather than charging every source
    // the maximum permitted value/key sizes even for a few tiny postings.
    term_workspace_limit_ = cursor.workspace_limit();
    uint64_t tokens = 0;
    for (uint64_t row = 0; row < statistics_.rows; ++row) {
      auto bytes = read_row(row);
      if (!bytes) {
        return bytes.error();
      }
      format::Decoder decoder(*bytes);
      const uint32_t length = decoder.u32();
      decoder.take(2);
      if (decoder.u64() != length) {
        return Corrupt();
      }
      tokens += length;
    }
    if (tokens != statistics_.total_tokens) {
      return Corrupt();
    }
    return dirty ? documents_->overwrite(first_row * kRowBytes, page)
                 : Status::OK();
  }

  std::shared_ptr<RocksdbContext> context_;
  rocksdb::ColumnFamilyHandle *postings_{nullptr};
  LegacyFtsReader::Ptr reader_;
  FtsSourceStatistics statistics_;
  format::FieldMetadata metadata_;
  size_t value_budget_{0};
  uint64_t term_workspace_limit_{kFtsLegacyCursorWorkspace};
  std::unique_ptr<FtsSpool> documents_;
};

LegacyTerms::LegacyTerms(std::shared_ptr<const LegacyFieldSource> source)
    : source_(std::move(source)), pin_(new_pin()) {}

std::shared_ptr<LegacyTerms::PinnedValue> LegacyTerms::new_pin() const {
  auto pin = std::make_shared<PinnedValue>();
  pin->context = source_->context_;
  pin->iterator.reset(pin->context->db_->NewIterator(pin->context->read_opts_,
                                                     source_->postings_));
  return pin;
}

Result<std::optional<FtsSourceTerm>> LegacyTerms::next() {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (!started_) {
    pin_->iterator->SeekToFirst();
    started_ = true;
  } else if (pin_->iterator->Valid()) {
    if (pin_.use_count() != 1) {
      // Only a caller retaining an earlier term needs another iterator.
      // The reducer releases the old head before advancing this cursor.
      auto next = new_pin();
      next->iterator->Seek(pin_->iterator->key());
      pin_ = std::move(next);
      if (!pin_->iterator->Valid()) {
        auto status = ReadStatus(pin_->iterator->status());
        return tl::make_unexpected(status_ = status.ok() ? Corrupt() : status);
      }
    }
    pin_->value.Reset();
    pin_->iterator->Next();
  }
  const auto &iterator = pin_->iterator;
  if (!iterator->Valid()) {
    status_ = ReadStatus(iterator->status());
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    return std::optional<FtsSourceTerm>{};
  }
  // RocksDB may materialize a large value internally before this check.
  // The legacy decoder also checks the retained value and composite key.
  if (iterator->value().size() > source_->value_budget_) {
    status_ = {StatusCode::RESOURCE_EXHAUSTED,
               "Legacy FTS source workspace exceeded"};
    return tl::make_unexpected(status_);
  }
  if (!BitPackedPostingList::is_bitpacked_format(iterator->value().data(),
                                                 iterator->value().size())) {
    return tl::make_unexpected(status_ = Corrupt());
  }
  // Both the streamed dictionary key and decoded posting pin this iterator.
  // next() leaves its slices in place if either outlives the current head.
  const auto key = iterator->key();
  pin_->value.PinSlice(iterator->value(), nullptr);
  auto value = std::shared_ptr<rocksdb::PinnableSlice>(pin_, &pin_->value);
  auto reader = source_->reader_->decode(
      std::string_view(key.data(), key.size()), std::move(value));
  if (!reader || !*reader) {
    return tl::make_unexpected(status_ = reader ? Corrupt() : reader.error());
  }
  // One iterator key, one decoded position key (term + NUL + big-endian row)
  // and one pinned value. decode() bounded the last two before allocation.
  workspace_limit_ =
      std::max(workspace_limit_,
               LegacyHeadWorkspace(key.size(), iterator->value().size()));
  FtsSourceTerm term;
  term.length = key.size();
  term.reader = std::move(*reader);
  term.bytes = [pin = pin_](uint64_t offset,
                            size_t count) -> Result<std::string> {
    const auto pinned_key = pin->iterator->key();
    if (count > format::kDictionaryBlockBytes ||
        !format::ValidRange(offset, count, pinned_key.size())) {
      return tl::make_unexpected(
          Status::InvalidArgument("Invalid legacy FTS term range"));
    }
    return std::string(pinned_key.data() + offset, count);
  };
  return std::optional<FtsSourceTerm>{std::move(term)};
}

class CustomTerms final : public FtsSourceTerms {
 public:
  explicit CustomTerms(FtsFieldReader::Pointer field)
      : field_(std::move(field)) {}
  Result<std::optional<FtsSourceTerm>> next() override {
    if (!status_.ok()) {
      return tl::make_unexpected(status_);
    }
    auto entry = field_->next_term(&scan_);
    if (!entry) {
      return tl::make_unexpected(status_ = entry.error());
    }
    if (!entry->has_value()) {
      return std::optional<FtsSourceTerm>{};
    }
    auto reader = OpenCustomFtsTerm(field_, **entry);
    if (!reader) {
      return tl::make_unexpected(status_ = reader.error());
    }
    FtsSourceTerm term;
    term.length = (**entry).term_size();
    term.reader = std::move(*reader);
    term.bytes = [key = std::move(**entry)](uint64_t offset, size_t length) {
      return key.read_term(offset, length);
    };
    return std::optional<FtsSourceTerm>{std::move(term)};
  }

 private:
  FtsFieldReader::Pointer field_;
  FtsDictionaryReader::Scan scan_;
  Status status_;
};

class CustomFieldSource final : public FtsFieldSource {
 public:
  CustomFieldSource(FtsFieldReader::Pointer field,
                    std::unique_ptr<FtsDocumentReader> documents)
      : field_(std::move(field)),
        documents_(std::move(documents)),
        statistics_{
            field_->row_count(), field_->metadata().scoring_document_count,
            field_->metadata().total_tokens, field_->metadata().present_count} {
  }
  const FtsSourceStatistics &statistics() const override {
    return statistics_;
  }
  const format::FieldMetadata &metadata() const override {
    return field_->metadata();
  }
  uint64_t term_workspace_limit() const override {
    return kFtsCustomTermWorkspace;
  }
  Result<FtsDocumentLength> document(uint32_t row) override {
    std::lock_guard lock(document_mutex_);
    return documents_->at(row);
  }
  Result<FtsSourceTerms::Ptr> terms() const override {
    return std::make_unique<CustomTerms>(field_);
  }

 private:
  FtsFieldReader::Pointer field_;
  std::unique_ptr<FtsDocumentReader> documents_;
  std::mutex document_mutex_;
  FtsSourceStatistics statistics_;
};

}  // namespace

uint64_t LegacyFtsWorkspaceBound(
    const std::shared_ptr<FtsColumnIndexer> &field) {
  const uint64_t maximum = FtsSourceWorkspaceBound(false);
  if (!field || !field->ctx() || !field->ctx()->db_ || !field->postings_cf()) {
    return maximum;
  }
  auto *db = field->ctx()->db_.get();
  auto *cf = field->postings_cf();
  uint64_t count = 0;
  for (const auto *property :
       {&rocksdb::DB::Properties::kNumEntriesActiveMemTable,
        &rocksdb::DB::Properties::kNumEntriesImmMemTables,
        &rocksdb::DB::Properties::kNumBlobFiles}) {
    if (!db->GetIntProperty(cf, *property, &count) || count != 0) {
      return maximum;
    }
  }
  rocksdb::TablePropertiesCollection tables;
  if (!db->GetPropertiesOfAllTables(cf, &tables).ok()) {
    return maximum;
  }
  // Sealed legacy postings are materialized BitPacked values. The sums over
  // their SSTs bound even the largest single head without opening data blocks.
  uint64_t bytes = kFtsLegacyCursorWorkspace + 1 + sizeof(uint32_t);
  for (const auto &entry : tables) {
    const auto &table = entry.second;
    if (!table || table->raw_key_size > (maximum - bytes) / 2) {
      return maximum;
    }
    bytes += 2 * table->raw_key_size;
    if (table->raw_value_size >= maximum - bytes) {
      return maximum;
    }
    bytes += table->raw_value_size;
  }
  return bytes;
}

uint64_t MeasureLegacyFtsWorkspace(
    const std::shared_ptr<FtsColumnIndexer> &field) {
  const uint64_t maximum = FtsSourceWorkspaceBound(false);
  if (!field || !field->ctx() || !field->ctx()->db_ || !field->postings_cf()) {
    return maximum;
  }
  auto options = field->ctx()->read_opts_;
  options.fill_cache = false;
  options.total_order_seek = true;
  options.verify_checksums = true;
  std::unique_ptr<rocksdb::Iterator> postings(
      field->ctx()->db_->NewIterator(options, field->postings_cf()));
  uint64_t peak = kFtsLegacyCursorWorkspace;
  for (postings->SeekToFirst(); postings->Valid(); postings->Next()) {
    const auto value = postings->value();
    if (!BitPackedPostingList::is_bitpacked_format(value.data(),
                                                   value.size())) {
      return maximum;
    }
    peak = std::max(peak,
                    LegacyHeadWorkspace(postings->key().size(), value.size()));
    if (peak == maximum) {
      return maximum;
    }
  }
  return postings->status().ok() ? peak : maximum;
}

Result<FtsFieldSource::Ptr> OpenLegacyFtsFieldSource(
    std::shared_ptr<FtsColumnIndexer> field, uint64_t rows,
    const FtsPresenceSource &presence, size_t value_budget,
    const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
  if (!field || !field->field_schema() || !field->ctx() ||
      !field->postings_cf() || !field->positions_cf() || !presence ||
      rows > UINT32_MAX || field->total_docs() > rows || value_budget == 0 ||
      value_budget > kFtsLegacyValueBudget) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid legacy FTS source"));
  }
  auto source = std::make_shared<LegacyFieldSource>();
  // The alias pins the field's generation-owned context even after its
  // original indexer/segment is retired.
  source->context_ = std::shared_ptr<RocksdbContext>(field, field->ctx());
  source->postings_ = field->postings_cf();
  source->statistics_ = {rows, field->total_docs(), field->total_tokens(), 0};
  source->metadata_.name = field->field_schema()->name();
  ManifestCodec::EncodeIndexParams(field->field_schema()->index_params().get(),
                                   &source->metadata_.analysis_identity);
  source->value_budget_ = value_budget;
  auto scorer = std::make_shared<BM25Scorer>();
  scorer->update_stats(field->total_docs(), field->total_tokens());
  auto reader = LegacyFtsReader::Create(
      {field->ctx(), source->context_, field->postings_cf(),
       field->positions_cf(), nullptr, nullptr, nullptr},
      scorer);
  if (!reader) {
    return tl::make_unexpected(reader.error());
  }
  source->reader_ = std::move(*reader);
  auto status = source->prepare(presence, workspace);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  source->metadata_.scoring_document_count =
      source->statistics_.scoring_documents;
  source->metadata_.total_tokens = source->statistics_.total_tokens;
  source->metadata_.present_count = source->statistics_.present;
  return source;
}

Result<FtsFieldSource::Ptr> OpenCustomFtsFieldSource(
    FtsFieldReader::Pointer field) {
  if (!field) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing custom FTS source"));
  }
  auto documents = field->documents();
  if (!documents) {
    return tl::make_unexpected(documents.error());
  }
  return std::make_shared<CustomFieldSource>(std::move(field),
                                             std::move(*documents));
}

}  // namespace zvec::fts
