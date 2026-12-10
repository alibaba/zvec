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
#include "fts_doc_term_scan.h"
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
  bool historical_keys{false};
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
  std::unique_ptr<rocksdb::Iterator> neighbor_, positions_;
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
    return read_document(row);
  }
  Result<FtsDocumentLength> read_document(uint32_t row) const {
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
    bool historical_keys = false;
    auto status = collect_lengths(&historical_keys);
    if (status.ok() || !historical_keys ||
        status.code() != StatusCode::INTERNAL_ERROR) {
      return status;
    }
    // Old seals could leave an empty Roaring posting or truncate the first
    // run of an interleaved binary key. The untouched positions CF and the
    // forward presence flags survive both cases. Retry only this legacy
    // shape, still checking every retained posting and the stored totals.
    repair_workspace_ = workspace;
    for (uint64_t row = 0; row < statistics_.rows; row += 256) {
      const auto count = std::min<uint64_t>(256, statistics_.rows - row);
      auto page = documents_->read(row * kRowBytes, count * kRowBytes);
      if (!page) {
        return page.error();
      }
      for (size_t i = 0; i < page->size(); i += kRowBytes) {
        const char present = (*page)[i + 4];
        std::fill_n(page->begin() + i, kRowBytes, '\0');
        (*page)[i + 4] = present;
      }
      status = documents_->overwrite(row * kRowBytes, *page);
      if (!status.ok()) {
        return status;
      }
    }
    return collect_lengths(&historical_keys);
  }

  Status collect_lengths(bool *historical_keys) {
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
      *historical_keys = cursor.historical_keys;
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
        auto payload = (*postings)->merge_payload();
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
        const uint32_t expected = payload->expected_length.value_or(length);
        const bool known = seen || payload->expected_length.has_value();
        if (!present || payload->tf == 0 || (seen && length != expected) ||
            !format::ValidRange(sum, payload->tf,
                                known ? expected : UINT32_MAX)) {
          return Corrupt();
        }
        std::string bytes;
        format::AppendU32(expected, &bytes);
        bytes.push_back('\1');
        bytes.push_back(known ? '\1' : '\0');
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
      decoder.take(1);
      const bool known = decoder.take(1)[0] != 0;
      const uint64_t sum = decoder.u64();
      if ((known && sum != length) || sum > UINT32_MAX) {
        return Corrupt();
      }
      if (!known && sum != 0) {
        std::string recovered;
        format::AppendU32(static_cast<uint32_t>(sum), &recovered);
        page.replace((row - first_row) * kRowBytes, recovered.size(),
                     recovered);
        dirty = true;
      }
      tokens += sum;
    }
    if (tokens != statistics_.total_tokens) {
      return Corrupt();
    }
    return dirty ? documents_->overwrite(first_row * kRowBytes, page)
                 : Status::OK();
  }

  std::shared_ptr<RocksdbContext> context_;
  rocksdb::ColumnFamilyHandle *postings_{nullptr}, *positions_{nullptr};
  std::shared_ptr<FtsSpoolWorkspace> repair_workspace_;
  LegacyFtsReader::Ptr reader_;
  FtsSourceStatistics statistics_;
  format::FieldMetadata metadata_;
  size_t value_budget_{0};
  uint64_t term_workspace_limit_{kFtsLegacyCursorWorkspace};
  std::unique_ptr<FtsSpool> documents_;
};

// Historical compatibility is only used during migration. Keep the repaired
// row/TF sequence in bounded scratch and read positions from their original
// keys. A retained packed row supplies an independent length check. For a row
// absent from old packed postings the validation pass recovers its length by
// summing all frequencies, including the empty term.
class RecoveredTerm final : public FtsReadTerm,
                            public std::enable_shared_from_this<RecoveredTerm> {
 public:
  RecoveredTerm(FtsReadTerm::Ptr original,
                std::shared_ptr<const LegacyFieldSource> field,
                std::unique_ptr<FtsSpool> rows)
      : original_(std::move(original)),
        field_(std::move(field)),
        rows_(std::move(rows)) {}

  class Posting final : public FtsReadPosting {
   public:
    explicit Posting(std::shared_ptr<const RecoveredTerm> term)
        : term_(std::move(term)) {}
    Result<uint32_t> next() override {
      if (offset_ == term_->rows_->size()) {
        return doc_ = UINT32_MAX;
      }
      auto bytes = term_->rows_->read(offset_, kRecordBytes);
      if (!bytes) {
        return tl::make_unexpected(bytes.error());
      }
      format::Decoder decoder(*bytes);
      doc_ = decoder.u32();
      tf_ = decoder.u32();
      length_ = decoder.u32();
      offset_ += kRecordBytes;
      return doc_;
    }
    Result<uint32_t> advance(uint32_t target) override {
      while (offset_ == 0 || doc_ < target) {
        auto row = next();
        if (!row || *row == UINT32_MAX) {
          return row;
        }
      }
      return doc_;
    }
    Result<FtsReadPayload> payload() override {
      auto row = term_->field_->read_document(doc_);
      if (!row) {
        return tl::make_unexpected(row.error());
      }
      return FtsReadPayload{tf_, row->length};
    }
    Result<MergePayload> merge_payload() override {
      return MergePayload{
          tf_, length_ ? std::optional<uint32_t>{length_} : std::nullopt};
    }
    Result<Bound> bound(uint32_t, float boost) override {
      return Bound{term_->max_score(boost), UINT32_MAX};
    }

   private:
    std::shared_ptr<const RecoveredTerm> term_;
    uint64_t offset_{0};
    uint32_t doc_{UINT32_MAX}, tf_{0}, length_{0};
  };
  uint64_t df() const override {
    return rows_->size() / kRecordBytes;
  }
  float max_score(float) const override {
    return std::numeric_limits<float>::infinity();
  }
  Result<FtsReadPosting::Ptr> postings() const override {
    return std::make_unique<Posting>(shared_from_this());
  }
  Result<FtsReadPosition::Ptr> positions(uint32_t doc) const override {
    return original_->positions(doc);
  }
  Status append(uint32_t doc, uint32_t tf, uint32_t known_length) {
    std::string bytes;
    format::AppendU32(doc, &bytes);
    format::AppendU32(tf, &bytes);
    format::AppendU32(known_length, &bytes);
    return rows_->append(bytes);
  }

 private:
  static constexpr size_t kRecordBytes = 3 * sizeof(uint32_t);
  FtsReadTerm::Ptr original_;
  std::shared_ptr<const LegacyFieldSource> field_;
  std::unique_ptr<FtsSpool> rows_;
};

Result<FtsReadTerm::Ptr> RecoverTerm(
    const std::shared_ptr<const LegacyFieldSource> &source,
    const rocksdb::Slice &term, bool packed, FtsReadTerm::Ptr original,
    rocksdb::Iterator *positions) {
  auto rows = FtsSpool::Create(source->repair_workspace_);
  if (!rows) {
    return tl::make_unexpected(rows.error());
  }
  auto repaired =
      std::make_shared<RecoveredTerm>(original, source, std::move(*rows));
  auto stored = original->postings();
  if (!stored) {
    return tl::make_unexpected(stored.error());
  }
  auto next = (*stored)->next();
  bool stored_after_boundary = false;
  auto status = VisitDocTermValues(
      positions, term,
      [&](uint32_t doc, const rocksdb::Slice &value,
          bool interleaved) -> Status {
        if (!next) {
          return next.error();
        }
        if (doc >= source->statistics_.rows || value.empty()) {
          return Corrupt();
        }
        if (value.size() > source->value_budget_) {
          return {StatusCode::RESOURCE_EXHAUSTED,
                  "Legacy FTS position value exceeds workspace"};
        }
        format::Decoder decoder(std::string_view(value.data(), value.size()));
        uint32_t tf = 0, position = 0;
        while (!decoder.done()) {
          const auto delta = decoder.varint();
          if (!decoder.ok() || delta > UINT32_MAX - position ||
              tf == UINT32_MAX) {
            return Corrupt();
          }
          position += static_cast<uint32_t>(delta);
          ++tf;
        }
        uint32_t length = 0;
        if (*next == doc) {
          stored_after_boundary |= interleaved;
          if (packed) {
            auto payload = (*stored)->payload();
            if (!payload || payload->tf != tf) {
              return payload ? Corrupt() : payload.error();
            }
            length = payload->length;
          }
          next = (*stored)->next();
        } else if (!packed || *next != UINT32_MAX || !interleaved ||
                   stored_after_boundary) {
          // The old converter retained precisely the first group for this term.
          // Empty Roaring postings must agree with every positions row.
          return Corrupt();
        }
        return repaired->append(doc, tf, length);
      });
  if (!status.ok() || !next) {
    return tl::make_unexpected(status.ok() ? next.error() : status);
  }
  if (*next != UINT32_MAX || repaired->df() == 0) {
    return tl::make_unexpected(Corrupt());
  }
  return repaired;
}

LegacyTerms::LegacyTerms(std::shared_ptr<const LegacyFieldSource> source)
    : source_(std::move(source)), pin_(new_pin()) {
  if (source_->repair_workspace_) {
    auto &context = *source_->context_;
    neighbor_.reset(
        context.db_->NewIterator(context.read_opts_, source_->postings_));
    positions_.reset(
        context.db_->NewIterator(context.read_opts_, source_->positions_));
  }
}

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
  const auto key = iterator->key();
  const bool packed = BitPackedPostingList::is_bitpacked_format(
      iterator->value().data(), iterator->value().size());
  const bool binary = std::memchr(key.data(), 0, key.size()) != nullptr;
  historical_keys |= binary || (!packed && key.empty());
  if (!packed && (!key.empty() || !positions_)) {
    return tl::make_unexpected(status_ = Corrupt());
  }
  // The streamed dictionary key and any zero-copy packed posting pin this
  // iterator. next() leaves its slices in place if either outlives the current
  // head.
  pin_->value.PinSlice(iterator->value(), nullptr);
  auto value = std::shared_ptr<rocksdb::PinnableSlice>(pin_, &pin_->value);
  auto reader = source_->reader_->decode(
      std::string_view(key.data(), key.size()), std::move(value));
  if (!reader || !*reader) {
    return tl::make_unexpected(status_ = reader ? Corrupt() : reader.error());
  }
  if (positions_) {
    // A shorter key can be split by its NUL-prefixed descendants, and a
    // binary key by its ancestors. Ordinary keys keep the packed reader.
    bool ambiguous = binary || !packed;
    if (!ambiguous) {
      neighbor_->Seek(key);
      if (!neighbor_->Valid()) {
        return tl::make_unexpected(status_ =
                                       neighbor_->status().ok()
                                           ? Corrupt()
                                           : ReadStatus(neighbor_->status()));
      }
      neighbor_->Next();
      if (!neighbor_->status().ok()) {
        return tl::make_unexpected(status_ = ReadStatus(neighbor_->status()));
      }
      ambiguous = neighbor_->Valid() && neighbor_->key().starts_with(key) &&
                  neighbor_->key()[key.size()] == '\0';
    }
    if (ambiguous) {
      reader = RecoverTerm(source_, key, packed, std::move(*reader),
                           positions_.get());
      if (!reader) {
        return tl::make_unexpected(status_ = reader.error());
      }
    }
  }
  // One iterator key, one decoded position key (term + NUL + big-endian row)
  // and one pinned value. decode() bounded the last two before allocation.
  workspace_limit_ =
      std::max(workspace_limit_,
               LegacyHeadWorkspace(key.size(), iterator->value().size()));
  FtsSourceTerm term;
  term.length = key.size();
  term.inline_key = std::string_view(key.data(), key.size());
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
    std::shared_ptr<const FtsDictionaryEntry> key;
    auto reader = OpenCustomFtsTerm(field_, std::move(**entry), &key);
    if (!reader) {
      return tl::make_unexpected(status_ = reader.error());
    }
    FtsSourceTerm term;
    term.length = key->term_size();
    term.inline_key = key->inline_term();
    term.reader = std::move(*reader);
    term.bytes = [key = std::move(key)](uint64_t offset, size_t length) {
      return key->read_term(offset, length);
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
  source->positions_ = field->positions_cf();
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
