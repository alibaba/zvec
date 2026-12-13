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

#include "fts_dictionary.h"
#include <algorithm>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "fts_stream.h"
#include "fts_types.h"

namespace zvec::fts {
namespace {

constexpr size_t kIndexHeader = 32;
constexpr size_t kIndexRecord = 32;
constexpr size_t kIndexPageRecords = 128;
constexpr size_t kChunk = format::kDictionaryBlockBytes;
constexpr std::string_view kIndexMagic = "ZVFTDI03";

// Unsigned, big-endian and zero-padded. Unequal prefixes order the full byte
// strings. Equal prefixes (including trailing NULs) need an exact comparison.
uint64_t FencePrefix(std::string_view term) {
  uint64_t value = 0;
  for (size_t i = 0; i < std::min(sizeof(value), term.size()); ++i) {
    value |= static_cast<uint64_t>(static_cast<uint8_t>(term[i]))
             << (56 - 8 * i);
  }
  return std::max(value, uint64_t{1});
}

Status Corrupt() {
  return Status::InternalError("Malformed FTS dictionary directory/reference");
}

Status Exhausted() {
  return {StatusCode::RESOURCE_EXHAUSTED,
          "FTS dictionary workspace/platform limit exceeded"};
}

Status NotFound() {
  return Status::NotFound("FTS dictionary term/ordinal not found");
}

}  // namespace

FtsDictionaryWriter::FtsDictionaryWriter() = default;
FtsDictionaryWriter::~FtsDictionaryWriter() = default;

Result<std::unique_ptr<FtsDictionaryWriter>> FtsDictionaryWriter::Create(
    const std::shared_ptr<FtsSpoolWorkspace> &workspace) {
  std::unique_ptr<FtsDictionaryWriter> writer(new FtsDictionaryWriter);
  for (auto *section : {&writer->terms_, &writer->index_}) {
    auto spool = FtsSpool::Create(workspace);
    if (!spool) {
      return tl::make_unexpected(spool.error());
    }
    *section = std::move(*spool);
  }
  return writer;
}

void FtsDictionaryWriter::append_metadata(std::string_view encoded) {
  static_assert(format::kDictionaryBlockTerms * format::kMaxTermMetadataBytes <=
                UINT16_MAX);
  metadata_values_.append(encoded);
  const auto end = metadata_values_.size();
  metadata_ends_.push_back(static_cast<char>(end & 255));
  metadata_ends_.push_back(static_cast<char>(end >> 8));
}

Status FtsDictionaryWriter::write_block(const format::DictionaryBlock &block) {
  auto encoded = format::EncodeDictionary(block);
  if (!encoded) {
    return encoded.error();
  }
  std::string index;
  format::AppendU64(block.first_ordinal, &index);
  format::AppendU32(static_cast<uint32_t>(block.terms.size()), &index);
  format::AppendU32(metadata_ends_.size() + metadata_values_.size(), &index);
  format::AppendU64(terms_->size(), &index);
  format::AppendU64(encoded->size(), &index);
  auto status = terms_->append(*encoded);
  if (status.ok()) {
    status = terms_->append(metadata_ends_);
  }
  if (status.ok()) {
    status = terms_->append(metadata_values_);
  }
  if (status.ok()) {
    status = index_->append(index);
    metadata_ends_.clear();
    metadata_values_.clear();
  }
  if (status.ok()) {
    ++blocks_;
  }
  return status;
}

Status FtsDictionaryWriter::flush_block() {
  if (pending_.terms.empty()) {
    return Status::OK();
  }
  auto status = write_block(pending_);
  if (status.ok()) {
    pending_ = {};
    pending_bytes_ = format::kDictionaryHeaderBytes;
  }
  return status;
}

Status FtsDictionaryWriter::add(std::string_view term,
                                const format::TermMetadata &metadata) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_) {
    return Status::FailedPrecondition("FTS dictionary writer is finished");
  }
  if (term.size() > kMaxTokenBytes) {
    return Status::InvalidArgument("FTS term exceeds maximum supported length");
  }
  if (count_ >=
      static_cast<uint64_t>(INT64_MAX) / format::kMaxTermMetadataBytes) {
    return Exhausted();
  }
  auto encoded_meta = format::EncodeTermMetadata(metadata);
  if (!encoded_meta) {
    return encoded_meta.error();
  }
  if (count_ != 0 && format::CompareTerms(previous_, term) >= 0) {
    return Status::InvalidArgument("FTS terms must be strictly sorted");
  }
  const size_t first_bytes = format::DictionaryEntryBytes({}, term);
  size_t bytes = pending_.terms.empty() ? first_bytes
                                        : format::DictionaryEntryBytes(
                                              pending_.terms.back(), term);
  if (pending_.terms.size() == format::kDictionaryBlockTerms ||
      bytes > kChunk - pending_bytes_) {
    status_ = flush_block();
    if (!status_.ok()) {
      return status_;
    }
    bytes = first_bytes;
  }
  if (pending_.terms.empty()) {
    pending_.first_ordinal = count_;
  }
  append_metadata(*encoded_meta);
  pending_.terms.emplace_back(term);
  pending_bytes_ += bytes;
  previous_.assign(term);
  ++count_;
  return status_;
}

Result<uint64_t> FtsDictionaryWriter::finish(FtsContainerWriter *container,
                                             uint32_t field_ordinal) {
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  if (finished_ || !container || field_ordinal >= format::kMaxFields) {
    return tl::make_unexpected(
        Status::FailedPrecondition("Invalid FTS dictionary finish"));
  }
  status_ = flush_block();
  std::string header(kIndexMagic);
  format::AppendU32(1, &header);
  format::AppendU32(kIndexRecord, &header);
  format::AppendU64(blocks_, &header);
  format::AppendU64(count_, &header);
  const auto prefix = "field." + std::to_string(field_ordinal) + ".";
  if (status_.ok()) {
    status_ = terms_->copy_to(container, prefix + "terms");
  }
  if (status_.ok()) {
    status_ = index_->copy_to(container, prefix + "term_index", header);
  }
  if (!status_.ok()) {
    return tl::make_unexpected(status_);
  }
  finished_ = true;
  return count_;
}

struct FtsDictionaryReader::Record {
  uint64_t first{0};
  uint32_t count{0}, metadata_bytes{0};
  format::ByteRange bytes;
};

FtsDictionaryReader::~FtsDictionaryReader() {
  if (fence_bytes_) {
    fence_prefixes_.reset();
    ailego::MemoryLimitPool::get_instance().release_metadata(fence_bytes_);
  }
}

Result<FtsDictionaryReader::Pointer> FtsDictionaryReader::Open(
    FtsContainerReader::Pointer container, uint32_t field_ordinal) {
  if (!container || field_ordinal >= container->metadata().fields.size()) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS dictionary field"));
  }
  Pointer reader(new FtsDictionaryReader);
  reader->container_ = std::move(container);
  reader->field_ = field_ordinal;
  const auto prefix = "field." + std::to_string(field_ordinal) + ".";
  reader->count_ =
      reader->container_->metadata().fields[field_ordinal].term_count;
  reader->terms_ = reader->container_->find_section(prefix + "terms");
  reader->index_ = reader->container_->find_section(prefix + "term_index");
  if (!reader->terms_ || !reader->index_ ||
      reader->index_->length < kIndexHeader) {
    return tl::make_unexpected(Corrupt());
  }
  const char *const posting_sections[] = {"postings", "skips", "positions",
                                          "position_index"};
  for (size_t i = 0; i < reader->posting_section_lengths_.size(); ++i) {
    const auto *section =
        reader->container_->find_section(prefix + posting_sections[i]);
    reader->posting_section_lengths_[i] = section ? section->length : 0;
  }
  auto header = reader->container_->read(reader->index_->name, 0, kIndexHeader);
  if (!header) {
    return tl::make_unexpected(header.error());
  }
  format::Decoder decoder(header->view());
  if (decoder.take(8) != kIndexMagic) {
    return tl::make_unexpected(Corrupt());
  }
  if (decoder.u32() != 1 || decoder.u32() != kIndexRecord) {
    return tl::make_unexpected(
        Status::NotSupported("Unknown FTS dictionary index format"));
  }
  reader->blocks_ = decoder.u64();
  if (decoder.u64() != reader->count_ || !decoder.done() ||
      reader->blocks_ > (UINT64_MAX - kIndexHeader) / kIndexRecord ||
      reader->blocks_ > reader->count_ ||
      (reader->blocks_ == 0 &&
       (reader->count_ != 0 || reader->terms_->length != 0)) ||
      (reader->count_ != 0 && reader->blocks_ == 0) ||
      reader->index_->length != kIndexHeader + reader->blocks_ * kIndexRecord) {
    return tl::make_unexpected(Corrupt());
  }
  if (!reader->container_->is_scan_view() && reader->blocks_ > 1) {
    auto &pool = ailego::MemoryLimitPool::get_instance();
    using Slot = std::atomic<uint64_t>;
    const size_t limit = std::min<size_t>(65536, pool.capacity() / 64);
    if (limit >= sizeof(Slot)) {
      uint64_t slots = reader->blocks_;
      while (slots > limit / sizeof(Slot)) {
        slots = (slots + 1) / 2;
        reader->fence_stride_ *= 2;
      }
      const size_t bytes = static_cast<size_t>(slots) * sizeof(Slot);
      if (pool.try_charge_metadata(bytes)) {
        reader->fence_prefixes_.reset(new (std::nothrow) Slot[slots]);
        if (reader->fence_prefixes_) {
          for (size_t i = 0; i < slots; ++i) {
            std::atomic_init(&reader->fence_prefixes_[i], uint64_t{0});
          }
          reader->fence_bytes_ = bytes;
        } else {
          pool.release_metadata(bytes);
        }
      }
    }
  }
  return reader;
}

Result<FtsDictionaryReader::Record> FtsDictionaryReader::record(
    uint64_t block, IndexPage *page) {
  if (block >= blocks_) {
    return tl::make_unexpected(Corrupt());
  }
  const uint64_t first = block / kIndexPageRecords * kIndexPageRecords;
  if (page->first != first) {
    page->bytes = {};
    auto range = container_->read(
        index_->name, kIndexHeader + first * kIndexRecord,
        std::min<uint64_t>(kIndexPageRecords, blocks_ - first) * kIndexRecord);
    if (!range) {
      return tl::make_unexpected(range.error());
    }
    page->bytes = std::move(*range);
    page->first = first;
  }
  const auto offset = static_cast<size_t>(block - first) * kIndexRecord;
  format::Decoder decoder(page->bytes.view().substr(offset, kIndexRecord));
  Record result;
  result.first = decoder.u64();
  result.count = decoder.u32();
  result.metadata_bytes = decoder.u32();
  result.bytes.offset = decoder.u64();
  result.bytes.length = decoder.u64();
  if (!decoder.done() || result.count == 0 ||
      result.count > format::kDictionaryBlockTerms ||
      !format::ValidRange(result.first, result.count, count_) ||
      result.bytes.length < 16 || result.bytes.length > kChunk ||
      result.metadata_bytes < result.count * 3 ||
      result.metadata_bytes >
          result.count * (format::kMaxTermMetadataBytes + 2) ||
      !format::ValidRange(result.bytes.offset,
                          result.bytes.length + result.metadata_bytes,
                          terms_->length) ||
      (block == 0 && result.first != 0) ||
      (block == blocks_ - 1 && result.first + result.count != count_)) {
    return tl::make_unexpected(Corrupt());
  }
  return result;
}

Result<format::DictionaryBlock> FtsDictionaryReader::block(
    const Record &record) {
  auto bytes =
      container_->read(terms_->name, record.bytes.offset, record.bytes.length);
  if (!bytes) {
    return tl::make_unexpected(bytes.error());
  }
  auto decoded = format::DecodeDictionary(bytes->view());
  if (!decoded) {
    return tl::make_unexpected(decoded.error());
  }
  if (decoded->first_ordinal != record.first ||
      decoded->terms.size() != record.count) {
    return tl::make_unexpected(Corrupt());
  }
  return decoded;
}

Result<FtsReadRange> FtsDictionaryReader::metadata_block(const Record &record) {
  return container_->read(terms_->name,
                          record.bytes.offset + record.bytes.length,
                          record.metadata_bytes);
}

Result<std::optional<FtsDictionaryEntry>> FtsDictionaryReader::select(
    const Record &record, format::DictionaryTarget target, bool with_metadata) {
  auto leaf =
      container_->read(terms_->name, record.bytes.offset, record.bytes.length,
                       with_metadata ? record.metadata_bytes : 0);
  if (!leaf) {
    return tl::make_unexpected(leaf.error());
  }
  auto selected = format::SelectDictionaryTerm(
      leaf->view().substr(0, record.bytes.length), target);
  if (!selected) {
    return tl::make_unexpected(selected.error());
  }
  if (selected->first_ordinal != record.first ||
      selected->count != record.count) {
    return tl::make_unexpected(Corrupt());
  }
  if (selected->index == selected->count) {
    return std::optional<FtsDictionaryEntry>{};
  }
  FtsDictionaryEntry result;
  result.owner_ = shared_from_this();
  result.ordinal_ = record.first + selected->index;
  result.term_ = std::move(selected->term);
  if (with_metadata) {
    auto bytes = leaf->view();
    if (bytes.size() > record.bytes.length) {
      bytes.remove_prefix(record.bytes.length);
    } else {
      *leaf = {};
      leaf = metadata_block(record);
      if (!leaf) {
        return tl::make_unexpected(leaf.error());
      }
      bytes = leaf->view();
    }
    auto metadata = decode_metadata(selected->index, record.count, bytes);
    if (!metadata) {
      return tl::make_unexpected(metadata.error());
    }
    result.metadata_ = *metadata;
  }
  return std::optional<FtsDictionaryEntry>{std::move(result)};
}

Result<FtsDictionaryEntry> FtsDictionaryReader::entry(
    const format::DictionaryBlock &block, size_t index,
    std::string_view bytes) {
  FtsDictionaryEntry result;
  result.owner_ = shared_from_this();
  result.ordinal_ = block.first_ordinal + index;
  result.term_ = block.terms[index];
  auto metadata = decode_metadata(index, block.terms.size(), bytes);
  if (!metadata) {
    return tl::make_unexpected(metadata.error());
  }
  result.metadata_ = *metadata;
  return result;
}

Result<format::TermMetadata> FtsDictionaryReader::decode_metadata(
    size_t index, size_t count, std::string_view bytes) const {
  const auto end_at = [&](size_t i) -> size_t {
    return static_cast<uint8_t>(bytes[2 * i]) |
           (static_cast<uint8_t>(bytes[2 * i + 1]) << 8);
  };
  const size_t payload = bytes.size() - 2 * count;
  const size_t begin = index == 0 ? 0 : end_at(index - 1);
  const size_t end = end_at(index);
  if (end_at(count - 1) != payload || begin >= end || end > payload) {
    return tl::make_unexpected(Corrupt());
  }
  auto metadata =
      format::DecodeTermMetadata(bytes.substr(2 * count + begin, end - begin));
  if (!metadata) {
    return tl::make_unexpected(metadata.error());
  }
  auto status = validate_metadata(*metadata);
  if (!status.ok()) {
    return tl::make_unexpected(status);
  }
  return metadata;
}

Status FtsDictionaryReader::validate_metadata(
    const format::TermMetadata &term) const {
  if (term.document_frequency > container_->metadata().row_count ||
      (term.posting_tag == format::PostingTag::kInline &&
       term.inline_doc >= container_->metadata().row_count)) {
    return Corrupt();
  }
  const format::ByteRange ranges[] = {term.postings, term.skips, term.positions,
                                      format::PositionCheckpointRange(term)};
  for (size_t i = 0; i < posting_section_lengths_.size(); ++i) {
    const auto &range = ranges[i];
    if (range.length != 0 && !format::ValidRange(range.offset, range.length,
                                                 posting_section_lengths_[i])) {
      return Corrupt();
    }
  }
  return Status::OK();
}

Result<std::optional<FtsDictionaryEntry>> FtsDictionaryReader::next(
    Scan *scan) {
  if (scan->remaining_ == 0) {
    if (scan->leaf_ == blocks_) {
      if (scan->ordinal_ != count_) {
        return tl::make_unexpected(Corrupt());
      }
      scan->directory_ = {};
      scan->term_meta_ = {};
      scan->block_ = {};
      return std::optional<FtsDictionaryEntry>{};
    }
    scan->term_meta_ = {};
    scan->block_ = {};
    auto leaf = record(scan->leaf_, &scan->directory_);
    if (!leaf || leaf->first != scan->ordinal_) {
      return tl::make_unexpected(leaf ? Corrupt() : leaf.error());
    }
    auto decoded = block(*leaf);
    if (!decoded) {
      return tl::make_unexpected(decoded.error());
    }
    auto bytes = metadata_block(*leaf);
    if (!bytes) {
      return tl::make_unexpected(bytes.error());
    }
    scan->term_meta_ = std::move(*bytes);
    scan->block_ = std::move(*decoded);
    scan->remaining_ = leaf->count;
    ++scan->leaf_;
  }
  const size_t index = scan->ordinal_ - scan->block_.first_ordinal;
  auto result = entry(scan->block_, index, scan->term_meta_.view());
  if (!result) {
    return tl::make_unexpected(result.error());
  }
  ++scan->ordinal_;
  --scan->remaining_;
  return std::optional<FtsDictionaryEntry>{std::move(*result)};
}

Result<FtsDictionaryEntry> FtsDictionaryReader::at(uint64_t ordinal) {
  if (ordinal >= count_) {
    return tl::make_unexpected(NotFound());
  }
  IndexPage page;
  uint64_t lo = 0;
  uint64_t hi = blocks_;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    auto found = record(mid, &page);
    if (!found) {
      return tl::make_unexpected(found.error());
    }
    if (found->first <= ordinal) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo == 0) {
    return tl::make_unexpected(Corrupt());
  }
  auto found = record(lo - 1, &page);
  if (!found) {
    return tl::make_unexpected(found.error());
  }
  if (ordinal < found->first || ordinal - found->first >= found->count) {
    return tl::make_unexpected(Corrupt());
  }
  page.bytes = {};
  auto result =
      select(*found, static_cast<size_t>(ordinal - found->first), true);
  if (!result || !*result) {
    return tl::make_unexpected(result ? Corrupt() : result.error());
  }
  return std::move(**result);
}

Result<int> FtsDictionaryReader::compare_fence(uint64_t block, IndexPage *page,
                                               std::string_view term,
                                               uint64_t prefix) {
  std::atomic<uint64_t> *slot = nullptr;
  if (fence_prefixes_ && block % fence_stride_ == 0) {
    slot = &fence_prefixes_[block / fence_stride_];
    const uint64_t cached = slot->load(std::memory_order_relaxed);
    if (cached != 0) {
      if (cached != prefix) {
        return cached < prefix ? -1 : 1;
      }
      slot = nullptr;
    }
  }
  auto found = record(block, page);
  if (!found) {
    return tl::make_unexpected(found.error());
  }
  auto first = select(*found, size_t{0}, false);
  if (!first || !*first) {
    return tl::make_unexpected(first ? Corrupt() : first.error());
  }
  const auto &entry = **first;
  if (slot) {
    slot->store(FencePrefix(entry.term_), std::memory_order_relaxed);
  }
  return format::CompareTerms(entry.term_, term);
}

Result<FtsDictionaryEntry> FtsDictionaryReader::seek_ge(std::string_view term) {
  if (blocks_ == 0) {
    return tl::make_unexpected(NotFound());
  }
  IndexPage page;
  const uint64_t prefix = FencePrefix(term);
  uint64_t lo = 1;
  uint64_t hi = blocks_;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    auto compared = compare_fence(mid, &page, term, prefix);
    if (!compared) {
      return tl::make_unexpected(compared.error());
    }
    if (*compared <= 0) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  auto found = record(lo - 1, &page);
  if (!found) {
    return tl::make_unexpected(found.error());
  }
  page.bytes = {};
  auto result = select(*found, term, true);
  if (!result) {
    return tl::make_unexpected(result.error());
  }
  if (*result) {
    return std::move(**result);
  }
  return at(found->first + found->count);
}

Result<FtsDictionaryEntry> FtsDictionaryReader::seek(std::string_view term) {
  auto found = seek_ge(term);
  if (!found) {
    return found;
  }
  if (format::CompareTerms(found->term_, term) != 0) {
    return tl::make_unexpected(NotFound());
  }
  return found;
}

Status FtsDictionaryReader::verify() {
  IndexPage page;
  std::string previous;
  bool have_previous = false;
  uint64_t ordinal = 0, end = 0;
  for (uint64_t i = 0; i < blocks_; ++i) {
    auto found = record(i, &page);
    if (!found) {
      return found.error();
    }
    auto decoded = block(*found);
    if (!decoded) {
      return decoded.error();
    }
    if (found->first != ordinal || found->bytes.offset != end) {
      return Corrupt();
    }
    end = found->bytes.offset + found->bytes.length + found->metadata_bytes;
    auto metadata = metadata_block(*found);
    if (!metadata) {
      return metadata.error();
    }
    for (size_t j = 0; j < found->count; ++j) {
      auto current = entry(*decoded, j, metadata->view());
      if (!current) {
        return current.error();
      }
      if (have_previous &&
          format::CompareTerms(previous, current->term_) >= 0) {
        return Corrupt();
      }
      previous = current->term_;
      have_previous = true;
      ++ordinal;
    }
  }
  if (ordinal != count_ || end != terms_->length) {
    return Corrupt();
  }
  return Status::OK();
}

}  // namespace zvec::fts
