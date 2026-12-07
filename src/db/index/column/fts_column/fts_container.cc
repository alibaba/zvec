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

#include "fts_container.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_unpacker.h>
#include "core/utility/utility_params.h"
#include "fts_stream.h"

namespace zvec::fts {
namespace {

constexpr size_t kChecksumPage = 4096;

size_t RoundUp(size_t bytes, size_t alignment) {
  return ((bytes - 1) / alignment + 1) * alignment;
}

std::array<uint8_t, 4> CrcBytes(uint32_t crc) {
  return {static_cast<uint8_t>(crc), static_cast<uint8_t>(crc >> 8),
          static_cast<uint8_t>(crc >> 16), static_cast<uint8_t>(crc >> 24)};
}

size_t PayloadLimit() {
  // IndexPacker uses size_t internally. Reserve the worst allowed outer table,
  // version string, alignment and footer before writing any section bytes.
  const size_t tail = (format::kMaxSections + 3) *
                          (sizeof(core::IndexFormat::SegmentMeta) + 256) +
                      std::strlen(core::IndexVersion::Details()) + 64 +
                      sizeof(core::IndexFormat::MetaFooter);
  return std::numeric_limits<size_t>::max() - tail;
}

Status IoError() {
  return {StatusCode::UNAVAILABLE,
          "FTS container I/O failed or short read/write"};
}

Status Corrupt() {
  return Status::InternalError("FTS container range/checksum is corrupt");
}

Status Exhausted() {
  return {StatusCode::RESOURCE_EXHAUSTED,
          "FTS range workspace budget exceeded"};
}

Status StorageError(int code) {
  if (code == core::IndexError_NoMemory) {
    return Exhausted();
  }
  if (code == core::IndexError_UnpackIndex ||
      code == core::IndexError_InvalidLength) {
    return Corrupt();
  }
  if (code == core::IndexError_Unsupported) {
    return Status::NotSupported("Unsupported FTS storage operation");
  }
  return IoError();
}

}  // namespace

FtsContainerWriter::FtsContainerWriter(
    core::IndexDumper::Pointer dumper, uint32_t granule,
    std::unique_ptr<FtsSpool> spool,
    std::shared_ptr<FtsSpoolWorkspace> workspace)
    : dumper_(std::move(dumper)),
      granule_(granule),
      spool_(std::move(spool)),
      workspace_(std::move(workspace)),
      output_size_(dumper_->size()) {}

FtsContainerWriter::~FtsContainerWriter() = default;

Result<std::unique_ptr<FtsContainerWriter>> FtsContainerWriter::Create(
    core::IndexDumper::Pointer dumper, uint32_t layout_granule,
    std::shared_ptr<FtsSpoolWorkspace> workspace) {
  if (!dumper || !workspace || layout_granule < 1024 ||
      layout_granule > 65536 || (layout_granule & (layout_granule - 1)) != 0) {
    return tl::make_unexpected(
        Status::InvalidArgument("Invalid FTS container writer"));
  }
  if (dumper->size() > PayloadLimit()) {
    return tl::make_unexpected(Exhausted());
  }
  // Header, version string, alignment of the version, payload and table,
  // generated section directory entries and footer. User sections charge
  // their own record and NUL-terminated name before appending them.
  const auto framing =
      dumper->size() + std::strlen(core::IndexVersion::Details()) + 96 +
      sizeof(core::IndexFormat::MetaFooter) +
      3 * sizeof(core::IndexFormat::SegmentMeta) + sizeof("IndexVersion") +
      sizeof("fts.meta") + sizeof("checksums");
  if (!workspace->take(framing)) {
    return tl::make_unexpected(
        Status{StatusCode::RESOURCE_EXHAUSTED,
               "FTS candidate framing exceeds disk budget"});
  }
  auto spool = FtsSpool::Create(workspace);
  if (!spool) {
    return tl::make_unexpected(spool.error());
  }
  return std::unique_ptr<FtsContainerWriter>(
      new FtsContainerWriter(std::move(dumper), layout_granule,
                             std::move(*spool), std::move(workspace)));
}

Status FtsContainerWriter::begin_section(const std::string &name) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || !active_name_.empty()) {
    return Status::FailedPrecondition(
        "FTS writer is finished or section is open");
  }
  if (name.empty() || name == "fts.meta" || name == "checksums" ||
      name == "IndexVersion" || name.find('\0') != std::string::npos) {
    return Status::InvalidArgument("Invalid FTS section name");
  }
  if (name.size() > 256 || sections_.size() >= format::kMaxSections) {
    return Exhausted();
  }
  if (!section_names_.insert(name).second) {
    return Status::InvalidArgument("Duplicate FTS section name");
  }
  active_name_ = name;
  section_length_ = 0;
  first_checksum_ = checksum_count_;
  return Status::OK();
}

Status FtsContainerWriter::checksum_page() {
  const size_t bytes = page_entries_ * sizeof(uint32_t);
  if (checksum_bytes_ > std::numeric_limits<size_t>::max() - bytes) {
    return status_ = Exhausted();
  }
  auto status = spool_->append(
      {reinterpret_cast<const char *>(checksum_page_.data()), bytes});
  if (!status.ok()) {
    return status_ = status;
  }
  directory_crc_ =
      ailego::Crc32c::Hash(checksum_page_.data(), bytes, directory_crc_);
  checksum_bytes_ += bytes;
  page_entries_ = 0;
  return Status::OK();
}

Status FtsContainerWriter::checksum_chunk() {
  const auto digest = CrcBytes(chunk_crc_);
  std::memcpy(checksum_page_.data() + page_entries_ * digest.size(),
              digest.data(), digest.size());
  ++page_entries_;
  ++checksum_count_;
  chunk_size_ = 0;
  chunk_crc_ = 0;
  if (page_entries_ == checksum_page_.size() / sizeof(uint32_t)) {
    return checksum_page();
  }
  return Status::OK();
}

Status FtsContainerWriter::write_bytes(std::string_view bytes) {
  if (bytes.size() > PayloadLimit() - output_size_) {
    return status_ = Exhausted();
  }
  if (!workspace_->take(bytes.size())) {
    return status_ = {StatusCode::RESOURCE_EXHAUSTED,
                      "FTS candidate exceeds disk budget"};
  }
  if (dumper_->write(bytes.data(), bytes.size()) != bytes.size()) {
    return status_ = IoError();
  }
  output_size_ += bytes.size();
  return Status::OK();
}

Status FtsContainerWriter::append(std::string_view bytes) {
  if (!status_.ok()) {
    return status_;
  }
  if (active_name_.empty() || finished_) {
    return Status::FailedPrecondition("FTS writer has no open section");
  }
  if (bytes.size() > std::numeric_limits<size_t>::max() - section_length_) {
    return status_ = Exhausted();
  }
  while (!bytes.empty()) {
    const size_t n = std::min(bytes.size(), granule_ - chunk_size_);
    if (!write_bytes(bytes.substr(0, n)).ok()) {
      return status_;
    }
    chunk_crc_ = ailego::Crc32c::Hash(bytes.data(), n, chunk_crc_);
    chunk_size_ += n;
    section_length_ += n;
    bytes.remove_prefix(n);
    if (chunk_size_ == granule_) {
      status_ = checksum_chunk();
      if (!status_.ok()) {
        return status_;
      }
    }
  }
  return Status::OK();
}

Status FtsContainerWriter::end_section() {
  if (!status_.ok()) {
    return status_;
  }
  if (active_name_.empty() || finished_) {
    return Status::FailedPrecondition("FTS writer has no open section");
  }
  if (chunk_size_ != 0) {
    status_ = checksum_chunk();
    if (!status_.ok()) {
      return status_;
    }
  }
  if (!workspace_->take(sizeof(core::IndexFormat::SegmentMeta) +
                        active_name_.size() + 1)) {
    return status_ = {StatusCode::RESOURCE_EXHAUSTED,
                      "FTS directory exceeds disk budget"};
  }
  if (dumper_->append(active_name_, static_cast<size_t>(section_length_), 0,
                      0) != 0) {
    return status_ = IoError();
  }
  sections_.push_back({active_name_, section_length_, first_checksum_});
  active_name_.clear();
  return Status::OK();
}

Status FtsContainerWriter::finish(const format::Metadata &metadata) {
  if (!status_.ok()) {
    return status_;
  }
  if (finished_ || !active_name_.empty()) {
    return Status::FailedPrecondition(
        "FTS writer is finished or section is open");
  }
  if (!metadata.sections.empty() || metadata.layout_granule != granule_) {
    return Status::InvalidArgument("FTS metadata disagrees with writer");
  }
  // Validate the caller's variable-size metadata before copying it into the
  // bounded candidate. Section descriptors are already limited by this writer.
  const auto checked = format::EncodeMetadata(metadata);
  if (!checked) {
    return checked.error();
  }
  format::Metadata candidate = metadata;
  candidate.sections = sections_;
  const auto encoded = format::EncodeMetadata(candidate);
  if (!encoded) {
    return encoded.error();
  }
  if (page_entries_ != 0) {
    status_ = checksum_page();
    if (!status_.ok()) {
      return status_;
    }
  }
  // A bounded copy buffer, independent of the size of the checksum directory.
  for (uint64_t offset = 0; offset < checksum_bytes_;) {
    const size_t n = static_cast<size_t>(
        std::min<uint64_t>(checksum_bytes_ - offset, 16384));
    auto bytes = spool_->read(offset, n);
    if (!bytes) {
      return status_ = bytes.error();
    }
    if (!write_bytes(*bytes).ok()) {
      return status_;
    }
    offset += n;
  }
  // One CRC protects the complete table; the footer is present even when
  // there are no data chunks.
  const auto trailer = CrcBytes(directory_crc_);
  if (!write_bytes(
           {reinterpret_cast<const char *>(trailer.data()), trailer.size()})
           .ok()) {
    return status_;
  }
  if (dumper_->append("checksums",
                      static_cast<size_t>(checksum_bytes_) + trailer.size(), 0,
                      0) != 0) {
    return status_ = IoError();
  }
  if (!write_bytes(*encoded).ok()) {
    return status_;
  }
  if (dumper_->append("fts.meta", encoded->size(), 0, 0) != 0 ||
      dumper_->close() != 0) {
    return status_ = IoError();
  }
  finished_ = true;
  return Status::OK();
}

struct FtsContainerReader::Lease {
  std::shared_ptr<FtsContainerReader> owner;
  size_t bytes;
  Lease(std::shared_ptr<FtsContainerReader> reader, size_t charge)
      : owner(std::move(reader)), bytes(charge) {}
  ~Lease() {
    owner->budget_->used_.fetch_sub(bytes, std::memory_order_relaxed);
  }
};

FtsReadRange::FtsReadRange(FtsReadRange &&other) noexcept {
  swap(other);
}

FtsReadRange &FtsReadRange::operator=(FtsReadRange &&other) noexcept {
  if (this != &other) {
    FtsReadRange replacement(std::move(other));
    swap(replacement);
    // Destroy old native pins before releasing their budget and file owner.
  }
  return *this;
}

void FtsReadRange::swap(FtsReadRange &other) noexcept {
  using std::swap;
  swap(lease_, other.lease_);
  swap(segment_, other.segment_);
  swap(block_, other.block_);
  swap(length_, other.length_);
  swap(skip_, other.skip_);
}

bool FtsReadBudget::try_acquire(size_t bytes) {
  size_t current = used_.load(std::memory_order_relaxed);
  do {
    if (bytes > limit_ - current) {
      return false;
    }
  } while (!used_.compare_exchange_weak(current, current + bytes,
                                        std::memory_order_relaxed));
  return true;
}

Result<std::shared_ptr<void>> FtsReadBudget::reserve(size_t bytes) try {
  auto owner = shared_from_this();
  if (!try_acquire(bytes)) {
    return tl::make_unexpected(Exhausted());
  }
  return std::shared_ptr<void>(this, [owner = std::move(owner), bytes](void *) {
    owner->used_.fetch_sub(bytes, std::memory_order_relaxed);
  });
} catch (const std::bad_alloc &) {
  // shared_ptr calls its deleter if allocating the control block fails.
  return tl::make_unexpected(Exhausted());
}

Result<std::shared_ptr<FtsContainerReader::Lease>> FtsContainerReader::reserve(
    size_t bytes) try {
  auto lease = std::make_shared<Lease>(shared_from_this(), 0);
  if (!budget_->try_acquire(bytes)) {
    return tl::make_unexpected(Exhausted());
  }
  lease->bytes = bytes;
  return lease;
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Exhausted());
}

Result<FtsContainerReader::Pointer> FtsContainerReader::Open(
    const std::string &path, bool enable_mmap, size_t read_budget,
    std::shared_ptr<void> file_owner) {
  return Open(path, enable_mmap, std::make_shared<FtsReadBudget>(read_budget),
              std::move(file_owner));
}

Result<FtsContainerReader::Pointer> FtsContainerReader::Open(
    const std::string &path, bool enable_mmap,
    std::shared_ptr<FtsReadBudget> read_budget,
    std::shared_ptr<void> file_owner) {
  if (!read_budget) {
    return tl::make_unexpected(
        Status::InvalidArgument("Missing FTS read budget"));
  }
  Pointer reader(new FtsContainerReader());
  reader->file_owner_ = std::move(file_owner);
  reader->budget_ = std::move(read_budget);
  reader->buffer_pool_ = !enable_mmap;
  reader->storage_ = core::IndexFactory::CreateStorage(
      enable_mmap ? "MMapFileReadStorage" : "BufferReadStorage");
  if (!reader->storage_) {
    return tl::make_unexpected(
        Status::NotSupported("FTS storage backend unavailable"));
  }
  ailego::Params params;
  params.set(
      core::READ_STORAGE_UNPACK_LIMITS,
      core::IndexUnpacker::Limits::Packed(format::kMaxSections + 3, 256, 4096));
  if (!enable_mmap) {
    params.set(core::BUFFER_READ_STORAGE_WARMUP_MODE,
               core::BUFFER_READ_STORAGE_WARMUP_NONE);
  }
  const int initialized = reader->storage_->init(params);
  if (initialized != 0) {
    return tl::make_unexpected(StorageError(initialized));
  }
  const int opened = reader->storage_->open(path, false);
  if (opened != 0) {
    return tl::make_unexpected(StorageError(opened));
  }
  const auto meta_section = reader->storage_->get("fts.meta");
  if (!meta_section || !reader->storage_->has("checksums")) {
    return tl::make_unexpected(Corrupt());
  }
  if (meta_section->data_size() > format::kMetadataBudget) {
    return tl::make_unexpected(Exhausted());
  }
  std::string bytes(meta_section->data_size(), '\0');
  if (meta_section->fetch(0, bytes.data(), bytes.size()) != bytes.size()) {
    return tl::make_unexpected(StorageError(meta_section->read_error()));
  }
  auto metadata = format::DecodeMetadata(bytes);
  if (!metadata) {
    return tl::make_unexpected(metadata.error());
  }
  format::Sha256 metadata_hash;
  auto hashed = metadata_hash.update(bytes);
  if (!hashed.ok()) {
    return tl::make_unexpected(hashed);
  }
  reader->metadata_digest_ = metadata_hash.digest();
  reader->metadata_ = std::move(*metadata);
  reader->section_by_name_.reserve(reader->metadata_.sections.size());
  uint64_t checksum_count = 0;
  for (const auto &section : reader->metadata_.sections) {
    if (section.length > std::numeric_limits<size_t>::max()) {
      return tl::make_unexpected(
          Status::NotSupported("FTS section exceeds platform size"));
    }
    const auto physical = reader->storage_->get(section.name);
    if (!physical || physical->data_size() != section.length) {
      return tl::make_unexpected(Corrupt());
    }
    const auto dot = section.name.rfind('.');
    const bool doc_lengths =
        dot != std::string::npos &&
        section.name.compare(dot, std::string::npos, ".doclen") == 0;
    reader->section_by_name_.emplace(
        section.name,
        Section{&section, physical->base_data(),
                physical->data_offset() % ailego::kVectorPageSize,
                doc_lengths && section.length > ailego::kVectorPageSize});
    checksum_count += section.length / reader->metadata_.layout_granule +
                      (section.length % reader->metadata_.layout_granule != 0);
  }
  reader->checksums_ = reader->storage_->get("checksums");
  if (checksum_count > SIZE_MAX / sizeof(uint32_t) - 1) {
    return tl::make_unexpected(
        Status::NotSupported("FTS checksum directory exceeds platform size"));
  }
  if (!reader->checksums_ || reader->checksums_->data_size() !=
                                 (checksum_count + 1) * sizeof(uint32_t)) {
    return tl::make_unexpected(Corrupt());
  }
  return reader;
}

const format::SectionMetadata *FtsContainerReader::find_section(
    std::string_view name) const {
  const auto *view = section_view(name);
  return view ? view->metadata : nullptr;
}

const FtsContainerReader::Section *FtsContainerReader::section_view(
    std::string_view name) const {
  const auto &index =
      scan_base_ ? scan_base_->section_by_name_ : section_by_name_;
  const auto it = index.find(name);
  return it == index.end() ? nullptr : &it->second;
}

size_t FtsContainerReader::Section::page_remaining(uint64_t offset) const {
  const size_t page = ailego::kVectorPageSize;
  return page - (page_offset + offset % page) % page;
}

Status FtsContainerReader::refill_window(const Section &section, size_t offset,
                                         size_t length, FtsReadRange *window) {
  if (section.mapped && !scan_base_) {
    return mapped_window(section, offset, length, window);
  }
  // Fixed-size length records straddle native pages. Refill one cursor-owned
  // allocation for both aligned and straddling reads instead of alternating a
  // borrowed page and a short-lived copy. Verified scans use read() below.
  const size_t page = ailego::kVectorPageSize;
  if (section.copy_doc_lengths && paged_queries() && length <= page) {
    using Block = core::IndexStorage::MemoryBlock;
    if (window->block_.type_ != Block::MBT_HEAP_SCRATCH ||
        !window->block_.can_reuse_scratch(page,
                                          core::kBufferReadCopyAlignment)) {
      *window = {};
      auto lease = reserve(sizeof(FtsReadRange) + page);
      if (lease) {
        try {
          window->block_ =
              Block::AllocateOwned(page, core::kBufferReadCopyAlignment);
          window->segment_ = storage_->get(section.metadata->name);
          if (!window->segment_) {
            *window = {};
            return Corrupt();
          }
          window->lease_ = std::move(*lease);
        } catch (const std::bad_alloc &) {
          // A short cross-page record can still fit the ordinary range budget.
          *window = {};
        }
      }
    }
    if (window->segment_) {
      if (length > section.page_remaining(offset)) {
        // Both pages are already needed. Include the next record without
        // copying a full native page for a sparse access.
        length = std::min<uint64_t>(std::min(page, 2 * length),
                                    section.metadata->length - offset);
      }
      count_range();
      if (window->segment_->fetch(offset, window->block_.data_, length) !=
          length) {
        auto status = StorageError(window->segment_->read_error());
        *window = {};
        return status;
      }
      window->skip_ = 0;
      window->length_ = length;
      return Status::OK();
    }
  }
  if (paged_queries() &&
      window->block_.type_ == core::IndexStorage::MemoryBlock::MBT_BUFFERPOOL &&
      length <= section.page_remaining(offset)) {
    // The same section and one-page charge cover the next pin. Release the
    // old page first. A bypass/copy falls back to a fresh lease next time.
    window->block_.reset();
    auto status = read_segment(offset, length, window);
    if (!status.ok()) {
      *window = {};
      return status;
    }
    window->length_ = length;
    return Status::OK();
  }
  *window = {};
  auto next = read(section.metadata->name, offset, length);
  if (!next) {
    return next.error();
  }
  *window = std::move(*next);
  return Status::OK();
}

Status FtsContainerReader::mapped_window(const Section &section, size_t offset,
                                         size_t length, FtsReadRange *window) {
  if (!window->lease_) {
    auto lease = reserve(sizeof(FtsReadRange));
    if (!lease) {
      return lease.error();
    }
    window->lease_ = std::move(*lease);
  }
  // The lease pins this storage and its mapping. No native page pin or
  // allocation changes when this cursor moves its window within the section.
  window->block_.reset(const_cast<uint8_t *>(section.mapped + offset));
  window->length_ = length;
  count_range();
  return Status::OK();
}

Status FtsContainerReader::read_segment(size_t offset, size_t length,
                                        FtsReadRange *range) {
  count_range();
  // The range releases the block before its segment, including on move.
  if (range->segment_->read_borrowed(offset, range->block_, length) != length ||
      range->block_.data() == nullptr) {
    return StorageError(range->segment_->read_error());
  }
  return Status::OK();
}

struct FtsContainerReader::ChecksumDirectory {
  // Prefix CRCs bind independently fetched pages to the single table CRC.
  // At 4 KiB granularity the index costs one byte per MiB of field data.
  std::shared_ptr<void> lease;
  std::vector<uint32_t> prefixes;
  std::string page;
  size_t page_index{SIZE_MAX};
};

Result<uint32_t> FtsContainerReader::read_checksum(size_t ordinal) try {
  const size_t table_size = checksums_->data_size() - sizeof(uint32_t);
  const size_t page_count =
      table_size / kChecksumPage + (table_size % kChecksumPage != 0);
  const size_t index = ordinal / (kChecksumPage / sizeof(uint32_t));
  std::lock_guard lock(checksum_mutex_);
  auto fetch = [&](size_t offset, void *data, size_t length) {
    return checksums_->fetch(offset, data, length) == length
               ? Status::OK()
               : StorageError(checksums_->read_error());
  };
  if (!checksum_directory_) {
    const size_t page_size = std::min(table_size, kChecksumPage);
    auto lease =
        budget_->reserve((page_count + 1) * sizeof(uint32_t) + page_size);
    if (!lease) {
      return tl::make_unexpected(lease.error());
    }
    auto directory = std::make_shared<ChecksumDirectory>();
    directory->lease = std::move(*lease);
    directory->prefixes.reserve(page_count + 1);
    directory->prefixes.push_back(0);
    directory->page.resize(page_size);
    std::array<char, kChecksumPage> scratch;
    for (size_t page = 0; page < page_count; ++page) {
      const size_t begin = page * kChecksumPage;
      const size_t length = std::min(table_size - begin, kChecksumPage);
      char *dest = page == index ? directory->page.data() : scratch.data();
      auto status = fetch(begin, dest, length);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
      directory->prefixes.push_back(
          ailego::Crc32c::Hash(dest, length, directory->prefixes.back()));
    }
    const auto crc = CrcBytes(directory->prefixes.back());
    std::array<uint8_t, 4> trailer;
    auto status = fetch(table_size, trailer.data(), trailer.size());
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    hashed_bytes_.fetch_add(table_size, std::memory_order_relaxed);
    if (trailer != crc) {
      return tl::make_unexpected(Corrupt());
    }
    directory->page_index = index;
    checksum_directory_ = std::move(directory);
  }
  auto &directory = *checksum_directory_;
  if (table_size == 0) {
    return 0;  // verify_all checked the empty table and its mandatory footer.
  }
  if (directory.page_index != index) {
    const size_t begin = index * kChecksumPage;
    const size_t length = std::min(table_size - begin, kChecksumPage);
    directory.page_index = SIZE_MAX;
    auto status = fetch(begin, directory.page.data(), length);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
    hashed_bytes_.fetch_add(length, std::memory_order_relaxed);
    if (ailego::Crc32c::Hash(directory.page.data(), length,
                             directory.prefixes[index]) !=
        directory.prefixes[index + 1]) {
      return tl::make_unexpected(Corrupt());
    }
    directory.page_index = index;
  }
  // Retain the verified bytes themselves. Remembering a page number would
  // leave a later storage fetch outside the integrity check.
  format::Decoder decoder(
      std::string_view(directory.page)
          .substr((ordinal * sizeof(uint32_t)) % kChecksumPage,
                  sizeof(uint32_t)));
  return decoder.u32();
} catch (const std::bad_alloc &) {
  return tl::make_unexpected(Exhausted());
}

Status FtsContainerReader::verify_chunk(const format::SectionMetadata &meta,
                                        uint64_t chunk,
                                        std::string_view bytes) {
  auto expected = read_checksum(meta.first_checksum + chunk);
  if (!expected) {
    return expected.error();
  }
  hashed_bytes_.fetch_add(bytes.size(), std::memory_order_relaxed);
  if (ailego::Crc32c::Hash(bytes.data(), bytes.size(), 0) != *expected) {
    return Corrupt();
  }
  verified_pages_.fetch_add(1, std::memory_order_relaxed);
  return Status::OK();
}

struct FtsContainerReader::ScanWindows {
  static constexpr size_t kBytes = 32768;
  struct Window {
    std::string name;
    uint64_t size{0}, begin{0};
    std::shared_ptr<FtsReadRange> range;
  };
  std::array<Window, 8> sections;
  std::mutex mutex;
};

FtsContainerReader::Pointer FtsContainerReader::scan_view() {
  if (scan_base_) {
    return scan_base_->scan_view();
  }
  // Leave at least half the shared budget for posting cursors, queries and
  // overlapping ranges. Tight budgets retain only the normal cursor windows.
  // A verified window includes its two partial wire chunks. Buffer storage
  // retains one contiguous copy or one page, while mmap borrows its bytes.
  const size_t granule = metadata_.layout_granule;
  const size_t verified = RoundUp(ScanWindows::kBytes + granule - 1, granule);
  const size_t charge =
      sizeof(FtsReadRange) +
      (buffer_pool_ ? RoundUp(verified, ailego::kVectorPageSize) : 0);
  Pointer view(new FtsContainerReader());
  if (budget_->limit_ / (2 * 16 * 8) >= charge) {
    view->scan_windows_ = std::make_shared<ScanWindows>();
  }
  view->scan_base_ = shared_from_this();
  view->storage_ = storage_;
  view->buffer_pool_ = buffer_pool_;
  return view;
}

Result<FtsReadRange> FtsContainerReader::scan_range(const std::string &section,
                                                    uint64_t offset,
                                                    uint64_t length) {
  constexpr size_t kWindow = ScanWindows::kBytes;
  if (!scan_windows_ || length == 0 || length > kWindow) {
    return scan_base_->read_range(section, offset, length, true);
  }
  std::lock_guard lock(scan_windows_->mutex);
  for (auto &window : scan_windows_->sections) {
    if (window.name.empty()) {
      const auto *found = find_section(section);
      if (!found) {
        return tl::make_unexpected(
            Status::NotFound("Missing FTS scan section"));
      }
      window.name = section;
      window.size = found->length;
    }
    if (window.name != section) {
      continue;
    }
    if (!format::ValidRange(offset, length, window.size)) {
      return tl::make_unexpected(Corrupt());
    }
    if (!window.range || offset < window.begin ||
        !format::ValidRange(offset - window.begin, length,
                            window.range->view().size())) {
      window.range.reset();
      window.begin = offset;
      auto bytes = scan_base_->read_range(
          section, offset, std::min<uint64_t>(kWindow, window.size - offset),
          true);
      if (!bytes) {
        if (bytes.error().code() == StatusCode::RESOURCE_EXHAUSTED) {
          return scan_base_->read_range(section, offset, length, true);
        }
        return tl::make_unexpected(bytes.error());
      }
      window.range = std::make_shared<FtsReadRange>(std::move(*bytes));
    }
    FtsReadRange slice;
    slice.lease_ = window.range;
    slice.length_ = length;
    // The storage API takes void* for a borrowed block, but FtsReadRange
    // only exports a read-only string_view.
    auto *data = const_cast<char *>(window.range->view().data());
    slice.block_ = core::IndexStorage::MemoryBlock::MakeBorrowedView(
        data + (offset - window.begin));
    return slice;
  }
  return scan_base_->read_range(section, offset, length, true);
}

Result<FtsReadRange> FtsContainerReader::read(const std::string &section_name,
                                              uint64_t offset, uint64_t length,
                                              uint64_t adjacent) {
  if (scan_base_) {
    return scan_range(section_name, offset, length);
  }
  return read_range(section_name, offset, length, false, adjacent);
}

Result<FtsReadRange> FtsContainerReader::read_range(
    const std::string &section_name, uint64_t offset, uint64_t length,
    bool verify, uint64_t adjacent) {
  const auto *section = section_view(section_name);
  if (!section) {
    return tl::make_unexpected(Status::NotFound("FTS section not found"));
  }
  const auto *meta = section->metadata;
  if (!format::ValidRange(offset, length, meta->length)) {
    return tl::make_unexpected(
        Status::InvalidArgument("FTS range is outside section"));
  }
  FtsReadRange range;
  if (length == 0) {
    return range;
  }
  if (adjacent && adjacent <= meta->length - offset - length &&
      (section->mapped ||
       length + adjacent <= section->page_remaining(offset))) {
    length += adjacent;
  }
  const auto requested = length;
  const auto granule = metadata_.layout_granule;
  if (verify) {
    // Read whole checksum chunks once. Return a slice of exactly the bytes
    // verified below, using the same storage pin and budget reservation.
    range.skip_ = offset % granule;
    const uint64_t end = offset + length;
    const uint64_t tail = granule - 1 - (end - 1) % granule;
    offset -= range.skip_;
    length += range.skip_ + std::min(tail, meta->length - end);
  }
  if (section->mapped) {
    auto status = mapped_window(*section, offset, length, &range);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  } else {
    range.segment_ = storage_->get(section_name);
    if (!range.segment_) {
      return tl::make_unexpected(Corrupt());
    }
    // mmap borrows a view, even for cross-page ranges. BufferReadStorage
    // returns one page pin when possible, otherwise one contiguous owned copy.
    // The source pages touched by fetch are not retained by that copy.
    const size_t page = ailego::kVectorPageSize;
    if (length > SIZE_MAX - page - sizeof(FtsReadRange)) {
      return tl::make_unexpected(Exhausted());
    }
    size_t data_bytes = 0;
    if (buffer_pool_) {
      if (length <= section->page_remaining(offset)) {
        data_bytes = page;
      } else {
        // Each get() supplies a fresh segment, so this read cannot inherit a
        // larger reusable scratch slot. Large copies use page-rounded mappings.
        data_bytes = RoundUp(length, core::kBufferReadCopyAlignment);
        if (data_bytes >= 2 * page) {
          data_bytes = RoundUp(data_bytes, page);
        }
      }
    }
    auto lease = reserve(sizeof(FtsReadRange) + data_bytes);
    if (!lease) {
      return tl::make_unexpected(lease.error());
    }
    range.lease_ = std::move(*lease);
    auto status = read_segment(static_cast<size_t>(offset),
                               static_cast<size_t>(length), &range);
    if (!status.ok()) {
      return tl::make_unexpected(status);
    }
  }
  range.length_ = static_cast<size_t>(requested);
  if (verify) {
    std::string_view bytes(static_cast<const char *>(range.block_.data()),
                           length);
    uint64_t chunk = offset / granule;
    while (!bytes.empty()) {
      auto part = bytes.substr(0, granule);
      auto status = verify_chunk(*meta, chunk++, part);
      if (!status.ok()) {
        return tl::make_unexpected(status);
      }
      bytes.remove_prefix(part.size());
    }
  }
  return range;
}

Result<FtsReadRange> FtsContainerReader::read_verified_chunk(
    const format::SectionMetadata &section, uint64_t offset) {
  if (scan_base_) {
    return scan_base_->read_verified_chunk(section, offset);
  }
  if (offset >= section.length || offset % metadata_.layout_granule != 0) {
    return tl::make_unexpected(Corrupt());
  }
  return read_range(
      section.name, offset,
      std::min<uint64_t>(metadata_.layout_granule, section.length - offset),
      true);
}

Status FtsContainerReader::verify_all() {
  if (scan_base_) {
    return scan_base_->verify_all();
  }
  {
    // An explicit scrub also checks the directory again, even if the last
    // verified scan left its first group in cache.
    std::lock_guard lock(checksum_mutex_);
    checksum_directory_.reset();
  }
  if (checksums_->data_size() == sizeof(uint32_t)) {
    auto empty = read_checksum(0);
    return empty ? Status::OK() : empty.error();
  }
  for (const auto &section : metadata_.sections) {
    uint64_t offset = 0;
    while (offset < section.length) {
      auto range = read_verified_chunk(section, offset);
      if (!range) {
        return range.error();
      }
      offset += range->view().size();
    }
  }
  return Status::OK();
}

}  // namespace zvec::fts
