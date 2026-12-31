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

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_storage.h>
#include "fts_format.h"

namespace zvec::fts {

class FtsSpool;
class FtsSpoolWorkspace;

// Low-level section writer for a PREPARED container. The caller supplies an
// already-created private dumper and retains responsibility for fsync, unique
// naming, publication and cleanup. This never commits a database version.
class FtsContainerWriter {
 public:
  static Result<std::unique_ptr<FtsContainerWriter>> Create(
      core::IndexDumper::Pointer dumper, uint32_t layout_granule,
      std::shared_ptr<FtsSpoolWorkspace> workspace, bool defer_close = false);
  ~FtsContainerWriter();
  FtsContainerWriter(const FtsContainerWriter &) = delete;
  FtsContainerWriter &operator=(const FtsContainerWriter &) = delete;

  Status begin_section(const std::string &name);
  Status append(std::string_view bytes);
  Status end_section();
  // sections must be empty; the writer supplies lengths/checksum references.
  Status finish(const format::Metadata &metadata);
  bool finished() const {
    return finished_;
  }
  ailego::File take_file() {
    return std::move(released_file_);
  }
  const std::shared_ptr<FtsSpoolWorkspace> &workspace() const {
    return workspace_;
  }

 private:
  FtsContainerWriter(core::IndexDumper::Pointer dumper, uint32_t granule,
                     std::unique_ptr<FtsSpool> spool,
                     std::shared_ptr<FtsSpoolWorkspace> workspace,
                     bool defer_close);
  Status checksum_chunk();
  Status checksum_page();
  Status write_bytes(std::string_view bytes);

  core::IndexDumper::Pointer dumper_;
  uint32_t granule_;
  std::unique_ptr<FtsSpool> spool_;
  std::shared_ptr<FtsSpoolWorkspace> workspace_;
  uint64_t output_size_{0};
  std::vector<format::SectionMetadata> sections_;
  std::unordered_set<std::string> section_names_;
  std::string active_name_;
  uint64_t section_length_{0};
  uint64_t checksum_count_{0};
  uint64_t checksum_bytes_{0};
  uint64_t first_checksum_{0};
  uint32_t chunk_crc_{0};
  size_t chunk_size_{0};
  uint32_t directory_crc_{0};
  std::array<uint8_t, 4096> checksum_page_{};
  size_t page_entries_{0};
  bool defer_close_{false};
  ailego::File released_file_;
  bool finished_{false};
  Status status_;
};

class FtsContainerReader;

// Shared by every generation of one writing index, including retired files
// that are still pinned. Acquisition never waits while holding a query lock.
class FtsReadBudget : public std::enable_shared_from_this<FtsReadBudget> {
 public:
  explicit FtsReadBudget(size_t bytes) : limit_(bytes) {}
  Result<std::shared_ptr<void>> reserve(size_t bytes);

 private:
  friend class FtsContainerReader;
  bool try_acquire(size_t bytes);
  const size_t limit_;
  std::atomic<size_t> used_{0};
};

// A range pins its file owner as well as the native storage's data handle.
// Reuse view() while this handle lives; no storage close is exposed to callers.
class FtsReadRange {
 public:
  FtsReadRange() = default;
  FtsReadRange(FtsReadRange &&other) noexcept;
  FtsReadRange &operator=(FtsReadRange &&other) noexcept;
  FtsReadRange(const FtsReadRange &) = delete;
  FtsReadRange &operator=(const FtsReadRange &) = delete;
  std::string_view view() const {
    if (length_ == 0) {
      return {};
    }
    return {static_cast<const char *>(block_.data()) + skip_, length_};
  }

 private:
  friend class FtsContainerReader;
  void swap(FtsReadRange &other) noexcept;
  std::shared_ptr<void> lease_;
  core::IndexStorage::Segment::Pointer segment_;
  core::IndexStorage::MemoryBlock block_;
  size_t length_{0};
  size_t skip_{0};
};

class FtsContainerReader
    : public std::enable_shared_from_this<FtsContainerReader> {
 public:
  using Pointer = std::shared_ptr<FtsContainerReader>;
  // enable_mmap must come from the persisted DB configuration at integration.
  // read_budget bounds concurrent range leases, separate from the global pool
  // and the fixed metadata budget. Insufficient budget is an explicit error.
  // file_owner pins generation retirement; it is released after native
  // storage handles, including when only a query's range remains alive.
  static Result<Pointer> Open(const std::string &path, bool enable_mmap,
                              size_t read_budget = 1024 * 1024,
                              std::shared_ptr<void> file_owner = {});
  static Result<Pointer> Open(const std::string &path, bool enable_mmap,
                              std::shared_ptr<FtsReadBudget> read_budget,
                              std::shared_ptr<void> file_owner);
  // A single-field merge scans each of eight sections in dictionary order.
  // Authenticate every checksum chunk used by the rewrite. Where the budget
  // permits, reuse one charged window per section across term cursors.
  // The windows die with this scan and never enter the query-facing reader.
  Pointer scan_view();
  bool is_scan_view() const {
    return scan_base_ != nullptr;
  }
  bool paged_queries() const {
    return buffer_pool_ && !scan_base_;
  }
  const format::Metadata &metadata() const {
    return scan_base_ ? scan_base_->metadata_ : metadata_;
  }
  const format::SectionMetadata *find_section(std::string_view name) const;
  // Digest of exact persisted metadata, including unknown optional records.
  const format::Digest &metadata_digest() const {
    return scan_base_ ? scan_base_->metadata_digest_ : metadata_digest_;
  }
  // An ordinary query may also receive the adjacent suffix when the entire
  // range shares one page pin or mapping. Verified scans return only length.
  Result<FtsReadRange> read(const std::string &section, uint64_t offset,
                            uint64_t length, uint64_t adjacent = 0);
  // Read and authenticate one complete source chunk before copying it.
  Result<FtsReadRange> read_verified_chunk(
      const format::SectionMetadata &section, uint64_t offset);
  // Full diagnostic scan. Normal query reads do not hash posting data.
  Status verify_all();

  struct ReadStats {
    uint64_t range_reads;
    uint64_t verified_pages;
    uint64_t hashed_bytes;
  };
  // Enable range counting from this sample onward. Normal query windows avoid
  // updating a shared counter. Checksum work is always counted.
  ReadStats start_read_stats() {
    if (scan_base_) {
      return scan_base_->start_read_stats();
    }
    count_ranges_.store(true, std::memory_order_relaxed);
    return read_stats();
  }
  ReadStats read_stats() const {
    if (scan_base_) {
      return scan_base_->read_stats();
    }
    return {range_reads_.load(std::memory_order_relaxed),
            verified_pages_.load(std::memory_order_relaxed),
            hashed_bytes_.load(std::memory_order_relaxed)};
  }
  bool counting_ranges() const {
    return scan_base_ ? scan_base_->counting_ranges()
                      : count_ranges_.load(std::memory_order_relaxed);
  }

 private:
  friend class FtsSectionWindow;
  struct Section {
    size_t page_remaining(uint64_t offset) const;
    const format::SectionMetadata *metadata;
    // MMapFileReadStorage owns the complete immutable mapping until close.
    const uint8_t *mapped;
    size_t page_offset;
  };
  const Section *section_view(std::string_view name) const;
  Status refill_window(const Section &section, size_t offset, size_t length,
                       FtsReadRange *window);
  Status mapped_window(const Section &section, size_t offset, size_t length,
                       FtsReadRange *window);
  Status read_segment(size_t offset, size_t length, FtsReadRange *range);
  void count_range() {
    if (count_ranges_.load(std::memory_order_relaxed)) {
      range_reads_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  struct Lease;
  FtsContainerReader() = default;
  Result<std::shared_ptr<Lease>> reserve(size_t bytes);
  Status verify_chunk(const format::SectionMetadata &meta, uint64_t chunk,
                      std::string_view bytes);
  Result<FtsReadRange> read_range(const std::string &section, uint64_t offset,
                                  uint64_t length, bool verify,
                                  uint64_t adjacent = 0);
  Result<FtsReadRange> scan_range(const std::string &section, uint64_t offset,
                                  uint64_t length);
  struct ScanWindows;
  Pointer scan_base_;
  std::shared_ptr<ScanWindows> scan_windows_;

  // Declaration order is intentional: storage must close before retirement.
  std::shared_ptr<void> file_owner_;
  core::IndexStorage::Pointer storage_;
  core::IndexStorage::Segment::Pointer checksums_;
  struct ChecksumDirectory;
  Result<uint32_t> read_checksum(size_t ordinal);
  std::mutex checksum_mutex_;
  std::shared_ptr<ChecksumDirectory> checksum_directory_;
  format::Metadata metadata_;
  // Both names and values borrow immutable records from metadata_.sections.
  std::unordered_map<std::string_view, Section> section_by_name_;
  std::shared_ptr<FtsReadBudget> budget_;
  format::Digest metadata_digest_{};
  std::atomic<bool> count_ranges_{false};
  std::atomic<uint64_t> range_reads_{0};
  std::atomic<uint64_t> verified_pages_{0};
  std::atomic<uint64_t> hashed_bytes_{0};
  bool buffer_pool_{false};
};

}  // namespace zvec::fts
