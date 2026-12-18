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

#include <algorithm>
#include "fts_container.h"

namespace zvec::fts {

class FtsTempDirectory;

// Successful logical stdio calls on the private section spools. The peak
// includes the candidate container and its reserved framing in the same job.
struct FtsSpoolStats {
  uint64_t read_bytes{0}, written_bytes{0}, peak_reserved_bytes{0};

  void add(const FtsSpoolStats &job) {
    read_bytes += job.read_bytes;
    written_bytes += job.written_bytes;
    peak_reserved_bytes =
        std::max(peak_reserved_bytes, job.peak_reserved_bytes);
  }
};

// One encoding job owns a private directory and a slice of the collection
// disk budget. The last workspace owner releases the directory and its files.
class FtsSpoolWorkspace {
 public:
  static Result<std::shared_ptr<FtsSpoolWorkspace>> Create(
      const std::string &parent, uint64_t bytes, uint32_t files,
      size_t memory_bytes = 16u << 20);
  const std::string &directory() const;
  static Result<uint64_t> AvailableBytes(const std::string &directory);
  const FtsSpoolStats &stats() const {
    return stats_;
  }

 private:
  FtsSpoolWorkspace(std::shared_ptr<FtsTempDirectory> directory, uint64_t bytes,
                    uint32_t files, size_t memory_bytes)
      : owner_(std::move(directory)),
        limit_(bytes),
        bytes_left_(bytes),
        files_left_(files),
        memory_left_(memory_bytes) {}
  friend class FtsSpool;
  friend class FtsContainerWriter;
  bool take(uint64_t bytes) {
    if (bytes > bytes_left_) {
      return false;
    }
    bytes_left_ -= bytes;
    stats_.peak_reserved_bytes =
        std::max(stats_.peak_reserved_bytes, limit_ - bytes_left_);
    return true;
  }
  std::shared_ptr<FtsTempDirectory> owner_;
  const uint64_t limit_;
  FtsSpoolStats stats_;
  uint64_t bytes_left_;
  uint32_t files_left_;
  // All streams in one job share this allowance, including growth overlap.
  size_t memory_left_;
  uint64_t next_file_{0};
  std::array<FtsSpool *, 16> open_streams_{};
};

// Private candidate workspace. All offsets are checked before platform casts;
// temporary bytes are never a committed database file. I/O failure is sticky.
class FtsSpool {
 public:
  static Result<std::unique_ptr<FtsSpool>> Create(
      const std::shared_ptr<FtsSpoolWorkspace> &workspace);
  ~FtsSpool();
  FtsSpool(const FtsSpool &) = delete;
  FtsSpool &operator=(const FtsSpool &) = delete;
  uint64_t size() const {
    return size_;
  }
  // Reserve a block-aligned prefix in an empty reusable stream. Keep at
  // least 15/16 of the available staging memory for other streams.
  size_t reserve_reusable_prefix(size_t block_bytes, uint64_t blocks);
  Status append(std::string_view bytes);
  Status overwrite(uint64_t offset, std::string_view bytes);
  Result<std::string> read(uint64_t offset, size_t length);
  Status append_to(FtsContainerWriter *container);
  Status copy_to(FtsContainerWriter *container, const std::string &section,
                 std::string_view header = {});

 private:
  explicit FtsSpool(std::shared_ptr<FtsSpoolWorkspace> workspace)
      : workspace_(std::move(workspace)) {}
  Status spill();
  Status open_backing(bool create);
  bool reserve_memory(uint64_t required);
  std::unique_ptr<char[]> memory_;
  size_t capacity_{0};
  Status seek(uint64_t offset, bool writing);
  std::FILE *file_{nullptr};
  std::shared_ptr<FtsSpoolWorkspace> workspace_;
  std::string path_;
  uint64_t charged_{0};
  uint64_t size_{0};
  uint64_t position_{0};
  bool writing_{true};
  Status status_;
};

// Cursor-local read-window reuse. Views survive until the next read on this
// object. The cursor pins the generation and the cache owns its range lease.
// Different cursors never share mutable state, but can share backend pages.
class FtsSectionWindow {
 public:
  // Resolved once per immutable field generation. Standalone cursors take a
  // pin; a posting cursor already holds the field that owns these layouts.
  class Layout {
   public:
    uint64_t size() const {
      return section_->metadata->length;
    }

   private:
    friend class FtsSectionWindow;
    friend class FtsSectionReader;
    FtsContainerReader::Pointer owner_;
    const FtsContainerReader::Section *section_{nullptr};
    uint64_t granule_{0};
  };
  static Result<Layout> Resolve(FtsContainerReader::Pointer container,
                                const std::string &section);
  uint64_t size() const {
    return section_->metadata->length;
  }
  size_t page_remaining(uint64_t offset) const {
    return section_->page_remaining(offset);
  }
  void release_window() {
    cache_ = {};
    full_mapped_ = false;
  }
  bool can_map_full() const {
    return section_->mapped != nullptr && !container_->is_scan_view() &&
           !container_->counting_ranges();
  }
  bool counting_ranges() const {
    return container_->counting_ranges();
  }
  Result<std::string_view> pin_full_mapped() {
    if (!can_map_full()) {
      return tl::make_unexpected(
          Status::NotSupported("FTS section cannot be full-mapped"));
    }
    const uint64_t total = size();
    if (full_mapped_ && cache_start_ == 0 && cache_.view().size() == total) {
      return cache_.view();
    }
    cache_start_ = 0;
    auto status = container_->refill_window(*section_, 0, total, &cache_);
    if (!status.ok()) {
      full_mapped_ = false;
      return tl::make_unexpected(status);
    }
    full_mapped_ = true;
    return cache_.view();
  }
  Result<std::string_view> read(uint64_t offset, size_t length) {
    if (full_mapped_ && container_->counting_ranges()) {
      full_mapped_ = false;
      cache_ = {};
      return refill(offset, length);
    }
    const auto view = cache_.view();
    // A retained window has already been bounded by the section. Keep hits
    // independent of backend alignment and range allocation, while preserving
    // the per-request limit even when an aligned window is larger than it.
    if (length != 0 && length <= 65536 && offset >= cache_start_) {
      const uint64_t relative = offset - cache_start_;
      if (relative <= view.size() && length <= view.size() - relative) {
        return view.substr(static_cast<size_t>(relative), length);
      }
    }
    return refill(offset, length);
  }
  // Return a view only when [offset, offset + length) is already cached in the
  // currently pinned window; never triggers a storage read or page pin.
  std::optional<std::string_view> try_cached_view(uint64_t offset,
                                                  size_t length) const {
    if (length == 0 || (full_mapped_ && container_->counting_ranges()) ||
        offset < cache_start_) {
      return std::nullopt;
    }
    const auto view = cache_.view();
    const uint64_t relative = offset - cache_start_;
    if (relative <= view.size() && length <= view.size() - relative) {
      return view.substr(static_cast<size_t>(relative), length);
    }
    return std::nullopt;
  }

  FtsSectionWindow(FtsSectionWindow &&) = default;
  FtsSectionWindow &operator=(FtsSectionWindow &&) = default;
  ~FtsSectionWindow() = default;

 private:
  friend class FtsDictionaryReader;
  friend class FtsPostingCursor;
  friend class FtsDocumentWindow;
  friend class FtsDocumentReader;
  friend class FtsSectionReader;
  friend class FtsFieldReader;
  explicit FtsSectionWindow(const Layout &layout)
      : container_(layout.owner_.get()),
        section_(layout.section_),
        granule_(layout.granule_) {}
  Result<std::string_view> refill(uint64_t offset, size_t length);
  FtsContainerReader *container_;
  const FtsContainerReader::Section *section_;
  uint64_t granule_;
  uint64_t cache_start_{0};
  FtsReadRange cache_;
  bool full_mapped_{false};
};

// Standalone readers retain their own generation across window refills.
class FtsSectionReader final : public FtsSectionWindow {
 public:
  explicit FtsSectionReader(Layout layout)
      : FtsSectionWindow(layout), pin_(std::move(layout.owner_)) {}
  static Result<std::unique_ptr<FtsSectionReader>> Open(
      FtsContainerReader::Pointer container, const std::string &section);

 private:
  FtsContainerReader::Pointer pin_;
};

}  // namespace zvec::fts
