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
#include <array>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/mmap_file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_mapping.h>
#include "ailego/utility/memory_helper.h"
#include "index_file_cleanup.h"
#include "index_file_write_lock.h"

#ifdef __linux__
#include <sys/statfs.h>
#include <sys/vfs.h>
#ifndef HUGETLBFS_MAGIC
#define HUGETLBFS_MAGIC 0x958458f6
#endif
#endif

namespace zvec {
namespace core {

static inline size_t CalcPageAlignedSize(size_t size, bool huge_size) {
  size_t page_size = ailego::MemoryHelper::PageSize();
  if (huge_size) {
    page_size = ailego::MemoryHelper::HugePageSize();
  }
  return (size + page_size - 1) / page_size * page_size;
}

static inline bool WritePadding(ailego::File &file, size_t size) {
  std::string padding(ailego::MemoryHelper::PageSize(), 0);
  for (size_t i = 0, count = size / padding.size(); i < count; ++i) {
    if (file.write(padding.data(), padding.size()) != padding.size()) {
      return false;
    }
  }
  padding.resize(size % padding.size());
  if (padding.size()) {
    if (file.write(padding.data(), padding.size()) != padding.size()) {
      return false;
    }
  }
  return true;
}

static inline int UnpackMappingSize(ailego::File &file, size_t *len) {
  IndexFormat::MetaHeader header;
  if (file.read(&header, sizeof(header)) != sizeof(header)) {
    LOG_ERROR("Failed to read file, %s",
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_ReadData;
  }

  if (header.meta_header_size != sizeof(IndexFormat::MetaHeader) ||
      header.meta_footer_size != sizeof(IndexFormat::MetaFooter)) {
    return IndexError_InvalidValue;
  }

  if (ailego::Crc32c::Hash(&header, sizeof(header), header.header_crc) !=
      header.header_crc) {
    return IndexError_InvalidChecksum;
  }

  if ((int32_t)header.meta_footer_offset < 0) {
    return IndexError_Unsupported;
  }

  *len = header.meta_footer_offset + header.meta_footer_size;
  if (*len > file.size()) {
    return IndexError_InvalidLength;
  }
  return 0;
}

int IndexMapping::open(const std::string &path, bool cow, bool full_mode) try {
  close();
  path_ = path;
  full_mode_ = full_mode;
  copy_on_write_ = cow;
  huge_page_ = ishugetlbfs(path);

  bool read_only = copy_on_write_ && !full_mode_;
  if (!file_.open(path.c_str(), read_only, false)) {
    LOG_ERROR("Failed to open file %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_OpenFile;
  }

  bool opened = false;
  AILEGO_DEFER([&] {
    if (!opened) close();
  });
  // Read the directory and recover its tail under the same lock as append.
  IndexFileWriteLock lock(file_.native_handle());
  if (!read_only) {
    const int status = lock.try_lock();
    if (status != 0) return status;
  }

  size_t mapping_size = 0u;
  int error_code = UnpackMappingSize(file_, &mapping_size);
  if (error_code != 0) return error_code;
  if (!file_.seek(0, ailego::File::Origin::End)) {
    LOG_ERROR("Failed to seek file %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_SeekFile;
  }
  error_code = this->init_index_mapping(mapping_size);
  if (error_code == 0) {
    const size_t file_size = file_.size();
    if (file_size < index_size_) {
      error_code = IndexError_InvalidLength;
    } else if (read_only) {
      // Keep private additions beyond the backing file in read-only COW mode.
      index_size_ = file_size;
    } else if (file_size > index_size_) {
      const size_t committed_size = index_size_;
      // Release the views before shrinking, while retaining the same handle.
      reset_mappings();
      pending_truncate_size_ = committed_size;
      bool mapped_tail = false;
      error_code = discard_unpublished_tail(&mapped_tail);
      if (error_code == 0) {
        error_code = init_index_mapping(mapping_size);
        // Future appends must allocate past a tail still covered by a reader.
        if (error_code == 0 && mapped_tail) index_size_ = file_size;
      }
    }
  }
  if (error_code == 0) {
    backing_file_size_ = file_.size();
    opened = true;
  }
  return error_code;
} catch (const std::bad_alloc &) {
  close();
  return IndexError_NoMemory;
}

int IndexMapping::create(const std::string &path, size_t seg_meta_capacity) {
  return create_impl(path, seg_meta_capacity, false);
}

int IndexMapping::create_exclusive(const std::string &path,
                                   size_t seg_meta_capacity) {
  IndexMapping candidate;
  const int ret = candidate.create_impl(path, seg_meta_capacity, true);
  if (ret == 0) swap(candidate);
  return ret;
}

#if !defined(_WIN32)
int IndexMapping::create_exclusive_at(int dir_fd, const std::string &path,
                                      size_t seg_meta_capacity) {
  IndexMapping candidate;
  const int ret = candidate.create_impl(path, seg_meta_capacity, true, dir_fd);
  if (ret == 0) swap(candidate);
  return ret;
}
#endif

int IndexMapping::init_temporary(const std::string &path,
                                 size_t seg_meta_capacity,
                                 const ailego::File::Identity &owner,
                                 int dir_fd) {
  IndexMapping candidate;
  const int ret =
      candidate.create_impl(path, seg_meta_capacity, false, dir_fd, &owner);
  if (ret == 0) swap(candidate);
  return ret;
}

int IndexMapping::create_impl(const std::string &path, size_t seg_meta_capacity,
                              bool exclusive, int dir_fd,
                              const ailego::File::Identity *owner) try {
  close();
  ailego::File::Identity created;
  bool initialized = false;
  AILEGO_DEFER([&] {
    if (initialized) return;
    close();
    if (exclusive) RemoveIncompleteIndexFile(dir_fd, path, created);
  });
  path_ = path;
  seg_meta_capacity_ = seg_meta_capacity;
  current_header_start_offset_ = 0;

  // write() & copying to mmap() will auto extend the file size
  bool opened = false;
  if (owner) {
    // Validate the actual handle before writing any metadata.
    opened = file_.open_at(dir_fd, path.c_str(), false, false);
    if (!opened || !(file_identity() == *owner) || file_.size() != 0) {
      return IndexError_OpenFile;
    }
  }
#if !defined(_WIN32)
  else if (dir_fd >= 0) {
    opened = file_.create_exclusive_at(dir_fd, path.c_str());
  }
#endif
  else {
    opened = exclusive ? file_.create_exclusive(path.c_str())
                       : file_.create(path.c_str(), 0);
  }
  if (!opened) {
    LOG_ERROR("Failed to create file %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_CreateFile;
  }
  if (exclusive) created = file_identity();
  huge_page_ = !owner && dir_fd < 0 && ishugetlbfs(path);
  const int ret =
      huge_page_ ? init_hugepage_meta_section() : init_meta_section();
  initialized = ret == 0;
  if (initialized) backing_file_size_ = file_.size();
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IndexMapping::init_meta_section() {
  // Existing files may end on a smaller writer-page boundary. MemoryMap
  // handles the host-page alignment when a new metadata section is appended.
  auto &path = path_;
  size_t len =
      CalcPageAlignedSize(seg_meta_capacity_ + sizeof(IndexFormat::MetaHeader) +
                              sizeof(IndexFormat::MetaFooter),
                          false);
  const size_t extent =
      ailego::File::MemoryMapFootprint(current_header_start_offset_, len);
  if (!extent) return IndexError_InvalidLength;

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t charge = pool.capacity() ? extent : 0;
  using Pending = ailego::MemoryLimitPool::PendingAllocation;
  Pending mapping_memory(pool, Pending::Kind::kWorkspace);
  if (!mapping_memory.reserve(charge)) return IndexError_NoMemory;
  auto pending_node = stage_header_mapping(len, charge);
  if (!pending_node) return IndexError_InvalidValue;

  IndexFormat::MetaHeader meta_header;
  IndexFormat::MetaFooter meta_footer;

  // Write index header
  IndexFormat::SetupMetaHeader(&meta_header, len - sizeof(meta_footer), len);
  if (!file_.seek(current_header_start_offset_, ailego::File::Origin::Begin)) {
    LOG_ERROR("Failed to seek file %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_SeekFile;
  }
  if (file_.write(&meta_header, sizeof(meta_header)) != sizeof(meta_header)) {
    LOG_ERROR("Failed to write file: %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_WriteData;
  }

  // Write padding data
  uint32_t segments_meta_size =
      static_cast<uint32_t>(len - (sizeof(meta_header) + sizeof(meta_footer)));
  if (!WritePadding(file_, segments_meta_size)) {
    LOG_ERROR("Failed to write file: %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_WriteData;
  }

  // Write index footer
  IndexFormat::SetupMetaFooter(&meta_footer);
  meta_footer.segments_meta_size = segments_meta_size;
  meta_footer.total_size = len;
  IndexFormat::UpdateMetaFooter(&meta_footer, 0);
  if (file_.write(&meta_footer, sizeof(meta_footer)) != sizeof(meta_footer)) {
    LOG_ERROR("Failed to write file: %s, %s", path.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_WriteData;
  }
  return init_index_mapping_admitted(len, std::move(pending_node),
                                     mapping_memory);
}

int IndexMapping::init_hugepage_meta_section() {
  ssize_t file_offset = (ssize_t)current_header_start_offset_;
  if (file_offset % ailego::MemoryHelper::HugePageSize() != 0) {
    LOG_ERROR("File offset %zu is not a multiple of the page size: %zu",
              file_offset, ailego::MemoryHelper::HugePageSize());
    return IndexError_InvalidValue;
  }

  size_t len =
      CalcPageAlignedSize(seg_meta_capacity_ + sizeof(IndexFormat::MetaHeader) +
                              sizeof(IndexFormat::MetaFooter),
                          true);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t charge = pool.capacity() ? len : 0;
  using Pending = ailego::MemoryLimitPool::PendingAllocation;
  Pending mapping_memory(pool, Pending::Kind::kWorkspace);
  if (!mapping_memory.reserve(charge)) return IndexError_NoMemory;
  auto pending_node = stage_header_mapping(len, charge);
  if (!pending_node) return IndexError_InvalidValue;

  int opts = ailego::File::MMAP_SHARED | ailego::File::MMAP_HUGE_PAGE;
  void *addr =
      ailego::File::MemoryMap(file_.native_handle(), file_offset, len, opts);

  if (!addr) return IndexError_MMapFile;
  file_offset = 0;

  IndexFormat::MetaHeader meta_header;
  IndexFormat::MetaFooter meta_footer;

  // Write index header
  IndexFormat::SetupMetaHeader(&meta_header, len - sizeof(meta_footer), len);
  memcpy((char *)addr + file_offset, &meta_header, sizeof(meta_header));
  file_offset += sizeof(meta_header);

  // Write padding data
  uint32_t segments_meta_size =
      static_cast<uint32_t>(len - (sizeof(meta_header) + sizeof(meta_footer)));
  std::memset(static_cast<char *>(addr) + file_offset, 0, segments_meta_size);
  file_offset += segments_meta_size;

  // Write index footer
  IndexFormat::SetupMetaFooter(&meta_footer);
  meta_footer.segments_meta_size = segments_meta_size;
  meta_footer.total_size = len;
  IndexFormat::UpdateMetaFooter(&meta_footer, 0);
  memcpy((char *)addr + file_offset, &meta_footer, sizeof(meta_footer));
  file_offset += sizeof(meta_footer);

  if (!ailego::File::TryMemoryUnmap(addr, len)) {
    mapping_memory.commit();
    LOG_ERROR("Failed to release temporary huge-page index metadata");
    return IndexError_MMapFile;
  }
  return init_index_mapping_admitted(len, std::move(pending_node),
                                     mapping_memory);
}

void IndexMapping::swap(IndexMapping &rhs) noexcept {
  using std::swap;
  swap(segment_ids_offset_, rhs.segment_ids_offset_);
  swap(segment_start_, rhs.segment_start_);
  swap(header_, rhs.header_);
  swap(header_addr_map_, rhs.header_addr_map_);
  swap(footer_, rhs.footer_);
  swap(segments_, rhs.segments_);
  swap(index_size_, rhs.index_size_);
  swap(backing_file_size_, rhs.backing_file_size_);
  swap(retry_footer_offset_, rhs.retry_footer_offset_);
  swap(retry_footer_, rhs.retry_footer_);
  swap(pending_truncate_size_, rhs.pending_truncate_size_);
  swap(file_, rhs.file_);
  swap(path_, rhs.path_);
  swap(copy_on_write_, rhs.copy_on_write_);
  swap(full_mode_, rhs.full_mode_);
  swap(header_dirty_, rhs.header_dirty_);
  swap(huge_page_, rhs.huge_page_);
  swap(seg_meta_capacity_, rhs.seg_meta_capacity_);
  swap(current_header_start_offset_, rhs.current_header_start_offset_);
}

void IndexMapping::release_meta_mapping(size_t offset,
                                        const MetaMapping &mapping) {
  if (!ailego::File::TryMemoryUnmapFile(mapping.header, mapping.length,
                                        offset)) {
    LOG_ERROR("Failed to unmap index metadata; retaining its memory charge");
    return;
  }
  if (mapping.charge) {
    ailego::MemoryLimitPool::get_instance().release_unmapped_external(
        mapping.charge, mapping.projection);
  }
}

void IndexMapping::reset_mappings() {
  this->unmap_all();
  for (const auto &item : header_addr_map_) {
    release_meta_mapping(item.first, item.second);
  }
  // Reset members
  segment_ids_offset_ = 0;
  segment_start_ = nullptr;
  header_ = nullptr;
  header_addr_map_.clear();
  footer_ = nullptr;
  index_size_ = 0u;
  backing_file_size_ = 0u;
  retry_footer_offset_ = 0;
  segments_.clear();
  current_header_start_offset_ = 0;
  seg_meta_capacity_ = 0;
  pending_truncate_size_ = 0;
  header_dirty_ = false;
}

void IndexMapping::close() {
  reset_mappings();
  file_.close();
  copy_on_write_ = false;
  full_mode_ = false;
  huge_page_ = false;
}

bool IndexMapping::read_footer(size_t offset, IndexFormat::MetaFooter *footer) {
  return file_.read(offset, footer, sizeof(*footer)) == sizeof(*footer);
}

int IndexMapping::check_backing_file() {
  if (retry_footer_offset_) {
    IndexFormat::MetaFooter current;
    if (!read_footer(retry_footer_offset_, &current))
      return IndexError_ReadData;
    if (std::memcmp(&current, &retry_footer_, sizeof(current)) != 0) {
      return IndexError_Busy;
    }
  }
  const size_t file_size = file_.size();
  if (file_size == backing_file_size_ ||
      (pending_truncate_size_ && file_size == pending_truncate_size_)) {
    return 0;
  }
  LOG_ERROR("Index file size changed; reopen %s before writing", path_.c_str());
  return IndexError_Busy;
}

int IndexMapping::discard_unpublished_tail(bool *mapped_tail) {
  if (pending_truncate_size_ == 0) return 0;
  const size_t file_size = file_.size();
  if (header_ && file_size > pending_truncate_size_) {
    // Another writer can recover and reuse the tail between retries, even
    // growing to the same EOF. Check the last committed directory on disk.
    IndexFormat::MetaFooter committed;
    const auto offset =
        current_header_start_offset_ + header_->meta_footer_offset;
    if (file_.read(offset, &committed, sizeof(committed)) !=
        sizeof(committed)) {
      return IndexError_ReadData;
    }
    if (ailego::Crc32c::Hash(&committed, sizeof(committed),
                             committed.footer_crc) != committed.footer_crc) {
      return IndexError_InvalidChecksum;
    }
    if (committed.next_meta_header_offset ||
        pending_truncate_size_ < current_header_start_offset_ ||
        committed.total_size >
            pending_truncate_size_ - current_header_start_offset_) {
      // The tail may now be committed. Reopen must reload the directory before
      // this mapping can safely write again.
      LOG_ERROR(
          "Index directory changed during tail recovery; reopen %s before "
          "writing",
          path_.c_str());
      return IndexError_Busy;
    }
  }
  if (file_size < pending_truncate_size_ ||
      (file_size > pending_truncate_size_ &&
       !file_.truncate(pending_truncate_size_))) {
#if defined(_WIN32) || defined(_WIN64)
    if (mapped_tail && file_size > pending_truncate_size_ &&
        ::GetLastError() == ERROR_USER_MAPPED_FILE) {
      *mapped_tail = true;
      pending_truncate_size_ = 0;
      return 0;
    }
#else
    (void)mapped_tail;
#endif
    LOG_ERROR("Failed to discard unlinked index metadata, %s",
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_TruncateFile;
  }
  pending_truncate_size_ = 0;
  return 0;
}

void IndexMapping::refresh(uint64_t check_point) {
  // support add_with_id
  for (auto item : header_addr_map_) {
    auto header = item.second.header;
    auto footer = reinterpret_cast<IndexFormat::MetaFooter *>(
        reinterpret_cast<uint8_t *>(header) + header->meta_footer_offset);
    auto segment_start = reinterpret_cast<IndexFormat::SegmentMeta *>(
        reinterpret_cast<uint8_t *>(header) +
        (header->meta_footer_offset - footer->segments_meta_size));
    footer->segments_meta_crc =
        ailego::Crc32c::Hash(segment_start, footer->segments_meta_size, 0);
    IndexFormat::UpdateMetaFooter(footer, check_point);
  }
  header_dirty_ = true;
}

int IndexMapping::append(const std::string &id, size_t size) {
  return append_impl(id, size);
}

int IndexMapping::append_impl(const std::string &id, size_t size,
                              bool holds_file_lock) try {
  if (id.find('\0') != std::string::npos) return IndexError_InvalidArgument;
  size = CalcPageAlignedSize(size, huge_page_);
  if (size == 0) {
    return IndexError_InvalidArgument;
  }
  if (!footer_) return IndexError_Uninitialized;
  IndexFileWriteLock lock(file_.native_handle());
  const bool writable = !copy_on_write_ || full_mode_;
  if (writable && !holds_file_lock) {
    const int status = lock.try_lock();
    if (status != 0) return status;
    const int backing_status = check_backing_file();
    if (backing_status != 0) return backing_status;
  }
  AILEGO_DEFER([&] {
    if (writable) backing_file_size_ = file_.size();
  });

  if (segments_.find(id) != segments_.end()) {
    return IndexError_Duplicate;
  }

  size_t id_size = std::strlen(id.c_str()) + 1;
  size_t need_size = sizeof(IndexFormat::SegmentMeta) + id_size;
  if (need_size > footer_->segments_meta_size) return IndexError_InvalidLength;
  int ret = discard_unpublished_tail();
  if (ret != 0) return ret;
  // Stage in the destination so a first insert also admits the lazy map.
  auto entry = segments_.try_emplace(std::string_view(id), SegmentInfo{});
  auto pending_node = segments_.extract(entry.first);
  if (sizeof(IndexFormat::SegmentMeta) * footer_->segment_count + need_size >
      segment_ids_offset_) {
    LOG_DEBUG("segment meta section expanded: %s", path_.c_str());
    // Build and admit the next metadata mapping before linking it. A budget
    // refusal must leave the current chain and its segment directory usable.
    auto *old_header = header_;
    auto *old_footer = footer_;
    auto *old_segment_start = segment_start_;
    const auto old_ids_offset = segment_ids_offset_;
    const auto old_header_offset = current_header_start_offset_;
    const auto old_size = index_size_;
    const auto old_file_size = file_.size();
    if (!old_file_size) return IndexError_InvalidLength;
    const auto old_meta_capacity = seg_meta_capacity_;
    current_header_start_offset_ = old_size;
    try {
      ret = huge_page_ ? init_hugepage_meta_section() : init_meta_section();
      if (ret == 0) {
        refresh(0);
        const auto unlinked_footer = *old_footer;
        old_footer->next_meta_header_offset = current_header_start_offset_;
        IndexFormat::UpdateMetaFooter(old_footer, 0);
        // The new directory is already on disk. Publish its link by writing
        // the last existing directory after all the others.
        bool published = false;
        AILEGO_DEFER([&] {
          if (!published) *old_footer = unlinked_footer;
        });
        ret = flush_locked(true, old_file_size);
        published = ret == 0;
        if (published) retry_footer_offset_ = 0;
      }
    } catch (const std::bad_alloc &) {
      ret = IndexError_NoMemory;
    }
    if (ret != 0) {
      auto it = header_addr_map_.find(old_size);
      if (it != header_addr_map_.end()) {
        release_meta_mapping(it->first, it->second);
        header_addr_map_.erase(it);
      }
      header_ = old_header;
      footer_ = old_footer;
      segment_start_ = old_segment_start;
      segment_ids_offset_ = old_ids_offset;
      current_header_start_offset_ = old_header_offset;
      index_size_ = old_size;
      seg_meta_capacity_ = old_meta_capacity;
      // The new section is still unlinked. Restore the physical EOF as well
      // as the logical cursor, which may be ahead of EOF in copy-on-write mode.
      pending_truncate_size_ = old_file_size;
      const int cleanup = discard_unpublished_tail();
      return cleanup == 0 ? ret : cleanup;
    }
  }

  if (!copy_on_write_ && !file_.truncate(index_size_ + size)) {
    LOG_ERROR("Failed to truncate file, %s",
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_TruncateFile;
  }

  // Update segment table
  segment_ids_offset_ -= static_cast<uint32_t>(id_size);
  IndexFormat::SegmentMeta *segment = segment_start_ + footer_->segment_count;
  segment->segment_id_offset = segment_ids_offset_;
  segment->data_index =
      index_size_ - header_->content_offset - current_header_start_offset_;
  segment->data_size = 0;
  segment->data_crc = 0;
  segment->padding_size = size;
  memcpy((uint8_t *)segment_start_ + segment_ids_offset_, id.c_str(), id_size);
  index_size_ += size;

  // Update index footer
  footer_->segments_meta_crc =
      ailego::Crc32c::Hash(segment_start_, footer_->segments_meta_size, 0);
  footer_->segment_count += 1;
  footer_->total_size = index_size_ - current_header_start_offset_;
  footer_->content_size = footer_->total_size - header_->content_offset;
  footer_->content_padding_size = 0;
  IndexFormat::UpdateMetaFooter(footer_, 0);
  pending_node.key() = std::string_view(
      reinterpret_cast<const char *>(segment_start_) + segment_ids_offset_,
      id_size - 1);
  pending_node.mapped() =
      SegmentInfo{Segment{segment}, current_header_start_offset_, header_};
  pending_node.mapped().segment.unpublished_ = copy_on_write_;
  segments_.insert(std::move(pending_node));
  header_dirty_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

IndexMapping::Segment *IndexMapping::map(const std::string &id, bool warmup,
                                         bool locked) {
  auto iter = segments_.find(id);
  if (iter == segments_.end()) {
    return nullptr;
  }
  SegmentInfo &segment_info = iter->second;
  Segment *item = &segment_info.segment;
  if (!item->data()) {
    auto meta = item->meta();
    size_t mapping_size = meta->data_size + meta->padding_size;
    size_t offset = segment_info.segment_header_start_offset +
                    segment_info.segment_header->content_offset +
                    meta->data_index;

    void *addr = nullptr;
    bool file_backed = true;
    if (!copy_on_write_) {
      int opts = ailego::File::MMAP_SHARED;
      if (huge_page_) {
        opts |= ailego::File::MMAP_HUGE_PAGE;
      }
      addr = ailego::File::MemoryMap(file_.native_handle(), offset,
                                     mapping_size, opts);
    } else {
      size_t file_size = file_.size();
      int opts = ailego::File::MMAP_POPULATE;
      if (huge_page_) {
        opts |= ailego::File::MMAP_HUGE_PAGE;
      }
      if (!item->unpublished_ && offset < file_size) {
        ailego_assert(offset + mapping_size <= file_size);
        addr = ailego::File::MemoryMap(file_.native_handle(), offset,
                                       mapping_size, opts);
      } else {
        file_backed = false;
        addr = ailego::File::MemoryMap(mapping_size, opts);
      }
    }

    if (!addr) {
      LOG_ERROR("Map segment failed, segment id %s", id.c_str());
      return nullptr;
    }
    item->set_data(addr);
    item->file_backed_ = file_backed;

    // Lock memory
    if (locked) {
      ailego::File::MemoryLock(item->data(), mapping_size);
    }
    // Warmup memory
    if (warmup && meta->data_size) {
      ailego::File::MemoryWarmup(item->data(), meta->data_size);
    }
  }
  return item;
}

void IndexMapping::unmap(const std::string &id) {
  auto iter = segments_.find(id);
  if (iter != segments_.end()) unmap_segment(iter->second);
}

void IndexMapping::unmap_all() {
  for (auto &entry : segments_) unmap_segment(entry.second);
}

void IndexMapping::unmap_segment(SegmentInfo &info) {
  auto &segment = info.segment;
  if (!segment.data()) return;
  const auto *meta = segment.meta();
  const size_t length = meta->data_size + meta->padding_size;
  if (segment.file_backed_) {
    const size_t offset = info.segment_header_start_offset +
                          info.segment_header->content_offset +
                          meta->data_index;
    ailego::File::TryMemoryUnmapFile(segment.data(), length, offset);
  } else {
    ailego::File::MemoryUnmap(segment.data(), length);
  }
  segment.set_data(nullptr);
}

int IndexMapping::flush() {
  if (!header_) return IndexError_Uninitialized;
  IndexFileWriteLock lock(file_.native_handle());
  const bool writable = !copy_on_write_ || full_mode_;
  if (writable) {
    const int status = lock.try_lock();
    if (status != 0) return status;
    const int backing_status = check_backing_file();
    if (backing_status != 0) return backing_status;
  }
  AILEGO_DEFER([&] {
    if (writable) backing_file_size_ = file_.size();
  });
  // Capture the committed footer before extending or writing the file. Track
  // our own writes below, including short writes, while we still hold the lock.
  if (full_mode_ && copy_on_write_ && !retry_footer_offset_ &&
      backing_file_size_ < index_size_) {
    const size_t offset =
        current_header_start_offset_ + header_->meta_footer_offset;
    if (!read_footer(offset, &retry_footer_)) return IndexError_ReadData;
    retry_footer_offset_ = offset;
  }
  const int ret = flush_locked();
  if (ret == 0) retry_footer_offset_ = 0;
  return ret;
}

size_t IndexMapping::write_directory_bytes(size_t offset, const void *data,
                                           size_t length) {
  const size_t written = file_.write(offset, data, length);
  if (retry_footer_offset_ && offset <= retry_footer_offset_) {
    const size_t prefix = retry_footer_offset_ - offset;
    if (prefix < written) {
      std::memcpy(&retry_footer_, static_cast<const uint8_t *>(data) + prefix,
                  (std::min)(written - prefix, sizeof(retry_footer_)));
    }
  }
  return written;
}

int IndexMapping::write_private_directory(size_t offset,
                                          const MetaMapping &mapping,
                                          bool expanding) {
  const auto *data = reinterpret_cast<const uint8_t *>(mapping.header);
  const auto report_write_failure = [&](size_t pos, size_t written,
                                        size_t length, bool restored) {
    LOG_ERROR("Short write at index directory %zu: %zu of %zu bytes",
              offset + pos, written, length);
    if (!restored) {
      LOG_ERROR("Failed to restore index directory at %zu", offset);
    }
    return IndexError_WriteData;
  };
  if (!expanding) {
    const size_t written = write_directory_bytes(offset, data, mapping.length);
    if (written == mapping.length) return 0;
    return report_write_failure(0, written, mapping.length, true);
  }

  // Back up changed table blocks only. The footer publishes the link last.
  constexpr size_t kBlockSize = 256;
  struct Backup {
    size_t pos;
    size_t size;
    std::array<uint8_t, kBlockSize> bytes;
  };
  const size_t footer_pos = mapping.header->meta_footer_offset;
  auto visit_changed_blocks = [&](auto visit) {
    std::array<uint8_t, 4096> read_buffer;
    for (size_t page = 0; page < footer_pos; page += read_buffer.size()) {
      const size_t length = (std::min)(read_buffer.size(), footer_pos - page);
      if (file_.read(offset + page, read_buffer.data(), length) != length) {
        return false;
      }
      for (size_t pos = 0; pos < length; pos += kBlockSize) {
        const size_t size = (std::min)(kBlockSize, length - pos);
        const auto *original = read_buffer.data() + pos;
        if (std::memcmp(data + page + pos, original, size) != 0) {
          visit(page + pos, original, size);
        }
      }
    }
    return true;
  };
  size_t changed_blocks = 0;
  if (!visit_changed_blocks(
          [&](size_t, const uint8_t *, size_t) { ++changed_blocks; })) {
    return IndexError_ReadData;
  }

  ailego::BudgetedVector<Backup> patches;
  ailego::BudgetedVector<uint8_t> full_backup;
  if (changed_blocks > footer_pos / sizeof(Backup)) {
    // Dense edits use one allocation with no per-block overhead.
    full_backup.resize(footer_pos);
    if (file_.read(offset, full_backup.data(), footer_pos) != footer_pos) {
      return IndexError_ReadData;
    }
  } else if (changed_blocks) {
    patches.reserve(changed_blocks);
    if (!visit_changed_blocks(
            [&](size_t pos, const uint8_t *original, size_t size) {
              auto &block = patches.emplace_back(Backup{pos, size, {}});
              std::memcpy(block.bytes.data(), original, size);
            })) {
      return IndexError_ReadData;
    }
  }
  IndexFormat::MetaFooter old_footer;
  if (!read_footer(offset + footer_pos, &old_footer))
    return IndexError_ReadData;
  const auto restore = [&](size_t pos, const void *original, size_t length) {
    return write_directory_bytes(offset + pos, original, length) == length;
  };
  bool restored = true;
  size_t failed_pos = footer_pos;
  size_t failed_size = sizeof(old_footer);
  size_t written = 0;
  if (!full_backup.empty()) {
    written = write_directory_bytes(offset, data, footer_pos);
    if (written != footer_pos) {
      restored = restore(0, full_backup.data(), written);
      return report_write_failure(0, written, footer_pos, restored);
    }
  }
  auto patch = patches.begin();
  for (; patch != patches.end(); ++patch) {
    written = write_directory_bytes(offset + patch->pos, data + patch->pos,
                                    patch->size);
    if (written != patch->size) {
      failed_pos = patch->pos;
      failed_size = patch->size;
      restored = restore(patch->pos, patch->bytes.data(), written);
      break;
    }
  }
  if (patch == patches.end()) {
    written = write_directory_bytes(offset + footer_pos, data + footer_pos,
                                    sizeof(old_footer));
    if (written == sizeof(old_footer)) return 0;
    // If the footer cannot be rolled back, it may already link the new
    // directory. Preserve the table that it describes in that case.
    if (!restore(footer_pos, &old_footer, written)) {
      return report_write_failure(failed_pos, written, failed_size, false);
    }
  }
  if (!full_backup.empty()) {
    restored = restore(0, full_backup.data(), footer_pos);
  }
  while (patch != patches.begin()) {
    --patch;
    restored =
        restore(patch->pos, patch->bytes.data(), patch->size) && restored;
  }
  return report_write_failure(failed_pos, written, failed_size, restored);
}

int IndexMapping::flush_locked(bool expanding, size_t pre_expansion_size) {
  const int cleanup = discard_unpublished_tail();
  if (cleanup != 0) return cleanup;
  const size_t physical_size = file_.size();
  const size_t existing_size = expanding ? pre_expansion_size : physical_size;
  if (physical_size < index_size_ && !file_.truncate(index_size_)) {
    LOG_ERROR("Failed to truncate file size %zu, %s", index_size_,
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_TruncateFile;
  }

  const bool defer_clean = expanding || (full_mode_ && copy_on_write_);
  for (auto iter = segments_.begin(); iter != segments_.end(); ++iter) {
    SegmentInfo &segment_info = iter->second;
    Segment *item = &segment_info.segment;
    const size_t segment_size =
        item->meta()->data_size + item->meta()->padding_size;
    if (full_mode_ && copy_on_write_) {
      const size_t off = segment_info.segment_header_start_offset +
                         segment_info.segment_header->content_offset +
                         item->meta()->data_index;
      if (item->data() && item->dirty()) {
        if (file_.write(off, item->data(), segment_size) != segment_size) {
          LOG_ERROR("Failed to write segment, size %zu, %s", segment_size,
                    ailego::FileHelper::GetLastErrorString().c_str());
          return IndexError_WriteData;
        }
      } else if (item->unpublished_ && off < existing_size) {
        // A failed flush can leave the same physical tail available to
        // another writer. An untouched private segment must still read zero.
        constexpr std::array<uint8_t, 4096> zeros{};
        const size_t reused = (std::min)(segment_size, existing_size - off);
        for (size_t pos = 0; pos < reused;) {
          const size_t length = (std::min)(zeros.size(), reused - pos);
          if (file_.write(off + pos, zeros.data(), length) != length) {
            LOG_ERROR("Failed to initialize private segment at %zu", off + pos);
            return IndexError_WriteData;
          }
          pos += length;
        }
      }
    } else if (!item->data() || !item->dirty()) {
      continue;
    } else if (!ailego::File::MemoryFlush(item->data(), segment_size)) {
      LOG_ERROR("Failed to flush mapped segment, size %zu, %s", segment_size,
                ailego::FileHelper::GetLastErrorString().c_str());
      return IndexError_WriteData;
    }
    if (!defer_clean) item->reset_dirty();
  }

  if (header_dirty_ && full_mode_ && copy_on_write_) {
    for (const auto &item : header_addr_map_) {
      if (expanding && item.second.header == header_) continue;
      const int status =
          write_private_directory(item.first, item.second, expanding);
      if (status != 0) return status;
    }
  } else if (header_dirty_) {
    for (auto item : header_addr_map_) {
      auto header = item.second.header;
      if (expanding && header == header_) continue;
      if (!ailego::File::MemoryFlush(header, header->content_offset)) {
        LOG_ERROR("Failed to flush mapped index header, size %zu, %s",
                  (size_t)header->content_offset,
                  ailego::FileHelper::GetLastErrorString().c_str());
        return IndexError_WriteData;
      }
    }
  }
  // Until publication succeeds another opener can reclaim the tail. Retain
  // private data for replay even if its first write completed successfully.
  if (defer_clean) {
    for (auto &entry : segments_) {
      auto &segment = entry.second.segment;
      if (segment.data()) segment.reset_dirty();
      if (full_mode_ && copy_on_write_) segment.unpublished_ = false;
    }
  }
  header_dirty_ = false;
  return 0;
}

int IndexMapping::init_index_mapping(size_t len) {
  const size_t extent = huge_page_ ? len
                                   : ailego::File::MemoryMapFootprint(
                                         current_header_start_offset_, len);
  if (!extent) return IndexError_InvalidLength;

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t charge = pool.capacity() ? extent : 0;
  using Pending = ailego::MemoryLimitPool::PendingAllocation;
  Pending mapping_memory(pool, Pending::Kind::kWorkspace);
  if (!mapping_memory.reserve(charge)) return IndexError_NoMemory;
  auto pending_node = stage_header_mapping(len, charge);
  if (!pending_node) return IndexError_InvalidValue;
  return init_index_mapping_admitted(len, std::move(pending_node),
                                     mapping_memory);
}

IndexMapping::HeaderMap::node_type IndexMapping::stage_header_mapping(
    size_t len, size_t charge) {
  // Admit both the map and its node before acquiring the native mapping.
  auto entry = header_addr_map_.try_emplace(current_header_start_offset_,
                                            MetaMapping{nullptr, len, charge});
  return entry.second ? header_addr_map_.extract(entry.first)
                      : HeaderMap::node_type{};
}

int IndexMapping::init_index_mapping_admitted(
    size_t len, HeaderMap::node_type pending_node,
    ailego::MemoryLimitPool::PendingAllocation &mapping_memory) {
  const size_t file_size = file_.size();
  if (current_header_start_offset_ > file_size ||
      len > file_size - current_header_start_offset_) {
    return IndexError_InvalidLength;
  }
  // The managed header already has a pending reservation for the whole view.
  // MAP_POPULATE would run the separate optional prefault admission again.
  int opts = ailego::File::MMAP_SHARED;
  if (copy_on_write_) {
    opts = pending_node.mapped().charge ? 0 : ailego::File::MMAP_POPULATE;
  }
  if (huge_page_) {
    opts |= ailego::File::MMAP_HUGE_PAGE;
  }
  uint8_t *start = reinterpret_cast<uint8_t *>(ailego::File::MemoryMap(
      file_.native_handle(), current_header_start_offset_, len, opts));
  if (!start) {
    LOG_ERROR("Failed to map file, %s",
              ailego::FileHelper::GetLastErrorString().c_str());
    return IndexError_MMapFile;
  }

  // Unpack header
  header_ = reinterpret_cast<IndexFormat::MetaHeader *>(start);
  pending_node.mapped().header = header_;
  pending_node.mapped().projection = mapping_memory.commit_mapping();
  header_addr_map_.insert(std::move(pending_node));
  if (header_->meta_header_size != sizeof(IndexFormat::MetaHeader)) {
    return IndexError_InvalidLength;
  }
  if (ailego::Crc32c::Hash(header_, sizeof(*header_), header_->header_crc) !=
      header_->header_crc) {
    return IndexError_InvalidChecksum;
  }

  switch (header_->version) {
    case IndexFormat::FORMAT_VERSION:
      break;
    default:
      LOG_ERROR("Unsupported index version: %u", header_->version);
      return IndexError_Unsupported;
  }

  // Unpack footer
  if (header_->meta_footer_size != sizeof(IndexFormat::MetaFooter)) {
    return IndexError_InvalidLength;
  }
  if ((int32_t)header_->meta_footer_offset < 0) {
    return IndexError_Unsupported;
  }
  size_t footer_offset = header_->meta_footer_offset;
  if (footer_offset + header_->meta_footer_size > len) {
    return IndexError_InvalidLength;
  }

  footer_ = reinterpret_cast<IndexFormat::MetaFooter *>(start + footer_offset);
  if (footer_offset < footer_->segments_meta_size) {
    return IndexError_InvalidLength;
  }

  seg_meta_capacity_ = footer_->segments_meta_size;
  if (ailego::Crc32c::Hash(footer_, sizeof(*footer_), footer_->footer_crc) !=
      footer_->footer_crc) {
    return IndexError_InvalidChecksum;
  }

  const uint64_t next_header = footer_->next_meta_header_offset;
  if (next_header && next_header <= current_header_start_offset_) {
    return IndexError_InvalidFormat;
  }
  const uint64_t section_end = next_header ? next_header : file_size;
  const uint64_t section_size = section_end - current_header_start_offset_;
  const uint64_t content_offset = header_->content_offset;
  if (section_end > file_size || content_offset < len ||
      content_offset > section_size || footer_->total_size > section_size) {
    return IndexError_InvalidLength;
  }
  const uint64_t content_capacity = section_size - content_offset;
  if (footer_->content_size > content_capacity ||
      footer_->content_padding_size >
          content_capacity - footer_->content_size) {
    return IndexError_InvalidLength;
  }
  uint64_t used_size =
      (std::max)(footer_->total_size, content_offset + footer_->content_size +
                                          footer_->content_padding_size);

  // Unpack segment table
  if (sizeof(IndexFormat::SegmentMeta) * footer_->segment_count >
      footer_->segments_meta_size) {
    return IndexError_InvalidLength;
  }

  segment_start_ = reinterpret_cast<IndexFormat::SegmentMeta *>(
      start + (footer_offset - footer_->segments_meta_size));
  if (ailego::Crc32c::Hash(segment_start_, footer_->segments_meta_size, 0u) !=
      footer_->segments_meta_crc) {
    LOG_ERROR("Index segments meta checksum is invalid.");
    return IndexError_InvalidChecksum;
  }

  segment_ids_offset_ = footer_->segments_meta_size;
  for (IndexFormat::SegmentMeta *iter = segment_start_,
                                *end = segment_start_ + footer_->segment_count;
       iter != end; ++iter) {
    if (iter->segment_id_offset >= footer_->segments_meta_size) {
      return IndexError_InvalidValue;
    }
    if (iter->data_index > footer_->content_size) {
      return IndexError_InvalidValue;
    }
    if (iter->data_size > footer_->content_size - iter->data_index ||
        iter->padding_size >
            content_capacity - iter->data_index - iter->data_size) {
      return IndexError_InvalidLength;
    }
    // Older writers could leave the footer short of the reserved segment.
    const uint64_t segment_end = content_offset + iter->data_index +
                                 iter->data_size + iter->padding_size;
    used_size = (std::max)(used_size, segment_end);

    if (iter->segment_id_offset < segment_ids_offset_) {
      segment_ids_offset_ = iter->segment_id_offset;
    }
    const char *name = reinterpret_cast<const char *>(segment_start_) +
                       iter->segment_id_offset;
    const size_t max_length =
        footer_->segments_meta_size - iter->segment_id_offset;
    const size_t length = ::strnlen(name, max_length);
    if (length == max_length) return IndexError_InvalidValue;
    segments_.emplace(
        std::string_view(name, length),
        SegmentInfo{Segment{iter}, current_header_start_offset_, header_});
  }
  if (sizeof(IndexFormat::SegmentMeta) * footer_->segment_count >
      segment_ids_offset_) {
    return IndexError_InvalidLength;
  }

  // if (header_->version == IndexFormat::COMPATIBLE_FORMAT_VERSION_0X0002) {
  //   header_->version = IndexFormat::CURRENT_FORMAT_VERSION;
  //   LOG_INFO("Index file format upgraded");
  //   IndexFormat::UpdateMetaHeader(header_);
  //   footer_->segments_meta_crc =
  //       ailego::Crc32c::Hash(segment_start_, footer_->segments_meta_size, 0);
  //   IndexFormat::UpdateMetaFooter(footer_, 0);
  //   header_dirty_ = true;
  // }

  if (next_header) {
    current_header_start_offset_ = next_header;
    // Growth on a different platform can use a different metadata page size.
    // Read each section's own length instead of reusing the first one's.
    if (!file_.seek(current_header_start_offset_,
                    ailego::File::Origin::Begin)) {
      return IndexError_SeekFile;
    }
    size_t next_len = 0;
    int ret = UnpackMappingSize(file_, &next_len);
    return ret == 0 ? this->init_index_mapping(next_len) : ret;
  }

  index_size_ = current_header_start_offset_ + used_size;
  return 0;
}

bool IndexMapping::ishugetlbfs(const std::string &path) const {
#ifdef __linux__
  struct statfs buf;
  if (statfs(path.c_str(), &buf) != 0) {
    perror("statfs");
    return false;
  }
  return static_cast<unsigned long>(buf.f_type) == HUGETLBFS_MAGIC;
#else
  static_cast<void>(path);
  return false;
#endif
}

}  // namespace core
}  // namespace zvec
