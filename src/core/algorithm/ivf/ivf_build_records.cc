// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "ivf_build_records.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#if defined(__linux__) && !defined(__ANDROID__)
#include <sys/stat.h>
#include <fcntl.h>
#endif

namespace zvec::core {
namespace {

// Leave two pages free for input reads, including a later provider switch.
// Only optional growth consults this estimate. The pool still admits the
// actual mapping while the previous one is live.
bool TryGrowWindow(ailego::BudgetedMappedBuffer &window, size_t bytes) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  if (pool.capacity()) {
    const size_t room = pool.available();
    const size_t growth = pool.workspace_buffer_charge(bytes) -
                          pool.workspace_buffer_charge(window.size());
    if (growth > room || room - growth < 2 * pool.page_buffer_size())
      return false;
  }
  return window.try_resize(bytes);
}

int CreateTemporaryFile(const std::string &prefix,
                        std::unique_ptr<ailego::File> &out) try {
  auto file = std::make_unique<ailego::File>();
  // TemporaryPath unlinks on scope exit on POSIX. Windows deletes on close.
  // Keep the original handle through all merge passes and dump retries.
  ailego::File::TemporaryPath path;
  std::error_code error;
  bool started = false;
  auto create = [&](const std::filesystem::path &parent) {
    return file->create_temporary(parent, path, error, &started);
  };
  if (!create(ailego::FileHelper::PathFromUtf8(prefix).parent_path())) {
    if (started) return IndexError_CreateFile;
    if (error != std::errc::permission_denied &&
        error != std::errc::operation_not_permitted &&
        error != std::errc::read_only_file_system)
      return IndexError_OpenFile;
    const auto temp = std::filesystem::temp_directory_path(error);
    if (error || !create(temp)) {
      if (started) return IndexError_CreateFile;
      if (!create({}))
        return started ? IndexError_CreateFile : IndexError_OpenFile;
    }
  }
  out = std::move(file);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

// Choose the mode once, before the first record. The temporary file owns its
// open file description exclusively. A successful F_SETFL alone does not
// guarantee that the backing filesystem accepts aligned reads and writes.
int ProbeDirectIO(ailego::File &file, size_t extent, bool merge,
                  ailego::BudgetedMappedBuffer &minimum, size_t &block) {
#if defined(__linux__) && !defined(__ANDROID__) && defined(O_DIRECT)
  const int fd = file.native_handle();
  size_t bytes = 4096;
#if defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
  struct statx info {};
  if (::statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &info) == 0 &&
      (info.stx_mask & STATX_DIOALIGN)) {
    if (!info.stx_dio_mem_align || !info.stx_dio_offset_align) return 0;
    bytes = std::max<size_t>(
        bytes, std::max(info.stx_dio_mem_align, info.stx_dio_offset_align));
    if (bytes % info.stx_dio_mem_align || bytes % info.stx_dio_offset_align)
      return 0;
  }
#endif
  // Merge runs alternate between two halves and need three tiles at sort.
  // A snapshot has a single extent and only needs one aligned block.
  if (kIVFBuildWindowBytes % bytes || bytes % sizeof(IVFBuildRecords::Record) ||
      ailego::MemoryLimitPool::page_buffer_size() % bytes ||
      extent > std::numeric_limits<ssize_t>::max() / (merge ? 2 : 1) - bytes)
    return 0;
  ailego::BudgetedMappedBuffer probe;
  if (!(merge ? probe.try_resize(3 * bytes) : TryGrowWindow(probe, bytes)) ||
      reinterpret_cast<uintptr_t>(probe.data()) % bytes)
    return 0;
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags < 0) return IndexError_OpenFile;
  if (::fcntl(fd, F_SETFL, flags | O_DIRECT) != 0) return 0;
  std::memset(probe.data(), 0, bytes);
  const bool supported = file.write(0, probe.data(), bytes) == bytes &&
                         file.read(0, probe.data(), bytes) == bytes;
  if (!file.truncate(0)) return IndexError_WriteData;
  if (!supported) {
    if (::fcntl(fd, F_SETFL, flags) != 0) return IndexError_OpenFile;
    return 0;
  }
  block = bytes;
  minimum = std::move(probe);
#else
  (void)file;
  (void)extent;
  (void)merge;
  (void)minimum;
  (void)block;
#endif
  return 0;
}

void GrowSnapshotWindow(ailego::BudgetedMappedBuffer &window, size_t minimum) {
  minimum = std::max(minimum, ailego::MemoryLimitPool::page_buffer_size());
  for (size_t bytes = kIVFBuildWindowBytes;
       bytes >= minimum && bytes > window.size(); bytes /= 2) {
    if (TryGrowWindow(window, bytes)) break;
  }
}

}  // namespace

int IVFBuildSnapshot::init(const std::string &prefix, size_t size) {
  if (file_) return IndexError_NoReady;
  if (size > static_cast<size_t>(std::numeric_limits<ssize_t>::max()))
    return IndexError_Overflow;
  if (int ret = CreateTemporaryFile(prefix, file_)) return ret;
  if (int ret = ProbeDirectIO(*file_, size, false, writer_, block_)) return ret;
  size_ = size;
  GrowSnapshotWindow(writer_, block_);
  return 0;
}

int IVFBuildSnapshot::append(const void *data, size_t bytes) {
  if (sealed_) return IndexError_NoReady;
  if (bytes > size_ - written_ - pending_) return IndexError_OutOfRange;
  if (!writer_.size()) {
    if (file_->write(written_, data, bytes) != bytes)
      return IndexError_WriteData;
    written_ += bytes;
    return 0;
  }
  auto *src = static_cast<const char *>(data);
  while (bytes) {
    const size_t n = std::min(bytes, writer_.size() - pending_);
    std::memcpy(writer_.data() + pending_, src, n);
    src += n;
    bytes -= n;
    pending_ += n;
    if (pending_ == writer_.size()) {
      if (file_->write(written_, writer_.data(), pending_) != pending_)
        return IndexError_WriteData;
      written_ += pending_;
      pending_ = 0;
    }
  }
  return 0;
}

int IVFBuildSnapshot::seal() {
  if (written_ + pending_ != size_) return IndexError_Mismatch;
  if (pending_) {
    const size_t bytes = padded(pending_);
    std::memset(writer_.data() + pending_, 0, bytes - pending_);
    if (file_->write(written_, writer_.data(), bytes) != bytes)
      return IndexError_WriteData;
    written_ += pending_;
    pending_ = 0;
  }
  writer_.clear();
  sealed_ = true;
  return 0;
}

int IVFBuildSnapshot::read(size_t offset, size_t bytes, ReadWindow &window,
                           const char **out, bool sequential) const {
  if (!sealed_) return IndexError_NoReady;
  if (offset > size_ || bytes > size_ - offset) return IndexError_OutOfRange;
  auto &buffer = window.buffer;
  if (offset < window.begin || offset + bytes > window.end) {
    // Centroid order can jump across the whole file. Fetch only the blocks
    // intersecting this row unless the caller is scanning in input order.
    const size_t start = offset - offset % block_;
    const size_t need = padded(offset - start + bytes);
    window.begin = window.end = 0;
    if (sequential && !buffer.size()) GrowSnapshotWindow(buffer, need);
    if (buffer.size() < need) {
      buffer.clear();
      if (buffer.resize(need)) return IndexError_NoMemory;
    }
    const size_t n =
        sequential ? std::min(buffer.size(), padded(size_ - start)) : need;
    if (file_->read(start, buffer.data(), n) != n) return IndexError_ReadData;
    window.begin = start;
    window.end = start + n;
  }
  *out = buffer.data() + (offset - window.begin);
  return 0;
}

int IVFBuildRecords::init(size_t count, const std::string &prefix) try {
  if (file_ || !memory_.empty()) return IndexError_NoReady;
  if (count > std::numeric_limits<uint32_t>::max() ||
      count > std::numeric_limits<ssize_t>::max() / sizeof(Record) / 2)
    return IndexError_Overflow;

  // An empty prefix includes in-place overwrites, which must have all
  // storage ready before truncation. A single run needs no external merge.
  if (prefix.empty() || count <= kRunSize) {
    memory_.resize(count);
  } else {
    if (int ret = CreateTemporaryFile(prefix, file_)) return ret;
  }
  count_ = count;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

int IVFBuildRecords::begin_write() {
  size_t bytes = sizeof(Record);
  int ret =
      ProbeDirectIO(*file_, count_ * sizeof(Record), true, minimum_, bytes);
  block_ = bytes / sizeof(Record);
  return ret;
}

int IVFBuildRecords::write_file(size_t offset, const Record *records,
                                size_t count) {
  const size_t bytes = count * sizeof(Record);
  return file_->write(offset * sizeof(Record), records, bytes) == bytes
             ? 0
             : IndexError_WriteData;
}

// Run boundaries are block-aligned. Only the last block of a half can be
// short, and each pass must supply its own padding.
int IVFBuildRecords::write_run(size_t offset, Record *records, size_t count) {
  std::fill(records + count, records + padded(count), Record{});
  return write_file(offset, records, padded(count));
}

int IVFBuildRecords::read_run(size_t offset, Record *records,
                              size_t count) const {
  const size_t bytes = padded(count) * sizeof(Record);
  return file_->read(offset * sizeof(Record), records, bytes) == bytes
             ? 0
             : IndexError_ReadData;
}

int IVFBuildRecords::write(size_t index, const Record *records, size_t count) {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (!file_) {
    std::copy_n(records, count, memory_.begin() + index);
    return 0;
  }
  if (index != appended_) return IndexError_Mismatch;
  if (!count) return 0;
  if (!appended_) {
    if (int ret = begin_write()) return ret;
    // Small posting blocks arrive after the input reader has acquired its
    // mandatory workspace. Coalesce them without waiting for pool reclaim.
    if (!minimal_windows_ && count < kRunSize)
      (void)TryGrowWindow(write_window_, kRunSize * sizeof(Record));
  }
  auto &window = write_window_.data() ? write_window_ : minimum_;
  const size_t capacity = window.size() / sizeof(Record);
  if (!capacity ||
      (!pending_ && index % block_ == 0 && count % block_ == 0 &&
       count >= capacity &&
       reinterpret_cast<uintptr_t>(records) % (block_ * sizeof(Record)) == 0)) {
    if (int ret = write_file(index, records, count)) return ret;
    appended_ += count;
  } else {
    auto *out = reinterpret_cast<Record *>(window.data());
    while (count) {
      const size_t n = std::min(count, capacity - pending_);
      std::copy_n(records, n, out + pending_);
      pending_ += n;
      appended_ += n;
      count -= n;
      records += n;
      if (pending_ == capacity || appended_ == count_) {
        if (int ret = write_run(appended_ - pending_, out, pending_))
          return ret;
        pending_ = 0;
      }
    }
  }
  if (appended_ == count_) write_window_.clear();
  return 0;
}

int IVFBuildRecords::release_write_window(bool *released) {
  minimal_windows_ = true;
  *released = false;
  if (!write_window_.data()) return 0;

  // The table is still being appended. Only its final write can pad a tail.
  const auto *rows = reinterpret_cast<const Record *>(write_window_.data());
  const size_t tail = pending_ % block_;
  const size_t full = pending_ - tail;
  if (full) {
    if (int ret = write_file(appended_ - pending_, rows, full)) return ret;
  }
  if (tail) std::memcpy(minimum_.data(), rows + full, tail * sizeof(Record));
  pending_ = tail;
  write_window_.clear();
  *released = true;
  return 0;
}

bool IVFBuildRecords::release_read_ahead(ReadWindow &window) const {
  window.read_ahead = false;
  if (window.buffer.size() <= block_ * sizeof(Record)) return false;
  window.buffer.clear();
  window.begin = window.end = 0;
  return true;
}

int IVFBuildRecords::read(size_t index, Record *records, size_t count,
                          ReadWindow *window) const {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (!file_) {
    std::copy_n(memory_.begin() + index, count, records);
    return 0;
  }
  if (block_ == 1) return read_run(base_ + index, records, count);
  ReadWindow local;
  while (count) {
    const Record *data = nullptr;
    size_t n = count;
    int ret = read_batch(index, &n, &data, window ? *window : local);
    if (ret != 0) return ret;
    std::copy_n(data, n, records);
    count -= n;
    index += n;
    records += n;
  }
  return 0;
}

int IVFBuildRecords::read_key_batch(size_t index, size_t *count,
                                    const Record **data, ReadWindow &window) {
  if (appended_ != count_ || pending_) return IndexError_NoReady;
  // Between the final flush and sort, the aligned merge buffer is idle.
  // After sort consumes it, the mapping scan uses its own window.
  if (!minimum_.data()) return read_batch(index, count, data, window);
  minimum_.swap(window.buffer);
  AILEGO_DEFER([&] { minimum_.swap(window.buffer); });
  return read_batch(index, count, data, window);
}

int IVFBuildRecords::read_batch(size_t index, size_t *count,
                                const Record **data, ReadWindow &w) const {
  if (!direct_io() || index >= count_ || *count > count_ - index)
    return IndexError_OutOfRange;
  if (index < w.begin || index >= w.end) {
    // A label batch fits in one block. Read only that block until the
    // caller has consumed it and acquired the input row and source page.
    // Key column batches already request more than a block up front.
    const bool first_refill = w.begin == 0 && w.end == block_;
    if (!minimal_windows_ && w.read_ahead &&
        ((!w.buffer.data() && *count > block_) ||
         (first_refill && *count > 1))) {
      // Try once per scan. A failed resize keeps the current block intact.
      for (size_t n = kRunSize / 4; n > block_; n /= 2)
        if (TryGrowWindow(w.buffer, n * sizeof(Record))) break;
    }
    if (!w.buffer.data() && w.buffer.resize(block_ * sizeof(Record)) != 0)
      return IndexError_NoMemory;
    const size_t first = index - index % block_;
    const size_t n = std::min(count_ - first, w.buffer.size() / sizeof(Record));
    w.end = 0;
    if (int ret = read_run(base_ + first,
                           reinterpret_cast<Record *>(w.buffer.data()), n))
      return ret;
    w.begin = first;
    w.end = first + n;
  }
  *count = std::min(*count, w.end - index);
  *data = reinterpret_cast<const Record *>(w.buffer.data()) + (index - w.begin);
  return 0;
}

int IVFBuildRecords::sort() {
  if (!file_) {
    std::sort(memory_.begin(), memory_.end());
    return 0;
  }

  if (appended_ != count_) return IndexError_Mismatch;

  // Larger merge tiles can also displace source pages. Stop shrinking at
  // the direct I/O minimum or when three buffered tiles fit in one page.
  auto workspace = std::move(minimum_);
  size_t tile = kRunSize;
  const size_t page = ailego::MemoryLimitPool::page_buffer_size();
  while (tile > block_ && 3 * tile * sizeof(Record) > page &&
         !TryGrowWindow(workspace, 3 * tile * sizeof(Record)))
    tile /= 2;
  if (workspace.resize(3 * tile * sizeof(Record)) != 0)
    return IndexError_NoMemory;
  auto *left = reinterpret_cast<Record *>(workspace.data());
  auto *right = left + tile;
  auto *merged = right + tile;
  for (size_t first = 0; first < count_; first += tile) {
    const size_t n = std::min(tile, count_ - first);
    int ret = read_run(base_ + first, left, n);
    if (ret != 0) return ret;
    std::sort(left, left + n);
    ret = write_run(base_ + first, left, n);
    if (ret != 0) return ret;
  }

  for (size_t width = tile; width < count_; width *= 2) {
    const size_t output = padded(count_) - base_;
    for (size_t first = 0; first < count_;) {
      const size_t middle = std::min(first + width, count_);
      const size_t end = std::min(middle + width, count_);
      size_t l = first, r = middle, ln = 0, rn = 0, li = 0, ri = 0;
      size_t written = first, pending = 0;
      while (written < end) {
        if (li == ln && l < middle) {
          ln = std::min(tile, middle - l);
          const int ret = read_run(base_ + l, left, ln);
          if (ret != 0) return ret;
          l += ln;
          li = 0;
        }
        if (ri == rn && r < end) {
          rn = std::min(tile, end - r);
          const int ret = read_run(base_ + r, right, rn);
          if (ret != 0) return ret;
          r += rn;
          ri = 0;
        }
        if (ri == rn || (li < ln && !(right[ri] < left[li]))) {
          merged[pending++] = left[li++];
        } else {
          merged[pending++] = right[ri++];
        }
        if (pending == tile || written + pending == end) {
          const int ret = write_run(output + written, merged, pending);
          if (ret != 0) return ret;
          written += pending;
          pending = 0;
        }
      }
      first = end;
    }
    // Read directly from the final run, even when it ends in the second half.
    base_ = output;
  }
#if defined(__linux__) && !defined(__ANDROID__) && defined(POSIX_FADV_DONTNEED)
  if (block_ == 1) {
    // The other half is dead after the last merge. Keep the sorted half hot
    // for readers and retries. Cache advice has no bearing on correctness.
    const size_t bytes = count_ * sizeof(Record);
    (void)::posix_fadvise(file_->native_handle(), base_ ? 0 : bytes, bytes,
                          POSIX_FADV_DONTNEED);
  }
#endif
  return 0;
}

}  // namespace zvec::core
