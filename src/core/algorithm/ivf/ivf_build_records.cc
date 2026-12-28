// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "ivf_build_records.h"
#include <algorithm>
#include <filesystem>
#include <limits>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#if defined(__linux__) && !defined(__ANDROID__)
#include <fcntl.h>
#endif

namespace zvec::core {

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
    file_ = std::move(file);
  }
  count_ = count;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

int IVFBuildRecords::write_file(size_t offset, const Record *records,
                                size_t count) {
  const size_t bytes = count * sizeof(Record);
  return file_->write(offset * sizeof(Record), records, bytes) == bytes
             ? 0
             : IndexError_WriteData;
}

int IVFBuildRecords::write(size_t index, const Record *records, size_t count) {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (file_) return write_file(base_ + index, records, count);
  std::copy_n(records, count, memory_.begin() + index);
  return 0;
}

int IVFBuildRecords::read(size_t index, Record *records, size_t count) const {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (file_) {
    const size_t bytes = count * sizeof(Record);
    return file_->read((base_ + index) * sizeof(Record), records, bytes) ==
                   bytes
               ? 0
               : IndexError_ReadData;
  }
  std::copy_n(memory_.begin() + index, count, records);
  return 0;
}

int IVFBuildRecords::sort() {
  if (!file_) {
    std::sort(memory_.begin(), memory_.end());
    return 0;
  }

  // Shrink optional read-ahead before asking for the minimum workspace.
  ailego::BudgetedMappedBuffer workspace;
  size_t tile = kRunSize;
  while (tile > 1 && !workspace.try_resize(3 * tile * sizeof(Record)))
    tile /= 2;
  if (workspace.resize(3 * tile * sizeof(Record)) != 0)
    return IndexError_NoMemory;
  auto *left = reinterpret_cast<Record *>(workspace.data());
  auto *right = left + tile;
  auto *merged = right + tile;
  for (size_t first = 0; first < count_; first += tile) {
    const size_t n = std::min(tile, count_ - first);
    int ret = read(first, left, n);
    if (ret != 0) return ret;
    std::sort(left, left + n);
    ret = write(first, left, n);
    if (ret != 0) return ret;
  }

  for (size_t width = tile; width < count_; width *= 2) {
    const size_t output = count_ - base_;
    for (size_t first = 0; first < count_;) {
      const size_t middle = std::min(first + width, count_);
      const size_t end = std::min(middle + width, count_);
      size_t l = first, r = middle, ln = 0, rn = 0, li = 0, ri = 0;
      size_t written = first, pending = 0;
      while (written < end) {
        if (li == ln && l < middle) {
          ln = std::min(tile, middle - l);
          const int ret = read(l, left, ln);
          if (ret != 0) return ret;
          l += ln;
          li = 0;
        }
        if (ri == rn && r < end) {
          rn = std::min(tile, end - r);
          const int ret = read(r, right, rn);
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
          const int ret = write_file(output + written, merged, pending);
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
  // The other half is dead after the last merge. Keep the sorted half hot
  // for readers and retries. Cache advice has no bearing on correctness.
  const size_t bytes = count_ * sizeof(Record);
  (void)::posix_fadvise(file_->native_handle(), base_ ? 0 : bytes, bytes,
                        POSIX_FADV_DONTNEED);
#endif
  return 0;
}

}  // namespace zvec::core
