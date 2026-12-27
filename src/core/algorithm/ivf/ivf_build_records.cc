// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "ivf_build_records.h"
#include <algorithm>
#include <limits>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>

namespace zvec::core {
namespace {

constexpr size_t kRunSize = 64 * 1024 / sizeof(IVFBuildRecords::Record);

}  // namespace

int IVFBuildRecords::init(size_t count, const std::string &prefix) {
  if (file_ || !memory_.empty()) return IndexError_NoReady;
  if (count > std::numeric_limits<uint32_t>::max() ||
      count > std::numeric_limits<size_t>::max() / sizeof(Record) / 2)
    return IndexError_Overflow;

  // Existing targets require resident records. For new targets the label and
  // key tables coexist during dump, each with its own page table if spilled.
  const size_t file_bytes = 2 * count * sizeof(Record);
  const auto resident = ailego::BudgetedAllocator<Record>::charge_bytes(count);
  if (prefix.empty() || count == 0 ||
      resident <= TemporaryBufferStorage::EstimatedOverheadBytes(file_bytes)) {
    memory_.resize(count);
  } else {
    const int ret = TemporaryBufferStorage::CreateWithDefault(
        prefix, "ivf-records", file_bytes, &file_);
    if (ret != 0) return ret;
  }
  count_ = count;
  return 0;
}

int IVFBuildRecords::write(size_t index, const Record *records, size_t count) {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (file_)
    return file_->write((base_ + index) * sizeof(Record), records,
                        count * sizeof(Record));
  std::copy_n(records, count, memory_.begin() + index);
  return 0;
}

int IVFBuildRecords::read(size_t index, Record *records, size_t count) const {
  if (index > count_ || count > count_ - index) return IndexError_OutOfRange;
  if (file_)
    return file_->read((base_ + index) * sizeof(Record), records,
                       count * sizeof(Record));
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
          const int ret = file_->write((output + written) * sizeof(Record),
                                       merged, pending * sizeof(Record));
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
  return file_->flush();
}

}  // namespace zvec::core
