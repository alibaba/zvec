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
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/hash/crc32c.h>
#include <zvec/core/framework/index_dumper.h>
#include "utility/temporary_buffer_storage.h"

namespace zvec::core {

// Fixed-size build payload. Keep small mappings in charged memory when a
// writable scratch pool would cost more than the payload itself.
// Callers only keep bounded row/batch scratch. A failed pool-backed allocation
// never silently falls back to an uncharged heap allocation.
class DiskAnnKeyMapping {
 public:
  DiskAnnKeyMapping() = default;
  DiskAnnKeyMapping(DiskAnnKeyMapping &&) = default;
  DiskAnnKeyMapping &operator=(DiskAnnKeyMapping &&) = default;
  DiskAnnKeyMapping(const DiskAnnKeyMapping &) = delete;
  DiskAnnKeyMapping &operator=(const DiskAnnKeyMapping &) = delete;

  int init(size_t bytes, const std::string &scratch_prefix) {
    DiskAnnKeyMapping candidate;
    if (ailego::MemoryLimitPool::get_instance().capacity() &&
        bytes > TemporaryBufferStorage::EstimatedOverheadBytes(bytes)) {
      int ret = TemporaryBufferStorage::CreateWithDefault(
          scratch_prefix, "zvec-diskann-keys", bytes, &candidate.file_);
      if (ret != 0) return ret;
    } else {
      candidate.memory_.resize(bytes);
    }
    candidate.size_ = bytes;
    *this = std::move(candidate);
    return 0;
  }

  int read(size_t offset, void *out, size_t bytes) const {
    if (offset > size_ || bytes > size_ - offset || (!out && bytes))
      return IndexError_InvalidArgument;
    if (!bytes) return 0;
    if (file_) return file_->read(offset, out, bytes);
    std::memcpy(out, memory_.data() + offset, bytes);
    return 0;
  }

  int write(size_t offset, const void *data, size_t bytes) {
    if (offset > size_ || bytes > size_ - offset || (!data && bytes))
      return IndexError_InvalidArgument;
    if (!bytes) return 0;
    if (file_) return file_->write(offset, data, bytes);
    std::memcpy(memory_.data() + offset, data, bytes);
    return 0;
  }

  int dump(const IndexDumper::Pointer &dumper, const std::string &id,
           size_t alignment = 32) const try {
    if (!dumper || alignment == 0) return IndexError_InvalidArgument;
    if (!size_) return 0;
    ailego::BudgetedVector<uint8_t> scratch;
    if (file_) scratch.resize(std::min<size_t>(size_, 64 * 1024));
    uint32_t crc = 0;
    for (size_t offset = 0; offset < size_;) {
      const size_t bytes =
          file_ ? std::min(scratch.size(), size_ - offset) : size_;
      const void *data = memory_.data();
      if (file_) {
        int ret = read(offset, scratch.data(), bytes);
        if (ret != 0) return ret;
        data = scratch.data();
      }
      crc = ailego::Crc32c::Hash(data, bytes, crc);
      if (dumper->write(data, bytes) != bytes) return IndexError_WriteData;
      offset += bytes;
    }
    const size_t padding_size = (alignment - (size_ % alignment)) % alignment;
    const uint8_t padding[4096]{};
    for (size_t left = padding_size; left;) {
      const size_t bytes = std::min(left, sizeof(padding));
      if (dumper->write(padding, bytes) != bytes) return IndexError_WriteData;
      left -= bytes;
    }
    return dumper->append(id, size_, padding_size, crc);
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_WriteData;
  }

  size_t size() const {
    return size_;
  }
  bool paged() const {
    return file_ != nullptr;
  }

  int truncate(size_t bytes) {
    if (bytes > size_) return IndexError_InvalidArgument;
    size_ = bytes;
    return 0;
  }

 private:
  size_t size_{0};
  TemporaryBufferStorage::Pointer file_;
  ailego::BudgetedVector<uint8_t> memory_;
};

struct DiskAnnKeyOrderRecord {
  uint64_t key{0};
  uint32_t id{0};
  uint32_t padding{0};
};

// Sort tiles in place and alternate merge passes between the two halves of
// one scratch segment. This keeps only three bounded tiles in memory.
inline int SortDiskAnnKeys(DiskAnnKeyMapping *records, size_t count) {
  using T = DiskAnnKeyOrderRecord;
  if (count < 2) return 0;
  auto less = [](const T &a, const T &b) {
    return a.key != b.key ? a.key < b.key : a.id < b.id;
  };
  const size_t tile = std::min<size_t>(count, 4096);
  ailego::BudgetedVector<T> workspace(tile == count ? tile : 3 * tile);
  T *left = workspace.data();
  for (size_t first = 0; first < count; first += tile) {
    const size_t n = std::min(tile, count - first);
    int ret = records->read(first * sizeof(T), left, n * sizeof(T));
    if (ret != 0) return ret;
    std::sort(left, left + n, less);
    ret = records->write(first * sizeof(T), left, n * sizeof(T));
    if (ret != 0) return ret;
  }
  if (count <= tile) return 0;
  size_t input_base = 0;
  size_t output_base = count * sizeof(T);
  T *right = left + tile;
  T *merged = right + tile;
  int ret = 0;
  for (size_t width = tile; width < count;) {
    for (size_t first = 0; first < count;) {
      const size_t middle = first + std::min(width, count - first);
      const size_t end = middle + std::min(width, count - middle);
      size_t l = first, r = middle, ln = 0, rn = 0, li = 0, ri = 0;
      size_t written = first, pending = 0;
      while (l < middle || r < end || li < ln || ri < rn) {
        if (li == ln && l < middle) {
          ln = std::min(tile, middle - l);
          ret = records->read(input_base + l * sizeof(T), left, ln * sizeof(T));
          if (ret != 0) return ret;
          l += ln;
          li = 0;
        }
        if (ri == rn && r < end) {
          rn = std::min(tile, end - r);
          ret =
              records->read(input_base + r * sizeof(T), right, rn * sizeof(T));
          if (ret != 0) return ret;
          r += rn;
          ri = 0;
        }
        if (ri == rn || (li < ln && !less(right[ri], left[li]))) {
          merged[pending++] = left[li++];
        } else {
          merged[pending++] = right[ri++];
        }
        if (pending == tile) {
          ret = records->write(output_base + written * sizeof(T), merged,
                               pending * sizeof(T));
          if (ret != 0) return ret;
          written += pending;
          pending = 0;
        }
      }
      if (pending) {
        ret = records->write(output_base + written * sizeof(T), merged,
                             pending * sizeof(T));
        if (ret != 0) return ret;
      }
      first = end;
    }
    std::swap(input_base, output_base);
    width = width > count / 2 ? count : width * 2;
  }
  if (input_base != 0) {
    for (size_t first = 0; first < count; first += tile) {
      const size_t bytes = std::min(tile, count - first) * sizeof(T);
      ret = records->read(input_base + first * sizeof(T), left, bytes);
      if (ret != 0) return ret;
      ret = records->write(first * sizeof(T), left, bytes);
      if (ret != 0) return ret;
    }
  }
  return 0;
}

template <typename ReadKey>
int BuildDiskAnnKeyMapping(size_t count, ReadKey &&read_key,
                           DiskAnnKeyMapping *mapping,
                           const std::string &scratch_prefix) try {
  if (!mapping || count > std::numeric_limits<uint32_t>::max() ||
      count > std::numeric_limits<size_t>::max() / 2 /
                  sizeof(DiskAnnKeyOrderRecord))
    return IndexError_InvalidArgument;
  DiskAnnKeyMapping records;
  const size_t copies = count > 4096 ? 2 : 1;
  int ret = records.init(copies * count * sizeof(DiskAnnKeyOrderRecord),
                         scratch_prefix);
  if (ret != 0) return ret;
  const size_t tile = 4096;
  ailego::BudgetedVector<DiskAnnKeyOrderRecord> batch(std::min(tile, count));
  for (size_t first = 0; first < count; first += tile) {
    const size_t n = std::min(tile, count - first);
    for (size_t i = 0; i < n; ++i) {
      batch[i].id = static_cast<uint32_t>(first + i);
      ret = read_key(first + i, &batch[i].key);
      if (ret != 0) return ret;
    }
    ret = records.write(first * sizeof(DiskAnnKeyOrderRecord), batch.data(),
                        n * sizeof(DiskAnnKeyOrderRecord));
    if (ret != 0) return ret;
  }
  ret = SortDiskAnnKeys(&records, count);
  if (ret != 0) return ret;
  // Compact ids into the front of the same file. Every input tile is consumed
  // before its prefix is overwritten, so no second result file is needed.
  ailego::BudgetedVector<uint32_t> ids(batch.size());
  for (size_t first = 0; first < count; first += tile) {
    const size_t n = std::min(tile, count - first);
    ret = records.read(first * sizeof(DiskAnnKeyOrderRecord), batch.data(),
                       n * sizeof(DiskAnnKeyOrderRecord));
    if (ret != 0) return ret;
    for (size_t i = 0; i < n; ++i) ids[i] = batch[i].id;
    ret = records.write(first * sizeof(uint32_t), ids.data(),
                        n * sizeof(uint32_t));
    if (ret != 0) return ret;
  }
  ret = records.truncate(count * sizeof(uint32_t));
  if (ret != 0) return ret;
  *mapping = std::move(records);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

}  // namespace zvec::core
