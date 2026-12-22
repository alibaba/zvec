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

#include <sys/stat.h>
#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/result.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/buffer/external_cache.h>
#include "parquet_cache_mutex.h"

namespace arrow {
class Array;
class Buffer;
class ChunkedArray;
namespace io {
class RandomAccessFile;
}
}  // namespace arrow

namespace parquet {
class FileMetaData;
namespace arrow {
class FileReader;
}
}  // namespace parquet

namespace zvec {

namespace ailego {
struct ExternalCacheTestPeer;
}

namespace detail {
struct ParquetScanBufferLease;

struct ParquetScanLeaseRegistry {
  using Key = std::pair<int, int>;
  std::mutex mutex;
  std::map<Key, std::weak_ptr<ParquetScanBufferLease>> leases;
};

struct ParquetCacheBudget {
  size_t payload_capacity;
  size_t idle_limit;
};

inline ParquetCacheBudget GetParquetCacheBudget(
    const ailego::MemoryLimitPool &pool) {
  const size_t capacity = pool.capacity();
  // Queue backing is charged to the pool for its lifetime. Apply the
  // Parquet thresholds to the capacity left for live consumers.
  const size_t queue_bytes = std::min(pool.queue_metadata_used(), capacity);
  const size_t payload_capacity = capacity - queue_bytes;
  return {payload_capacity, queue_bytes + payload_capacity / 2};
}
}  // namespace detail

struct ParquetBufferID {
  int column{0};
  int row_group{0};
  uint64_t file_id{0};
  uint64_t device_id{0};
  int64_t mtime{0};
  uint64_t generation{0};

  ParquetBufferID() = default;
  ParquetBufferID(const std::string &filename,
                  const std::shared_ptr<arrow::io::RandomAccessFile> &file,
                  int column, int row_group);

  std::string_view filename() const noexcept {
    return source_ ? std::string_view(source_->filename) : std::string_view("");
  }

  std::shared_ptr<arrow::io::RandomAccessFile> opened_file() const noexcept {
    return source_ ? source_->file.lock() : nullptr;
  }

  arrow::Result<std::unique_ptr<parquet::arrow::FileReader>> open_reader()
      const;

  const std::string to_string() const;

 private:
  // Cache entries share the open identity without keeping the file alive.
  // The file pointer does not participate in hashing or equality.
  struct Source {
    std::string filename;
    std::weak_ptr<arrow::io::RandomAccessFile> file;
  };
  std::shared_ptr<const Source> source_;
};

struct ParquetFileContext {
  static arrow::Result<std::shared_ptr<const ParquetFileContext>> make(
      const std::string &filename,
      std::shared_ptr<arrow::io::RandomAccessFile> opened_file,
      std::unique_ptr<parquet::arrow::FileReader> *initial_reader = nullptr);

  ParquetFileContext(const std::string &filename,
                     std::shared_ptr<arrow::io::RandomAccessFile> opened_file)
      : file(std::move(opened_file)), buffer_id(filename, file, 0, 0) {}

  const std::shared_ptr<arrow::io::RandomAccessFile> file;
  const ParquetBufferID buffer_id;

 private:
  friend class ParquetBufferContextHandle;
  friend struct ailego::ExternalCacheTestPeer;
  // A slice may outlive the context. Its lease can unregister without
  // retaining the open file or accessing a destroyed mutex.
  const std::shared_ptr<detail::ParquetScanLeaseRegistry> scan_leases_ =
      std::make_shared<detail::ParquetScanLeaseRegistry>();
};

struct ParquetBufferIDHash {
  size_t operator()(const ParquetBufferID &buffer_id) const {
    size_t hash = std::hash<int>{}(1);
    hash = hash ^ (std::hash<uint64_t>{}(buffer_id.file_id));
    hash = hash * 31 + std::hash<uint64_t>{}(buffer_id.device_id);
    hash = hash * 31 + std::hash<int64_t>{}(buffer_id.mtime);
    hash = hash * 31 + std::hash<uint64_t>{}(buffer_id.generation);
    hash = hash * 31 + std::hash<int>{}(buffer_id.column);
    hash = hash * 31 + std::hash<int>{}(buffer_id.row_group);
    return hash;
  }
};

struct ParquetBufferIDEqual {
  bool operator()(const ParquetBufferID &a, const ParquetBufferID &b) const {
    if (a.filename() != b.filename()) {
      return false;
    }
    if (a.file_id != b.file_id) {
      return false;
    }
    if (a.device_id != b.device_id || a.generation != b.generation) {
      return false;
    }
    if (a.mtime != b.mtime) {
      return false;
    }
    return a.column == b.column && a.row_group == b.row_group;
  }
};

namespace detail {

struct ParquetBufferPayload {
  // Keep buffer owners alive longer than the non-owning views in arrow.
  std::vector<std::shared_ptr<arrow::Buffer>> arrow_refs{};
  std::shared_ptr<arrow::ChunkedArray> arrow{nullptr};
};

class ParquetBufferLoader {
 public:
  using Value = std::shared_ptr<arrow::ChunkedArray>;

  bool load(const ParquetBufferID &buffer_id, ParquetBufferPayload &payload,
            size_t &size);

  Value value(const ParquetBufferPayload &payload) const {
    return payload.arrow;
  }

  void clear(ParquetBufferPayload &payload) const;
};

struct ParquetFooterPayload {
  std::shared_ptr<parquet::FileMetaData> metadata{nullptr};
};

class ParquetFooterLoader {
 public:
  using Value = std::shared_ptr<parquet::FileMetaData>;

  bool load(const ParquetBufferID &buffer_id, ParquetFooterPayload &payload,
            size_t &size);

  Value value(const ParquetFooterPayload &payload) const {
    return payload.metadata;
  }

  void clear(ParquetFooterPayload &payload) const {
    payload.metadata.reset();
  }
};

}  // namespace detail

class ParquetBufferContextHandle {
 public:
  ParquetBufferContextHandle() = default;
  ParquetBufferContextHandle(ParquetBufferID buffer_id,
                             std::shared_ptr<arrow::ChunkedArray> arrow)
      : buffer_id_(std::move(buffer_id)), arrow_(std::move(arrow)) {}
  ParquetBufferContextHandle(const ParquetBufferContextHandle &handle);
  ParquetBufferContextHandle(ParquetBufferContextHandle &&handle)
      : buffer_id_(std::move(handle.buffer_id_)),
        arrow_(std::move(handle.arrow_)) {}

  ~ParquetBufferContextHandle();

  std::shared_ptr<arrow::ChunkedArray> data() {
    return arrow_;
  }

  // Synchronous access only; this handle must retain its pin throughout use.
  const arrow::ChunkedArray *borrowed_data() const & noexcept {
    return arrow_.get();
  }
  const arrow::ChunkedArray *borrowed_data() const && = delete;

  // Concurrent scans of this file share one budget reservation and cache pin
  // per live column/row group. Owned-copy fallback keeps the same allowance.
  std::shared_ptr<arrow::ChunkedArray> borrow_for_scan(
      const ParquetFileContext &context) &&;

 private:
  ParquetBufferID buffer_id_;
  std::shared_ptr<arrow::ChunkedArray> arrow_{nullptr};
};

class ParquetBufferPool {
 public:
  typedef std::shared_ptr<ParquetBufferPool> Pointer;

  ParquetBufferContextHandle acquire_buffer(ParquetBufferID buffer_id);

  // A resident-only pin never starts decoding or cache admission.
  ParquetBufferContextHandle try_acquire_buffer(ParquetBufferID buffer_id);

  // Return a leased or owned column. Admission misses may decode directly
  // under the same global limit. Reader errors are returned to the caller.
  arrow::Result<std::shared_ptr<arrow::ChunkedArray>> read_for_scan(
      const ParquetFileContext &context, int column, int row_group,
      std::unique_ptr<parquet::arrow::FileReader> &reader);

  // Resident-only lookup for scans: returns a leased or owned copy when the
  // column is already cached, or nullptr without starting any cold decode.
  arrow::Result<std::shared_ptr<arrow::ChunkedArray>> try_read_cached_for_scan(
      const ParquetFileContext &context, int column, int row_group);

  static constexpr int64_t kMaxInlineValueBytes = 4096;

  using SelectionPositions =
      std::vector<size_t, ailego::BudgetedAllocator<size_t>>;

  struct SelectedValues {
    // Unique selected rows in ascending physical order.
    std::shared_ptr<arrow::Array> values;
    // Empty when requested rows were strictly ascending without duplicates;
    // otherwise maps each request position to its index in `values`.
    SelectionPositions request_to_unique;
  };

  // A full column may not fit while another scan holds a lease.
  arrow::Result<SelectedValues> read_selected(
      const ParquetFileContext &context, int column, int row_group,
      const std::vector<uint64_t> &rows);

  // A nonnegative row permits a bounded copy under the shard's shared lock,
  // even under pressure. The callback must not reenter the pool. Large or
  // nested values use a pin or an owned decode outside the shard lock.
  template <typename Read>
  bool read_owned_column(const ParquetFileContext &context, int column,
                         int row_group, Read &&read, int64_t row = -1,
                         arrow::Status *failure = nullptr) {
    auto key = context.buffer_id;
    key.column = column;
    key.row_group = row_group;
    if (row >= 0) {
      auto copied = cache_for(key).read_if_cached(
          key,
          [&](const detail::ParquetBufferPayload &payload)
              -> std::optional<bool> {
            if (!payload.arrow || !small_owned_row(*payload.arrow, row))
              return std::nullopt;
            return read(*payload.arrow);
          });
      if (copied) return *copied;
    }
    arrow::Status error;
    auto data = acquire(key, &error);
    if (!data) {
      if (!error.ok()) {
        if (failure) *failure = error;
        return false;
      }
      // An admission miss has no pin to release. Keep the owned column
      // alive only until the caller has copied the selected values.
      auto owned = read_uncached(key);
      if (!owned.ok()) {
        if (failure) *failure = owned.status();
        return false;
      }
      return read(**owned);
    }
    auto unpin = ailego::ScopeGuard::Make([&] { release(key); });
    return read(*data);
  }

  // Shared evictable footer cache: active FileReaders hold a strong
  // FileMetaData reference while idle footers can be evicted by
  // BlockEvictionQueue to release their MemoryReservation.
  arrow::Result<std::shared_ptr<parquet::FileMetaData>> acquire_footer(
      const ParquetBufferID &buffer_id);

  static ParquetBufferPool &get_instance() {
    static ParquetBufferPool instance;
    return instance;
  }

  ParquetBufferPool(const ParquetBufferPool &) = delete;
  ParquetBufferPool &operator=(const ParquetBufferPool &) = delete;
  ParquetBufferPool(ParquetBufferPool &&) = delete;
  ParquetBufferPool &operator=(ParquetBufferPool &&) = delete;

 private:
  friend class ParquetBufferContextHandle;
  friend class ParquetRecordBatchReader;
  friend struct ailego::ExternalCacheTestPeer;

  // The Arrow allocations own their budget until the last buffer is freed.
  using Cache =
      ailego::ExternalCache<ParquetBufferID, detail::ParquetBufferPayload,
                            detail::ParquetBufferLoader, ParquetBufferIDHash,
                            ParquetBufferIDEqual, /*PayloadOwnsBudget=*/true,
                            detail::ParquetCacheMutex>;
  using FooterCache =
      ailego::ExternalCache<ParquetBufferID, detail::ParquetFooterPayload,
                            detail::ParquetFooterLoader, ParquetBufferIDHash,
                            ParquetBufferIDEqual, /*PayloadOwnsBudget=*/true,
                            detail::ParquetCacheMutex>;

  ParquetBufferPool() = default;

  static constexpr size_t kCacheShards = 16;
  struct alignas(AILEGO_CACHE_LINE_SIZE) CacheShard {
    Cache cache;
  };
  struct alignas(AILEGO_CACHE_LINE_SIZE) FooterCacheShard {
    FooterCache cache;
  };

  class LoadSlot {
   public:
    explicit LoadSlot(ParquetBufferPool &pool);
    ~LoadSlot();
    LoadSlot(const LoadSlot &) = delete;
    LoadSlot &operator=(const LoadSlot &) = delete;

   private:
    ParquetBufferPool &pool_;
  };

  Cache &cache_for(const ParquetBufferID &buffer_id);
  FooterCache &footer_cache_for(const ParquetBufferID &buffer_id);

  static bool small_owned_row(const arrow::ChunkedArray &column, int64_t row);

  arrow::Result<std::shared_ptr<arrow::ChunkedArray>> read_uncached(
      const ParquetBufferID &key,
      std::unique_ptr<parquet::arrow::FileReader> *reuse = nullptr);

  std::shared_ptr<arrow::ChunkedArray> acquire(const ParquetBufferID &buffer_id,
                                               arrow::Status *error = nullptr);

  std::shared_ptr<arrow::ChunkedArray> retain(const ParquetBufferID &buffer_id);

  void release(const ParquetBufferID &buffer_id);
  void release_footer(const ParquetBufferID &buffer_id);

 private:
  std::array<CacheShard, kCacheShards> caches_;
  std::array<FooterCacheShard, kCacheShards> footer_caches_;
  // Only load owners share the ceiling. Hits and waiters stay on their shard.
  std::mutex load_mutex_;
  std::condition_variable load_cv_;
  size_t active_loads_{0};
};

}  // namespace zvec
