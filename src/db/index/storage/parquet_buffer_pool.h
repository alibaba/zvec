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
#include <zvec/ailego/buffer/external_cache.h>
#include "parquet_cache_mutex.h"

namespace arrow {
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
  ParquetBufferID(const ParquetBufferID &other) noexcept
      : column(other.column),
        row_group(other.row_group),
        file_id(other.file_id),
        device_id(other.device_id),
        mtime(other.mtime),
        generation(other.generation),
        source_(other.identity().source_) {}
  ParquetBufferID(ParquetBufferID &&) = default;
  ParquetBufferID &operator=(const ParquetBufferID &other) noexcept {
    if (this != &other) *this = ParquetBufferID(other);
    return *this;
  }
  ParquetBufferID &operator=(ParquetBufferID &&) = default;
  ParquetBufferID(const std::string &filename,
                  const std::shared_ptr<arrow::io::RandomAccessFile> &file,
                  int column, int row_group,
                  const std::shared_ptr<parquet::FileMetaData> &metadata = {});

  std::string_view filename() const noexcept {
    const auto &source = identity().source_;
    return source ? std::string_view(source->filename) : std::string_view("");
  }

  std::shared_ptr<arrow::io::RandomAccessFile> opened_file() const noexcept {
    const auto &source = identity().source_;
    return source ? source->file.lock() : nullptr;
  }

  arrow::Result<std::unique_ptr<parquet::arrow::FileReader>> open_reader()
      const;

  const std::string to_string() const;

 private:
  friend class ParquetBufferPool;

  const ParquetBufferID &identity() const noexcept {
    return borrowed_identity_ ? *borrowed_identity_ : *this;
  }

  // Only the synchronous pool callback can create a borrowed lookup key.
  // Any copy (including insertion into the cache) materializes ownership.
  static ParquetBufferID borrowed(const ParquetBufferID &source, int column,
                                  int row_group) noexcept {
    ParquetBufferID key;
    key.column = column;
    key.row_group = row_group;
    key.file_id = source.file_id;
    key.device_id = source.device_id;
    key.mtime = source.mtime;
    key.generation = source.generation;
    key.borrowed_identity_ = &source.identity();
    return key;
  }

  // Cache entries share the open identity without keeping the file or its
  // footer alive. Neither pointer participates in hashing or equality.
  struct Source {
    std::string filename;
    std::weak_ptr<arrow::io::RandomAccessFile> file;
    std::weak_ptr<parquet::FileMetaData> metadata;
  };
  std::shared_ptr<const Source> source_;
  const ParquetBufferID *borrowed_identity_{nullptr};
};

struct ParquetFileContext {
  static arrow::Result<std::shared_ptr<const ParquetFileContext>> make(
      const std::string &filename,
      std::shared_ptr<arrow::io::RandomAccessFile> opened_file,
      std::unique_ptr<parquet::arrow::FileReader> *initial_reader = nullptr);

  ParquetFileContext(const std::string &filename,
                     std::shared_ptr<arrow::io::RandomAccessFile> opened_file,
                     std::shared_ptr<parquet::FileMetaData> footer = {})
      : file(std::move(opened_file)),
        metadata(std::move(footer)),
        buffer_id(filename, file, 0, 0, metadata) {}

  const std::shared_ptr<arrow::io::RandomAccessFile> file;
  const std::shared_ptr<parquet::FileMetaData> metadata;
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
  std::shared_ptr<arrow::ChunkedArray> arrow{nullptr};
  std::vector<std::shared_ptr<arrow::Buffer>> arrow_refs{};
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

  // Returned arrays retain the cache pin through their buffers. Returns null
  // when the shared scan lease budget is exhausted; the handle stays usable.
  std::shared_ptr<arrow::ChunkedArray> borrow_for_scan() &&;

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

  static constexpr int64_t kMaxInlineValueBytes = 4096;

  // A nonnegative row permits a bounded copy under the shard's shared lock,
  // even under pressure. The callback must not reenter the pool. Large or
  // nested values use a pin or an owned decode outside the shard lock.
  template <typename Read>
  bool read_owned_column(const ParquetFileContext &context, int column,
                         int row_group, Read &&read, int64_t row = -1) {
    auto key = ParquetBufferID::borrowed(context.buffer_id, column, row_group);
    if (row >= 0) {
      auto copied = cache_for(key).read_if_cached(
          key,
          [&](const detail::ParquetBufferPayload &payload)
              -> std::optional<bool> {
            if (!payload.arrow || !small_owned_row(*payload.arrow, row))
              return std::nullopt;
            return std::forward<Read>(read)(*payload.arrow);
          });
      if (copied) return *copied;
    }
    // A borrowed key never enters a movable handle. The context outlives
    // both the synchronous callback and its pin, including on exceptions.
    arrow::Status error;
    auto data = acquire(key, &error);
    if (!data) {
      if (!error.ok()) return false;
      // An admission miss has no pin to release. Keep the owned column
      // alive only until the caller has copied the selected values.
      auto owned = read_uncached(key);
      return owned.ok() && std::forward<Read>(read)(**owned);
    }
    auto unpin = ailego::ScopeGuard::Make([&] { release(key); });
    return std::forward<Read>(read)(*data);
  }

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
  friend struct ailego::ExternalCacheTestPeer;

  using Cache =
      ailego::ExternalCache<ParquetBufferID, detail::ParquetBufferPayload,
                            detail::ParquetBufferLoader, ParquetBufferIDHash,
                            ParquetBufferIDEqual, false,
                            detail::ParquetCacheMutex>;

  ParquetBufferPool() = default;

  static constexpr size_t kCacheShards = 16;
  struct alignas(AILEGO_CACHE_LINE_SIZE) CacheShard {
    Cache cache;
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

  static bool small_owned_row(const arrow::ChunkedArray &column, int64_t row);

  arrow::Result<std::shared_ptr<arrow::ChunkedArray>> read_uncached(
      const ParquetBufferID &key,
      std::unique_ptr<parquet::arrow::FileReader> *reuse = nullptr);

  std::shared_ptr<arrow::ChunkedArray> acquire(const ParquetBufferID &buffer_id,
                                               arrow::Status *error = nullptr);

  std::shared_ptr<arrow::ChunkedArray> retain(const ParquetBufferID &buffer_id);

  void release(const ParquetBufferID &buffer_id);

 private:
  std::array<CacheShard, kCacheShards> caches_;
  // Only load owners share the ceiling. Hits and waiters stay on their shard.
  std::mutex load_mutex_;
  std::condition_variable load_cv_;
  size_t active_loads_{0};
};

}  // namespace zvec
