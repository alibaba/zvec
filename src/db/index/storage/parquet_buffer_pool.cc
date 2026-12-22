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

#include "parquet_buffer_pool.h"
#include <atomic>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_set>
#include <arrow/array/array_binary.h>
#include <arrow/array/builder_base.h>
#include <arrow/array/builder_binary.h>
#include <arrow/array/concatenate.h>
#include <arrow/array/util.h>
#include <arrow/io/file.h>
#include <arrow/ipc/reader.h>
#include <arrow/pretty_print.h>
#include <arrow/result.h>
#include <arrow/status.h>
#include <arrow/table.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include "parquet_memory_pool.h"

#if defined(_WIN32) || defined(_WIN64)
#include <io.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace zvec {

arrow::Result<std::shared_ptr<const ParquetFileContext>>
ParquetFileContext::make(
    const std::string &filename,
    std::shared_ptr<arrow::io::RandomAccessFile> opened_file,
    std::unique_ptr<parquet::arrow::FileReader> *initial_reader) {
  if (auto *mapped =
          dynamic_cast<arrow::io::MemoryMappedFile *>(opened_file.get())) {
    // Keep the existing pread-based cache loader without reopening a path
    // that may now refer to another file.
    const int source_fd = mapped->file_descriptor();
    if (source_fd < 0) {
      return arrow::Status::IOError("Opened parquet file is closed: ",
                                    filename);
    }
#if defined(_WIN32) || defined(_WIN64)
    int fd = _dup(source_fd);
#else
    int fd = fcntl(source_fd, F_DUPFD_CLOEXEC, 0);
#endif
    if (fd < 0) {
      return arrow::Status::IOError("Failed to duplicate opened parquet file: ",
                                    filename);
    }
    auto readable =
        arrow::io::ReadableFile::Open(fd, detail::parquet_memory_pool());
    if (!readable.ok()) {
#if defined(_WIN32) || defined(_WIN64)
      _close(fd);
#else
      close(fd);
#endif
      return readable.status();
    }
    opened_file = std::move(readable).ValueOrDie();
  }
  auto context = std::shared_ptr<const ParquetFileContext>(
      std::make_shared<ParquetFileContext>(filename, std::move(opened_file)));
  if (initial_reader) {
    ARROW_ASSIGN_OR_RAISE(*initial_reader, context->buffer_id.open_reader());
  }
  return context;
}

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>>
ParquetBufferID::open_reader() const {
  auto file = opened_file();
  if (!file) return arrow::Status::IOError("Parquet file is no longer open");
  // Share parsed footers through the evictable cache so cold files can release
  // their footer reservation under pressure while active readers stay pinned.
  ARROW_ASSIGN_OR_RAISE(
      auto metadata, ParquetBufferPool::get_instance().acquire_footer(*this));
  return detail::open_managed_parquet_reader(file, std::move(metadata));
}

ParquetBufferID::ParquetBufferID(
    const std::string &filename,
    const std::shared_ptr<arrow::io::RandomAccessFile> &file, int column,
    int row_group)
    : column(column),
      row_group(row_group),
      source_(std::make_shared<const Source>(Source{filename, file})) {
  int fd = -1;
  if (auto *readable = dynamic_cast<arrow::io::ReadableFile *>(file.get())) {
    fd = readable->file_descriptor();
  } else if (auto *mapped =
                 dynamic_cast<arrow::io::MemoryMappedFile *>(file.get())) {
    fd = mapped->file_descriptor();
  }
  // Identify the opened file, so a pathname replacement cannot mix the
  // cache identity with bytes from a different file.
#if defined(_WIN32) || defined(_WIN64)
  BY_HANDLE_FILE_INFORMATION info;
  if (fd >= 0 && GetFileInformationByHandle(
                     reinterpret_cast<HANDLE>(_get_osfhandle(fd)), &info)) {
    file_id =
        (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
    device_id = info.dwVolumeSerialNumber;
    mtime = static_cast<int64_t>(
        (static_cast<uint64_t>(info.ftLastWriteTime.dwHighDateTime) << 32) |
        info.ftLastWriteTime.dwLowDateTime);
    return;
  }
#else
  struct stat file_stat;
  if (fd >= 0 && fstat(fd, &file_stat) == 0) {
    file_id = file_stat.st_ino;
    device_id = file_stat.st_dev;
#if defined(__APPLE__)
    mtime = static_cast<int64_t>(file_stat.st_mtimespec.tv_sec) * 1000000000 +
            file_stat.st_mtimespec.tv_nsec;
#else
    mtime = static_cast<int64_t>(file_stat.st_mtim.tv_sec) * 1000000000 +
            file_stat.st_mtim.tv_nsec;
#endif
    return;
  }
#endif
  // Backends without a local descriptor cannot safely share a pathname
  // identity across opens. Isolate their caches for this open lifetime.
  static std::atomic<uint64_t> next_generation{1};
  generation = next_generation.fetch_add(1, std::memory_order_relaxed);
}

const std::string ParquetBufferID::to_string() const {
  std::string msg{"Buffer["};
  msg += "parquet: " + std::string(filename()) + "[" + std::to_string(file_id) +
         "]" + ", column: " + std::to_string(column) +
         ", row_group: " + std::to_string(row_group);
  msg += ", mtime: " + std::to_string(mtime);
  msg += ", device: " + std::to_string(device_id) +
         ", generation: " + std::to_string(generation);
  msg += "]";
  return msg;
}

ParquetBufferContextHandle::ParquetBufferContextHandle(
    const ParquetBufferContextHandle &handle)
    : buffer_id_(handle.buffer_id_) {
  if (handle.arrow_) {
    arrow_ = ParquetBufferPool::get_instance().retain(buffer_id_);
  }
}

ParquetBufferContextHandle::~ParquetBufferContextHandle() {
  if (arrow_) {
    ParquetBufferPool::get_instance().release(buffer_id_);
  }
}

namespace {
// Bound outstanding borrowed scan buffers across readers. Leave most of the
// managed pool available for loads; retained batches fall back to owned copies.
std::atomic<size_t> scan_lease_bytes{0};

bool ScanBufferBytes(const std::shared_ptr<arrow::ArrayData> &data,
                     size_t limit, size_t *bytes) {
  for (const auto &buffer : data->buffers) {
    if (!buffer) continue;
    const auto size = static_cast<size_t>(buffer->capacity());
    if (size > limit - *bytes) return false;
    *bytes += size;
  }
  for (const auto &child : data->child_data) {
    if (!ScanBufferBytes(child, limit, bytes)) return false;
  }
  return !data->dictionary || ScanBufferBytes(data->dictionary, limit, bytes);
}

}  // namespace

namespace detail {
struct ParquetScanBufferLease {
  ~ParquetScanBufferLease() {
    if (auto live = registry.lock()) {
      std::lock_guard<std::mutex> lock(live->mutex);
      auto it = live->leases.find(key);
      // A concurrent reader may already have replaced our expired entry.
      if (it != live->leases.end() && it->second.expired())
        live->leases.erase(it);
    }
    // Publish budget availability only after releasing the cache pin.
    handle.reset();
    scan_lease_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  }
  std::optional<ParquetBufferContextHandle> handle;
  std::weak_ptr<ParquetScanLeaseRegistry> registry;
  ParquetScanLeaseRegistry::Key key;
  size_t bytes{0};
};
}  // namespace detail

namespace {
using ScanBufferLease = detail::ParquetScanBufferLease;

std::shared_ptr<arrow::ArrayData> LeaseArrayData(
    const std::shared_ptr<arrow::ArrayData> &source,
    const std::shared_ptr<ScanBufferLease> &lease) {
  auto data = source->Copy();
  for (auto &buffer : data->buffers) {
    if (buffer) buffer = std::shared_ptr<arrow::Buffer>(lease, buffer.get());
  }
  for (auto &child : data->child_data) child = LeaseArrayData(child, lease);
  if (data->dictionary) {
    data->dictionary = LeaseArrayData(data->dictionary, lease);
  }
  return data;
}

std::shared_ptr<ScanBufferLease> MakeScanLease(
    ParquetBufferContextHandle &handle) {
  const auto *source = handle.borrowed_data();
  if (!source) return nullptr;
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto budget = detail::GetParquetCacheBudget(pool);
  // Borrowing pins already-accounted cache buffers; it allocates no data.
  // Use idle headroom to avoid copying an otherwise resident scan. Keep at
  // least three quarters reclaimable, and restore the smaller bound when
  // live consumers use more than half the pool. Existing leases stay valid.
  const size_t limit =
      budget.payload_capacity / (pool.used() <= budget.idle_limit ? 4 : 8);
  size_t bytes = 0;
  for (const auto &chunk : source->chunks()) {
    if (!ScanBufferBytes(chunk->data(), limit, &bytes)) return nullptr;
  }
  auto lease = std::make_shared<ScanBufferLease>();
  size_t used = scan_lease_bytes.load(std::memory_order_relaxed);
  do {
    if (used > limit || bytes > limit - used) return nullptr;
  } while (!scan_lease_bytes.compare_exchange_weak(used, used + bytes,
                                                   std::memory_order_relaxed));
  lease->bytes = bytes;
  lease->handle.emplace(std::move(handle));
  return lease;
}

std::shared_ptr<arrow::ChunkedArray> MakeLeasedColumn(
    const std::shared_ptr<ScanBufferLease> &lease) {
  if (!lease) return nullptr;
  const auto *source = lease->handle->borrowed_data();
  arrow::ArrayVector chunks;
  chunks.reserve(source->num_chunks());
  for (const auto &chunk : source->chunks()) {
    chunks.push_back(arrow::MakeArray(LeaseArrayData(chunk->data(), lease)));
  }
  return std::make_shared<arrow::ChunkedArray>(std::move(chunks),
                                               source->type());
}

bool RetainParquetColumnBuffers(
    const std::shared_ptr<arrow::ArrayData> &data,
    detail::ParquetBufferPayload &payload, size_t &size,
    std::unordered_set<const arrow::Buffer *> &seen) {
  for (auto &buffer : data->buffers) {
    if (!buffer) continue;
    if (seen.insert(buffer.get()).second) {
      const auto bytes = static_cast<size_t>(buffer->capacity());
      if (bytes > (std::numeric_limits<size_t>::max)() - size) return false;
      payload.arrow_refs.push_back(buffer);
      size += bytes;
    }
    // Cache ownership belongs to arrow_refs, including nested values and
    // dictionaries. Consumers either hold a pin or copy the selected data.
    buffer =
        std::shared_ptr<arrow::Buffer>(buffer.get(), [](arrow::Buffer *) {});
  }
  for (const auto &child : data->child_data) {
    if (!RetainParquetColumnBuffers(child, payload, size, seen)) return false;
  }
  return !data->dictionary ||
         RetainParquetColumnBuffers(data->dictionary, payload, size, seen);
}
}  // namespace

std::shared_ptr<arrow::ChunkedArray>
ParquetBufferContextHandle::borrow_for_scan(
    const ParquetFileContext &context) && {
  if (!arrow_) return nullptr;
  std::shared_ptr<ScanBufferLease> lease;
  const auto &registry = context.scan_leases_;
  const detail::ParquetScanLeaseRegistry::Key key{buffer_id_.column,
                                                  buffer_id_.row_group};
  {
    std::lock_guard<std::mutex> lock(registry->mutex);
    auto it = registry->leases.find(key);
    if (it != registry->leases.end()) lease = it->second.lock();
    if (lease && !ParquetBufferIDEqual{}(lease->handle->buffer_id_, buffer_id_))
      return nullptr;
    if (!lease) {
      lease = MakeScanLease(*this);
      if (!lease) return nullptr;
      registry->leases.insert_or_assign(key, lease);
      lease->key = key;
      lease->registry = registry;
    }
  }
  // A reused lease already owns its pin. Consume this redundant handle only
  // after successful lookup; admission failure must leave it usable for copy.
  ParquetBufferContextHandle redundant(std::move(*this));
  return MakeLeasedColumn(lease);
}

namespace {
// ExternalCache forwards loader exceptions to every waiter in the flight.
// Preserve Arrow's status through that channel so only admission failures
// yield an empty cache result that can be retried as an owned scan read.
struct ParquetReadFailure {
  arrow::Status status;
};

arrow::Result<std::shared_ptr<arrow::ChunkedArray>> ReadFullColumn(
    parquet::arrow::FileReader &reader, const ParquetBufferID &key) {
  std::shared_ptr<arrow::ChunkedArray> column;
  ARROW_RETURN_NOT_OK(
      reader.RowGroup(key.row_group)->Column(key.column)->Read(&column));
  // With a cached footer, early EOF can produce a successful short read.
  // Reject it before the cache publishes the column to subsequent readers.
  const auto group =
      reader.parquet_reader()->metadata()->RowGroup(key.row_group);
  if (!column || column->length() != group->num_rows()) {
    return arrow::Status::IOError("Unexpected Parquet row group length");
  }
  return column;
}
}  // namespace

bool detail::ParquetBufferLoader::load(const ParquetBufferID &buffer_id,
                                       ParquetBufferPayload &payload,
                                       size_t &size) {
  auto reader_result = buffer_id.open_reader();
  if (!reader_result.ok()) throw ParquetReadFailure{reader_result.status()};
  auto reader = std::move(*reader_result);

  auto column = ReadFullColumn(*reader, buffer_id);
  if (!column.ok()) throw ParquetReadFailure{column.status()};
  payload.arrow = std::move(*column);

  size = 0;
  payload.arrow_refs.clear();
  std::unordered_set<const arrow::Buffer *> seen;
  for (auto &array : payload.arrow->chunks()) {
    if (!RetainParquetColumnBuffers(array->data(), payload, size, seen)) {
      throw ParquetReadFailure{
          arrow::Status::CapacityError("Parquet column buffer size overflow")};
    }
  }

  return true;
}

bool detail::ParquetFooterLoader::load(const ParquetBufferID &buffer_id,
                                       ParquetFooterPayload &payload,
                                       size_t &size) {
  auto file = buffer_id.opened_file();
  if (!file) {
    throw ParquetReadFailure{
        arrow::Status::IOError("Parquet file is no longer open")};
  }
  size_t charged = 0;
  auto res = detail::read_managed_parquet_footer(file, &charged);
  if (!res.ok()) throw ParquetReadFailure{std::move(res).status()};
  payload.metadata = std::move(*res);
  size = charged;
  return true;
}

void detail::ParquetBufferLoader::clear(ParquetBufferPayload &payload) const {
  payload.arrow = nullptr;
  payload.arrow_refs.clear();
}

ParquetBufferPool::FooterCache &ParquetBufferPool::footer_cache_for(
    const ParquetBufferID &buffer_id) {
  return footer_caches_[ParquetBufferIDHash{}(buffer_id) % kCacheShards].cache;
}

void ParquetBufferPool::release_footer(const ParquetBufferID &buffer_id) {
  footer_cache_for(buffer_id).release(buffer_id);
}

arrow::Result<std::shared_ptr<parquet::FileMetaData>>
ParquetBufferPool::acquire_footer(const ParquetBufferID &buffer_id) {
  ParquetBufferID key = buffer_id;
  key.column = -1;
  key.row_group = -1;
  try {
    auto &cache = footer_cache_for(key);
    auto meta = cache.acquire(key);
    if (!meta) return nullptr;
    bool pin_transferred = false;
    auto release_on_error = ailego::ScopeGuard::Make([&] {
      if (!pin_transferred) {
        meta.reset();
        cache.release(key);
      }
    });
    struct FooterPin {
      FooterPin(ParquetBufferID pin_key,
                std::shared_ptr<parquet::FileMetaData> pin_meta)
          : key(std::move(pin_key)), meta(std::move(pin_meta)) {}
      FooterPin(const FooterPin &) = delete;
      FooterPin &operator=(const FooterPin &) = delete;
      ~FooterPin() {
        // Drop our copy while the cache entry is still pinned so eviction can
        // release the sole remaining Footer::reservation once idle.
        meta.reset();
        ParquetBufferPool::get_instance().release_footer(key);
      }
      ParquetBufferID key;
      std::shared_ptr<parquet::FileMetaData> meta;
    };
    auto pin = std::make_shared<FooterPin>(key, std::move(meta));
    pin_transferred = true;
    return std::shared_ptr<parquet::FileMetaData>(pin, pin->meta.get());
  } catch (const ParquetReadFailure &failure) {
    return failure.status;
  } catch (const std::bad_alloc &) {
    return arrow::Status::OutOfMemory("Parquet footer pin allocation failed");
  }
}

std::shared_ptr<arrow::ChunkedArray> ParquetBufferPool::acquire(
    const ParquetBufferID &buffer_id, arrow::Status *error) {
  try {
    auto data = cache_for(buffer_id).acquire(
        buffer_id, [this] { return LoadSlot(*this); });
    if (!data && !error) {
      LOG_ERROR("Failed to acquire parquet buffer: %s",
                buffer_id.to_string().c_str());
    }
    return data;
  } catch (const ParquetReadFailure &failure) {
    if (error) {
      *error = failure.status;
    } else {
      LOG_ERROR("Failed to load %s: %s", buffer_id.to_string().c_str(),
                failure.status.ToString().c_str());
    }
    return nullptr;
  }
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
ParquetBufferPool::read_for_scan(
    const ParquetFileContext &context, int column, int row_group,
    std::unique_ptr<parquet::arrow::FileReader> &reader) {
  auto key = context.buffer_id;
  key.column = column;
  key.row_group = row_group;
  arrow::Status error;
  auto data = acquire(key, &error);
  ARROW_RETURN_NOT_OK(error);
  if (data) {
    ParquetBufferContextHandle handle(std::move(key), std::move(data));
    auto leased = std::move(handle).borrow_for_scan(context);
    if (leased) return leased;
    // A lease refusal leaves the handle pinned until the copy is complete.
    const auto *cached = handle.borrowed_data();
    if (cached->chunks().empty()) {
      return std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{},
                                                   cached->type());
    }
    ARROW_ASSIGN_OR_RAISE(
        auto owned,
        arrow::Concatenate(cached->chunks(), detail::parquet_memory_pool()));
    return std::make_shared<arrow::ChunkedArray>(std::move(owned));
  }

  return read_uncached(key, &reader);
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
ParquetBufferPool::try_read_cached_for_scan(const ParquetFileContext &context,
                                            int column, int row_group) {
  auto key = context.buffer_id;
  key.column = column;
  key.row_group = row_group;
  auto handle = try_acquire_buffer(key);
  if (!handle.borrowed_data()) return nullptr;
  auto leased = std::move(handle).borrow_for_scan(context);
  if (leased) return leased;
  const auto *cached = handle.borrowed_data();
  if (cached->chunks().empty()) {
    return std::make_shared<arrow::ChunkedArray>(arrow::ArrayVector{},
                                                 cached->type());
  }
  ARROW_ASSIGN_OR_RAISE(
      auto owned,
      arrow::Concatenate(cached->chunks(), detail::parquet_memory_pool()));
  return std::make_shared<arrow::ChunkedArray>(std::move(owned));
}

arrow::Result<std::shared_ptr<arrow::ChunkedArray>>
ParquetBufferPool::read_uncached(
    const ParquetBufferID &key,
    std::unique_ptr<parquet::arrow::FileReader> *reuse) {
  // The cache flight has finished and released its slot. Each caller that
  // needs an uncached result now owns a separate decode, including waiters.
  LoadSlot slot(*this);
  std::unique_ptr<parquet::arrow::FileReader> local;
  auto &reader = reuse ? *reuse : local;
  if (!reader) {
    ARROW_ASSIGN_OR_RAISE(reader, key.open_reader());
  }
  return ReadFullColumn(*reader, key);
}

namespace {
using Positions = ParquetBufferPool::SelectionPositions;
using UniqueRows = std::vector<uint64_t, ailego::BudgetedAllocator<uint64_t>>;

arrow::Result<std::shared_ptr<arrow::Array>> ReadUniqueSelectedRows(
    parquet::arrow::FileReader &reader, int column, int row_group,
    const uint64_t *target_rows, size_t target_count, bool *retryable) try {
  *retryable = false;
  auto *pool = detail::parquet_memory_pool();
  ARROW_ASSIGN_OR_RAISE(auto batches,
                        reader.GetRecordBatchReader({row_group}, {column}));
  if (batches->schema()->num_fields() != 1) {
    return arrow::Status::Invalid("Expected one Parquet column");
  }
  const auto type = batches->schema()->field(0)->type();
  ARROW_ASSIGN_OR_RAISE(auto values, arrow::MakeBuilder(type, pool));
  // Reserve fixed-size builder slots before decoding so unrecoverable output
  // sizes fail immediately without retrying smaller decode batches.
  ARROW_RETURN_NOT_OK(values->Reserve(static_cast<int64_t>(target_count)));
  // Copy unique selected rows in file order before advancing so decode
  // batches are not retained across pages.
  uint64_t start = 0;
  size_t next = 0;
  while (next < target_count) {
    *retryable = true;
    ARROW_ASSIGN_OR_RAISE(auto batch, batches->Next());
    if (!batch || batch->num_columns() != 1 || !batch->num_rows()) {
      *retryable = false;
      return arrow::Status::Invalid("Incomplete Parquet selection");
    }
    const int64_t decoded_rows = batch->num_rows();
    const uint64_t end = start + static_cast<uint64_t>(decoded_rows);
    const arrow::ArraySpan span(*batch->column(0)->data());
    while (next < target_count && target_rows[next] < end) {
      const int64_t local_row = static_cast<int64_t>(target_rows[next] - start);
      detail::clear_last_parquet_allocation_failure();
      auto status = values->AppendArraySlice(span, local_row, 1);
      if (!status.ok()) {
        if (status.IsOutOfMemory()) {
          const size_t failed_bytes =
              detail::last_parquet_allocation_failure_bytes();
          batch.reset();
          batches.reset();
          if (decoded_rows <= 1) {
            *retryable = false;
          } else if (failed_bytes > 0) {
            auto &budget = ailego::MemoryLimitPool::get_instance();
            if (budget.capacity() > 0) {
              detail::reclaim_parquet_budget(failed_bytes);
              // Even with no active decode batch, the output builder still
              // needs at least `failed_bytes` for this exact growth step.
              *retryable = budget.available() >= failed_bytes;
            } else if (failed_bytes == std::numeric_limits<size_t>::max()) {
              *retryable = false;
            }
          }
        } else {
          *retryable = false;
        }
        return status;
      }
      ++next;
    }
    start = end;
  }
  // Release the decode stream before Finish() so an OOM here is not retried.
  batches.reset();
  *retryable = false;
  return values->Finish();
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
}
}  // namespace

arrow::Result<ParquetBufferPool::SelectedValues>
ParquetBufferPool::read_selected(const ParquetFileContext &context, int column,
                                 int row_group,
                                 const std::vector<uint64_t> &rows) try {
  LoadSlot slot(*this);
  ARROW_ASSIGN_OR_RAISE(auto reader, context.buffer_id.open_reader());
  const auto metadata = reader->parquet_reader()->metadata();
  if (rows.empty() || column < 0 || column >= metadata->num_columns() ||
      row_group < 0 || row_group >= metadata->num_row_groups()) {
    return arrow::Status::Invalid("Invalid Parquet selection");
  }
  // Zvec stores one physical leaf per field, including list fields.
  const auto group = metadata->RowGroup(row_group);
  const auto bytes = group->ColumnChunk(column)->total_uncompressed_size();
  if (group->num_rows() <= 0 || bytes < 0) {
    return arrow::Status::Invalid("Invalid Parquet column metadata");
  }

  bool strictly_increasing = true;
  uint64_t max_row = rows[0];
  for (size_t i = 1; i < rows.size(); ++i) {
    if (rows[i] <= rows[i - 1]) {
      strictly_increasing = false;
    }
    if (rows[i] > max_row) {
      max_row = rows[i];
    }
  }
  if (max_row >= static_cast<uint64_t>(group->num_rows())) {
    return arrow::Status::IndexError("Invalid Parquet row");
  }

  // Fast path: strictly ascending requests without duplicates skip sorting and
  // workspace allocations completely.
  UniqueRows unique_rows;
  Positions request_to_unique;
  const uint64_t *target_rows = rows.data();
  size_t target_count = rows.size();
  if (!strictly_increasing) {
    Positions order(rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return rows[a] < rows[b]; });
    size_t unique_count = 1;
    for (size_t i = 1; i < order.size(); ++i) {
      if (rows[order[i]] != rows[order[i - 1]]) {
        ++unique_count;
      }
    }
    unique_rows.reserve(unique_count);
    request_to_unique.resize(rows.size());
    for (size_t i = 0; i < order.size(); ++i) {
      const uint64_t row = rows[order[i]];
      if (unique_rows.empty() || row != unique_rows.back()) {
        unique_rows.push_back(row);
      }
      request_to_unique[order[i]] = unique_rows.size() - 1;
    }
    // Release the sorting workspace before decoding starts.
    order = Positions{};
    target_rows = unique_rows.data();
    target_count = unique_rows.size();
  }

  constexpr int64_t kTargetBytes = 256 * 1024;
  const int64_t width = std::min(bytes / group->num_rows(), kTargetBytes);
  // Dictionary indices can be much smaller than the decoded values. Retry
  // with a fresh stream and builder only while a larger decode batch could
  // have contributed to the memory failure.
  int64_t batch_size = std::min<int64_t>(
      group->num_rows(),
      std::clamp<int64_t>(kTargetBytes / (width + 1), 1, 4096));
  for (;;) {
    reader->set_batch_size(batch_size);
    bool retryable = false;
    auto values = ReadUniqueSelectedRows(*reader, column, row_group,
                                         target_rows, target_count, &retryable);
    if (values.ok()) {
      return SelectedValues{std::move(*values), std::move(request_to_unique)};
    }
    if (!retryable || batch_size == 1 || !values.status().IsOutOfMemory()) {
      return values.status();
    }
    batch_size = std::max<int64_t>(1, batch_size / 8);
  }
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet row selection");
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const parquet::ParquetException &error) {
  return arrow::Status::Invalid(error.what());
}

ParquetBufferContextHandle ParquetBufferPool::acquire_buffer(
    ParquetBufferID buffer_id) {
  auto arrow = acquire(buffer_id);
  return ParquetBufferContextHandle(std::move(buffer_id), std::move(arrow));
}

ParquetBufferContextHandle ParquetBufferPool::try_acquire_buffer(
    ParquetBufferID buffer_id) {
  auto value = cache_for(buffer_id).retain(buffer_id);
  return ParquetBufferContextHandle(std::move(buffer_id), std::move(value));
}

bool ParquetBufferPool::small_owned_row(const arrow::ChunkedArray &column,
                                        int64_t row) {
  for (const auto &chunk : column.chunks()) {
    if (row >= chunk->length()) {
      row -= chunk->length();
      continue;
    }
    if (chunk->IsNull(row)) return true;
    switch (chunk->type_id()) {
      case arrow::Type::BOOL:
      case arrow::Type::INT32:
      case arrow::Type::INT64:
      case arrow::Type::UINT32:
      case arrow::Type::UINT64:
      case arrow::Type::FLOAT:
      case arrow::Type::DOUBLE:
        return true;
      case arrow::Type::STRING:
        return static_cast<const arrow::StringArray &>(*chunk).value_length(
                   row) <= kMaxInlineValueBytes;
      case arrow::Type::BINARY:
        return static_cast<const arrow::BinaryArray &>(*chunk).value_length(
                   row) <= kMaxInlineValueBytes;
      default:
        return false;
    }
  }
  return false;
}

void ParquetBufferPool::release(const ParquetBufferID &buffer_id) {
  cache_for(buffer_id).release(buffer_id);
}

std::shared_ptr<arrow::ChunkedArray> ParquetBufferPool::retain(
    const ParquetBufferID &buffer_id) {
  return cache_for(buffer_id).retain(buffer_id);
}

ParquetBufferPool::Cache &ParquetBufferPool::cache_for(
    const ParquetBufferID &buffer_id) {
  // Stable identity components select the lock shard; the cache still checks
  // the full key, including the pathname, for equality.
  const uint64_t hash = buffer_id.file_id ^ buffer_id.generation ^
                        (static_cast<uint64_t>(buffer_id.column) * 31) ^
                        static_cast<uint64_t>(buffer_id.row_group);
  return caches_[hash % kCacheShards].cache;
}

ParquetBufferPool::LoadSlot::LoadSlot(ParquetBufferPool &pool) : pool_(pool) {
  std::unique_lock<std::mutex> lock(pool_.load_mutex_);
  pool_.load_cv_.wait(lock, [&] {
    return pool_.active_loads_ < Cache::kDefaultMaxConcurrentLoads;
  });
  ++pool_.active_loads_;
}

ParquetBufferPool::LoadSlot::~LoadSlot() {
  {
    std::lock_guard<std::mutex> lock(pool_.load_mutex_);
    --pool_.active_loads_;
  }
  pool_.load_cv_.notify_one();
}

}  // namespace zvec
