// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include "parquet_memory_pool.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <new>
#include <arrow/io/interfaces.h>
#include <arrow/memory_pool.h>
#include <arrow/status.h>
#include <parquet/arrow/reader.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>

namespace zvec::detail {
namespace {

using Budget = ailego::MemoryLimitPool;
// The reader can already hold buffers needed for this decode. Reclaim
// idle entries, but do not wait for the reader's own reservations.
template <bool AllowEvict>
struct Heap : ailego::BudgetedAllocator<uint8_t> {
  uint8_t *allocate(size_t bytes) {
    return allocate_with_policy(
        bytes, AllowEvict ? Budget::PendingAllocation::Kind::kExternal
                          : Budget::PendingAllocation::Kind::kLockedExternal);
  }
};

// Both backings reserve native capacity and RSS headroom before allocating.
// Large decode buffers release their pages on eviction instead of leaving
// them in the heap. Keep the backing identity even across a logical shrink.
struct Allocation {
  uint8_t *base;
  Budget::WorkspaceBuffer *mapping;
  size_t capacity;

  size_t charge(const uint8_t *data) const {
    if (mapping) return mapping->bytes + sizeof(Budget::WorkspaceBuffer);
    using Allocator = ailego::BudgetedAllocator<uint8_t>;
    if (!Allocator::charged(base)) return 0;
    // std::align leaves the remainder of the backing in capacity.
    return Allocator::charge_bytes((data - base) + capacity);
  }
};

thread_local size_t g_last_refused_bytes = 0;

arrow::internal::MemoryPoolStats &shared_parquet_pool_stats() {
  static auto *stats = new arrow::internal::MemoryPoolStats();
  return *stats;
}

template <bool AllowEvict>
class ParquetMemoryPool final : public arrow::MemoryPool {
 public:
  arrow::Status Allocate(int64_t size, int64_t alignment,
                         uint8_t **out) override {
    return allocate(size, alignment, out, 0);
  }

 private:
  arrow::Status allocate(int64_t size, int64_t alignment, uint8_t **out,
                         size_t retained) {
    if (size < 0 || alignment <= 0 || (alignment & (alignment - 1)) || !out) {
      return arrow::Status::Invalid("Invalid Parquet buffer request");
    }
    if (!size) return empty_pool_->Allocate(0, alignment, out);
    alignment = std::max<int64_t>(alignment, arrow::kDefaultBufferAlignment);
    const uint64_t overhead = sizeof(Allocation) + uint64_t(alignment) - 1;
    constexpr auto limit = std::numeric_limits<size_t>::max();
    if (overhead > limit || uint64_t(size) > limit - overhead) {
      g_last_refused_bytes = limit;
      return arrow::Status::OutOfMemory("Parquet buffer size overflow");
    }
    const size_t bytes = size + overhead;
    auto &budget = Budget::get_instance();
    Budget::WorkspaceBuffer *mapping = nullptr;
    uint8_t *base;
    constexpr size_t kMapThreshold = 256 * 1024;
    const bool use_mapping = bytes >= kMapThreshold && budget.capacity();
    const size_t needed = use_mapping ? Budget::workspace_buffer_charge(bytes)
                                      : Heap<AllowEvict>::charge_bytes(bytes);
    // A resize keeps the original backing live through the copy, even after
    // a logical trim. Neither native nor RSS headroom can reclaim those bytes.
    if (retained && !budget.can_fit_metadata(needed, retained)) {
      // Report the full peak so selected-row retries cannot evict for just
      // the replacement after releasing their decode batch.
      g_last_refused_bytes = retained + std::min(needed, limit - retained);
      return arrow::Status::OutOfMemory("Parquet resize exceeds budget");
    }
    try {
      if (use_mapping) {
        mapping = budget.try_acquire_workspace_buffer(bytes, false);
        if constexpr (AllowEvict) {
          if (!mapping && needed <= budget.native_allocation_limit() &&
              needed <= budget.rss_allocation_limit()) {
            auto &queue = ailego::BlockEvictionQueue::get_instance();
            constexpr int kMaxReclaimPasses = 512;
            for (int pass = 0; pass < kMaxReclaimPasses && !mapping; ++pass) {
              const size_t before = budget.available();
              const size_t shortfall =
                  needed > before ? (needed - before) : needed;
              const size_t evicted = queue.reclaim_for_allocation(shortfall);
              mapping = budget.try_acquire_workspace_buffer(bytes, false);
              if (!mapping && evicted == 0 && budget.available() <= before) {
                break;
              }
            }
          }
        }
        if (!mapping) {
          g_last_refused_bytes = needed;
          return arrow::Status::OutOfMemory("Parquet mapping refused: ", bytes);
        }
        base = mapping->data;
      } else {
        base = Heap<AllowEvict>().allocate(bytes);
      }
    } catch (const std::bad_alloc &) {
      g_last_refused_bytes = needed;
      return arrow::Status::OutOfMemory("Parquet allocation refused: ", size);
    }
    // The prefix always leaves room for the header and alignment padding.
    void *data = base + sizeof(Allocation);
    size_t space = bytes - sizeof(Allocation);
    std::align(alignment, size, data, space);
    *out = static_cast<uint8_t *>(data);
    new (*out - sizeof(Allocation)) Allocation{base, mapping, space};
    stats_.DidAllocateBytes(size);
    return arrow::Status::OK();
  }

 public:
  arrow::Status Reallocate(int64_t old_size, int64_t new_size,
                           int64_t alignment, uint8_t **ptr) override {
    if (!ptr || (old_size && !*ptr) || old_size < 0 || new_size < 0 ||
        alignment <= 0 || (alignment & (alignment - 1))) {
      return arrow::Status::Invalid("Invalid Parquet buffer resize");
    }
    if (old_size && new_size && uint64_t(new_size) <= header(*ptr)->capacity &&
        reinterpret_cast<uintptr_t>(*ptr) % alignment == 0) {
      // Arrow builders trim after decoding. No extra allocation is needed
      // and the actual backing stays charged until the last owner frees it.
      stats_.DidReallocateBytes(old_size, new_size);
      return arrow::Status::OK();
    }
    uint8_t *replacement = nullptr;
    const size_t retained = old_size ? header(*ptr)->charge(*ptr) : 0;
    ARROW_RETURN_NOT_OK(allocate(new_size, alignment, &replacement, retained));
    if (old_size && new_size) {
      std::memcpy(replacement, *ptr, std::min(old_size, new_size));
    }
    Free(*ptr, old_size, alignment);
    *ptr = replacement;
    return arrow::Status::OK();
  }

  void Free(uint8_t *ptr, int64_t size, int64_t alignment) override {
    if (!ptr) return;
    if (!size) {
      empty_pool_->Free(ptr, 0, alignment);
      return;
    }
    const auto allocation = *header(ptr);
    if (allocation.mapping) {
      Budget::get_instance().release_workspace_buffer(allocation.mapping);
    } else {
      Heap<AllowEvict>().deallocate(allocation.base, 0);
    }
    stats_.DidFreeBytes(size);
  }

  int64_t bytes_allocated() const override {
    return stats_.bytes_allocated();
  }
  int64_t max_memory() const override {
    return stats_.max_memory();
  }
  int64_t total_bytes_allocated() const override {
    return stats_.total_bytes_allocated();
  }
  int64_t num_allocations() const override {
    return stats_.num_allocations();
  }
  std::string backend_name() const override {
    return AllowEvict ? "zvec-parquet" : "zvec-parquet-non-evicting";
  }

 private:
  static Allocation *header(uint8_t *ptr) {
    return reinterpret_cast<Allocation *>(ptr - sizeof(Allocation));
  }
  // Cached empty buffers can be released during static teardown, after
  // Arrow's backend selection table is gone. Keep the original allocator.
  arrow::MemoryPool *const empty_pool_ = arrow::default_memory_pool();
  arrow::internal::MemoryPoolStats &stats_ = shared_parquet_pool_stats();
};

class ParquetFooterBudgetDetail final : public arrow::StatusDetail {
 public:
  explicit ParquetFooterBudgetDetail(size_t required_bytes)
      : required_bytes_(required_bytes) {}

  const char *type_id() const override {
    return kTypeId;
  }

  std::string ToString() const override {
    return "Parquet footer requires " + std::to_string(required_bytes_) +
           " bytes";
  }

  size_t required_bytes() const noexcept {
    return required_bytes_;
  }

  static constexpr const char *kTypeId = "zvec.parquet.footer_budget";

 private:
  size_t required_bytes_;
};

}  // namespace

arrow::MemoryPool *parquet_memory_pool() {
  // Arrow stores a raw pool pointer. Cached arrays may be destroyed during
  // static teardown, after the first reader has gone away.
  static auto *pool = new ParquetMemoryPool<true>();
  return pool;
}

arrow::MemoryPool *parquet_non_evicting_memory_pool() {
  static auto *pool = new ParquetMemoryPool<false>();
  return pool;
}

void clear_last_parquet_allocation_failure() noexcept {
  g_last_refused_bytes = 0;
}

size_t last_parquet_allocation_failure_bytes() noexcept {
  return g_last_refused_bytes;
}

size_t parquet_footer_refusal_bytes(const arrow::Status &status) noexcept {
  if (!status.IsOutOfMemory() || !status.detail()) return 0;
  if (std::strcmp(status.detail()->type_id(),
                  ParquetFooterBudgetDetail::kTypeId) != 0) {
    return 0;
  }
  return static_cast<const ParquetFooterBudgetDetail *>(status.detail().get())
      ->required_bytes();
}

void reclaim_parquet_budget(size_t needed) {
  auto &budget = Budget::get_instance();
  if (!needed || !budget.capacity()) return;
  if (needed > budget.native_allocation_limit() ||
      needed > budget.rss_allocation_limit()) {
    return;
  }
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  constexpr int kMaxReclaimPasses = 512;
  for (int pass = 0; pass < kMaxReclaimPasses; ++pass) {
    // Use one budget snapshot for both the stop check and shortfall subtraction
    // so concurrent releases cannot underflow `needed - before`.
    const size_t before = budget.available();
    if (before >= needed) break;
    const size_t evicted = queue.reclaim_for_allocation(needed - before);
    if (evicted == 0 && budget.available() <= before) {
      break;
    }
  }
}

arrow::Result<std::shared_ptr<parquet::FileMetaData>>
read_managed_parquet_footer(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    size_t *charged_bytes) try {
  auto *pool = parquet_memory_pool();
  parquet::ReaderProperties properties(pool);
  properties.enable_buffered_stream();
  properties.set_buffer_size(64 * 1024);

  ARROW_ASSIGN_OR_RAISE(const int64_t size, file->GetSize());
  if (size < 12) return arrow::Status::Invalid("Invalid Parquet size");
  std::array<uint8_t, 8> footer{};
  ARROW_ASSIGN_OR_RAISE(auto read, file->ReadAt(size - 8, 8, footer.data()));
  if (read != 8 || std::memcmp(footer.data() + 4, "PAR1", 4) != 0) {
    return arrow::Status::Invalid("Invalid Parquet footer");
  }
  const size_t bytes = uint32_t{footer[0]} | (uint32_t{footer[1]} << 8) |
                       (uint32_t{footer[2]} << 16) |
                       (uint32_t{footer[3]} << 24);
  if (bytes > static_cast<uint64_t>(size - 12)) {
    return arrow::Status::Invalid("Parquet footer exceeds file size");
  }
  // Thrift allocates outside the Arrow pool. Reserve an estimate for its
  // parsed footer before opening, once per shared metadata lifetime.
  struct Footer {
    ailego::MemoryReservation reservation;
    std::shared_ptr<parquet::FileMetaData> metadata;
  };
  if (bytes > (std::numeric_limits<size_t>::max() - kParquetFooterOverhead) /
                  kParquetThriftExpansion) {
    return arrow::Status::CapacityError("Parquet footer is too large");
  }
  const size_t charge =
      bytes * kParquetThriftExpansion + kParquetFooterOverhead;
  reclaim_parquet_budget(charge);
  auto owner = std::make_shared<Footer>();
  properties.set_footer_read_size(bytes + footer.size());
  bool footer_reserved = false;
  try {
    owner->reservation.add_for_allocation(charge, [&] {
      footer_reserved = true;
      clear_last_parquet_allocation_failure();
      auto reader = parquet::ParquetFileReader::Open(file, properties);
      owner->metadata = reader->metadata();
    });
  } catch (const std::bad_alloc &) {
    if (!footer_reserved) {
      LOG_DEBUG("Parquet footer budget refused: %zu bytes", charge);
      return arrow::Status::OutOfMemory("Parquet footer budget exhausted")
          .WithDetail(std::make_shared<ParquetFooterBudgetDetail>(charge));
    }
    throw;
  } catch (const parquet::ParquetStatusException &error) {
    if (error.status().IsOutOfMemory()) {
      const size_t read_bytes = last_parquet_allocation_failure_bytes();
      const size_t required =
          read_bytes > std::numeric_limits<size_t>::max() - charge
              ? std::numeric_limits<size_t>::max()
              : charge + read_bytes;
      LOG_DEBUG("Parquet footer budget refused: %zu bytes", required);
      return error.status().WithDetail(
          std::make_shared<ParquetFooterBudgetDetail>(required));
    }
    throw;
  }
  if (charged_bytes) *charged_bytes = owner->reservation.bytes();
  return std::shared_ptr<parquet::FileMetaData>(owner, owner->metadata.get());
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet reader budget exhausted");
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const parquet::ParquetException &error) {
  return arrow::Status::Invalid(error.what());
}

arrow::Result<std::unique_ptr<parquet::arrow::FileReader>>
open_managed_parquet_reader(
    const std::shared_ptr<arrow::io::RandomAccessFile> &file,
    std::shared_ptr<parquet::FileMetaData> metadata) try {
  auto *pool = parquet_memory_pool();
  parquet::ReaderProperties properties(pool);
  properties.enable_buffered_stream();
  properties.set_buffer_size(64 * 1024);
  if (!metadata) {
    ARROW_ASSIGN_OR_RAISE(metadata, read_managed_parquet_footer(file));
  }
  parquet::ArrowReaderProperties output(/*use_threads=*/false);
  output.set_pre_buffer(false);
  std::unique_ptr<parquet::arrow::FileReader> reader;
  ARROW_RETURN_NOT_OK(parquet::arrow::FileReader::Make(
      pool,
      parquet::ParquetFileReader::Open(file, properties, std::move(metadata)),
      output, &reader));
  return reader;
} catch (const std::bad_alloc &) {
  return arrow::Status::OutOfMemory("Parquet reader budget exhausted");
} catch (const parquet::ParquetStatusException &error) {
  return error.status();
} catch (const parquet::ParquetException &error) {
  return arrow::Status::Invalid(error.what());
}

}  // namespace zvec::detail
