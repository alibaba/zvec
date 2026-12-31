// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>

namespace zvec::core {

// Bypass-only storage still needs process admission when the pool is off.
inline ailego::AllocationBudget DiskAnnReadBudget(
    bool buffered,
    ailego::AllocationBudget fallback = ailego::AllocationBudget::kProcess) {
  if (!buffered) return fallback;
  return ailego::MemoryLimitPool::get_instance().capacity()
             ? ailego::AllocationBudget::kWorkspace
             : ailego::AllocationBudget::kProcess;
}

inline void ResizeDiskAnnReadBuffer(ailego::BudgetedAlignedBuffer &buffer,
                                    size_t bytes, size_t align, bool buffered) {
  if (DiskAnnReadBudget(buffered) == ailego::AllocationBudget::kWorkspace)
    buffer.resize(bytes, align);
  else
    buffer.resize_process_rss(bytes, align);
}

class DiskAnnReadReservation {
 public:
  DiskAnnReadReservation() = default;
  explicit DiskAnnReadReservation(bool workspace) : workspace_(workspace) {}
  DiskAnnReadReservation(const DiskAnnReadReservation &) = delete;
  DiskAnnReadReservation &operator=(const DiskAnnReadReservation &) = delete;
  DiskAnnReadReservation(DiskAnnReadReservation &&other) noexcept {
    swap(other);
  }
  DiskAnnReadReservation &operator=(DiskAnnReadReservation &&other) noexcept {
    swap(other);
    return *this;
  }
  ~DiskAnnReadReservation() {
    if (!bytes_) return;
    auto &pool = ailego::MemoryLimitPool::get_instance();
    if (workspace_)
      pool.release_heap_external(
          bytes_,
          ailego::ProcessRssBudget::HeapProjection::Full(bytes_, stamp_));
    else
      pool.release_heap_process_backing(bytes_, stamp_);
  }

  // A vector moved to the caller is no longer scratch. Keep its process
  // backing until the last owner of the result releases it.
  void publish() noexcept {
    if (workspace_ && bytes_)
      ailego::MemoryLimitPool::get_instance().release_workspace_plan(bytes_);
    workspace_ = false;
  }
  void adopt(size_t bytes,
             ailego::ProcessRssBudget::MaterializationStamp stamp) noexcept {
    ailego_assert(bytes_ == 0);
    bytes_ = bytes;
    stamp_ = stamp;
  }

  void release_with(size_t bytes,
                    ailego::ProcessRssBudget::MaterializationStamp stamp) {
    using Projection = ailego::ProcessRssBudget::HeapProjection;
    auto projection = Projection::Full(bytes_, stamp_);
    projection.append(Projection::Full(bytes, stamp));
    ailego::MemoryLimitPool::get_instance()
        .release_projected_heap_process_backing(
            std::exchange(bytes_, 0) + bytes, projection);
  }

  template <typename T>
  T *create() {
    T *value;
    allocate<false>(sizeof(T), [&] {
      value = new T();
      return sizeof(T);
    });
    return value;
  }

  template <bool WaitForReclaim = true>
  void resize(std::string &value, size_t size) {
    if (size <= value.capacity()) {
      value.resize(size);
      return;
    }
    // A fresh sized string avoids geometric growth. The supported standard
    // libraries round its backing up by less than a cache line, including
    // the terminator. Settle the charge against the allocated capacity.
    constexpr size_t kAllocationSlack = 64;
    if (size > value.max_size() ||
        size > (std::numeric_limits<size_t>::max)() - kAllocationSlack)
      throw std::bad_alloc();
    DiskAnnReadReservation replacement_charge(workspace_);
    std::string replacement;
    replacement_charge.allocate<WaitForReclaim>(size + kAllocationSlack, [&] {
      replacement = std::string(size, '\0');
      return replacement.capacity() + 1;
    });
    value.swap(replacement);
    swap(replacement_charge);
  }

  template <bool WaitForReclaim = true, typename T>
  void reserve(std::vector<T> &value, size_t count) {
    if (count <= value.capacity()) return;
    constexpr auto max_count = (std::numeric_limits<size_t>::max)() / sizeof(T);
    if (count > max_count) throw std::bad_alloc();
    DiskAnnReadReservation replacement_charge(workspace_);
    std::vector<T> replacement;
    replacement_charge.allocate<WaitForReclaim>(count * sizeof(T), [&] {
      replacement.reserve(count);
      return replacement.capacity() * sizeof(T);
    });
    replacement.assign(value.begin(), value.end());
    value.swap(replacement);
    swap(replacement_charge);
  }

  // Admit one aggregate reservation for related allocations.
  template <bool WaitForReclaim = true, typename Allocate>
  void allocate(size_t maximum, Allocate &&allocate) {
    ailego_assert(bytes_ == 0);
    auto &pool = ailego::MemoryLimitPool::get_instance();
    if (DiskAnnReadBudget(workspace_) == ailego::AllocationBudget::kWorkspace) {
      using Pending = ailego::MemoryLimitPool::PendingAllocation;
      Pending pending(pool, WaitForReclaim ? Pending::Kind::kWorkspace
                                           : Pending::Kind::kLockedExternal);
      if (!pending.reserve(maximum)) throw std::bad_alloc();
      const size_t actual = allocate();
      if (actual > maximum) throw std::bad_alloc();
      stamp_ = pending.commit(actual);
      bytes_ = actual;
      return;
    }
    workspace_ = false;
    if (!pool.try_reserve_process_backing(maximum)) throw std::bad_alloc();
    size_t actual;
    try {
      actual = allocate();
      if (actual > maximum) throw std::bad_alloc();
    } catch (...) {
      pool.finish_process_backing(maximum, false);
      throw;
    }
    bytes_ = actual;
    stamp_ = pool.finish_reserved_process_backing(maximum, actual);
  }

 private:
  void swap(DiskAnnReadReservation &other) noexcept {
    std::swap(workspace_, other.workspace_);
    std::swap(bytes_, other.bytes_);
    std::swap(stamp_, other.stamp_);
  }
  bool workspace_{false};
  size_t bytes_{0};
  ailego::ProcessRssBudget::MaterializationStamp stamp_{};
};

inline auto DiskAnnReadAllocator(
    bool buffered,
    ailego::AllocationBudget fallback = ailego::AllocationBudget::kProcess) {
  return ailego::ConditionalBudgetedAllocator<uint8_t>(
      DiskAnnReadBudget(buffered, fallback));
}

inline auto DiskAnnOptionalAllocator(bool buffered) {
  using Budget = ailego::AllocationBudget;
  return ailego::ConditionalBudgetedAllocator<uint8_t>(
      DiskAnnReadBudget(buffered) == Budget::kWorkspace
          ? Budget::kOptionalWorkspace
          : Budget::kProcess);
}

template <typename T>
using DiskAnnReadVector = ailego::ConditionalBudgetedVector<T>;

// Allocate before touching live candidates. Adopt the empty allocation
// with the original allocator before moving any entries or swapping.
template <typename T>
void ReserveOptionalDiskAnnResults(DiskAnnReadVector<T> &values, size_t count) {
  if (count <= values.capacity()) return;
  const auto alloc = values.get_allocator();
  if (alloc.budget() != ailego::AllocationBudget::kWorkspace) {
    values.reserve(count);
    return;
  }
  DiskAnnReadVector<T> storage(DiskAnnOptionalAllocator(true));
  storage.reserve(count);
  DiskAnnReadVector<T> next(std::move(storage), alloc);
  if (next.capacity() < count) throw std::bad_alloc();
  for (auto &entry : values) next.emplace_back(std::move_if_noexcept(entry));
  values.swap(next);
}

// Scratch contents are disposable between scoring calls. Only optional
// batch growth may fail without waiting for workspace reclamation.
template <typename T>
void ReserveOptionalDiskAnnScratch(DiskAnnReadVector<T> &scratch,
                                   size_t count) {
  if (count <= scratch.capacity()) return;
  DiskAnnReadVector<T> batch(DiskAnnOptionalAllocator(true));
  batch.reserve(count);
  batch.swap(scratch);
}

}  // namespace zvec::core
