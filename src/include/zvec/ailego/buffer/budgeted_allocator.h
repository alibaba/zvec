// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <zvec/ailego/buffer/block_eviction_queue.h>

namespace zvec::ailego {
// For live, non-evictable workspaces. Charge before allocating and reject
// pressure explicitly; never silently allocate beyond the configured pool.
template <typename T>
class BudgetedAllocator {
  struct alignas(alignof(T) > alignof(ProcessRssBudget::MaterializationStamp)
                     ? alignof(T)
                     : alignof(ProcessRssBudget::MaterializationStamp)) Header {
    size_t charged;
    ProcessRssBudget::MaterializationStamp creation;
  };

  static constexpr size_t allocation_size(size_t n) noexcept {
    // Count T slots even when T itself is a pointer.
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    return sizeof(Header) + n * sizeof(T);
  }

 public:
  using value_type = T;
  // sparsehash still uses the pre-allocator_traits interface.
  using pointer = T *;
  using const_pointer = const T *;
  using reference = T &;
  using const_reference = const T &;
  using size_type = size_t;
  using difference_type = ptrdiff_t;
  template <typename U>
  // The legacy allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = BudgetedAllocator<U>;
  };
  size_t max_size() const noexcept {
    // T can be a pointer slot (e.g. a hash bucket), not the pointed-to object.
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    return (std::numeric_limits<size_t>::max() - sizeof(Header)) / sizeof(T);
  }
  using is_always_equal = std::true_type;
  BudgetedAllocator() = default;
  template <typename U>
  BudgetedAllocator(const BudgetedAllocator<U> &) {}
  static bool charged(const T *ptr) {
    return ptr && (reinterpret_cast<const Header *>(ptr) - 1)->charged != 0;
  }
  static size_t charge_bytes(size_t n) noexcept {
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    // NOLINTNEXTLINE(bugprone-sizeof-expression)
    if (n > (limit - sizeof(Header)) / sizeof(T)) return limit;
    return allocation_size(n);
  }
  T *allocate(size_t n) {
    return allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kWorkspace);
  }
  void deallocate(T *ptr, size_t) noexcept {
    if (!ptr) return;
    auto *header = reinterpret_cast<Header *>(ptr) - 1;
    const size_t charged = header->charged;
    const auto creation = header->creation;
    ::operator delete(header, std::align_val_t{alignof(Header)});
    if (charged) {
      MemoryLimitPool::get_instance().release_heap_external(
          charged, ProcessRssBudget::HeapProjection::Full(charged, creation));
    }
  }
  template <typename U>
  bool operator==(const BudgetedAllocator<U> &) const {
    return true;
  }
  template <typename U>
  bool operator!=(const BudgetedAllocator<U> &) const {
    return false;
  }

 protected:
  T *allocate_with_policy(size_t n,
                          MemoryLimitPool::PendingAllocation::Kind kind,
                          std::chrono::milliseconds wait = {}) {
    if (n > max_size()) throw std::bad_alloc();
    const size_t bytes = allocation_size(n);
    auto &pool = MemoryLimitPool::get_instance();
    const size_t charge = pool.capacity() ? bytes : 0;
    using Pending = MemoryLimitPool::PendingAllocation;
    Pending pending(pool, kind);
    if (!pending.reserve(charge) &&
        !(wait.count() != 0 && pool.wait_for_available(charge, wait) &&
          pending.reserve(charge))) {
      throw std::bad_alloc();
    }
    void *raw = ::operator new(bytes, std::align_val_t{alignof(Header)});
    const auto creation = pending.commit();
    auto *header = new (raw) Header{charge, creation};
    return reinterpret_cast<T *>(header + 1);
  }
  // Private read buffers share process admission without occupying page
  // cache slots. Keep the materialization stamp next to the allocation.
  T *allocate_process(size_t n) {
    if (n > max_size()) throw std::bad_alloc();
    const size_t bytes = allocation_size(n);
    auto &pool = MemoryLimitPool::get_instance();
    if (!pool.try_reserve_process_backing(bytes)) throw std::bad_alloc();
    T *data;
    try {
      data = allocate_unbudgeted(n);
    } catch (...) {
      pool.finish_process_backing(bytes, false);
      throw;
    }
    auto *header = reinterpret_cast<Header *>(data) - 1;
    header->creation = pool.finish_process_backing(bytes, true);
    return data;
  }

  void deallocate_process(T *data, size_t n) noexcept {
    if (!data) return;
    auto *header = reinterpret_cast<Header *>(data) - 1;
    const auto stamp = header->creation;
    ::operator delete(header, std::align_val_t{alignof(Header)});
    MemoryLimitPool::get_instance().release_heap_process_backing(
        allocation_size(n), stamp);
  }

  T *allocate_unbudgeted(size_t n) {
    if (n > max_size()) throw std::bad_alloc();
    const size_t bytes = allocation_size(n);
    void *raw = ::operator new(bytes, std::align_val_t{alignof(Header)});
    auto *header = new (raw) Header{0, {}};
    return reinterpret_cast<T *>(header + 1);
  }
};

// kProcess admits non-evictable read buffers against the process limit only.
// kWorkspace also consumes capacity in the shared page pool.
// kOptionalWorkspace charges the same bytes without waiting for eviction.
enum class AllocationBudget : uint8_t {
  kHeap,
  kWorkspace,
  kProcess,
  kOptionalWorkspace
};
template <typename T>
class ConditionalBudgetedAllocator : public BudgetedAllocator<T> {
 public:
  using is_always_equal = std::false_type;
  using propagate_on_container_copy_assignment = std::true_type;
  using propagate_on_container_move_assignment = std::true_type;
  using propagate_on_container_swap = std::true_type;

  template <typename U>
  // The allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = ConditionalBudgetedAllocator<U>;
  };

  explicit ConditionalBudgetedAllocator(bool enabled = true) noexcept
      : budget_(enabled ? AllocationBudget::kWorkspace
                        : AllocationBudget::kHeap) {}
  explicit ConditionalBudgetedAllocator(AllocationBudget budget) noexcept
      : budget_(budget) {}
  template <typename U>
  ConditionalBudgetedAllocator(
      const ConditionalBudgetedAllocator<U> &other) noexcept
      : budget_(other.budget()) {}

  bool enabled() const noexcept {
    return budget_ != AllocationBudget::kHeap;
  }
  AllocationBudget budget() const noexcept {
    return budget_;
  }

  T *allocate(size_t n) {
    if (budget_ == AllocationBudget::kProcess) return this->allocate_process(n);
    if (budget_ == AllocationBudget::kOptionalWorkspace)
      return this->allocate_with_policy(
          n, MemoryLimitPool::PendingAllocation::Kind::kLockedExternal);
    if (!enabled()) {
      return this->allocate_unbudgeted(n);
    }
    return this->allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kWorkspace);
  }

  void deallocate(T *data, size_t n) noexcept {
    if (budget_ == AllocationBudget::kProcess)
      this->deallocate_process(data, n);
    else
      BudgetedAllocator<T>::deallocate(data, n);
  }

  template <typename U>
  bool operator==(const ConditionalBudgetedAllocator<U> &other) const noexcept {
    // Both workspace policies can free each other's allocations. Only
    // admission differs, so a vector can adopt storage with either policy.
    const auto workspace = [](AllocationBudget budget) {
      return budget == AllocationBudget::kWorkspace ||
             budget == AllocationBudget::kOptionalWorkspace;
    };
    return budget_ == other.budget() ||
           (workspace(budget_) && workspace(other.budget()));
  }
  template <typename U>
  bool operator!=(const ConditionalBudgetedAllocator<U> &other) const noexcept {
    return !(*this == other);
  }

 private:
  AllocationBudget budget_;
};

// Used when a synchronous path can proceed with already admitted buffers.
template <typename T>
class OptionalBudgetedAllocator : public BudgetedAllocator<T> {
 public:
  template <typename U>
  // The allocator protocol requires this exact spelling.
  // NOLINTNEXTLINE(readability-identifier-naming)
  struct rebind {
    using other = OptionalBudgetedAllocator<U>;
  };

  OptionalBudgetedAllocator() = default;
  template <typename U>
  OptionalBudgetedAllocator(const OptionalBudgetedAllocator<U> &) {}
  T *allocate(size_t n) {
    return this->allocate_with_policy(
        n, MemoryLimitPool::PendingAllocation::Kind::kLockedExternal);
  }
};
}  // namespace zvec::ailego
