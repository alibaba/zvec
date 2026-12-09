// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <future>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_storage.h>
#include "../ailego/buffer/pool_payload_budget.h"

namespace zvec::core::test {

// Base delegating Segment for test fault-injection / counting wrappers.
// Intentionally leaves read_borrowed / read_immutable on IndexStorage::Segment
// defaults (which delegate to read()) so overriding read() intercepts all of
// them, and does not inherit StagedWriteSegment so legacy 3-arg extensions can
// derive from it directly.
class ForwardingSegment : public IndexStorage::Segment {
 public:
  explicit ForwardingSegment(Pointer inner) : inner_(std::move(inner)) {}

  size_t data_size() const override {
    return inner_->data_size();
  }
  size_t data_offset() const override {
    return inner_->data_offset();
  }
  uint32_t data_crc() const override {
    return inner_->data_crc();
  }
  size_t padding_size() const override {
    return inner_->padding_size();
  }
  size_t capacity() const override {
    return inner_->capacity();
  }
  size_t fetch(size_t offset, void *buf, size_t len) const override {
    return inner_->fetch(offset, buf, len);
  }
  int read_error() const override {
    return inner_->read_error();
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &data,
              size_t len) override {
    return inner_->read(offset, data, len);
  }
  size_t write(size_t offset, const void *data, size_t len) override {
    return inner_->write(offset, data, len);
  }
  int write_error() const override {
    return inner_->write_error();
  }
  bool write_batch(const IndexStorage::SegmentData *writes,
                   size_t count) override {
    return inner_->write_batch(writes, count);
  }
  int prepare_write_batch(const IndexStorage::SegmentData *writes, size_t count,
                          std::unique_ptr<PreparedWrite> *out) override {
    return inner_->prepare_write_batch(writes, count, out);
  }
  size_t resize(size_t size) override {
    return inner_->resize(size);
  }
  void update_data_crc(uint32_t crc) override {
    inner_->update_data_crc(crc);
  }
  Pointer clone() override {
    return inner_->clone();
  }
  const uint8_t *base_data() const override {
    return inner_->base_data();
  }
  size_t abs_data_offset() const override {
    return inner_->abs_data_offset();
  }
  void prefetch(size_t offset, size_t len,
                CachePriority priority = CachePriority::kLow) override {
    inner_->prefetch(offset, len, priority);
  }

 protected:
  Pointer inner_;
};

// Base delegating IndexStorage for test wrappers. Subclasses override
// wrap_segment() to intercept selected segments.
class ForwardingStorage : public IndexStorage {
 public:
  explicit ForwardingStorage(IndexStorage::Pointer inner)
      : inner_(std::move(inner)) {}

  int init(const ailego::Params &params) override {
    return inner_->init(params);
  }
  int cleanup() override {
    return inner_->cleanup();
  }
  int open(const std::string &path, bool create_if_missing) override {
    return inner_->open(path, create_if_missing);
  }
  int flush() override {
    return inner_->flush();
  }
  int close() override {
    return inner_->close();
  }
  int append(const std::string &id, size_t size) override {
    return inner_->append(id, size);
  }
  void refresh(uint64_t check_point) override {
    inner_->refresh(check_point);
  }
  uint64_t check_point() const override {
    return inner_->check_point();
  }
  Segment::Pointer get(const std::string &id, int level = -1) override {
    auto seg = inner_->get(id, level);
    return seg ? wrap_segment(id, std::move(seg)) : nullptr;
  }
  std::map<std::string, Segment::Pointer> get_all() const override {
    return inner_->get_all();
  }
  bool has(const std::string &id) const override {
    return inner_->has(id);
  }
  uint32_t magic() const override {
    return inner_->magic();
  }
  bool is_huge_page() const override {
    return inner_->is_huge_page();
  }
  MemoryBlock::MemoryBlockType memory_block_type() const override {
    return inner_->memory_block_type();
  }
  std::shared_ptr<ailego::VecBufferPool> vec_buffer_pool() const override {
    return inner_->vec_buffer_pool();
  }
  bool is_dirty() const override {
    return inner_->is_dirty();
  }
  std::shared_ptr<ailego::File> file() const override {
    return inner_->file();
  }
  std::string file_path() const override {
    return inner_->file_path();
  }
  int publish_creation() override {
    return inner_->publish_creation();
  }
  bool automatic_warmup_enabled() const override {
    return inner_->automatic_warmup_enabled();
  }

 protected:
  int open_with_options(const std::string &path,
                        const OpenOptions &options) override {
    return inner_->open(path, options);
  }
  virtual Segment::Pointer wrap_segment(const std::string &id,
                                        Segment::Pointer seg) {
    (void)id;
    return seg;
  }

  IndexStorage::Pointer inner_;
};

// RAII guard for PoolPayloadBudget capacity.
struct ScopedBudget {
  explicit ScopedBudget(size_t capacity)
      : prev_(ailego::PoolPayloadBudget::get_instance().capacity()) {
    ailego::PoolPayloadBudget::get_instance().init(capacity);
  }
  ~ScopedBudget() {
    ailego::PoolPayloadBudget::get_instance().init(prev_);
  }
  ScopedBudget(const ScopedBudget &) = delete;
  ScopedBudget &operator=(const ScopedBudget &) = delete;

 private:
  size_t prev_;
};

inline void DrainEvictablePages() {
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) {
    queue.reclaim_for_allocation(budget.capacity());
  }
}

// Reclaim evictable pages, reserve down to |headroom| bytes, and invoke |fn|.
template <typename Fn>
void WithBudgetHeadroom(size_t headroom, Fn &&fn) {
  auto &budget = ailego::PoolPayloadBudget::get_instance();
  DrainEvictablePages();
  ailego::MemoryReservation pressure;
  const size_t avail = budget.available();
  if (avail > headroom) {
    pressure.add(avail - headroom);
  }
  fn();
}

// One-shot two-way synchronization latch for deterministic concurrency tests.
// Both sides have symmetric RAII guards so neither worker exit before the pause
// point nor main-thread failure while paused can leave the peer blocked.
class PauseLatch {
 public:
  class WorkerGuard {
   public:
    explicit WorkerGuard(PauseLatch *latch) noexcept : latch_(latch) {}
    ~WorkerGuard() {
      if (latch_) latch_->notify_worker_exit();
    }
    WorkerGuard(const WorkerGuard &) = delete;
    WorkerGuard &operator=(const WorkerGuard &) = delete;
    WorkerGuard(WorkerGuard &&other) noexcept
        : latch_(std::exchange(other.latch_, nullptr)) {}
    WorkerGuard &operator=(WorkerGuard &&other) noexcept {
      if (this != &other) {
        if (latch_) latch_->notify_worker_exit();
        latch_ = std::exchange(other.latch_, nullptr);
      }
      return *this;
    }

   private:
    PauseLatch *latch_{nullptr};
  };

  class ReleaseGuard {
   public:
    explicit ReleaseGuard(PauseLatch *latch) noexcept : latch_(latch) {}
    ~ReleaseGuard() {
      if (latch_) latch_->release();
    }
    ReleaseGuard(const ReleaseGuard &) = delete;
    ReleaseGuard &operator=(const ReleaseGuard &) = delete;
    ReleaseGuard(ReleaseGuard &&other) noexcept
        : latch_(std::exchange(other.latch_, nullptr)) {}
    ReleaseGuard &operator=(ReleaseGuard &&other) noexcept {
      if (this != &other) {
        if (latch_) latch_->release();
        latch_ = std::exchange(other.latch_, nullptr);
      }
      return *this;
    }

   private:
    PauseLatch *latch_{nullptr};
  };

  PauseLatch()
      : arrived_future_(arrived_.get_future()),
        release_future_(release_.get_future().share()) {}
  ~PauseLatch() {
    notify_worker_exit();
    release();
  }

  void pause_once() {
    if (!entered_.exchange(true, std::memory_order_acq_rel)) {
      arrived_.set_value(true);
      release_future_.wait();
    }
  }
  void notify_worker_exit() noexcept {
    if (!entered_.exchange(true, std::memory_order_acq_rel)) {
      arrived_.set_value(false);
    }
  }
  bool wait_arrived(
      std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    if (arrived_future_.wait_for(timeout) != std::future_status::ready) {
      return false;
    }
    return arrived_future_.get();
  }
  void release() noexcept {
    if (!released_.exchange(true, std::memory_order_acq_rel)) {
      release_.set_value();
    }
  }
  // Declare at the start of the worker task so early return/exception before
  // pause_once() immediately wakes wait_arrived() with false.
  [[nodiscard]] WorkerGuard worker_guard() noexcept {
    return WorkerGuard(this);
  }
  // Declare after any std::future / std::thread waiting on this latch so
  // stack unwinding releases the worker before joining/waiting on it.
  [[nodiscard]] ReleaseGuard release_guard() noexcept {
    return ReleaseGuard(this);
  }

 private:
  std::atomic<bool> entered_{false};
  std::atomic<bool> released_{false};
  std::promise<bool> arrived_;
  std::future<bool> arrived_future_;
  std::promise<void> release_;
  std::shared_future<void> release_future_;
};

// Runs |worker_fn| asynchronously with |arm_hook| installing a pause callback,
// invokes |while_paused| once the worker reaches the pause point, and ensures
// both wait edges unblock cleanly on early worker failure, timeout, or main-
// thread failure. Returns true iff the worker paused and finished within
// |timeout|; stores |worker_fn|'s return value in |out_result| whenever the
// worker completes within |timeout|.
template <typename ArmHook, typename DisarmHook, typename WorkerFn,
          typename WhilePausedFn, typename Result>
bool RunPausedAsync(
    ArmHook &&arm_hook, DisarmHook &&disarm_hook, WorkerFn &&worker_fn,
    WhilePausedFn &&while_paused, Result *out_result,
    std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  PauseLatch latch;
  arm_hook([&] { latch.pause_once(); });
  struct DisarmGuard {
    DisarmHook &disarm;
    ~DisarmGuard() {
      disarm();
    }
  } disarm_guard{disarm_hook};
  auto fut = std::async(std::launch::async, [&] {
    const auto worker_guard = latch.worker_guard();
    return worker_fn();
  });
  const auto release_guard = latch.release_guard();
  const bool arrived = latch.wait_arrived(timeout);
  disarm_hook();
  if (arrived) {
    while_paused();
  }
  latch.release();
  if (fut.wait_for(timeout) != std::future_status::ready) {
    return false;
  }
  auto res = fut.get();
  if (out_result) *out_result = std::move(res);
  return arrived;
}

}  // namespace zvec::core::test
