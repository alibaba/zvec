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

#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/buffer/retained_block_allocator.h>
#include <zvec/ailego/io/io_backend.h>
#include <zvec/export.h>
#include "block_eviction_queue.h"

namespace zvec {
namespace ailego {

extern ZVEC_AILEGO_API const size_t kVectorPageSize;

#if defined(__linux__) && !defined(__ANDROID__)
class IoUringRing;
#endif

class ZVEC_AILEGO_API VectorPageTable : public EvictableBlockOwner {
  // Keep every field used by the resident hit/release path in one compact
  // object. Each cache line holds several complete entries, so pinning a
  // page also brings its resident pointer into cache.
  struct alignas(16) Entry {
    std::atomic<char *> buffer{nullptr};
    std::atomic<int> ref_count;
    std::atomic<bool> in_evict_queue;
    std::atomic<bool> referenced;
    std::atomic<uint8_t> evict_priority{0};
    std::atomic<uint8_t> ghost_state{0};
  };
  static_assert(sizeof(Entry) == 16,
                "VectorPageTable::Entry must stay hot and compact");

  // Metadata that is not needed by a resident cache hit. Field order keeps
  // the combined hot+cold cost at the previous 40 bytes per page.
  struct MetadataEntry {
    size_t next_loaded;
    size_t file_offset;
    // High 24 bits: aging epoch; low 8 bits: recent rejected-miss count.
    std::atomic<uint32_t> admission_state{0};
    std::atomic<bool> is_dirty;
    std::atomic<bool> writeback_pending{false};
    std::atomic<bool> ever_loaded{
        false};  // true once the page has been loaded at least once
  };
  static_assert(sizeof(MetadataEntry) == 24,
                "VectorPageTable::MetadataEntry must stay compact");
  static_assert(sizeof(Entry) + sizeof(MetadataEntry) == 40,
                "VectorPageTable metadata must remain 40 bytes per page");
  // Immutable files need neither arbitrary write offsets nor dirty/writeback
  // state. The table's 128M-entry maximum leaves room for both 32-bit
  // sentinels.
  struct ReadOnlyMetadataEntry {
    std::atomic<uint32_t> next_loaded{std::numeric_limits<uint32_t>::max() - 1};
    std::atomic<uint32_t> admission_state{0};
  };
  static_assert(sizeof(Entry) + sizeof(ReadOnlyMetadataEntry) == 24,
                "Read-only page metadata must stay compact");

 public:
  static constexpr uint8_t kLowPriority =
      BlockEvictionQueue::kProbationPriority;
  static constexpr uint8_t kNormalPriority =
      BlockEvictionQueue::kProtectedPriority;
  static constexpr uint8_t kHighPriority =
      BlockEvictionQueue::kExplicitHotPriority;
  static constexpr size_t kPriorityCount = BlockEvictionQueue::kQueueCount;

  enum class LoadClaimResult : uint8_t {
    kClaimed,
    kResident,
    kLoading,
    kEvicting,
  };

  // Callback invoked by evict_block() to persist a dirty block before its
  // memory is released. Signature: (block_id, buffer, size, file_offset).
  using FlushCallback = std::function<int(block_id_t, char *, size_t, size_t)>;
  // Writable pools enqueue dirty candidates here instead of performing disk
  // I/O on the global eviction thread.
  using WritebackCallback = std::function<bool(block_id_t)>;

  VectorPageTable() : owner_version_(next_owner_version()) {
    BlockEvictionQueue::get_instance().set_valid(this);
  }
  ~VectorPageTable() override {
    BlockEvictionQueue::get_instance().set_invalid(this);
    // No readers remain during destruction.
    size_t cnt = segment_count_.load(std::memory_order_relaxed);
    for (size_t i = 0; i < cnt; ++i) {
      RetainedMetadataDeleter<Entry>{}(segments_[i]);
      if (read_only_)
        RetainedMetadataDeleter<ReadOnlyMetadataEntry>{}(
            read_only_segments_[i]);
      else
        RetainedMetadataDeleter<MetadataEntry>{}(metadata_segments_[i]);
    }
  }

  VectorPageTable(const VectorPageTable &) = delete;
  VectorPageTable &operator=(const VectorPageTable &) = delete;
  VectorPageTable(VectorPageTable &&) = delete;
  VectorPageTable &operator=(VectorPageTable &&) = delete;

  //! Initialize up to kMaxEntries entries without partial publication.
  //! Fixed tables allocate only their current extent and reject growth.
  bool init(size_t entry_num, bool extensible = true, bool read_only = false);

  //! Extend without moving existing entries or partial publication.
  bool extend(size_t new_entry_num);

  //! Roll back an extension not yet exposed to page users.
  bool rollback_extend(size_t old_entry_num);

  char *acquire_block(block_id_t block_id, bool record_reuse = true);

  //! Claim an unloaded page before issuing I/O. Exactly one concurrent loader
  //! may receive kClaimed for a residency cycle.
  LoadClaimResult try_claim_block_load(block_id_t block_id);

  //! Wait until an in-flight load or eviction publishes a stable state.
  bool wait_for_block_transition(block_id_t block_id) const;

  //! Publish a page whose loading state is owned by the caller.
  [[nodiscard]] char *publish_claimed_block(block_id_t block_id, char *buffer,
                                            size_t file_offset);

  //! Roll an owned loading claim back to the unloaded state after I/O failure.
  bool cancel_block_load(block_id_t block_id);

  void release_block(block_id_t block_id);

  bool evict_block(block_id_t block_id) override;

  void eviction_requeue_failed(eviction_key_t owner_key,
                               version_t version) override {
    if (version == owner_version_ &&
        owner_key < entry_num_.load(std::memory_order_acquire)) {
      handle_unqueued_block(owner_key, /*enqueue_failed=*/true);
    }
  }

  size_t recover_eviction_queue() override;

  uint8_t eviction_priority(eviction_key_t owner_key) const override {
    if (owner_key >= entry_num_.load(std::memory_order_acquire)) {
      return 0;
    }
    return entry_at(owner_key).evict_priority.load(std::memory_order_relaxed);
  }

  //! Reclaim a block without CLOCK second chance.
  bool force_evict_block(block_id_t block_id);

  //! Reclaim only if the released block is already clean. Unlike teardown
  //! eviction this never persists or discards a dirty page.
  bool reclaim_clean_block(block_id_t block_id);

  void set_evict_priority(block_id_t block_id, uint8_t priority) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    Entry &e = entry_at(block_id);
    e.evict_priority.store(priority, std::memory_order_relaxed);
    // Existing queue membership adopts the priority on its next requeue.
  }

  //! Raise an admission hint without allowing a colder caller to demote an
  //! already protected page.
  bool promote_evict_priority(block_id_t block_id, uint8_t priority) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    Entry &e = entry_at(block_id);
    uint8_t current = e.evict_priority.load(std::memory_order_relaxed);
    while (current < priority &&
           !e.evict_priority.compare_exchange_weak(current, priority,
                                                   std::memory_order_relaxed,
                                                   std::memory_order_relaxed)) {
    }
    if (current >= priority) {
      return false;
    }
    e.referenced.store(true, std::memory_order_relaxed);
    inc_priority_promotion(priority);
    // Existing queue membership adopts the priority on its next requeue.
    return true;
  }

  void set_adaptive_priority(bool enabled) {
    adaptive_priority_enabled_ = enabled;
  }

  [[nodiscard]] char *set_block_acquired(block_id_t block_id, char *buffer,
                                         size_t file_offset);

  void set_flush_callback(FlushCallback cb) {
    flush_callback_ = std::move(cb);
  }

  void set_writeback_callback(WritebackCallback cb) {
    writeback_callback_ = std::move(cb);
  }

  //! Mark a loaded block as dirty so that it is persisted on eviction.
  void mark_dirty(block_id_t block_id) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_) return;
    auto &dirty = metadata_entry_at(block_id).is_dirty;
    // Page writers hold the page's exclusive latch, while flush keeps its
    // shared latch through dirty clearing. Avoid repeatedly taking ownership
    // of the cold metadata cache line once a build page is already dirty.
    if (!dirty.load(std::memory_order_relaxed)) {
      dirty.store(true, std::memory_order_relaxed);
    }
  }

  bool is_block_dirty(block_id_t block_id) const {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    return !read_only_ &&
           metadata_entry_at(block_id).is_dirty.load(std::memory_order_relaxed);
  }

  bool try_mark_writeback_pending(block_id_t block_id) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_) return false;
    bool expected = false;
    return metadata_entry_at(block_id)
        .writeback_pending.compare_exchange_strong(expected, true,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_relaxed);
  }

  void clear_writeback_pending(block_id_t block_id) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_) return;
    metadata_entry_at(block_id).writeback_pending.store(
        false, std::memory_order_release);
  }

  void record_dirty_flush(size_t count) {
    inc_dirty_flush(count);
  }

  //! Clear the dirty flag after a successful batched flush.
  void clear_dirty(block_id_t block_id) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_) return;
    metadata_entry_at(block_id).is_dirty.store(false,
                                               std::memory_order_relaxed);
  }

  //! Flush a single dirty block without evicting it. Caller guarantees the
  //! block is currently loaded (buffer != nullptr).
  int flush_block(block_id_t block_id) {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_) return 0;
    Entry &e = entry_at(block_id);
    MetadataEntry &metadata = metadata_entry_at(block_id);
    char *buffer = e.buffer.load(std::memory_order_acquire);
    if (!buffer || !flush_callback_) {
      return 0;
    }
    if (!metadata.is_dirty.load(std::memory_order_relaxed)) {
      return 0;
    }
    int rc = flush_callback_(block_id, buffer, kVectorPageSize,
                             metadata.file_offset);
    if (rc == 0) {
      metadata.is_dirty.store(false, std::memory_order_relaxed);
    }
    return rc;
  }

  //! Return the published entry count with initialized segments visible.
  size_t entry_num() const {
    return entry_num_.load(std::memory_order_acquire);
  }

  size_t metadata_bytes() const {
    return metadata_bytes_for_entries(entry_num(), extensible_, read_only_);
  }

  //! Cache observability counters (monotonic, relaxed atomics).
  struct Stats {
    uint64_t hit{0};              // estimated cache hits (1/64 sampling)
    uint64_t evict{0};            // pages actually reclaimed
    uint64_t second_chance{0};    // pages spared by the CLOCK bit
    uint64_t dirty_flush{0};      // dirty pages written back on eviction
    uint64_t ghost_hot_marks{0};  // protected residencies remembered on aging
    uint64_t ghost_hot_hits{0};   // remembered pages recognized on reload
    std::array<uint64_t, kPriorityCount> priority_promotions{};
    std::array<uint64_t, kPriorityCount> priority_demotions{};
    std::array<uint64_t, kPriorityCount> evictions_by_priority{};
  };
  Stats stats() const {
    Stats s;
    for (size_t i = 0; i < kCounterShards; ++i) {
      const CounterShard &c = counters_[i];
      s.hit += c.hit.load(std::memory_order_relaxed);
      s.evict += c.evict.load(std::memory_order_relaxed);
      s.second_chance += c.second_chance.load(std::memory_order_relaxed);
      s.dirty_flush += c.dirty_flush.load(std::memory_order_relaxed);
    }
    s.ghost_hot_marks = ghost_hot_marks_.load(std::memory_order_relaxed);
    s.ghost_hot_hits = ghost_hot_hits_.load(std::memory_order_relaxed);
    for (size_t priority = 0; priority < kPriorityCount; ++priority) {
      s.priority_promotions[priority] =
          priority_promotions_[priority].load(std::memory_order_relaxed);
      s.priority_demotions[priority] =
          priority_demotions_[priority].load(std::memory_order_relaxed);
      s.evictions_by_priority[priority] =
          evictions_by_priority_[priority].load(std::memory_order_relaxed);
    }
    return s;
  }

  //! Logical resident pages in each priority tier. Intended for infrequent
  //! diagnostics; this scans pages that have been loaded at least once.
  std::array<size_t, kPriorityCount> resident_pages_by_priority() const;

  bool is_released(block_id_t block_id) const {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    return entry_at(block_id).ref_count.load(std::memory_order_relaxed) <= 0;
  }

  inline bool is_dead_block(block_id_t block_id, version_t version) override {
    // Reject stale entries after owner-address reuse.
    if (version != owner_version_ ||
        block_id >= entry_num_.load(std::memory_order_acquire)) {
      return true;
    }
    const Entry &e = entry_at(block_id);
    return !e.in_evict_queue.load(std::memory_order_relaxed);
  }

  //! Check if a page is loaded (has a non-null buffer).
  bool is_loaded(block_id_t block_id) const {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    return entry_at(block_id).buffer.load(std::memory_order_acquire) != nullptr;
  }

  //! Check whether reload requires I/O rather than initial zero-fill.
  bool is_ever_loaded(block_id_t block_id) const {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    if (read_only_)
      return read_only_entry_at(block_id).next_loaded.load(
                 std::memory_order_relaxed) != kReadOnlyNeverLoaded;
    return metadata_entry_at(block_id).ever_loaded.load(
        std::memory_order_relaxed);
  }

  bool has_evicted() const {
    return has_evicted_.load(std::memory_order_relaxed);
  }

  //! Whether a page is resident or currently changing residency. Used to
  //! rejoin cache single-flight without recording another admission miss.
  bool has_residency_activity(block_id_t block_id) const {
    assert(block_id < entry_num_.load(std::memory_order_acquire));
    return entry_at(block_id).ref_count.load(std::memory_order_acquire) !=
           kUnloadedRefCount;
  }

  //! Return true when an unloaded demand page is worth admitting under
  //! pressure. Resident/in-flight, protected, and ghost-hot pages always use
  //! the cache path; cold pages require a second recent miss.
  bool should_admit_miss(block_id_t block_id, uint32_t epoch);

 private:
  // Segmented page table: entries are split across fixed-size segments so
  // that extend() can grow the table without moving existing entries.
  static constexpr size_t kSegmentShift = 14;  // 16384 entries per segment
  static constexpr size_t kSegmentSize = size_t{1} << kSegmentShift;
  static constexpr size_t kSegmentMask = kSegmentSize - 1;

 public:
  static constexpr size_t kMaxSegments =
      8192;  // up to 128M entries (512GB @ 4K)
  // Capacity used to validate growth before changing the file.
  static constexpr size_t kMaxEntries = kMaxSegments * kSegmentSize;

  //! Charged backing bytes (including mapping headers/alignment).
  static size_t metadata_bytes_for_entries(size_t entry_num,
                                           bool extensible = true,
                                           bool read_only = false);

 private:
  friend struct VectorPageTableTestPeer;
  friend class VecBufferPool;

  //! Reclaim loaded entries during teardown without scanning untouched pages.
  void force_evict_all_loaded(bool discard_dirty);

  bool extend_with_retained_metadata(size_t new_entry_num,
                                     size_t retained_metadata);
  bool can_discard_tail(size_t new_entry_num) const;
  void discard_unused_tail(size_t new_entry_num);

  // Release/acquire publication makes initialized segment slots visible.
  std::atomic<size_t> entry_num_{0};
  std::atomic<size_t> segment_count_{0};
  bool extensible_{true};
  bool read_only_{false};
  RetainedMetadataArray<Entry *> segments_{};
  RetainedMetadataArray<MetadataEntry *> metadata_segments_{};
  RetainedMetadataArray<ReadOnlyMetadataEntry *> read_only_segments_{};
  static constexpr size_t kInvalidLoadedBlock =
      std::numeric_limits<size_t>::max();
  static constexpr uint32_t kReadOnlyInvalidLoaded =
      std::numeric_limits<uint32_t>::max();
  static constexpr uint32_t kReadOnlyNeverLoaded = kReadOnlyInvalidLoaded - 1;
  static_assert(kMaxEntries < kReadOnlyNeverLoaded,
                "Read-only list indices must fit below the sentinels");
  static constexpr int kUnloadedRefCount = std::numeric_limits<int>::min();
  static constexpr int kLoadingRefCount = kUnloadedRefCount + 1;
  static constexpr int kEvictingRefCount = std::numeric_limits<int>::min() / 2;
  // A failed requeue asks the exclusive owner to recheck membership.
  static constexpr int kEvictingUnqueuedRefCount = kEvictingRefCount + 1;
  // Only the dirty check is allowed here. Last releasers retry this state.
  static constexpr int kReclaimingCleanRefCount = kEvictingRefCount + 2;
  // Resident and unpinned. Unlike ordinary zero, recovery may claim it.
  static constexpr int kRecoverableRefCount = -1;

  static bool is_evicting_state(int state) {
    return state == kEvictingRefCount || state == kEvictingUnqueuedRefCount ||
           state == kReclaimingCleanRefCount;
  }

  static constexpr uint8_t kNoGhostHistory = 0;
  static constexpr uint8_t kEvictedHot = 1;
  static constexpr uint8_t kGhostAdmitted = 2;
  std::atomic<size_t> loaded_head_{kInvalidLoadedBlock};
  std::atomic<bool> has_evicted_{false};
  bool adaptive_priority_enabled_{true};

  // Pair with segment_count_ publication before dereferencing a segment.
  Entry &entry_at(size_t idx) {
    (void)segment_count_.load(std::memory_order_acquire);
    return segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  const Entry &entry_at(size_t idx) const {
    (void)segment_count_.load(std::memory_order_acquire);
    return segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  MetadataEntry &metadata_entry_at(size_t idx) {
    assert(!read_only_);
    (void)segment_count_.load(std::memory_order_acquire);
    return metadata_segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  const MetadataEntry &metadata_entry_at(size_t idx) const {
    assert(!read_only_);
    (void)segment_count_.load(std::memory_order_acquire);
    return metadata_segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  ReadOnlyMetadataEntry &read_only_entry_at(size_t idx) {
    (void)segment_count_.load(std::memory_order_acquire);
    return read_only_segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  const ReadOnlyMetadataEntry &read_only_entry_at(size_t idx) const {
    (void)segment_count_.load(std::memory_order_acquire);
    return read_only_segments_[idx >> kSegmentShift][idx & kSegmentMask];
  }
  std::atomic<uint32_t> &admission_state_at(size_t idx) {
    return read_only_ ? read_only_entry_at(idx).admission_state
                      : metadata_entry_at(idx).admission_state;
  }
  size_t next_loaded_block(size_t idx) const {
    if (!read_only_) return metadata_entry_at(idx).next_loaded;
    const auto next =
        read_only_entry_at(idx).next_loaded.load(std::memory_order_relaxed);
    return next == kReadOnlyInvalidLoaded ? kInvalidLoadedBlock : next;
  }
  void register_loaded_block(block_id_t block_id);

  // `force` bypasses CLOCK second chance.
  static void initialize_segment(Entry *entries,
                                 MetadataEntry *metadata_entries,
                                 size_t count = kSegmentSize);
  static void initialize_entries(Entry *entries, size_t count);
  static void initialize_segment(Entry *entries,
                                 ReadOnlyMetadataEntry *metadata_entries,
                                 size_t count);
  bool do_evict_block(block_id_t block_id, bool force);
  bool demote_for_eviction(Entry &entry);
  static bool claim_released(Entry &entry, int next, int &previous);
  void handle_unqueued_block(block_id_t block_id, bool enqueue_failed);
  bool enqueue_block(block_id_t block_id);
  // Both return false with exclusive ownership still held.
  bool requeue_exclusive(block_id_t block_id);
  static bool release_queued_block(Entry &entry);
  void publish_recoverable(Entry &entry);
  // Deferred or failed writeback leaves the caller in control of the page.
  bool finish_eviction(block_id_t block_id, bool force);
  void unload_block(Entry &entry);
  static version_t next_owner_version();

  // Prevent stale queue entries from targeting a reused owner address.
  const version_t owner_version_;

  FlushCallback flush_callback_{};
  WritebackCallback writeback_callback_{};
  // Scan loaded entries only after a queue insertion failure.
  std::atomic<bool> eviction_recovery_needed_{false};

  // Shard relaxed statistics to avoid hot-path cache-line contention.
  static constexpr size_t kCounterShards = 64;  // power of two for masking
  struct alignas(AILEGO_CACHE_LINE_SIZE) CounterShard {
    std::atomic<uint64_t> hit{0};
    std::atomic<uint64_t> evict{0};
    std::atomic<uint64_t> second_chance{0};
    std::atomic<uint64_t> dirty_flush{0};
  };
  CounterShard counters_[kCounterShards];
  // Priority transitions happen at most once per residency phase, so they do
  // not need the per-hit counter sharding above.
  std::array<std::atomic<uint64_t>, kPriorityCount> priority_promotions_{};
  std::array<std::atomic<uint64_t>, kPriorityCount> priority_demotions_{};
  std::array<std::atomic<uint64_t>, kPriorityCount> evictions_by_priority_{};
  std::atomic<uint64_t> ghost_hot_marks_{0};
  std::atomic<uint64_t> ghost_hot_hits_{0};

  // Keep each thread on one counter shard.
  static size_t counter_shard() {
    static std::atomic<size_t> seq{0};
    thread_local size_t idx = seq.fetch_add(1, std::memory_order_relaxed);
    return idx & (kCounterShards - 1);
  }
  // Sample and scale hits to avoid an atomic RMW on every acquisition.
  static constexpr uint32_t kHitSampleRate = 64;
  static constexpr uint32_t kReusePolicySampleRate = 8;
  static uint32_t next_hit_sample() {
    thread_local uint32_t sample_cursor = 0;
    return sample_cursor++;
  }
  void inc_sampled_hit() {
    counters_[counter_shard()].hit.fetch_add(kHitSampleRate,
                                             std::memory_order_relaxed);
  }
  void inc_evict(uint8_t priority) {
    has_evicted_.store(true, std::memory_order_relaxed);
    CounterShard &counter = counters_[counter_shard()];
    counter.evict.fetch_add(1, std::memory_order_relaxed);
    if (priority < kPriorityCount) {
      evictions_by_priority_[priority].fetch_add(1, std::memory_order_relaxed);
    }
  }
  void inc_second_chance() {
    counters_[counter_shard()].second_chance.fetch_add(
        1, std::memory_order_relaxed);
  }
  void inc_dirty_flush() {
    counters_[counter_shard()].dirty_flush.fetch_add(1,
                                                     std::memory_order_relaxed);
  }
  void inc_dirty_flush(size_t count) {
    counters_[counter_shard()].dirty_flush.fetch_add(count,
                                                     std::memory_order_relaxed);
  }
  void inc_priority_promotion(uint8_t priority) {
    if (priority < kPriorityCount) {
      priority_promotions_[priority].fetch_add(1, std::memory_order_relaxed);
    }
  }
  void inc_priority_demotion(uint8_t priority) {
    if (priority < kPriorityCount) {
      priority_demotions_[priority].fetch_add(1, std::memory_order_relaxed);
    }
  }
};

class VecBufferPool;
class VecBufferPoolHandle;

enum class PageWriteStatus { kOk, kError, kNoMemory };

struct VecBufferWriteFragment {
  size_t file_offset;
  size_t length;
  const char *src;
};

class ZVEC_AILEGO_API VecBufferPool {
 public:
  typedef std::shared_ptr<VecBufferPool> Pointer;

  static constexpr size_t kMutexBucketCount = 4UL * 1024UL;
  static constexpr size_t kWritebackBatchPages = 128;
  static constexpr uint8_t kLowPriority = VectorPageTable::kLowPriority;
  static constexpr uint8_t kNormalPriority = VectorPageTable::kNormalPriority;
  static constexpr uint8_t kHighPriority = VectorPageTable::kHighPriority;

  //! Non-evictable page-table and striped-lock memory required for a pool
  //! covering `page_count` pages.
  static size_t metadata_bytes_for_page_count(size_t page_count,
                                              bool writable = false);
  static size_t metadata_bytes_for_page_count(size_t page_count, bool writable,
                                              bool discard_on_close);

  VecBufferPool(const std::string &filename, bool writable = false);
  VecBufferPool(const std::string &filename, bool writable,
                bool share_delete_for_publish, int dir_fd = -1);
#if !defined(_WIN32)
  // Preserve both channels of an unlinked scratch file across pool teardown.
  class ZVEC_AILEGO_API SealedFile {
   public:
    explicit SealedFile(const VecBufferPool &source);
    ~SealedFile();
    SealedFile(const SealedFile &) = delete;
    SealedFile &operator=(const SealedFile &) = delete;

   private:
    friend class VecBufferPool;
    int data_{-1};
    int meta_{-1};
    bool direct_io_{false};
  };
  VecBufferPool(const std::string &filename, SealedFile &&file);
#endif
  ~VecBufferPool();

  int init();

  //! Aggregated cache statistics for this pool.
  struct Stats {
    uint64_t hit{0};
    uint64_t miss{0};
    uint64_t evict{0};
    uint64_t second_chance{0};
    uint64_t dirty_flush{0};
    uint64_t writeback_requests{0};
    uint64_t writeback_batches{0};
    uint64_t writeback_pages{0};
    uint64_t writeback_failures{0};
    uint64_t writeback_aio_batches{0};
    uint64_t writeback_aio_pages{0};
    uint64_t writeback_aio_fallbacks{0};
    uint64_t writeback_waits{0};
    uint64_t writeback_wait_us{0};
    uint64_t writeback_pending{0};
    uint64_t writeback_peak_pending{0};
    uint64_t bypass_reads{0};
    uint64_t bypass_bytes{0};
    uint64_t bypass_io_requests{0};
    uint64_t bypass_rechecks{0};
    uint64_t bypass_cache_joins{0};
    uint64_t singleflight_waits{0};
    uint64_t aio_pages_submitted{0};
    uint64_t admission_admitted{0};
    uint64_t admission_rejected{0};
    uint64_t ghost_hot_marks{0};
    uint64_t ghost_hot_hits{0};
    size_t page_table_metadata_bytes{0};
    size_t page_lock_metadata_bytes{0};
    size_t writeback_staging_bytes{0};
    size_t writeback_io_staging_bytes{0};
    std::array<uint64_t, VectorPageTable::kPriorityCount> priority_promotions{};
    std::array<uint64_t, VectorPageTable::kPriorityCount> priority_demotions{};
    std::array<uint64_t, VectorPageTable::kPriorityCount>
        evictions_by_priority{};
    double hit_rate() const {
      uint64_t total = hit + miss;
      return total ? static_cast<double>(hit) / static_cast<double>(total)
                   : 0.0;
    }
  };
  Stats stats() const {
    VectorPageTable::Stats p = page_table_.stats();
    Stats s;
    s.hit = p.hit;
    s.evict = p.evict;
    s.second_chance = p.second_chance;
    s.dirty_flush = p.dirty_flush;
    s.writeback_requests = writeback_requests_.load(std::memory_order_relaxed);
    s.writeback_batches = writeback_batches_.load(std::memory_order_relaxed);
    s.writeback_pages = writeback_pages_.load(std::memory_order_relaxed);
    s.writeback_failures = writeback_failures_.load(std::memory_order_relaxed);
    s.writeback_aio_batches =
        writeback_aio_batches_.load(std::memory_order_relaxed);
    s.writeback_aio_pages =
        writeback_aio_pages_.load(std::memory_order_relaxed);
    s.writeback_aio_fallbacks =
        writeback_aio_fallbacks_.load(std::memory_order_relaxed);
    s.writeback_waits = writeback_waits_.load(std::memory_order_relaxed);
    s.writeback_wait_us = writeback_wait_us_.load(std::memory_order_relaxed);
    s.writeback_pending = writeback_pending_.load(std::memory_order_relaxed);
    s.writeback_peak_pending =
        writeback_peak_pending_.load(std::memory_order_relaxed);
    s.priority_promotions = p.priority_promotions;
    s.priority_demotions = p.priority_demotions;
    s.evictions_by_priority = p.evictions_by_priority;
    s.miss = miss_count_.load(std::memory_order_relaxed);
    s.bypass_reads = bypass_reads_.load(std::memory_order_relaxed);
    s.bypass_bytes = bypass_bytes_.load(std::memory_order_relaxed);
    s.bypass_io_requests = bypass_io_requests_.load(std::memory_order_relaxed);
    s.bypass_rechecks = bypass_rechecks_.load(std::memory_order_relaxed);
    s.bypass_cache_joins = bypass_cache_joins_.load(std::memory_order_relaxed);
    s.singleflight_waits = singleflight_waits_.load(std::memory_order_relaxed);
    s.aio_pages_submitted =
        aio_pages_submitted_.load(std::memory_order_relaxed);
    s.admission_admitted = admission_admitted_.load(std::memory_order_relaxed);
    s.admission_rejected = admission_rejected_.load(std::memory_order_relaxed);
    s.ghost_hot_marks = p.ghost_hot_marks;
    s.ghost_hot_hits = p.ghost_hot_hits;
    s.page_table_metadata_bytes = page_table_.metadata_bytes();
    s.page_lock_metadata_bytes = block_mutex_metadata_bytes();
    s.writeback_staging_bytes = writeback_staging_size_;
    s.writeback_io_staging_bytes = writeback_io_staging_charge_;
    return s;
  }

  //! Log the current cache statistics at INFO level.
  void log_stats() const;

  VecBufferPoolHandle get_handle();

  char *acquire_buffer(block_id_t page_id, int retry = 0,
                       bool record_reuse = true);

  //! Pin scattered pages only when every page is already resident. Rolls back
  //! all pins on the first miss and never triggers I/O or cache admission.
  bool try_acquire_resident_pages(const block_id_t *page_ids, size_t count,
                                  char **pages);

  //! Pin scattered pages; roll back all pins on failure.
  bool acquire_pages(const block_id_t *page_ids, size_t count, char **pages);

  // Optional read-only cache installation for an external asynchronous read.
  // A claimed buffer is charged and not visible until complete_read_page().
  enum class ReadPageClaim { kClaimed, kJoin, kBypass };
  ReadPageClaim claim_read_page(block_id_t page_id, char *&buffer);
  // Completes the load and consumes the claimed buffer.
  void complete_read_page(block_id_t page_id, char *buffer, const char *data);
  void cancel_read_page(block_id_t page_id, char *buffer);

  //! Release one pin per page id acquired by acquire_pages().
  void release_pages(const block_id_t *page_ids, size_t count);

  //! Observe residency without changing hit or CLOCK state.
  bool is_page_resident(block_id_t page_id) const {
    return page_id < page_table_.entry_num() && page_table_.is_loaded(page_id);
  }

  //! Decide whether a demand miss should enter the cache. Admission control
  //! activates when the process-wide shared pool is under pressure.
  bool should_admit_page(block_id_t page_id);

  //! Recheck a rejected page without adding another frequency observation.
  bool should_join_cache_path(block_id_t page_id) const {
    return page_id < page_table_.entry_num() &&
           page_table_.has_residency_activity(page_id);
  }

  void record_bypass_recheck(size_t checked, size_t joined) {
    if (checked != 0) {
      bypass_rechecks_.fetch_add(checked, std::memory_order_relaxed);
    }
    if (joined != 0) {
      bypass_cache_joins_.fetch_add(joined, std::memory_order_relaxed);
    }
  }

  //! Account for one successful direct read that bypassed cache admission.
  void record_bypass_read(size_t length, size_t io_requests = 1) {
    bypass_reads_.fetch_add(1, std::memory_order_relaxed);
    bypass_bytes_.fetch_add(length, std::memory_order_relaxed);
    bypass_io_requests_.fetch_add(io_requests, std::memory_order_relaxed);
  }

  int get_meta(size_t offset, size_t length, char *buffer);

  //! Read without cache admission.
  // Read without cache admission. Writable pools still use resident bytes and
  // synchronize with page loads/evictions before falling back to the file.
  bool read_range_bypass(size_t file_offset, size_t length, char *buffer);

  struct ReadRange {
    size_t offset;
    size_t length;
    char *buffer;
  };

  //! Read into disjoint caller-owned buffers. All submitted I/O is complete
  //! on return, including failure. Writable pools retain synchronized reads.
  bool read_ranges_bypass(const ReadRange *ranges, size_t count);

  //! Write a contiguous range via the page cache; marks touched pages dirty.
  //! Returns 0 on success, -1 on failure (e.g. read-only pool or I/O error).
  int write_range(size_t file_offset, size_t length, const char *src);

  //! Report the prefix copied into the cache, including on a failed write.
  int write_range(size_t file_offset, size_t length, const char *src,
                  size_t *written);

  //! Apply ordered fragments after acquiring every destination page.
  //! Admission failure leaves all destination bytes unchanged.
  int write_fragments(const VecBufferWriteFragment *fragments, size_t count);

  class PreparedWritePages {
   public:
    PreparedWritePages() = default;
    PreparedWritePages(const PreparedWritePages &) = delete;
    PreparedWritePages &operator=(const PreparedWritePages &) = delete;
    ~PreparedWritePages() {
      reset();
    }
    void reset() noexcept {
      if (pool_) {
        for (size_t i = 0; i < pages_.size(); ++i) {
          if (pages_[i]) pool_->page_table_.release_block(ids_[i]);
        }
      }
      pool_ = nullptr;
      ids_.clear();
      pages_.clear();
    }

   private:
    friend class VecBufferPool;
    VecBufferPool *pool_{nullptr};
    std::vector<block_id_t, BudgetedAllocator<block_id_t>> ids_;
    std::vector<char *, BudgetedAllocator<char *>> pages_;
  };

  // The live pool must outlast the pin set. Apply the same validated
  // fragments at commit, with no further allocation or file reads.
  PageWriteStatus prepare_write_fragments(const VecBufferWriteFragment *writes,
                                          size_t count,
                                          PreparedWritePages &pins);
  void commit_write_fragments(const VecBufferWriteFragment *writes,
                              size_t count, PreparedWritePages &pins) noexcept;

  //! Write metadata without cache admission.
  int write_meta(size_t offset, size_t length, const char *buffer);
  //! Report the persisted prefix, even when subsequent error logging throws.
  //! SIZE_MAX means the underlying write threw before returning a byte count.
  int write_meta(size_t offset, size_t length, const char *buffer,
                 size_t *written);

  //! Exclude an unaligned directory from data writeback. Register before
  //! exposing its data pages, and remove only an unpublished directory.
  void register_metadata_range(size_t offset, size_t length);
  void unregister_metadata_range(size_t offset);

  //! Iterate all entries and persist any dirty blocks to disk. Safe to call
  //! repeatedly; no-op in read-only mode.
  int flush_all();

  //! Mark an exclusively owned temporary file for disposal at final release.
  void discard_on_close() noexcept {
    discard_on_close_ = true;
  }

  //! Extend the backing file and page table to at least `new_size`, rounding
  //! the physical size up to the host page size. Callers only need to align
  //! their requests to the index format's own page size.
  bool extend_file(size_t new_size);

  //! Shorten the file and discard unused page entries beyond `new_size`.
  //! The caller must keep the removed range inaccessible to page users.
  bool truncate_unused_tail(size_t new_size);

  //! Reconcile a tail already trimmed by another opener under the file lock.
  bool sync_backing_file_tail(size_t committed_end);

  //! Publish the directory's extent, excluding physical host-page padding.
  void set_committed_end(size_t end) {
    committed_end_.store(end, std::memory_order_release);
  }

  bool writable() const {
    return writable_;
  }

  bool has_evicted() const {
    return page_table_.has_evicted();
  }

  size_t file_size() const {
    return file_size_.load(std::memory_order_acquire);
  }

  //! End of readable data, excluding removable host-page padding.
  size_t readable_file_end() const;

  //! The backing file remains available when the budget cannot fit a cache.
  bool cache_enabled() const {
    return initialized_;
  }

  //! Borrow the page-data descriptor (a CRT descriptor on Windows). The pool
  //! owns it: callers must not close it or change its flags, and must retain
  //! the pool until they have captured their own handle to the same file.
  int file_descriptor() const {
    return fd_;
  }

  //! Partial/unaligned reads need an admitted intermediary page only for
  //! O_DIRECT, not for Darwin F_NOCACHE or ordinary file handles.
  bool requires_aligned_io() const;

  //! Sequentially preload pages into the pool until pool is full.
  void warmup();

  enum class PrepareStatus {
    kSkipped,
    kComplete,
    kPressure,
    kBusy,
    kReadError
  };
  struct PrepareResult {
    PrepareStatus status{PrepareStatus::kSkipped};
    size_t pages_loaded{0};
    size_t bytes_read{0};
  };
  //! Prepare an immutable range only if all missing pages plus scratch fit.
  //! Never reclaim other pages or wait for space. Concurrent preparations
  //! serialize opportunistically; foreground reads keep their normal policy.
  PrepareResult prepare_pages_if_fits(block_id_t first_page, size_t page_count,
                                      uint8_t priority = kHighPriority);

  void prefetch_pages(block_id_t first_page, size_t page_count,
                      uint8_t priority = kLowPriority);

  void prefetch_pages_aio(block_id_t first_page, size_t page_count,
                          uint8_t priority = kLowPriority);

  bool set_page_priority(block_id_t page_id, uint8_t priority) {
    if (page_id >= page_table_.entry_num() || priority > kHighPriority) {
      return false;
    }
    page_table_.set_evict_priority(page_id, priority);
    return true;
  }

  bool aio_enabled() const {
#if defined(__linux__) && !defined(__ANDROID__)
    // Backend contexts are created lazily per calling thread.
    return aio_enabled_;
#else
    return false;
#endif
  }

  IOBackendType io_backend_type() const {
#if defined(__linux__) && !defined(__ANDROID__)
    return io_backend_type_;
#else
    return IOBackendType::kPread;
#endif
  }

  //! Acquire a resident page without triggering I/O.
  char *try_acquire_buffer(block_id_t page_id) {
    assert(page_id < page_table_.entry_num());
    return page_table_.acquire_block(page_id);
  }

 private:
  void finish_open(const std::string &filename);
  bool shrink_unused_tail(size_t new_size, bool already_truncated);

  friend class VecBufferPoolHandle;
  friend struct VecBufferPoolAioTestPeer;
  friend struct VecBufferPoolTestPeer;
  bool read_range_bypass(size_t file_offset, size_t length, char *buffer,
                         bool &allocation_failed);
  char *acquire_buffer(block_id_t page_id, int retry, bool record_reuse,
                       bool *allocation_failed);
  PageWriteStatus write_range_status(size_t file_offset, size_t length,
                                     const char *src,
                                     size_t *written = nullptr);
  PageWriteStatus write_fragments_status(
      const VecBufferWriteFragment *fragments, size_t count);
  PageWriteStatus write_fragments_status_staged(
      const VecBufferWriteFragment *fragments, size_t count,
      const std::function<void()> &on_prepared);
  struct WriteFragmentLayout {
    block_id_t page_id{0};
    bool has_data{false};
    bool single_page{true};
  };
  bool validate_write_fragments(const VecBufferWriteFragment *writes,
                                size_t count,
                                WriteFragmentLayout &layout) const;
  PageWriteStatus pin_write_fragments(const VecBufferWriteFragment *writes,
                                      size_t count, PreparedWritePages &pins);
  void write_pinned_fragments(const VecBufferWriteFragment *writes,
                              size_t count, const block_id_t *ids,
                              char *const *pages, size_t page_count) noexcept;
  bool acquire_pages_impl(const block_id_t *page_ids, size_t count,
                          char **pages, int retry,
                          bool *allocation_failed = nullptr);
  void prefetch_pages_sync(block_id_t first_page, size_t page_count,
                           uint8_t priority);
  bool load_pages_aio(const block_id_t *page_ids, size_t count,
                      uint8_t priority);
  bool read_ranges_bypass_aio(const ReadRange *ranges, size_t count);
  bool enqueue_writeback(block_id_t page_id);
  void start_writeback();
  void stop_writeback();
  void drain_writeback();
  void writeback_loop();
  bool flush_writeback_batch(block_id_t *page_ids, size_t count, char *staging);
  bool flush_whole_pages(const block_id_t *page_ids, size_t count,
                         char *staging);
  bool flush_shared_page(block_id_t page_id);
  int writeback_page(size_t offset, size_t length, const char *buffer);
  bool page_overlaps_metadata(size_t offset) const;
  using MetadataRanges =
      std::map<size_t, size_t, std::less<size_t>,
               BudgetedAllocator<std::pair<const size_t, size_t>>>;
  static MetadataRanges::const_iterator first_metadata_range(
      const MetadataRanges &ranges, size_t offset);
  // Pin a dirty page for writeback. Waits out an in-flight load/eviction so a
  // flush never mistakes a temporarily unavailable dirty page for a persisted
  // one. Returns nullptr for clean pages; sets *failed when the page is still
  // dirty but unloaded, or a transition times out. With wait=false, a busy
  // page returns nullptr without failure so the caller can release its latches
  // before retrying.
  char *acquire_writeback_block(block_id_t page_id, bool *failed,
                                bool wait = true);
  int writeback_error() const {
    return writeback_error_.load(std::memory_order_acquire);
  }
  // Ordinary failures store a positive errno and can be retried.
  static constexpr int kWritebackQuarantined = -1;
  bool writeback_quarantined() const {
    return writeback_error() == kWritebackQuarantined;
  }

  int fd_;       // page-data channel: O_DIRECT or F_NOCACHE when supported
  int meta_fd_;  // metadata channel: always buffered IO
  std::atomic<size_t> file_size_{0};
  std::atomic<size_t> committed_end_{(std::numeric_limits<size_t>::max)()};
  // Newly extended pages without metadata can skip pread on first load.
  std::atomic<size_t> initial_file_size_{0};
  std::string file_name_;
  bool writable_{false};
  bool direct_io_enabled_{false};
  bool initialized_{false};
  // One miss per page populated on the cold path.
  std::atomic<uint64_t> miss_count_{0};
  std::atomic<uint64_t> bypass_reads_{0};
  std::atomic<uint64_t> bypass_bytes_{0};
  std::atomic<uint64_t> bypass_io_requests_{0};
  std::atomic<uint64_t> bypass_rechecks_{0};
  std::atomic<uint64_t> bypass_cache_joins_{0};
  std::atomic<uint64_t> singleflight_waits_{0};
  std::atomic<uint64_t> aio_pages_submitted_{0};
  std::atomic<uint64_t> admission_observations_{0};
  std::atomic<uint64_t> admission_admitted_{0};
  std::atomic<uint64_t> admission_rejected_{0};
  std::atomic<uint64_t> writeback_requests_{0};
  std::atomic<uint64_t> writeback_batches_{0};
  std::atomic<uint64_t> writeback_pages_{0};
  std::atomic<uint64_t> writeback_failures_{0};
  std::atomic<uint64_t> writeback_aio_batches_{0};
  std::atomic<uint64_t> writeback_aio_pages_{0};
  std::atomic<uint64_t> writeback_aio_fallbacks_{0};
  std::atomic<uint64_t> writeback_waits_{0};
  std::atomic<uint64_t> writeback_wait_us_{0};
  std::atomic<uint64_t> writeback_pending_{0};
  std::atomic<uint64_t> writeback_peak_pending_{0};
  std::atomic<int> writeback_error_{0};
#if defined(__linux__) && !defined(__ANDROID__)
  IOBackendType io_backend_type_{IOBackendType::kPread};
  bool aio_enabled_{false};
#endif

 public:
  VectorPageTable page_table_;

 private:
  // Serialize writable in-place payload access. Single-flight owns loading.
  size_t block_mutex_metadata_bytes() const {
    return block_mutexes_ ? block_mutexes_.get_deleter().mapped_bytes : 0;
  }
  size_t writable_metadata_bytes() const {
    return block_mutex_metadata_bytes() + writeback_staging_size_ +
           writeback_io_staging_charge_;
  }
  struct PageLockDeleter {
    size_t count{0};
    size_t mapped_bytes{0};
    ProcessRssBudget::MaterializationStamp projection{};
    void operator()(std::shared_mutex *data) const noexcept;
  };
  // The deleter destroys every lock, unmaps its backing, then refunds only
  // successfully released pages. Ordinary delete[] can retain a charged-away
  // allocation in malloc's small-object regions across collection lifecycles.
  using PageLockArray = std::unique_ptr<std::shared_mutex[], PageLockDeleter>;
  PageLockArray block_mutexes_{nullptr, PageLockDeleter{}};
  size_t block_mutex_count_{0};

  // Page-aligned directories cannot share a page with segment data.
  std::atomic<bool> has_unaligned_metadata_{false};
  mutable std::shared_mutex metadata_ranges_mutex_;
  // MSVC allocates a sentinel even for an empty map.
  std::unique_ptr<MetadataRanges> metadata_ranges_;

  std::thread writeback_thread_{};
  // Anonymous page mapping: unmap before refunding its metadata reservation.
  char *writeback_staging_{nullptr};
  size_t writeback_staging_size_{0};
  ProcessRssBudget::MaterializationStamp writeback_staging_projection_{};
  size_t writeback_io_staging_charge_{0};
#if defined(__linux__) && !defined(__ANDROID__)
  friend class VecBufferPoolWritebackTestAccess;
  std::unique_ptr<IoUringRing> writeback_io_uring_{};
#endif
  std::mutex writeback_mutex_{};
  std::condition_variable writeback_cv_{};
  std::condition_variable writeback_drained_cv_{};
  std::deque<block_id_t> writeback_queue_{};
  std::mutex writeback_flush_mutex_{};
  size_t writeback_inflight_{0};
  bool writeback_stopping_{false};
  bool discard_on_close_{false};
};

class ZVEC_AILEGO_API VecBufferPoolHandle {
 public:
  VecBufferPoolHandle(VecBufferPool &pool) : pool_(pool) {}
  explicit VecBufferPoolHandle(std::shared_ptr<VecBufferPool> pool)
      : pool_owner_(std::move(pool)), pool_(checked_pool(pool_owner_)) {}
  VecBufferPoolHandle(VecBufferPoolHandle &&other)
      : pool_owner_(std::move(other.pool_owner_)), pool_(other.pool_) {}

  ~VecBufferPoolHandle() = default;

  typedef std::shared_ptr<VecBufferPoolHandle> Pointer;

  char *get_single_page(size_t file_offset, size_t len, size_t &out_page_id);

  bool try_acquire_resident_pages(const block_id_t *page_ids, size_t count,
                                  char **pages);

  bool acquire_pages(const block_id_t *page_ids, size_t count, char **pages);

  void release_pages(const block_id_t *page_ids, size_t count);

  // Synchronize a payload copy with writers without acquiring another pin.
  // The caller must keep the page pinned until the returned lock is released.
  // Read-only pools need no payload latch and return an empty lock.
  std::shared_lock<std::shared_mutex> lock_pinned_page_for_read(
      block_id_t page_id) const {
    if (!pool_.writable_) return {};
    return std::shared_lock<std::shared_mutex>(
        pool_.block_mutexes_[page_id % pool_.block_mutex_count_]);
  }

  bool read_range(size_t file_offset, size_t len, char *out);
  bool read_range(size_t file_offset, size_t len, char *out,
                  bool &allocation_failed);

  // Copy a range whose bytes are immutable after publication. Writers may
  // still update disjoint records in the same page, so pages stay pinned for
  // the copy but do not need the writable payload latch.
  bool read_range_immutable(size_t file_offset, size_t len, char *out);

  bool read_range_bypass(size_t file_offset, size_t len, char *out);
  bool read_range_bypass(size_t file_offset, size_t len, char *out,
                         bool &allocation_failed);

  void prefetch_range(size_t file_offset, size_t len,
                      uint8_t priority = VecBufferPool::kLowPriority);

  int get_meta(size_t offset, size_t length, char *buffer);

  int write_range(size_t file_offset, size_t len, const char *src);
  PageWriteStatus write_range_status(size_t file_offset, size_t len,
                                     const char *src,
                                     size_t *written = nullptr);

  int write_range(size_t file_offset, size_t len, const char *src,
                  size_t *written);

  int write_fragments(const VecBufferWriteFragment *fragments, size_t count);

  //! Apply ordered fragments after acquiring every destination page.
  //! Admission failure leaves all destination bytes unchanged.
  PageWriteStatus write_fragments_status(
      const VecBufferWriteFragment *fragments, size_t count);

  //! Run the callback after page admission and before writing any fragments.
  PageWriteStatus write_fragments_status_staged(
      const VecBufferWriteFragment *fragments, size_t count,
      const std::function<void()> &on_prepared);

  int write_meta(size_t offset, size_t length, const char *buffer);

  int flush_all();

  bool writable() const;

  void release_one(block_id_t block_id);

  void acquire_one(block_id_t block_id);

 private:
  static VecBufferPool &checked_pool(
      const std::shared_ptr<VecBufferPool> &pool) {
    if (!pool) {
      throw std::invalid_argument(
          "VecBufferPoolHandle requires a non-null owning pool");
    }
    return *pool;
  }

  // Storage-backed handles own the pool; stack handles remain non-owning.
  std::shared_ptr<VecBufferPool> pool_owner_{};
  VecBufferPool &pool_;
};

}  // namespace ailego
}  // namespace zvec
