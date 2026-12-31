// Copyright 2025-present the zvec project
// Licensed under the Apache License, Version 2.0.
#include "chunk_read_storage.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_unpacker.h>
#include "ailego/utility/memory_helper.h"
#include "chunk_file_reader.h"
#include "utility_params.h"

namespace zvec {
namespace core {
namespace {
constexpr size_t kDirectoryLimit = 128UL << 10;
// Thresholds apply to the charged size, including alignment and class slack.
constexpr size_t kMaxFirstMissReplacementBytes = 128UL << 20;
constexpr size_t kMaxWholeCacheBytes = 1UL << 30;
constexpr size_t kMaxTemporaryWholeBytes = 128UL << 20;
constexpr uint32_t kPostingMissWindow = 1024;
constexpr int kUnloaded = std::numeric_limits<int>::min();
constexpr int kLoading = kUnloaded + 1;
constexpr int kEvicting = std::numeric_limits<int>::min() / 2;
constexpr int kEvictingUnqueued = kEvicting + 1;
using Pool = ailego::MemoryLimitPool;
thread_local int chunk_read_error = IndexError_ReadData;

size_t AlignPage(size_t size) {
  const size_t page = ailego::MemoryHelper::PageSize();
  return ailego_align(size, page);
}

struct MetadataCharge {
  explicit MetadataCharge(size_t count, bool optional = false) : bytes(0) {
    add(count, optional);
  }
  void add(size_t count, bool optional = false) {
    if (!count) return;
    auto &pool = Pool::get_instance();
    if (!(optional ? pool.try_charge_metadata_without_reclaim(count)
                   : pool.try_charge_metadata(count)))
      throw std::bad_alloc();
    bytes += count;
  }
  ~MetadataCharge() {
    Pool::get_instance().release_metadata(bytes);
  }
  size_t bytes;
};
struct WorkspaceBuffer {
  WorkspaceBuffer(std::atomic<size_t> &total, size_t count, bool required)
      : total_bytes(total) {
    mapping =
        Pool::get_instance().try_acquire_workspace_buffer(count, required);
    if (!mapping) throw std::bad_alloc();
    data = mapping->data;
    bytes = mapping->bytes;
    total_bytes.fetch_add(bytes, std::memory_order_relaxed);
  }
  ~WorkspaceBuffer() {
    Pool::get_instance().release_workspace_buffer(mapping);
    total_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  }
  uint8_t *data{nullptr};
  size_t bytes;
  Pool::WorkspaceBuffer *mapping{nullptr};
  std::atomic<size_t> &total_bytes;
};

// All other eviction keys are non-null cache entry addresses.
constexpr ailego::eviction_key_t kWorkspaceKey = 0;

struct ScanWorkspace {
  std::atomic<bool> busy{false};
  std::atomic<size_t> capacity{0};
  std::unique_ptr<WorkspaceBuffer> workspace;

  // Only the holder of busy may touch the backing.
  void discard() noexcept {
    capacity.store(0, std::memory_order_relaxed);
    workspace.reset();
  }
};

class ScanWorkspaces {
 public:
  void initialize(size_t count) {
    views.reserve(count);
    for (size_t i = 0; i < count; ++i)
      views.emplace_back(std::make_unique<ScanWorkspace>());
  }
  ScanWorkspace *try_acquire(size_t bytes) {
    for (;;) {
      ScanWorkspace *fit = nullptr, *fallback = nullptr;
      size_t fit_size = std::numeric_limits<size_t>::max(), fallback_size = 0;
      for (auto &view : views) {
        if (view->busy.load(std::memory_order_relaxed)) continue;
        const size_t size = view->capacity.load(std::memory_order_relaxed);
        if (size >= bytes && size < fit_size) {
          fit = view.get();
          fit_size = size;
        }
        if (!fallback || size > fallback_size) {
          fallback = view.get();
          fallback_size = size;
        }
      }
      auto *candidate = fit ? fit : fallback;
      if (!candidate) return nullptr;
      bool expected = false;
      if (candidate->busy.compare_exchange_strong(expected, true,
                                                  std::memory_order_acquire))
        return candidate;
    }
  }
  ScanWorkspace *acquire(size_t bytes, size_t wait_ms) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    for (;;) {
      if (auto *view = try_acquire(bytes)) return view;
      waits.fetch_add(1, std::memory_order_relaxed);
      std::unique_lock<std::mutex> lock(wait_mutex);
      if (std::chrono::steady_clock::now() >= deadline) return nullptr;
      changed.wait_for(lock, std::chrono::milliseconds(1));
    }
  }
  // The owner enqueues one eviction record for all idle views.
  bool release(ScanWorkspace &view) noexcept {
    const bool retained = view.workspace != nullptr;
    view.busy.store(false, std::memory_order_release);
    changed.notify_one();
    return retained && !queued_.exchange(true, std::memory_order_acq_rel);
  }
  bool queued() const {
    return queued_.load(std::memory_order_acquire);
  }
  bool reclaim() noexcept {
    // A concurrent release either precedes this pass or queues another one.
    queued_.exchange(false, std::memory_order_acq_rel);
    bool released = false;
    for (auto &view : views) {
      if (!view->capacity.load(std::memory_order_relaxed)) continue;
      bool expected = false;
      if (!view->busy.compare_exchange_strong(expected, true,
                                              std::memory_order_acquire))
        continue;
      released |= view->workspace != nullptr;
      view->discard();
      view->busy.store(false, std::memory_order_release);
    }
    return released;
  }
  bool ensure(ScanWorkspace &view, size_t bytes, bool required = true) {
    if (view.workspace && view.workspace->bytes >= bytes) return true;
    // Preserve the smaller stream buffer if an optional upgrade fails.
    // A required allocation can reclaim its own old backing first.
    if (required && view.workspace) view.discard();
    try {
      view.workspace =
          std::make_unique<WorkspaceBuffer>(allocated, bytes, required);
      view.capacity.store(view.workspace->bytes, std::memory_order_relaxed);
      return true;
    } catch (const std::bad_alloc &) {
      return false;
    }
  }

  std::atomic<size_t> allocated{0};
  std::atomic<uint64_t> waits{0};

 private:
  std::atomic<bool> queued_{false};
  std::vector<std::unique_ptr<ScanWorkspace>> views;
  std::mutex wait_mutex;
  std::condition_variable changed;
};
}  // namespace

struct ChunkReadStorage::State : ailego::EvictableBlockOwner,
                                 std::enable_shared_from_this<State> {
  // Negative ref values exclusively own loading/eviction transitions. Pinning
  // precedes pointer access; only a successful 0 -> kEvicting may free backing.
  struct Entry {
    std::atomic<uint8_t *> data{nullptr};
    std::atomic<int> refs{kUnloaded};
    std::atomic<bool> queued{false}, referenced{false};
    std::atomic<uint8_t> priority{0};
    std::atomic<bool> has_point_pages{false}, superseded{false};
    bool ever_loaded{false};
    uint64_t last_miss_epoch{0};  // Only the kLoading owner reads or writes it.
    size_t offset{0}, bytes{0}, allocation_bytes{0};
    size_t reuse_next{0};  // immutable capacity-class ring after layout setup
    Pool::CacheBuffer *buffer{nullptr};
    std::atomic<size_t> capacity{0};

    // Only under exclusive eviction ownership. Clear one level per pass.
    bool give_second_chance() {
      return referenced.exchange(false, std::memory_order_relaxed) ||
             priority.exchange(0, std::memory_order_relaxed);
    }
  };
  static constexpr size_t kPageWays = 16;
  static constexpr size_t kReuseClasses =
      std::numeric_limits<size_t>::digits * 4;
  static constexpr size_t kNoEntry = std::numeric_limits<size_t>::max();
  // Ranges are linked once under table_mutex; entries live until State dies.
  struct Range {
    Entry *first{};
    size_t count{};
    Range *next{};
  };
  struct Layout {
    explicit Layout(size_t count)
        : charge(sizeof(Layout) + count * sizeof(Entry)),
          entries(new Entry[count]),
          size(count) {
      for (auto &cursor : reuse_clock)
        cursor.store(kNoEntry, std::memory_order_relaxed);
    }
    MetadataCharge charge;
    std::unique_ptr<Entry[]> entries;
    size_t size;
    Range range;
    std::array<std::atomic<size_t>, kReuseClasses> reuse_clock{};
    std::array<size_t, kReuseClasses> reuse_count{};
    std::unique_ptr<Layout> next;
    void add_reuse_entry(size_t index, size_t bucket) {
      const size_t cursor = reuse_clock[bucket].load(std::memory_order_relaxed);
      if (cursor == kNoEntry) {
        reuse_clock[bucket].store(index, std::memory_order_relaxed);
        entries[index].reuse_next = index;
      } else {
        entries[index].reuse_next = entries[cursor].reuse_next;
        entries[cursor].reuse_next = index;
      }
      ++reuse_count[bucket];
    }
    Entry *find(size_t offset) const {
      size_t lo = 0, hi = size;
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (entries[mid].offset <= offset)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (!lo) return nullptr;
      auto *item = &entries[lo - 1];
      return offset - item->offset < item->bytes ? item : nullptr;
    }
  };
  struct ReadSlot {
    std::atomic<bool> busy{false};
    Segment::ScatterBlock block;
  };
  struct Lease : Segment::ScatterBlock::Workspace, MemoryBlock::ScratchLease {
    ~Lease() override {
      reset();
    }
    void retain() noexcept override {
      readers.fetch_add(1, std::memory_order_relaxed);
    }
    void release() noexcept override {
      const size_t previous = readers.fetch_sub(1, std::memory_order_acq_rel);
      assert(previous != 0);
      if (previous == 1) reset();
    }
    bool reusable(size_t, size_t) const noexcept override {
      return false;
    }
    void release_pins() noexcept {
      for (Entry *entry : pins) owner->unpin(*entry);
      decltype(pins){}.swap(pins);
    }
    void reset() noexcept override {
      if (single) owner->unpin(*single);
      release_pins();
      buffer.reset();
      if (view) {
        if (view->workspace &&
            view->workspace->bytes >
                owner->max_read_bytes + 2 * ailego::MemoryHelper::PageSize()) {
          view->discard();
        }
        owner->release_view(*view);
      }
      single = nullptr;
      stream_range = nullptr;
      view = nullptr;
      // State owns the slot. Keep it alive through the release even if the
      // last MemoryBlock outlives the storage.
      auto keep_alive = std::move(owner);
      if (auto *slot = std::exchange(read_slot, nullptr))
        slot->busy.store(false, std::memory_order_release);
    }
    std::shared_ptr<State> owner;
    ReadSlot *read_slot{nullptr};
    ScanWorkspace *view{nullptr};
    Entry *single{nullptr};
    const Entry *stream_range{nullptr};  // Immutable bounds, no cache pin.
    ailego::BudgetedVector<Entry *> pins;
    std::unique_ptr<WorkspaceBuffer> buffer;
    std::atomic<size_t> readers{0};
  };

  ~State() override {
    if (registered)
      ailego::BlockEvictionQueue::get_instance().set_invalid(this);
    for (auto *layout = layouts.get(); layout; layout = layout->next.get())
      for (size_t i = 0; i < layout->size; ++i)
        release_backing(detach_backing(layout->entries[i]));
    for (size_t i = 0; i < pages.count; ++i)
      release_backing(detach_backing(pages.first[i]));
  }

  bool initialize(const std::string &file_path, size_t cache, size_t max_read,
                  size_t count, size_t wait, bool direct, bool adapt) {
    if (!reader.open(file_path, direct)) return false;
    const size_t file_size = reader.size();
    cache_limit = cache;
    stream_bytes = AlignPage(max_read);
    wait_ms = wait;
    const size_t page = chunk_bytes;
    if (adapt) {
      // A concurrent build can temporarily consume most of the pool. Size
      // descriptors by capacity and admit the backing at read time.
      const size_t budget = Pool::get_instance().capacity();
      count = std::min(count, std::max<size_t>(4, budget / (8 * 3 * page)));
      max_read =
          std::max(page, std::min({max_read, file_size, size_t{64UL << 10},
                                   budget / (count * 16)}));
    }
    max_read_bytes = AlignPage(max_read);
    // The unpacker's SegmentMap and its names already use budgeted allocators.
    metadata_charge = sizeof(State) + file_path.size() +
                      count * (sizeof(ScanWorkspace) + sizeof(ReadSlot) +
                               sizeof(std::unique_ptr<ScanWorkspace>) +
                               sizeof(std::unique_ptr<ReadSlot>));
    metadata_owner = std::make_unique<MetadataCharge>(metadata_charge);
    workspaces.initialize(count);
    read_slots.reserve(count);
    // Charge the descriptor and one span once. An idle slot must not own
    // State, and multi-page reads must not grow its retained capacity.
    for (size_t i = 0; i < count; ++i) {
      auto slot = std::make_unique<ReadSlot>();
      slot->block.workspace =
          std::allocate_shared<Lease>(ailego::BudgetedAllocator<Lease>{});
      slot->block.spans.reserve(1);
      read_slots.emplace_back(std::move(slot));
    }
    return true;
  }
  // Reserve page descriptors once, after reading the directory. A point read
  // must never convert spare query workspace into permanent reader metadata.
  void init_pages() {
    auto &pool = Pool::get_instance();
    const size_t chunks = 1 + (reader.size() - 1) / chunk_bytes;
    const size_t limit =
        std::min(cache_limit, pool.cache_payload_limit()) / chunk_bytes;
    if (!limit) return;
    // Small files keep direct indexing. For larger files, bound the directory
    // by the number of pages the cache could hold, rounded to whole sets.
    const size_t sets = 1 + (limit - 1) / kPageWays;
    const size_t count = std::min(chunks, sets * kPageWays);
    const size_t charge = count * sizeof(Entry);
    if (pool.cache_allocation_shortfall(charge + chunk_bytes)) return;
    try {
      auto owner = std::make_unique<MetadataCharge>(charge, /*optional=*/true);
      page_entries = std::make_unique<Entry[]>(count);
      page_charge = std::move(owner);
    } catch (const std::bad_alloc &) {
      return;  // No optional cache. Ordinary reads use the uncached path.
    }
    metadata_charge += charge;
    if (count == chunks) {
      for (size_t i = 0; i < count; ++i) {
        page_entries[i].offset = i * chunk_bytes;
        page_entries[i].bytes =
            std::min(chunk_bytes, reader.size() - i * chunk_bytes);
      }
    } else {
      page_sets = sets;
    }
    add_range(pages, page_entries.get(), count);
  }
  void start() {
    init_pages();
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    version = queue.next_version();
    queue.set_valid(this);
    registered = true;
  }
  // Return a pinned page only. The queue tracks a stable slot, never a page
  // number. A slot can change identity only from kUnloaded under load_mutex.
  Entry *page(size_t key, bool supersede = false) {
    if (!pages.count) return nullptr;
    if (!page_sets) {
      auto *item = &pages.first[key];
      if (supersede) return pin(*item, true) ? item : nullptr;
      return cached(item, nullptr);
    }
    // Mix high bits into the set index for power-of-two vector strides.
    const uint64_t hash = uint64_t{key} * 0x9e3779b97f4a7c15ULL;
    auto *set = pages.first + ((hash >> 32) % page_sets) * kPageWays;
    const size_t offset = key * chunk_bytes;
    std::unique_lock<std::mutex> lock(load_mutex);
    for (;;) {
      Entry *slot = nullptr;
      for (size_t i = 0; i < kPageWays; ++i) {
        auto &item = set[i];
        if (item.bytes && item.offset == offset) {
          if (pin(item, supersede)) return &item;
          slot = &item;
          break;
        }
        if (!slot && item.refs.load(std::memory_order_acquire) == kUnloaded)
          slot = &item;
      }
      if (supersede) return nullptr;
      Pool::CacheBuffer *victim = nullptr;
      if (!slot) {
        for (size_t i = 0; i < kPageWays; ++i) {
          if ((victim = detach_cold(set[i], 0))) {
            slot = &set[i];
            break;
          }
        }
        if (!slot) return nullptr;
      }
      int expected = kUnloaded;
      if (!slot->refs.compare_exchange_strong(expected, kLoading,
                                              std::memory_order_acq_rel)) {
        if (victim) release_backing(victim);
        if (expected == kLoading) {
          loaded.wait_for(lock, std::chrono::milliseconds(1), [&] {
            return slot->refs.load(std::memory_order_acquire) != kLoading;
          });
        }
        continue;  // Recheck the tag after waiting or racing an eviction.
      }
      slot->offset = offset;
      slot->bytes = std::min(chunk_bytes, reader.size() - offset);
      lock.unlock();
      release_backing(victim);
      return fill(slot, nullptr, false);
    }
  }
  bool enqueue(Entry &item) {
    ailego::BlockEvictionQueue::BlockType block;
    block.owner = this;
    block.owner_key = reinterpret_cast<size_t>(&item);
    block.version = version;
    return ailego::BlockEvictionQueue::get_instance().add_single_block(
        block, item.priority.load(std::memory_order_relaxed));
  }

  // A queue consumer can run before enqueue returns. A failed requeue
  // interrupts the exclusive owner instead of racing its return to zero.
  void restore_idle(Entry &item) {
    int expected = kEvicting;
    if (item.refs.compare_exchange_strong(expected, 0,
                                          std::memory_order_acq_rel))
      return;
    assert(expected == kEvictingUnqueued);
    retire(item);
  }
  void retire(Entry &item) {
    release_backing(detach_backing(item));
    item.refs.store(kUnloaded, std::memory_order_release);
  }
  void unpin(Entry &item) {
    const int previous = item.refs.fetch_sub(1, std::memory_order_release);
    assert(previous > 0);
    if (previous != 1) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (item.queued.load(std::memory_order_relaxed) &&
        !item.superseded.load(std::memory_order_relaxed))
      return;
    int expected = 0;
    if (!item.refs.compare_exchange_strong(expected, kEvicting,
                                           std::memory_order_acq_rel))
      return;
    if (item.superseded.load(std::memory_order_relaxed)) {
      retire(item);
      return;
    }
    if (!item.queued.exchange(true, std::memory_order_acq_rel) &&
        !enqueue(item)) {
      item.queued.store(false, std::memory_order_relaxed);
      retire(item);
      return;
    }
    restore_idle(item);
  }
  bool pin(Entry &item, bool supersede = false) {
    int refs = item.refs.load(std::memory_order_acquire);
    while (refs >= 0 && refs < std::numeric_limits<int>::max()) {
      if (item.refs.compare_exchange_weak(refs, refs + 1,
                                          std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
        if (supersede) {
          item.superseded.store(true, std::memory_order_relaxed);
          return true;
        }
        hits.fetch_add(1, std::memory_order_relaxed);
        // A hit represents an entire chunk, not an individual vector.
        // Global every-eighth sampling aliases fixed list traversal orders
        // and can leave seven hot lists unprotected on every repeated scan.
        item.referenced.store(true, std::memory_order_relaxed);
        item.priority.store(ailego::BlockEvictionQueue::kProtectedPriority,
                            std::memory_order_relaxed);
        return true;
      }
    }
    return false;
  }
  static Pool::CacheBuffer *detach_backing(Entry &item) {
    if (!item.buffer) return nullptr;
    item.data.store(nullptr, std::memory_order_relaxed);
    item.capacity.store(0, std::memory_order_relaxed);
    return std::exchange(item.buffer, nullptr);
  }
  // Transfers between entries keep their charge until the buffer is returned.
  size_t release_backing(Pool::CacheBuffer *buffer) {
    if (!buffer) return 0;
    const size_t bytes = buffer->bytes;
    Pool::get_instance().release_cache_buffer(buffer);
    cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    return bytes;
  }
  bool claim_capacity(size_t count) {
    size_t bytes = cache_bytes.load(std::memory_order_relaxed);
    while (bytes <= cache_limit && count <= cache_limit - bytes) {
      if (cache_bytes.compare_exchange_weak(bytes, bytes + count,
                                            std::memory_order_relaxed))
        return true;
    }
    return false;
  }
  struct CacheClass {
    size_t bytes, bucket;
  };
  static CacheClass cache_class(size_t requested) {
    // Page granularity below eight pages, then four classes per doubling.
    size_t quantum = ailego::MemoryHelper::PageSize(), offset = 0;
    while (quantum <= requested / 8) {
      quantum *= 2;
      offset += 4;
    }
    const size_t bytes =
        requested > std::numeric_limits<size_t>::max() - (quantum - 1)
            ? requested
            : (requested + quantum - 1) / quantum * quantum;
    return {bytes, offset + bytes / quantum};
  }
  void add_range(Range &range, Entry *first, size_t count) {
    if (!count) return;
    range = {first, count, victims ? victims->next : &range};
    if (victims)
      victims->next = &range;
    else
      victims = &range;
  }

  // Local replacement does not own a popped global queue item. Keep its
  // membership until the consumer observes an empty entry under exclusion.
  Pool::CacheBuffer *detach_cold(Entry &item, size_t required) {
    if (!item.capacity.load(std::memory_order_relaxed)) return nullptr;
    int expected = 0;
    if (!item.refs.compare_exchange_strong(expected, kEvicting,
                                           std::memory_order_acq_rel))
      return nullptr;
    if (!item.buffer || (required && item.buffer->bytes != required) ||
        item.give_second_chance()) {
      restore_idle(item);
      return nullptr;
    }
    auto *buffer = detach_backing(item);
    item.refs.store(kUnloaded, std::memory_order_release);
    trims.fetch_add(1, std::memory_order_relaxed);
    return buffer;
  }
  Pool::CacheBuffer *reuse_backing(Layout &layout, size_t required,
                                   bool cold_only) {
    const size_t bucket = cache_class(required).bucket;
    auto &cursor = layout.reuse_clock[bucket];
    size_t id = cursor.load(std::memory_order_relaxed);
    const size_t attempts =
        cold_only ? std::min<size_t>(64, layout.reuse_count[bucket])
                  : std::min<size_t>(1024, layout.reuse_count[bucket] * 3);
    for (size_t i = 0; i < attempts; ++i) {
      const size_t next = layout.entries[id].reuse_next;
      if (!cursor.compare_exchange_strong(id, next, std::memory_order_relaxed))
        continue;
      auto &candidate = layout.entries[id];
      if (cold_only && (candidate.referenced.load(std::memory_order_relaxed) ||
                        candidate.priority.load(std::memory_order_relaxed))) {
        id = next;
        continue;
      }
      auto *buffer = detach_cold(candidate, required);
      id = next;
      if (!buffer) continue;
      backing_reuses.fetch_add(1, std::memory_order_relaxed);
      backing_reuse_scans.fetch_add(i + 1, std::memory_order_relaxed);
      return buffer;
    }
    backing_reuse_scans.fetch_add(attempts, std::memory_order_relaxed);
    return nullptr;
  }

  void reclaim_local(size_t required) {
    size_t inspected = 0;
    while (required && inspected < 1024) {
      Entry *first;
      size_t n;
      {
        std::lock_guard<std::mutex> lock(table_mutex);
        if (!victims) return;
        first = victims->first + victim_index;
        n = std::min<size_t>(
            {32, victims->count - victim_index, 1024 - inspected});
        victim_index += n;
        if (victim_index == victims->count) {
          victims = victims->next;
          victim_index = 0;
        }
      }
      inspected += n;
      for (size_t i = 0; i < n && required; ++i) {
        const size_t bytes = release_backing(detach_cold(first[i], 0));
        required -= std::min(required, bytes);
      }
    }
  }

  bool can_cache_chunk(size_t bytes) const {
    return bytes <= kMaxWholeCacheBytes && bytes <= cache_limit &&
           bytes <= Pool::get_instance().cache_payload_limit();
  }

  // Called under kLoading, including when the budget rules out a fill.
  bool record_miss(Entry &item) {
    const auto now = posting_epoch.load(std::memory_order_relaxed);
    const auto last = std::exchange(item.last_miss_epoch, now);
    return last && now - last <= kPostingMissWindow;
  }
  void record_bypassed_miss(Entry &item) {
    if (item.allocation_bytes <= kMaxFirstMissReplacementBytes ||
        item.allocation_bytes > kMaxWholeCacheBytes ||
        item.allocation_bytes > cache_limit)
      return;
    // Never count a resident list or race a concurrent fill's publish().
    int expected = kUnloaded;
    if (!item.refs.compare_exchange_strong(expected, kLoading,
                                           std::memory_order_acq_rel))
      return;
    record_miss(item);
    item.refs.store(kUnloaded, std::memory_order_release);
    loaded.notify_all();
  }

  Pool::CacheBuffer *acquire_backing(Entry &item, Layout *layout,
                                     size_t capacity, bool speculative) {
    auto &pool = Pool::get_instance();
    const bool large = layout && capacity > kMaxFirstMissReplacementBytes;
    const bool allow_replacement = !large || record_miss(item);
    if (!can_cache_chunk(capacity)) return nullptr;
    if (!pool.can_reuse_cache_backing()) {
      if (speculative && !large) reclaim_local(1);
      return nullptr;
    }
    bool claimed = claim_capacity(capacity);
    if (claimed) {
      if (auto *buffer = pool.try_acquire_cache_buffer(capacity)) return buffer;
    }
    // A large posting may use free space immediately. Before displacing any
    // cached data (even a same-class backing), require a recent second miss.
    if (!allow_replacement) {
      if (claimed) cache_bytes.fetch_sub(capacity, std::memory_order_relaxed);
      return nullptr;
    }
    // At the shared watermark, avoid aging this query's just-used lists.
    // Multiple local CLOCK passes are reserved for a hard per-reader limit.
    if (layout && pool.can_reuse_cache_backing()) {
      if (auto *buffer =
              reuse_backing(*layout, capacity, speculative || claimed)) {
        if (claimed) cache_bytes.fetch_sub(capacity, std::memory_order_relaxed);
        return buffer;
      }
    }
    if (!speculative && pool.can_reuse_cache_backing()) {
      if (!claimed) {
        const auto free =
            cache_limit - std::min(cache_limit, cache_bytes.load());
        reclaim_local(capacity - std::min(capacity, free));
        claimed = claim_capacity(capacity);
      }
      if (claimed) {
        if (auto *buffer = pool.try_acquire_cache_buffer(capacity))
          return buffer;
        if (pool.can_reuse_cache_backing() &&
            capacity <= pool.cache_payload_limit()) {
          const size_t deficit = pool.cache_allocation_shortfall(capacity);
          if (deficit) {
            pool.request_cache_reclaim(deficit);
            if (layout)
              ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(
                  deficit);
          }
          if (auto *buffer = pool.try_acquire_cache_buffer(capacity))
            return buffer;
        }
      }
    }
    if (claimed) cache_bytes.fetch_sub(capacity, std::memory_order_relaxed);
    return nullptr;
  }

  void install(Entry &item, Pool::CacheBuffer *buffer, size_t prefix) {
    item.superseded.store(false, std::memory_order_relaxed);
    item.buffer = buffer;
    item.capacity.store(buffer->bytes, std::memory_order_relaxed);
    item.data.store(buffer->data + prefix, std::memory_order_relaxed);
  }
  // Drop only existing pages. A point lease that escaped the call keeps its
  // bytes valid until the last unpin.
  void supersede_pages(size_t offset, size_t len) {
    const size_t last = (offset + len - 1) / chunk_bytes;
    for (size_t key = offset / chunk_bytes; key <= last; ++key) {
      if (auto *item = page(key, /*supersede=*/true)) unpin(*item);
    }
  }
  void publish(Entry &item) {
    if (item.ever_loaded) replacements.fetch_add(1, std::memory_order_relaxed);
    item.ever_loaded = true;
    item.last_miss_epoch = 0;
    item.referenced.store(false, std::memory_order_relaxed);
    item.priority.store(0, std::memory_order_relaxed);
    fills.fetch_add(1, std::memory_order_relaxed);
    item.refs.store(1, std::memory_order_release);
    if (item.allocation_bytes &&
        item.has_point_pages.exchange(false, std::memory_order_acq_rel))
      supersede_pages(item.offset, item.bytes);
    if (!item.queued.exchange(true, std::memory_order_acq_rel) &&
        !enqueue(item))
      eviction_requeue_failed(reinterpret_cast<size_t>(&item), version);
  }

  bool read_data(const ChunkFileReader::Range &range, uint8_t *output) {
    const size_t got = reader.read(range, output);
    io_calls.fetch_add(1, std::memory_order_relaxed);
    io_bytes.fetch_add(got, std::memory_order_relaxed);
    return got >= range.required;
  }
  bool can_cache_scan_file() const {
    const size_t file_size = reader.size();
    const size_t resident = cache_bytes.load(std::memory_order_relaxed);
    const size_t missing = file_size - std::min(file_size, resident);
    return file_size <= cache_limit &&
           missing <= Pool::get_instance().prefetch_available();
  }
  Entry *cached(Entry *item, Layout *layout, bool scan_window = false,
                bool point = false) {
    if (!item) return nullptr;
    for (;;) {
      if (pin(*item)) return item;
      int expected = item->refs.load(std::memory_order_acquire);
      if (point && expected != kLoading) return nullptr;
      if (expected == kLoading) {
        std::unique_lock<std::mutex> lock(load_mutex);
        loaded.wait_for(lock, std::chrono::milliseconds(1), [&] {
          return item->refs.load(std::memory_order_acquire) != kLoading;
        });
        continue;
      }
      if (expected != kUnloaded) continue;
      if (item->refs.compare_exchange_strong(expected, kLoading,
                                             std::memory_order_acq_rel))
        break;
    }
    return fill(item, layout, scan_window);
  }
  Entry *fill(Entry *item, Layout *layout, bool scan_window) {
    auto wake = ailego::ScopeGuard::Make([&] { loaded.notify_all(); });
    // Filling or reloading a large window can displace useful pages. Use the
    // normal page cache while the rest of this index exceeds spare capacity.
    if (scan_window && !can_cache_scan_file()) {
      item->refs.store(kUnloaded, std::memory_order_release);
      return nullptr;
    }
    const auto range = reader.range(item->offset, item->bytes);
    const size_t capacity = item->allocation_bytes
                                ? item->allocation_bytes
                                : cache_class(range.requested).bytes;
    auto *buffer = acquire_backing(*item, layout, capacity, scan_window);
    if (!buffer) {
      item->refs.store(kUnloaded, std::memory_order_release);
      return nullptr;
    }
    install(*item, buffer, range.prefix);
    if (!read_data(range, buffer->data)) {
      chunk_read_error = IndexError_ReadData;
      retire(*item);
      return nullptr;
    }
    publish(*item);
    return item;
  }
  // One aligned region per result, shared by all missing runs and any
  // subsequent coalescing. A busy scratch slot never blocks another read.
  uint8_t *read_buffer(Lease &lease, size_t bytes) {
    if (lease.buffer) return lease.buffer->data;
    if (lease.view) return lease.view->workspace->data;
    bytes = AlignPage(bytes);
    // Bypass-only readers leave all views available for posting scans.
    if (cache_limit) {
      if (auto *view = workspaces.try_acquire(bytes)) {
        if (workspaces.ensure(*view, bytes, /*required=*/false)) {
          lease.view = view;
          return view->workspace->data;
        }
        // Mandatory admission may need to evict this view's smaller backing.
        release_view(*view);
      }
    }
    lease.buffer =
        std::make_unique<WorkspaceBuffer>(workspaces.allocated, bytes, true);
    return lease.buffer->data;
  }
  void release_view(ScanWorkspace &view) noexcept {
    if (workspaces.release(view) &&
        !ailego::BlockEvictionQueue::get_instance().add_single_block(
            {kWorkspaceKey, version, this},
            ailego::BlockEvictionQueue::kProbationPriority))
      workspaces.reclaim();
  }
  std::shared_ptr<Lease> lease(Segment::ScatterBlock &out, ScanWorkspace *view,
                               Entry *single = nullptr) {
    try {
      auto result = std::dynamic_pointer_cast<Lease>(out.workspace);
      if (!result) {
        result =
            std::allocate_shared<Lease>(ailego::BudgetedAllocator<Lease>{});
        out.workspace = result;
      }
      result->owner = shared_from_this();
      result->view = view;
      result->single = single;
      return result;
    } catch (...) {
      if (view) release_view(*view);
      if (single) unpin(*single);
      throw;
    }
  }
  size_t scatter(size_t offset, size_t len, Segment::ScatterBlock &out,
                 bool contiguous, Layout *layout = nullptr,
                 bool scan_windows = false) {
    out.reset();
    if (!len || offset > reader.size() || len > reader.size() - offset)
      return 0;
    if (len > (1UL << 30)) {
      chunk_read_error = IndexError_NoMemory;
      return 0;
    }
    // Large contiguous model reads need a single owned region. Pinning all
    // pages and then coalescing would require the same bytes a second time.
    if (!layout && len > max_read_bytes) {
      out.lease = lease(out, nullptr);
      auto *owner = static_cast<Lease *>(out.lease.get());
      const auto range = reader.range(offset, len);
      auto *data = read_buffer(*owner, range.required);
      if (!read_data(range, data)) {
        out.reset();
        return 0;
      }
      out.spans.push_back({data + range.prefix, len});
      out.size = len;
      return len;
    }
    auto *first = layout ? layout->find(offset) : nullptr;
    // Compute ordinary page bounds without borrowing an unpinned slot.
    const bool single =
        layout ? first && len <= first->bytes - (offset - first->offset)
               : len <= chunk_bytes - offset % chunk_bytes;
    // A point read must not load an entire scan window. A full-window miss
    // that cannot get contiguous backing uses the ordinary shared page cache.
    if (single) {
      Entry *item = first;
      // Point lookups can reuse a resident chunk.
      // A cold point read warms only its pages until the whole list arrives.
      if (!layout) {
        item = page(offset / chunk_bytes);
      } else if ((len < first->bytes && first->bytes > max_read_bytes) ||
                 (scan_windows && len != first->bytes)) {
        if (!cached(first, layout, false, true)) {
          const size_t got = scatter(offset, len, out, contiguous);
          if (got && !scan_windows && len <= max_read_bytes) {
            // Pair with publish(): whichever fill finishes last removes the
            // overlap, without serializing page I/O with whole-list I/O.
            first->has_point_pages.exchange(true, std::memory_order_acq_rel);
            if (first->refs.load(std::memory_order_acquire) >= 0)
              supersede_pages(offset, len);
          }
          return got;
        }
      } else {
        item = cached(first, layout, scan_windows);
      }
      if (item) {
        out.lease = lease(out, nullptr, item);
        out.spans.push_back({item->data.load(std::memory_order_relaxed) +
                                 (offset - item->offset),
                             len});
        out.size = len;
        return len;
      }
    }
    if (scan_windows) return scatter(offset, len, out, contiguous);
    out.lease = lease(out, nullptr);
    auto *owner = static_cast<Lease *>(out.lease.get());
    // Preserve the precharged single span in a reusable slot. A slotless
    // read already owns a temporary block and can use its vector directly.
    const bool coalesce = contiguous && !single;
    Segment::ScatterBlock::Spans parts;
    auto &spans = coalesce && out.spans.capacity() ? parts : out.spans;
    spans.reserve(single ? 1 : len / chunk_bytes + 2);
    const auto range = reader.range(offset, len);
    // A contiguous result spanning chunks needs its own backing. Reserve it
    // while the source pages are still evictable, before any cache fills.
    uint8_t *result = nullptr;
    if (coalesce) result = read_buffer(*owner, range.required) + range.prefix;
    size_t run_first = 0, run_end = 0;
    const auto finish_run = [&]() {
      if (run_first == run_end) return true;
      auto *data = read_buffer(*owner, range.required);
      const size_t bytes = run_end - run_first;
      const auto run = reader.range(run_first, bytes);
      auto *destination = data + (run.offset - range.offset);
      if (!read_data(run, destination)) return false;
      spans.push_back({destination + run.prefix, bytes});
      run_first = run_end = 0;
      return true;
    };
    for (size_t begin = offset; begin < offset + len;) {
      Entry *source = layout ? layout->find(begin) : nullptr;
      const size_t end =
          source
              ? std::min(source->offset + source->bytes, offset + len)
              : std::min((begin / chunk_bytes + 1) * chunk_bytes, offset + len);
      Entry *item = nullptr;
      if (!single)
        item = layout ? cached(source, layout) : page(begin / chunk_bytes);
      if (item) {
        // Record the pin before any descriptor growth or I/O can throw.
        try {
          owner->pins.push_back(item);
        } catch (...) {
          unpin(*item);
          throw;
        }
        if (!finish_run()) {
          out.reset();
          return 0;
        }
        spans.push_back({item->data.load(std::memory_order_relaxed) +
                             (begin - item->offset),
                         end - begin});
      } else {
        if (run_first == run_end) run_first = begin;
        run_end = end;
      }
      begin = end;
    }
    if (!finish_run()) {
      out.reset();
      return 0;
    }
    if (coalesce && spans.size() > 1) {
      size_t cursor = 0;
      for (const auto &span : spans) {
        std::memmove(result + cursor, span.data, span.size);
        cursor += span.size;
      }
      owner->release_pins();
      copied.fetch_add(len, std::memory_order_relaxed);
      spans.clear();
      spans.push_back({result, len});
    }
    if (!parts.empty()) out.spans.push_back(parts.front());
    out.size = len;
    return len;
  }

  bool is_dead_block(ailego::eviction_key_t key,
                     ailego::version_t generation) override {
    if (generation != version) return true;
    if (key == kWorkspaceKey) return !workspaces.queued();
    auto *item = reinterpret_cast<Entry *>(key);
    return !item->queued.load(std::memory_order_relaxed);
  }
  uint8_t eviction_priority(ailego::eviction_key_t key) const override {
    auto *item = reinterpret_cast<Entry *>(key);
    return item ? item->priority.load(std::memory_order_relaxed) : 0;
  }
  size_t eviction_bytes(ailego::eviction_key_t key) const override {
    auto *item = reinterpret_cast<Entry *>(key);
    return item ? item->capacity.load(std::memory_order_relaxed) : 0;
  }
  void eviction_requeue_failed(ailego::eviction_key_t key,
                               ailego::version_t generation) override {
    if (generation != version) return;
    if (key == kWorkspaceKey) {
      workspaces.reclaim();
      return;
    }
    auto &item = *reinterpret_cast<Entry *>(key);
    // Publish lost membership through the refcount release sequence even
    // when a reader still holds the last pin.
    item.queued.exchange(false, std::memory_order_acquire);
    int state = item.refs.fetch_add(0, std::memory_order_acq_rel);
    while (state == 0 || state == kEvicting) {
      const int next = state == 0 ? kEvicting : kEvictingUnqueued;
      if (!item.refs.compare_exchange_weak(state, next,
                                           std::memory_order_acq_rel))
        continue;
      if (next == kEvicting) {
        if (item.queued.load(std::memory_order_acquire))
          restore_idle(item);
        else
          retire(item);
      }
      return;
    }
  }

  bool evict_block(ailego::eviction_key_t key) override {
    if (key == kWorkspaceKey) return workspaces.reclaim();
    auto &item = *reinterpret_cast<Entry *>(key);
    int state = item.refs.load(std::memory_order_acquire);
    while (state == 0 || state == kUnloaded) {
      if (!item.refs.compare_exchange_weak(state, kEvicting,
                                           std::memory_order_acq_rel))
        continue;
      if (state == kUnloaded) {
        item.queued.store(false, std::memory_order_release);
        item.refs.store(kUnloaded, std::memory_order_release);
        return false;
      }
      if (!item.give_second_chance()) {
        item.queued.store(false, std::memory_order_release);
        retire(item);
        trims.fetch_add(1, std::memory_order_relaxed);
        return true;
      }
      restore_idle(item);
      break;
    }
    if (!enqueue(item)) eviction_requeue_failed(key, version);
    return false;
  }

  ChunkFileReader reader;
  const size_t chunk_bytes{ailego::MemoryHelper::PageSize()};
  size_t max_read_bytes{0}, wait_ms{0};
  size_t stream_bytes{0};
  size_t index_offset{0}, metadata_charge{0}, cache_limit{0};
  size_t page_sets{0};
  uint32_t file_magic{0};
  std::string path;
  IndexUnpacker::SegmentMap segments;
  std::unique_ptr<MetadataCharge> metadata_owner;
  Range pages;
  std::unique_ptr<MetadataCharge> page_charge;
  std::unique_ptr<Entry[]> page_entries;
  std::mutex layout_mutex;
  std::unique_ptr<Layout> layouts;
  // All live leases retain State. Destroy idle backing before its counter.
  ScanWorkspaces workspaces;
  // The last copy of the returned MemoryBlock releases its slot.
  std::vector<std::unique_ptr<ReadSlot>> read_slots;
  std::mutex table_mutex;
  std::condition_variable loaded;
  std::mutex load_mutex;
  bool registered{false};
  ailego::version_t version{0};
  Range *victims{nullptr};
  size_t victim_index{0};
  std::atomic<size_t> cache_bytes{0}, layout_metadata{0};
  std::atomic<uint64_t> posting_epoch{1};
  std::atomic<uint64_t> hits{0}, fills{0}, replacements{0};
  std::atomic<uint64_t> io_calls{0}, io_bytes{0}, copied{0};
  std::atomic<uint64_t> trims{0};
  std::atomic<uint64_t> backing_reuses{0}, backing_reuse_scans{0};
};

class ChunkReadStorage::ReadSegment final : public ChunkReadSegment {
 public:
  ReadSegment(std::shared_ptr<State> state,
              const IndexUnpacker::SegmentMeta &meta)
      : state_(std::move(state)),
        offset_(state_->index_offset + meta.data_offset()),
        size_(meta.data_size()),
        padding_(meta.padding_size()),
        crc_(meta.data_crc()) {}
  size_t data_size() const override {
    return size_;
  }
  size_t data_offset() const override {
    return offset_;
  }
  uint32_t data_crc() const override {
    return crc_;
  }
  size_t padding_size() const override {
    return padding_;
  }
  size_t capacity() const override {
    return size_ + padding_;
  }
  int read_error() const override {
    return chunk_read_error;
  }
  size_t read_scatter(size_t offset, ScatterBlock &out, size_t len) override {
    return read_scatter_block(offset, out, len);
  }
  void hint_scan_windows(size_t offset, size_t bytes, size_t window) override
      try {
    if (layout_ || std::min(bytes, window) <= state_->chunk_bytes ||
        offset > size_ || bytes > size_ - offset ||
        !state_->can_cache_scan_file())
      return;
    ReadChunks chunks;
    chunks.reserve(1 + (bytes - 1) / window);
    while (bytes) {
      const size_t len = std::min(window, bytes);
      chunks.push_back({offset, len});
      offset += len;
      bytes -= len;
    }
    scan_windows_ = set_read_chunks(chunks) == 0;
  } catch (const std::bad_alloc &) {
    // Optional cache metadata. The page reader remains usable.
  }

  int set_read_chunks(const ReadChunks &chunks) override try {
    if (layout_) return IndexError_InvalidArgument;
    if (chunks.size() >
        (std::numeric_limits<size_t>::max() - sizeof(State::Layout)) /
            sizeof(State::Entry))
      return IndexError_NoMemory;
    size_t end = 0;
    for (const auto &chunk : chunks) {
      if (!chunk.size || chunk.offset < end || chunk.offset > size_ ||
          chunk.size > size_ - chunk.offset)
        return IndexError_InvalidArgument;
      end = chunk.offset + chunk.size;
    }
    // Segments from repeated loads share the same immutable file ranges.
    // Serialize registration separately: charging a layout can reclaim pages
    // and must not hold table_mutex.
    std::lock_guard<std::mutex> registration(state_->layout_mutex);
    for (auto *existing = state_->layouts.get(); existing;
         existing = existing->next.get()) {
      if (existing->size == chunks.size() &&
          std::equal(chunks.begin(), chunks.end(), existing->entries.get(),
                     [this](const ReadChunk &chunk, const State::Entry &entry) {
                       return entry.offset == offset_ + chunk.offset &&
                              entry.bytes == chunk.size;
                     })) {
        layout_ = existing;
        return 0;
      }
    }
    auto layout = std::make_unique<State::Layout>(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
      auto &entry = layout->entries[i];
      entry.offset = offset_ + chunks[i].offset;
      entry.bytes = chunks[i].size;
      const auto range = state_->reader.range(entry.offset, entry.bytes);
      const auto cls = State::cache_class(AlignPage(range.required));
      entry.allocation_bytes = cls.bytes;
      layout->add_reuse_entry(i, cls.bucket);
    }
    std::lock_guard<std::mutex> lock(state_->table_mutex);
    const size_t charged = layout->charge.bytes;
    auto *published = layout.get();
    state_->add_range(layout->range, layout->entries.get(), layout->size);
    layout->next = std::move(state_->layouts);
    state_->layouts = std::move(layout);
    state_->layout_metadata.fetch_add(charged);
    layout_ = published;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  size_t workspace_charge(size_t bytes) const override {
    const size_t padding = state_->reader.alignment() - 1;
    return bytes > SIZE_MAX - padding
               ? SIZE_MAX
               : Pool::workspace_buffer_charge(bytes + padding);
  }
  int open_range(size_t offset, size_t len, size_t unit_bytes,
                 size_t preferred_bytes, RangeScan &scan,
                 size_t reserved_bytes) override try {
    scan = {};
    if (!layout_ || !len || !unit_bytes || unit_bytes > (1UL << 30) ||
        preferred_bytes < unit_bytes || offset > size_ || len > size_ - offset)
      return IndexError_InvalidArgument;
    auto *item = layout_->find(offset_ + offset);
    if (!item || item->offset != offset_ + offset || item->bytes != len)
      return IndexError_InvalidFormat;
    // Age misses once per valid posting scan, including hits and bypasses.
    // Point reads and the individual batches of a scan do not advance it.
    state_->posting_epoch.fetch_add(1, std::memory_order_relaxed);
    // Exclude this range's own capacity from reclaimable space while pinned.
    auto &pool = Pool::get_instance();
    const size_t reclaimable = pool.available() + pool.evictable_cache_used();
    const bool resident = item->refs.load(std::memory_order_acquire) >= 0;
    if (reclaimable >= reserved_bytes &&
        item->allocation_bytes <= reclaimable - reserved_bytes &&
        (resident || state_->can_cache_chunk(item->allocation_bytes))) {
      chunk_read_error = IndexError_NoMemory;
      if (read_impl(offset, scan.whole, len, item) == len) {
        // Other readers can pin part of evictable_cache_used(). Give this
        // range back for streaming if our pin alone prevents its eviction.
        if (pool.available() >= reserved_bytes ||
            item->refs.load(std::memory_order_relaxed) > 1)
          return 0;
        scan.whole.reset();
      } else if (chunk_read_error != IndexError_NoMemory) {
        return chunk_read_error;
      }
    } else if (!resident) {
      state_->record_bypassed_miss(*item);
    }

    // Only the smallest read unit can wait for mandatory admission.
    size_t n = std::min(preferred_bytes / unit_bytes,
                        std::max(size_t{1}, state_->stream_bytes / unit_bytes));
    const auto range = state_->reader.range(item->offset, len);
    auto request = [&](size_t count) {
      // No subrange can start before the aligned list or end past its tail.
      const auto bytes = count > len / unit_bytes ? len : count * unit_bytes;
      return std::min(range.required, bytes + (state_->reader.alignment() - 1));
    };
    auto *view = state_->workspaces.acquire(request(n), state_->wait_ms);
    ScatterBlock holder;
    auto owner = state_->lease(holder, view);
    owner->stream_range = item;
    if (!view) {
      // Slot contention is not a budget failure. Charge one block to this
      // scan and release it with the last batch lease.
      owner->buffer = std::make_unique<WorkspaceBuffer>(
          state_->workspaces.allocated, request(1), /*required=*/true);
      scan.workspace = std::move(owner);
      scan.window_bytes = std::min(len, unit_bytes);
      return 0;
    }
    // A workspace borrowed from an earlier query is now pinned. If keeping
    // it would consume reserved space, size the stream from scratch.
    if (view->workspace && pool.available() < reserved_bytes &&
        view->workspace->bytes > AlignPage(request(1))) {
      view->discard();
    }
    // Optional growth must leave the caller its requested headroom.
    auto fits = [&](size_t bytes) {
      const size_t room = pool.available();
      if (room < reserved_bytes) return false;
      return (view->workspace && view->workspace->bytes >= bytes) ||
             Pool::workspace_buffer_charge(bytes) <= room - reserved_bytes;
    };
    // A pinned local cache or size-class padding can prevent admission even
    // when the exact aligned range fits. Borrow only spare space, using the
    // same execution view as the streaming fallback.
    if (item->allocation_bytes <= kMaxTemporaryWholeBytes &&
        pool.can_reuse_cache_backing()) {
      const size_t bytes = AlignPage(range.required);
      if (bytes <= state_->cache_limit && fits(bytes) &&
          (view->capacity.load(std::memory_order_relaxed) >= bytes ||
           !pool.cache_allocation_shortfall(bytes)) &&
          state_->workspaces.ensure(*view, bytes, /*required=*/false)) {
        auto *data = view->workspace->data;
        if (!state_->read_data(range, data)) return IndexError_ReadData;
        owner->retain();
        scan.whole =
            MemoryBlock::MakeReusedScratch(data + range.prefix, owner, false);
        return 0;
      }
    }
    scan.workspace = std::move(owner);
    while ((n > 1 && !fits(request(n))) ||
           !state_->workspaces.ensure(*view, request(n), n == 1)) {
      if (n == 1) {
        scan.workspace.reset();
        return IndexError_NoMemory;
      }
      n /= 2;
    }
    scan.window_bytes = std::min(len, n * unit_bytes);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int read_stream(const RangeScan &scan, size_t offset, size_t bytes,
                  ScatterBlock &out) override try {
    out.reset();
    if (!scan.workspace || scan.workspace.use_count() != 1 || offset > size_ ||
        bytes > size_ - offset || !bytes || bytes > scan.window_bytes)
      return IndexError_InvalidArgument;
    auto *lease = dynamic_cast<State::Lease *>(scan.workspace.get());
    if (!lease || lease->owner.get() != state_.get() || !lease->stream_range)
      return IndexError_InvalidArgument;
    const auto &item = *lease->stream_range;
    const size_t start = offset_ + offset;
    if (start < item.offset || bytes > item.bytes ||
        start - item.offset > item.bytes - bytes)
      return IndexError_InvalidArgument;
    auto &buffer = lease->view ? lease->view->workspace : lease->buffer;
    if (!buffer) return IndexError_InvalidArgument;
    auto &workspace = *buffer;
    const auto range = state_->reader.range(start, bytes);
    if (range.requested > workspace.bytes ||
        !state_->read_data(range, workspace.data))
      return IndexError_ReadData;
    out.spans.push_back({workspace.data + range.prefix, bytes});
    out.lease = scan.workspace;
    out.size = bytes;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  size_t read(size_t offset, MemoryBlock &out, size_t len) override {
    return read_impl(offset, out, len, nullptr);
  }
  size_t read_impl(size_t offset, MemoryBlock &out, size_t len,
                   State::Entry *chunk) {
    out.reset();
    State::ReadSlot *slot = nullptr;
    for (auto &candidate : state_->read_slots) {
      bool expected = false;
      if (candidate->busy.compare_exchange_strong(expected, true,
                                                  std::memory_order_acquire)) {
        // The last reader may still be dropping its shared_ptr after it
        // released the slot. Avoid discarding the cached descriptor then.
        if (candidate->block.workspace &&
            candidate->block.workspace.use_count() != 1) {
          candidate->busy.store(false, std::memory_order_release);
          continue;
        }
        slot = candidate.get();
        break;
      }
    }
    ScatterBlock local;
    auto &block = slot ? slot->block : local;
    auto release_slot = ailego::ScopeGuard::Make([&] {
      if (!slot) return;
      block.reset();
      slot->busy.store(false, std::memory_order_release);
    });
    size_t got = len;
    if (chunk) {
      auto *item = state_->cached(chunk, layout_);
      if (!item) return 0;
      block.lease = state_->lease(block, nullptr, item);
    } else {
      got = read_scatter_block(offset, block, len, /*contiguous=*/true);
    }
    if (!got) return 0;
    auto owner = std::static_pointer_cast<State::Lease>(block.lease);
    auto publish = [&](void *data) {
      owner->retain();
      out = MemoryBlock::MakeReusedScratch(data, owner, false);
      if (slot) {
        // Hand the slot to the last reader. Its reset must finish before
        // another thread acquires the slot and reuses the cached Lease.
        block.spans.clear();
        block.lease.reset();
        block.fallback.reset();
        block.size = 0;
        owner->read_slot = std::exchange(slot, nullptr);
      }
      return got;
    };
    if (chunk) return publish(chunk->data.load(std::memory_order_relaxed));
    assert(block.spans.size() == 1);
    return publish(const_cast<uint8_t *>(block.spans.front().data));
  }
  size_t fetch(size_t offset, void *destination, size_t len) const override {
    chunk_read_error = IndexError_ReadData;
    if (offset > capacity() || !destination) return 0;
    len = std::min(len, capacity() - offset);
    size_t done = 0;
    while (done < len) {
      ScatterBlock block;
      const size_t count = std::min(len - done, state_->max_read_bytes);
      if (read_scatter_block(offset + done, block, count) != count) return done;
      size_t cursor = done;
      for (const auto &span : block.spans) {
        std::memcpy(static_cast<uint8_t *>(destination) + cursor, span.data,
                    span.size);
        cursor += span.size;
      }
      state_->copied.fetch_add(count, std::memory_order_relaxed);
      done += count;
    }
    return done;
  }
  size_t write(size_t, const void *, size_t) override {
    return 0;
  }
  size_t resize(size_t) override {
    return capacity();
  }
  void update_data_crc(uint32_t) override {}
  Pointer clone() override {
    return std::make_shared<ReadSegment>(*this);
  }

 private:
  size_t read_scatter_block(size_t offset, ScatterBlock &out, size_t len,
                            bool contiguous = false) const try {
    chunk_read_error = IndexError_ReadData;
    if (offset > capacity()) {
      out.reset();
      return 0;
    }
    return state_->scatter(offset_ + offset, std::min(len, capacity() - offset),
                           out, contiguous, layout_, scan_windows_);
  } catch (const std::bad_alloc &) {
    out.reset();
    chunk_read_error = IndexError_NoMemory;
    return 0;
  }

  std::shared_ptr<State> state_;
  size_t offset_, size_, padding_;
  uint32_t crc_;
  State::Layout *layout_{nullptr};
  bool scan_windows_{false};
};

ChunkReadStorage::~ChunkReadStorage() = default;
void ChunkReadStorage::set_posting_epoch_for_test(uint64_t epoch) {
  state_->posting_epoch.store(epoch, std::memory_order_relaxed);
}
int ChunkReadStorage::init(const ailego::Params &params) {
  params.get(CHUNK_READ_STORAGE_CACHE_BYTES, &cache_bytes_);
  params.get(CHUNK_READ_STORAGE_MAX_READ_BYTES, &max_read_bytes_);
  params.get(CHUNK_READ_STORAGE_WORKSPACE_COUNT, &workspace_count_);
  params.get(CHUNK_READ_STORAGE_WAIT_MS, &wait_ms_);
  params.get(CHUNK_READ_STORAGE_DIRECT_IO, &direct_io_);
  params.get(CHUNK_READ_STORAGE_ADAPTIVE, &adaptive_);
  params.get(BUFFER_READ_STORAGE_HEADER_OFFSET, &header_offset_);
  params.get(BUFFER_READ_STORAGE_FOOTER_OFFSET, &footer_offset_);
  params.get(BUFFER_READ_STORAGE_CHECKSUM_VALIDATION, &checksum_);
  if (workspace_count_ == 0 || workspace_count_ > 1024 ||
      max_read_bytes_ == 0 || max_read_bytes_ > (1UL << 30) || wait_ms_ > 60000)
    return IndexError_InvalidArgument;
  return 0;
}
int ChunkReadStorage::open(const std::string &path, bool) {
  try {
    auto candidate = std::make_shared<State>();
    if (!candidate->initialize(path, cache_bytes_, max_read_bytes_,
                               workspace_count_, wait_ms_, direct_io_,
                               adaptive_))
      return IndexError_OpenFile;
    const size_t file_size = candidate->reader.size();
    size_t end = 0;
    if (!IndexUnpacker::ResolveContainerOffset(file_size, header_offset_,
                                               /*zero_from_end=*/false,
                                               &candidate->index_offset) ||
        !IndexUnpacker::ResolveContainerOffset(file_size, footer_offset_,
                                               /*zero_from_end=*/true, &end) ||
        candidate->index_offset >= end)
      return IndexError_InvalidArgument;
    const size_t container_size = end - candidate->index_offset;
    ScanWorkspace view;
    bool metadata_no_memory = false;
    auto read = [&](size_t offset, const void **data, size_t length) {
      if (offset > container_size || length > container_size - offset)
        return size_t{0};
      const auto range =
          candidate->reader.range(candidate->index_offset + offset, length);
      if (!candidate->workspaces.ensure(view, range.required)) {
        metadata_no_memory = true;
        return size_t{0};
      }
      *data = view.workspace->data + range.prefix;
      const auto got = candidate->reader.read(range, view.workspace->data);
      return got >= range.required ? length : size_t{0};
    };
    IndexUnpacker unpacker;
    if (!unpacker.unpack(read, container_size, checksum_))
      return metadata_no_memory ? IndexError_NoMemory : IndexError_UnpackIndex;
    view.workspace.reset();
    size_t estimated = 0;
    for (const auto &item : unpacker.segments()) {
      estimated += 512 + item.first.size();
      if (estimated > kDirectoryLimit) return IndexError_NoMemory;
    }
    candidate->segments = std::move(*unpacker.mutable_segments());
    candidate->file_magic = unpacker.magic();
    candidate->path = path;
    candidate->start();
    state_ = std::move(candidate);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &error) {
    LOG_ERROR("ChunkReadStorage open failed: %s", error.what());
    return IndexError_Runtime;
  }
}
int ChunkReadStorage::cleanup() {
  return close();
}
int ChunkReadStorage::close() {
  state_.reset();
  return 0;
}
int ChunkReadStorage::flush() {
  return 0;
}
int ChunkReadStorage::append(const std::string &, size_t) {
  return IndexError_NotImplemented;
}
void ChunkReadStorage::refresh(uint64_t) {}
uint64_t ChunkReadStorage::check_point() const {
  return 0;
}
IndexStorage::Segment::Pointer ChunkReadStorage::get(const std::string &id,
                                                     int) {
  if (!state_) return {};
  auto it = state_->segments.find(id);
  return it == state_->segments.end()
             ? Segment::Pointer{}
             : std::make_shared<ReadSegment>(state_, it->second);
}
std::map<std::string, IndexStorage::Segment::Pointer>
ChunkReadStorage::get_all() const {
  std::map<std::string, Segment::Pointer> result;
  if (state_)
    for (const auto &item : state_->segments)
      result.emplace(std::string(item.first.data(), item.first.size()),
                     std::make_shared<ReadSegment>(state_, item.second));
  return result;
}
bool ChunkReadStorage::has(const std::string &id) const {
  return state_ && state_->segments.find(id) != state_->segments.end();
}
uint32_t ChunkReadStorage::magic() const {
  return state_ ? state_->file_magic : 0;
}
IndexStorage::MemoryBlock::MemoryBlockType ChunkReadStorage::memory_block_type()
    const {
  return MemoryBlock::MBT_REUSABLE_SCRATCH;
}
std::string ChunkReadStorage::file_path() const {
  return state_ ? state_->path : std::string{};
}
ChunkReadStorage::Stats ChunkReadStorage::stats() const {
  Stats result;
  if (!state_) return result;
  auto &s = *state_;
  result.cache_hits = s.hits.load();
  result.fills = s.fills.load();
  result.replacements = s.replacements.load();
  result.io_calls = s.io_calls.load();
  result.io_bytes = s.io_bytes.load();
  result.copied_bytes = s.copied.load();
  result.workspace_waits = s.workspaces.waits.load();
  result.trims = s.trims.load();
  result.cache_bytes = s.cache_bytes.load();
  result.workspace_bytes = s.workspaces.allocated.load();
  result.metadata_bytes = s.metadata_charge + s.layout_metadata.load();
  result.backing_reuses = s.backing_reuses.load();
  result.backing_reuse_scans = s.backing_reuse_scans.load();
  return result;
}
INDEX_FACTORY_REGISTER_STORAGE(ChunkReadStorage);
}  // namespace core
}  // namespace zvec
