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
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_scan_windows.h>
#include <zvec/core/framework/index_unpacker.h>
#include "ailego/utility/memory_helper.h"
#include "reusable_read_scratch.h"
#include "utility_params.h"

#if defined(__linux__) && !defined(__ANDROID__)
#include <ailego/io/libaio_loader.h>
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <sys/stat.h>
#endif

namespace zvec {
namespace core {
namespace {
constexpr size_t kMetadataReserve = 128UL << 10;
constexpr int kUnloaded = std::numeric_limits<int>::min();
constexpr int kLoading = kUnloaded + 1;
constexpr int kEvicting = std::numeric_limits<int>::min() / 2;
constexpr int kEvictingUnqueued = kEvicting + 1;
using Pool = ailego::MemoryLimitPool;
thread_local int chunk_read_error = IndexError_ReadData;

size_t AlignPage(size_t size) {
  const size_t page = ailego::MemoryHelper::PageSize();
  return (size + page - 1) / page * page;
}
bool ResolveOffset(size_t size, int64_t offset, bool from_end, size_t *out) {
  if (offset > 0 || (offset == 0 && !from_end)) {
    if (static_cast<uint64_t>(offset) > size) return false;
    *out = static_cast<size_t>(offset);
    return true;
  }
  const uint64_t distance = offset == 0 ? 0 : uint64_t(-(offset + 1)) + 1;
  if (distance > size) return false;
  *out = size - static_cast<size_t>(distance);
  return true;
}
struct MetadataCharge {
  explicit MetadataCharge(size_t count, bool optional = false) : bytes(count) {
    auto &pool = Pool::get_instance();
    if (!(optional ? pool.try_charge_metadata_without_reclaim(bytes)
                   : pool.try_charge_metadata(bytes)))
      throw std::bad_alloc();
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
  bool reserved{false};
};
}  // namespace

struct ChunkReadStorage::State : ailego::EvictableBlockOwner,
                                 Pool::SpeculativeSource,
                                 std::enable_shared_from_this<State> {
  // Negative ref values exclusively own loading/eviction transitions. Pinning
  // precedes pointer access; only a successful 0 -> kEvicting may free backing.
  struct Entry {
    std::atomic<uint8_t *> data{nullptr};
    std::atomic<int> refs{kUnloaded};
    std::atomic<bool> queued{false}, referenced{false};
    std::atomic<uint8_t> priority{0};
    std::atomic<uint32_t> requests{0};
    std::atomic<bool> transient{false};
    std::atomic<bool> unconsumed_prefetch{false};
    std::atomic<uint64_t> plan{0};
    bool ever_loaded{false}, filter_readmission{false};
    size_t offset{0}, bytes{0}, allocation_bytes{0};
    size_t reuse_next{0};  // immutable capacity-class ring after layout setup
    Pool::CacheBuffer *buffer{nullptr};
    std::atomic<size_t> capacity{0};
  };
  static constexpr size_t kEntries = 256;
  static constexpr size_t kReuseClasses =
      std::numeric_limits<size_t>::digits * 4;
  static constexpr size_t kNoEntry = std::numeric_limits<size_t>::max();
  // Ranges are linked once under table_mutex; entries live until State dies.
  struct Range {
    Entry *first{};
    size_t count{};
    Range *next{};
  };
  struct TableSegment {
    Range range;
    MetadataCharge charge{sizeof(TableSegment), true};
    std::array<Entry, kEntries> entries;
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
  struct PostingWorkspace {
    std::atomic<bool> busy{false};
    std::atomic<size_t> capacity{0};
    std::unique_ptr<WorkspaceBuffer> workspace;
  };
  struct ReadSlot {
    std::atomic<bool> busy{false};
    Segment::ScatterBlock block;
  };
  struct Lease : Segment::ScatterBlock::Workspace, MemoryBlock::ScratchLease {
    Lease(std::shared_ptr<State> owner_arg, PostingWorkspace *view_arg,
          Entry *single_arg)
        : owner(std::move(owner_arg)), view(view_arg), single(single_arg) {}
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
    void reset() noexcept override {
      if (single) owner->unpin(*single);
      for (Entry *entry : pins) owner->unpin(*entry);
      pins.clear();
      arena.reset();
      if (buffer) owner->release_buffer(buffer);
      if (view) {
        if (!owner->adaptive ||
            (view->workspace &&
             view->workspace->bytes >
                 owner->max_read_bytes + 2 * ailego::MemoryHelper::PageSize())) {
          owner->release_buffer(view->workspace);
          view->capacity.store(0, std::memory_order_relaxed);
        }
        view->busy.store(false, std::memory_order_release);
        owner->changed.notify_one();
      }
      single = nullptr;
      view = nullptr;
      // State owns the slot. Keep it alive through the release even if the
      // last MemoryBlock outlives the storage.
      auto keep_alive = std::move(owner);
      if (auto *slot = std::exchange(read_slot, nullptr))
        slot->busy.store(false, std::memory_order_release);
    }
    std::shared_ptr<State> owner;
    ReadSlot *read_slot{nullptr};
    PostingWorkspace *view;
    Entry *single;
    ailego::BudgetedVector<Entry *> pins;
    ReusableReadScratch::SliceArena arena;
    std::unique_ptr<WorkspaceBuffer> buffer;
    std::atomic<size_t> readers{0};
  };

#if defined(__linux__) && !defined(__ANDROID__)
  // No worker threads or unbounded task queue. One storage-wide native AIO
  // context owns a fixed number of descriptors and charged cache buffers.
  // Completed plans are hints only. Only a one-shot transient may retain
  // a revocable pin until its first consumer arrives.
  struct ReadAhead {
    enum Phase{Prepared, Submitted, Done};
    struct Slot {
      iocb control{};
      Entry *item{nullptr};
      size_t bytes{0}, required{0};
      uint64_t requester{0};
      uint64_t id{0};
      Layout *layout{nullptr};
      Phase phase{Prepared};
      bool transient{false}, consumed{false};
      // Non-zero only until rollback, ordinary publication or transfer
      // of a one-shot transient to a real reader.
      size_t reserved{0};
    };
    ReadAhead(State &state, std::unique_ptr<MetadataCharge> reservation,
              size_t count, size_t limit)
        : owner(state),
          charge(std::move(reservation)),
          depth(count),
          byte_limit(limit) {
      auto &aio = LibAioLoader::Instance();
      if (!aio.load() || aio.setup_budgeted(static_cast<int>(depth), context,
                                            ring_memory) != 0)
        return;
      // setup_budgeted admits the kernel mapping to the RSS budget. Charge
      // its actual size to the managed budget too, before any submission.
      try {
        ring_charge = std::make_unique<MetadataCharge>(ring_memory.bytes);
      } catch (const std::bad_alloc &) {
        aio.destroy_budgeted(context, ring_memory);
        return;
      }
      ready = true;
    }
    void account_slot(size_t requested) {
      ++occupied;
      bytes += requested;
      owner.prefetch_pending_bytes.store(bytes, std::memory_order_relaxed);
      owner.prefetch_pending_requests.store(occupied,
                                            std::memory_order_release);
      owner.prefetch_peak_requests.store(
          std::max<uint64_t>(owner.prefetch_peak_requests.load(), occupied));
      owner.prefetch_peak_bytes.store(
          std::max<uint64_t>(owner.prefetch_peak_bytes.load(), bytes));
    }
    using Lock = std::unique_lock<std::mutex>;
    ~ReadAhead() {
      Lock lock(mutex);
      while (inflight) reap(lock, true);
      for (auto &slot : slots)
        if (slot.item) release(lock, slot);
      if (context &&
          LibAioLoader::Instance().destroy_budgeted(context, ring_memory))
        LOG_ERROR("%s", "ChunkReadStorage: failed to destroy idle AIO context");
    }

    void release(Lock &lock, Slot &slot) {
      assert(slot.phase != Submitted);
      Entry *drop = slot.transient ? slot.item : nullptr;
      const size_t reserved = slot.reserved;
      auto id = slot.id;
      slot.item->plan.compare_exchange_strong(id, 0, std::memory_order_release);
      bytes -= slot.bytes;
      --occupied;
      slot = {};
      owner.prefetch_pending_bytes.store(bytes, std::memory_order_relaxed);
      owner.prefetch_pending_requests.store(occupied,
                                            std::memory_order_release);
      if (drop || reserved) {
        lock.unlock();
        if (drop) owner.unpin(*drop);
        if (reserved) Pool::get_instance().release_speculative(reserved);
        lock.lock();
      }
    }

    void consumed(Entry &item) {
      const auto id = item.plan.load(std::memory_order_acquire);
      if (!id) return;
      Lock lock(mutex);
      for (auto &slot : slots)
        if (slot.id == id) {
          if (slot.phase == Done) release(lock, slot);
          // Publication can race the first reader before finish relocks.
          else
            slot.consumed = true;
          break;
        }
    }

    // One context driver owns the submitted slots until it hands off.
    // Other readers may still plan, consume and read unrelated entries.
    void flush(Lock &lock, uint64_t requester,
               const PostingWindow *window = nullptr) {
      if (!ready || driving) return;
      std::array<Slot *, 64> batch;
      size_t size = 0;
      for (size_t i = 0; i < depth; ++i) {
        auto &slot = slots[i];
        if (!slot.item || slot.phase != Prepared) continue;
        if (slot.requester != requester) continue;
        slot.phase = Submitted;
        batch[size++] = &slot;
      }
      if (!size) return;
      driving = true;
      lock.unlock();
      std::array<iocb *, 64> controls;
      size_t count = 0;
      for (size_t i = 0; i < size; ++i) {
        auto &slot = *batch[i];
        auto &item = *slot.item;
        int expected = kUnloaded;
        if (!item.refs.compare_exchange_strong(expected, kLoading,
                                               std::memory_order_acq_rel))
          continue;
        if (!Pool::get_instance().try_reserve_speculative(slot.bytes)) {
          item.refs.store(kUnloaded, std::memory_order_release);
          owner.loaded.notify_all();
          continue;
        }
        slot.reserved = slot.bytes;
        auto *buffer =
            owner.acquire_backing(slot.layout, slot.bytes, true, window);
        if (!buffer) {
          item.refs.store(kUnloaded, std::memory_order_release);
          owner.loaded.notify_all();
          continue;
        }
        const auto prefix = item.offset % owner.io_alignment;
        const auto requests =
            item.requests.fetch_add(1, std::memory_order_relaxed);
        owner.install(item, buffer, prefix,
                      item.filter_readmission && item.ever_loaded && !requests);
        slot.required = prefix + item.bytes;
        io_prep_pread(&slot.control, owner.data_file.native_handle(),
                      buffer->data, AlignPage(slot.required),
                      item.offset - prefix);
        slot.control.data = &slot;
        controls[count++] = &slot.control;
      }
      int submitted = 0;
      if (count && Pool::get_instance().can_reuse_cache_backing()) {
        do {
          submitted = LibAioLoader::Instance().io_submit(context, count,
                                                         controls.data());
        } while (submitted == -EINTR);
        if (submitted > 0) {
          owner.io_calls.fetch_add(submitted, std::memory_order_relaxed);
          owner.prefetch_submitted.fetch_add(submitted,
                                             std::memory_order_relaxed);
          owner.prefetch_submit_batches.fetch_add(1, std::memory_order_relaxed);
        } else
          submitted = 0;
      }
      lock.lock();
      inflight += submitted;
      for (size_t i = 0; i < size; ++i) {
        auto &slot = *batch[i];
        if (!slot.control.data) {
          slot.phase = Done;
          release(lock, slot);
        }
      }
      // Only the accepted prefix belongs to the kernel. Roll the rest
      // back immediately, including zero-progress EAGAIN.
      for (size_t i = submitted; i < count; ++i)
        finish(lock, *static_cast<Slot *>(controls[i]->data), -1);
      driving = false;
      progress.notify_all();
    }

    void reap(Lock &lock, bool wait) {
      if (driving || !inflight) return;
      driving = true;
      const auto n = inflight;
      lock.unlock();
      std::array<io_event, 64> events;
      timespec timeout{0, wait ? 1000000L : 0L};
      int count;
      do {
        count = LibAioLoader::Instance().io_getevents(context, wait ? 1 : 0, n,
                                                      events.data(), &timeout);
      } while (count == -EINTR);
      if (count < 0 &&
          LibAioLoader::Instance().destroy_budgeted(context, ring_memory)) {
        LOG_ERROR("ChunkReadStorage: cannot drain failed AIO context (%d)",
                  count);
        std::terminate();
      }
      lock.lock();
      if (count < 0) {
        ready = false;
        inflight = 0;
        for (auto &slot : slots) {
          if (!slot.item) continue;
          if (slot.phase == Submitted)
            finish(lock, slot, -1);
          else if (slot.phase == Prepared)
            release(lock, slot);
        }
      } else {
        inflight -= count;
        for (int i = 0; i < count; ++i)
          finish(lock, *static_cast<Slot *>(events[i].data),
                 events[i].res2 ? -1 : static_cast<long>(events[i].res));
      }
      driving = false;
      progress.notify_all();
    }

    void finish(Lock &lock, Slot &slot, long got) {
      auto &item = *slot.item;
      const bool valid = got >= 0 && static_cast<size_t>(got) >= slot.required;
      const bool transient =
          valid && item.transient.load(std::memory_order_relaxed);
      lock.unlock();
      if (got > 0) {
        owner.io_bytes.fetch_add(got, std::memory_order_relaxed);
        owner.prefetch_read_bytes.fetch_add(got, std::memory_order_relaxed);
      }
      if (!valid) {
        owner.prefetch_failed.fetch_add(1, std::memory_order_relaxed);
        owner.retire(item);
      } else {
        owner.publish(item, true);
        if (!transient) owner.unpin(item);
      }
      if (!transient)
        Pool::get_instance().release_speculative(
            std::exchange(slot.reserved, 0));
      owner.loaded.notify_all();
      lock.lock();
      slot.phase = Done;
      slot.transient = transient;
      if (!valid || slot.consumed || item.plan.load() != slot.id)
        release(lock, slot);
    }

    void join(Entry &item, uint64_t id, const PostingWindow *window) {
      const auto start = std::chrono::steady_clock::now();
      Lock lock(mutex);
      while (item.plan.load(std::memory_order_acquire) == id) {
        int refs = item.refs.load(std::memory_order_acquire);
        if (refs >= 0) break;
        if (refs == kUnloaded) {
          for (auto &slot : slots) {
            if (slot.id != id || slot.phase != Prepared) continue;
            // A slow submission elsewhere cannot stop demand from claiming
            // this unsent entry synchronously. Its owner's other plans stay.
            if (!ready || driving) {
              release(lock, slot);
              return;
            }
            flush(lock, slot.requester, window);
            break;
          }
          if (item.plan.load(std::memory_order_acquire) != id) break;
        }
        if (driving) {
          progress.wait_for(lock, std::chrono::milliseconds(1));
          continue;
        }
        if (!inflight) break;
        if (item.plan.load() == id) reap(lock, true);
      }
      owner.prefetch_wait_ns.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - start)
              .count(),
          std::memory_order_relaxed);
    }

    void release_prefetch(uint64_t requester) {
      Lock lock(mutex);
      for (auto &slot : slots) {
        while (slot.item && slot.requester == requester) {
          if (slot.phase != Submitted) {
            release(lock, slot);
            break;
          }
          if (driving)
            progress.wait(lock);
          else
            reap(lock, true);
        }
      }
    }

    bool hint(size_t offset, size_t length, Layout *layout, bool normal,
              uint64_t requester, PostingWindow *window) {
      Entry *item = layout->find(offset);
      if (!item) return false;
      if (window) window->add(item);
      if (!normal && length <= item->offset + item->bytes - offset) {
        if (item->refs.load(std::memory_order_relaxed) != kUnloaded ||
            item->plan.load(std::memory_order_relaxed))
          return true;
        if (window &&
            (item->allocation_bytes > byte_limit ||
             item->allocation_bytes > owner.cache_limit ||
             item->allocation_bytes > Pool::get_instance().capacity()))
          return true;
      }
      if (!Pool::get_instance().can_reuse_cache_backing()) {
        owner.reclaim_local(1, window);
        return false;
      }
      Lock lock(mutex);
      reap(lock, false);
      // A failed reap destroys the context and drains all existing plans.
      if (!ready) return false;
      size_t begin = offset;
      while (begin < offset + length) {
        if (!item) break;
        const auto end = std::min(offset + length, item->offset + item->bytes);
        if (item->refs.load(std::memory_order_acquire) == kUnloaded &&
            !item->plan.load()) {
          Slot *free = nullptr;
          for (size_t i = 0; i < depth; ++i) {
            auto &s = slots[i];
            if (s.item && s.phase == Done && !s.transient &&
                s.item->plan.load() != s.id)
              release(lock, s);
            if (!s.item) {
              free = &s;
              break;
            }
          }
          if (!free && normal) {
            for (size_t i = 0; i < depth; ++i) {
              auto &s = slots[i];
              if (s.requester == requester && s.phase != Submitted &&
                  (s.item->offset < offset ||
                   s.item->offset >= offset + length)) {
                release(lock, s);
                if (!s.item) free = &s;
                break;
              }
            }
          }
          // Dropping a stale transient above may have released the lock.
          if (!ready) return false;
          if (item->plan.load() || item->refs.load() != kUnloaded) continue;
          const size_t capacity = item->allocation_bytes;
          if (!free || capacity > byte_limit - bytes) break;
          if (window) {
            if (!window->requester)
              window->requester = owner.next_prefetch_requester.fetch_add(1);
            requester = window->requester;
            window->prepared = true;
          }
          free->item = item;
          free->layout = layout;
          free->bytes = capacity;
          free->id = ++serial;
          free->requester = requester;
          item->plan.store(free->id, std::memory_order_release);
          account_slot(capacity);
        }
        begin = end;
        if (begin < offset + length) item = layout->find(begin);
      }
      if (normal) flush(lock, requester);
      return begin == offset + length;
    }
    void poll() {
      Lock lock(mutex, std::try_to_lock);
      if (!lock || driving) return;
      reap(lock, false);
      for (auto &slot : slots) {
        if (slot.item && slot.phase != Submitted) release(lock, slot);
      }
    }

    void submit(PostingWindow &window) {
      Lock lock(mutex, std::try_to_lock);
      if (!lock || driving) return;
      flush(lock, window.requester, &window);
      window.prepared = false;
    }
    bool driving{false};
    uint64_t serial{0};
    std::condition_variable progress;
    State &owner;
    std::unique_ptr<MetadataCharge> charge;
    std::unique_ptr<MetadataCharge> ring_charge;
    size_t depth, byte_limit, occupied{0}, inflight{0}, bytes{0};
    io_context_t context{nullptr};
    LibAioLoader::RingMemory ring_memory{};
    bool ready{false};
    std::array<Slot, 64> slots{};
    std::mutex mutex;
  };
#endif

  ~State() override {
#if defined(__linux__) && !defined(__ANDROID__)
    read_ahead.reset();  // join all kernel writes before freeing buffers/FDs
#endif
    if (registered)
      ailego::BlockEvictionQueue::get_instance().set_invalid(this);
    for (auto *layout = layouts.get(); layout; layout = layout->next.get())
      for (size_t i = 0; i < layout->size; ++i)
        release_backing(layout->entries[i]);
    for (size_t i = 0; table && i < table_count; ++i) {
      auto *segment = table[i].load(std::memory_order_relaxed);
      if (!segment) continue;
      for (auto &item : segment->entries) {
        assert(item.refs.load(std::memory_order_relaxed) <= 0);
        release_backing(item);
      }
      delete segment;
    }
  }

  bool initialize(const std::string &file_path, size_t chunk, size_t cache,
                  size_t max_read, size_t count, size_t wait, bool direct,
                  bool adapt, size_t prefetch_depth, size_t prefetch_bytes) {
    if (!meta_file.open(file_path, true, false)) return false;
    if (!data_file.open(file_path, true, direct)) {
      if (!direct || !data_file.open(file_path, true, false)) return false;
      direct = false;
    }
    // F_NOCACHE accepts unaligned requests on macOS, but page-aligned I/O
    // also avoids its slower partial-page path. Logical chunk bounds remain
    // independent of this physical prefix/suffix padding.
    io_alignment = direct ? ailego::MemoryHelper::PageSize() : 1;
#if !defined(_WIN32)
    struct stat a {
    }, b{};
    if (::fstat(meta_file.native_handle(), &a) ||
        ::fstat(data_file.native_handle(), &b) || a.st_dev != b.st_dev ||
        a.st_ino != b.st_ino)
      return false;
#else
    BY_HANDLE_FILE_INFORMATION a{}, b{};
    if (!GetFileInformationByHandle(meta_file.native_handle(), &a) ||
        !GetFileInformationByHandle(data_file.native_handle(), &b) ||
        a.dwVolumeSerialNumber != b.dwVolumeSerialNumber ||
        a.nFileIndexHigh != b.nFileIndexHigh ||
        a.nFileIndexLow != b.nFileIndexLow)
      return false;
#endif
    file_size = meta_file.size();
    chunk_bytes = chunk;
    cache_limit = cache;
    adaptive = adapt;
    stream_bytes = AlignPage(max_read);
    wait_ms = wait;
    const size_t page = ailego::MemoryHelper::PageSize();
    if (adaptive) {
      auto &pool = Pool::get_instance();
      const size_t external = pool.external_used();
      const size_t fixed = pool.metadata_used() + external -
                           std::min(external, pool.evictable_cache_used());
      const size_t budget = pool.capacity() - std::min(pool.capacity(), fixed);
      count = std::min(count, std::max<size_t>(4, budget / (8 * 3 * page)));
      max_read =
          std::max(page, std::min({max_read, file_size, size_t{64UL << 10},
                                   budget / (count * 16)}));
    }
    max_read_bytes = AlignPage(max_read);
    chunks = file_size / chunk + (file_size % chunk != 0);
    table_count = chunks / kEntries + (chunks % kEntries != 0);
    if (table_count > (std::numeric_limits<size_t>::max() - kMetadataReserve) /
                          sizeof(std::atomic<TableSegment *>))
      throw std::bad_alloc();
    metadata_charge = kMetadataReserve +
                      table_count * sizeof(std::atomic<TableSegment *>) +
                      count * (sizeof(PostingWorkspace) + sizeof(ReadSlot) +
                               sizeof(std::unique_ptr<PostingWorkspace>) +
                               sizeof(std::unique_ptr<ReadSlot>));
    metadata_owner = std::make_unique<MetadataCharge>(metadata_charge);
    table = std::make_unique<std::atomic<TableSegment *>[]>(table_count);
    for (size_t i = 0; i < table_count; ++i)
      table[i].store(nullptr, std::memory_order_relaxed);
    views.reserve(count);
    if (!adaptive) reserved.reserve(count);
    read_slots.reserve(count);
    // Execution backing is independent of cache chunk size. Two I/O pages,
    // rather than two chunks, cover the aligned edges of any missing range.
    for (size_t i = 0; i < count; ++i) {
      if (!adaptive) {
        auto buffer = std::make_unique<WorkspaceBuffer>(
            workspace_bytes, max_read_bytes + 2 * page, true);
        buffer->reserved = true;
        reserved.emplace_back(std::move(buffer));
      }
      views.emplace_back(std::make_unique<PostingWorkspace>());
      read_slots.emplace_back(std::make_unique<ReadSlot>());
    }
#if defined(__linux__) && !defined(__ANDROID__)
    if (prefetch_depth && prefetch_bytes && direct) {
      try {
        auto charge = std::make_unique<MetadataCharge>(sizeof(ReadAhead));
        auto queue = std::make_unique<ReadAhead>(
            *this, std::move(charge), prefetch_depth, prefetch_bytes);
        if (queue->ready) read_ahead = std::move(queue);
      } catch (const std::bad_alloc &) {
      }  // optional lookahead; demand still works
    }
#else
    (void)prefetch_depth;
    (void)prefetch_bytes;
#endif
    return true;
  }
  void poll_completions() override {
#if defined(__linux__) && !defined(__ANDROID__)
    if (read_ahead) read_ahead->poll();
#endif
  }
  void start() {
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    version = queue.next_version();
    queue.set_valid(this);
    registered = true;
#if defined(__linux__) && !defined(__ANDROID__)
    if (read_ahead) {
      try {
        Pool::get_instance().register_speculative_source(shared_from_this());
      } catch (const std::bad_alloc &) {
        read_ahead.reset();
      }
    }
#endif
  }
  Entry *entry(size_t key, bool create) {
    if (key >= chunks) return nullptr;
    auto &slot = table[key / kEntries];
    auto *segment = slot.load(std::memory_order_acquire);
    if (!segment && create) {
      std::lock_guard<std::mutex> lock(table_mutex);
      segment = slot.load(std::memory_order_relaxed);
      if (!segment) {
        try {
          segment = new TableSegment();
        } catch (const std::bad_alloc &) {
          return nullptr;
        }
        for (size_t i = 0; i < kEntries; ++i) {
          auto &item = segment->entries[i];
          item.offset = (key / kEntries * kEntries + i) * chunk_bytes;
          item.bytes = item.offset < file_size
                           ? std::min(chunk_bytes, file_size - item.offset)
                           : 0;
        }
        add_range(segment->range, segment->entries.data(), kEntries);
        table_metadata.fetch_add(sizeof(TableSegment),
                                 std::memory_order_relaxed);
        slot.store(segment, std::memory_order_release);
      }
    }
    return segment ? &segment->entries[key % kEntries] : nullptr;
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
    item.plan.store(0, std::memory_order_release);
    release_backing(item, !item.transient.load(std::memory_order_relaxed));
    item.transient.store(false, std::memory_order_relaxed);
    item.refs.store(kUnloaded, std::memory_order_release);
  }
  void unpin(Entry &item) {
    const int previous = item.refs.fetch_sub(1, std::memory_order_release);
    assert(previous > 0);
    if (previous != 1) return;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (item.queued.load(std::memory_order_relaxed) &&
        !item.transient.load(std::memory_order_relaxed))
      return;
    int expected = 0;
    if (!item.refs.compare_exchange_strong(expected, kEvicting,
                                           std::memory_order_acq_rel))
      return;
    // The last reader can resume after a different residency was published.
    if (item.transient.load(std::memory_order_relaxed)) {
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
  bool pin(Entry &item) {
    int refs = item.refs.load(std::memory_order_acquire);
    while (refs >= 0 && refs < std::numeric_limits<int>::max()) {
      if (item.refs.compare_exchange_weak(refs, refs + 1,
                                          std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
        if (item.unconsumed_prefetch.load(std::memory_order_relaxed) &&
            item.unconsumed_prefetch.exchange(false,
                                              std::memory_order_relaxed)) {
          prefetch_consumed.fetch_add(1, std::memory_order_relaxed);
          misses.fetch_add(1, std::memory_order_relaxed);
#if defined(__linux__) && !defined(__ANDROID__)
          if (read_ahead) read_ahead->consumed(item);
#endif
        } else {
          hits.fetch_add(1, std::memory_order_relaxed);
          // A hit represents an entire posting list, not an individual vector.
          // Global every-eighth sampling aliases fixed list traversal orders
          // and can leave seven hot lists unprotected on every repeated scan.
          item.referenced.store(true, std::memory_order_relaxed);
          item.priority.store(ailego::BlockEvictionQueue::kProtectedPriority,
                              std::memory_order_relaxed);
        }
        return true;
      }
    }
    return false;
  }
  bool release_backing(Entry &item, bool reset_requests = true) {
    if (!item.buffer) return true;
    const size_t bytes = item.capacity.load(std::memory_order_relaxed);
    Pool::get_instance().release_cache_buffer(item.buffer);
    item.buffer = nullptr;
    item.data.store(nullptr, std::memory_order_relaxed);
    item.capacity.store(0, std::memory_order_relaxed);
    if (reset_requests) item.requests.store(0, std::memory_order_relaxed);
    cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    return true;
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
  size_t cache_capacity(size_t requested) const {
    // Four classes per doubling bound padding to 25%, independently of the
    // index's longest list. Buffers and direct I/O remain whole-list sized.
    const size_t smallest_class = 4 * ailego::MemoryHelper::PageSize();
    if (!adaptive || requested < smallest_class) return AlignPage(requested);
    size_t base = smallest_class;
    while (base <= requested / 2) base *= 2;
    const size_t quantum = base / 4;
    if (requested > std::numeric_limits<size_t>::max() - (quantum - 1))
      return requested;  // callers already include physical page alignment
    return (requested + quantum - 1) / quantum * quantum;
  }
  static size_t reuse_class(size_t capacity) {
    const size_t page = ailego::MemoryHelper::PageSize();
    if (capacity < 4 * page) return capacity / page;
    size_t base = 4 * page, bucket = 4;
    while (base <= capacity / 2) {
      base *= 2;
      bucket += 4;
    }
    return bucket + (capacity - base) / (base / 4);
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
  Pool::CacheBuffer *detach_cold(Entry &item, size_t required,
                                 const PostingWindow *window) {
    if (!item.capacity.load(std::memory_order_relaxed) ||
        item.plan.load(std::memory_order_relaxed) ||
        (window && window->contains(&item)))
      return nullptr;
    int expected = 0;
    if (!item.refs.compare_exchange_strong(expected, kEvicting,
                                           std::memory_order_acq_rel))
      return nullptr;
    if (item.plan.load() || !item.buffer ||
        (required && item.buffer->bytes != required) ||
        item.transient.load(std::memory_order_relaxed) ||
        item.referenced.exchange(false, std::memory_order_relaxed) ||
        item.priority.exchange(0, std::memory_order_relaxed)) {
      restore_idle(item);
      return nullptr;
    }
    auto *buffer = std::exchange(item.buffer, nullptr);
    item.data.store(nullptr, std::memory_order_relaxed);
    item.capacity.store(0, std::memory_order_relaxed);
    item.requests.store(0, std::memory_order_relaxed);
    item.refs.store(kUnloaded, std::memory_order_release);
    trims.fetch_add(1, std::memory_order_relaxed);
    return buffer;
  }
  Pool::CacheBuffer *reuse_backing(Layout &layout, size_t required,
                                   bool cold_only,
                                   const PostingWindow *window) {
    const size_t bucket = reuse_class(required);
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
      auto *buffer = detach_cold(candidate, required, window);
      id = next;
      if (!buffer) continue;
      backing_reuses.fetch_add(1, std::memory_order_relaxed);
      backing_reuse_scans.fetch_add(i + 1, std::memory_order_relaxed);
      return buffer;
    }
    backing_reuse_scans.fetch_add(attempts, std::memory_order_relaxed);
    return nullptr;
  }

  void reclaim_local(size_t required, const PostingWindow *window) {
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
        if (auto *buffer = detach_cold(first[i], 0, window)) {
          const size_t bytes = buffer->bytes;
          Pool::get_instance().release_cache_buffer(buffer);
          cache_bytes.fetch_sub(bytes, std::memory_order_relaxed);
          required -= std::min(required, bytes);
        }
      }
    }
  }

  Pool::CacheBuffer *acquire_backing(Layout *layout, size_t capacity,
                                     bool speculative,
                                     const PostingWindow *window = nullptr) {
    auto &pool = Pool::get_instance();
    if (capacity > cache_limit || capacity > pool.capacity()) return nullptr;
    if (!pool.can_reuse_cache_backing()) {
      if (speculative) reclaim_local(1, window);
      return nullptr;
    }
    bool claimed = claim_capacity(capacity);
    if (claimed) {
      if (auto *buffer = pool.try_acquire_cache_buffer(capacity)) return buffer;
    }
    // At the shared watermark, avoid aging this query's just-used lists.
    // Multiple local CLOCK passes are reserved for a hard per-reader limit.
    if (layout && pool.can_reuse_cache_backing()) {
      if (auto *buffer = reuse_backing(*layout, capacity,
                                       speculative || claimed, window)) {
        if (claimed) cache_bytes.fetch_sub(capacity, std::memory_order_relaxed);
        return buffer;
      }
    }
    if (!speculative && pool.can_reuse_cache_backing()) {
      if (!claimed) {
        const auto free =
            cache_limit - std::min(cache_limit, cache_bytes.load());
        reclaim_local(capacity - std::min(capacity, free), window);
        claimed = claim_capacity(capacity);
      }
      if (claimed) {
        if (auto *buffer = pool.try_acquire_cache_buffer(capacity))
          return buffer;
        if (pool.can_reuse_cache_backing()) {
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

  void install(Entry &item, Pool::CacheBuffer *buffer, size_t prefix,
               bool transient) {
    item.buffer = buffer;
    item.capacity.store(buffer->bytes, std::memory_order_relaxed);
    item.data.store(buffer->data + prefix, std::memory_order_relaxed);
    item.transient.store(transient, std::memory_order_relaxed);
  }
  void publish(Entry &item, bool prefetched = false) {
    item.unconsumed_prefetch.store(prefetched, std::memory_order_relaxed);
    const bool resident = !item.transient.load(std::memory_order_relaxed);
    if (resident) {
      if (item.ever_loaded)
        replacements.fetch_add(1, std::memory_order_relaxed);
      item.ever_loaded = true;
      item.referenced.store(false, std::memory_order_relaxed);
      item.priority.store(0, std::memory_order_relaxed);
      fills.fetch_add(1, std::memory_order_relaxed);
    }
    item.refs.store(1, std::memory_order_release);
    if (resident && !item.queued.exchange(true, std::memory_order_acq_rel) &&
        !enqueue(item))
      eviction_requeue_failed(reinterpret_cast<size_t>(&item), version);
  }

  bool read_data(size_t offset, size_t requested, uint8_t *output,
                 size_t required) {
    if (offset >= file_size || required > file_size - offset) return false;
    const size_t got =
        data_file.read(static_cast<ssize_t>(offset), output, requested);
    io_calls.fetch_add(1, std::memory_order_relaxed);
    io_bytes.fetch_add(got, std::memory_order_relaxed);
    return got >= required;
  }
  bool can_cache_scan_file() const {
    const size_t resident = cache_bytes.load(std::memory_order_relaxed);
    const size_t missing = file_size - std::min(file_size, resident);
    return file_size <= cache_limit &&
           missing <= Pool::get_instance().prefetch_available();
  }
  Entry *cached(Entry *item, Layout *layout, bool scan_window = false,
                const PostingWindow *window = nullptr, bool point = false) {
    if (!item) {
      misses.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    for (;;) {
      if (pin(*item)) return item;
      int expected = item->refs.load(std::memory_order_acquire);
      if (point && expected != kLoading) return nullptr;
#if defined(__linux__) && !defined(__ANDROID__)
      if (read_ahead) {
        const auto id = item->plan.load(std::memory_order_acquire);
        if (id && (expected == kUnloaded || expected == kLoading)) {
          read_ahead->join(*item, id, window);
          if (item->refs.load(std::memory_order_acquire) != kLoading) continue;
        }
      }
#endif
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
    auto wake = ailego::ScopeGuard::Make([&] { loaded.notify_all(); });
    misses.fetch_add(1, std::memory_order_relaxed);
    const auto requests =
        item->requests.fetch_add(1, std::memory_order_relaxed);
    // Filling or reloading a large window can displace useful pages. Use the
    // normal page cache while the rest of this index exceeds spare capacity.
    if (scan_window && !can_cache_scan_file()) {
      item->refs.store(kUnloaded, std::memory_order_release);
      return nullptr;
    }
    // A just-evicted posting batch must demonstrate reuse before spending
    // cache backing again. One-pass reads still execute in reserved scratch.
    // Metadata and the first residency are admitted immediately.
    if (item->filter_readmission && item->ever_loaded && requests == 0) {
      item->refs.store(kUnloaded, std::memory_order_release);
      return nullptr;
    }
    const size_t physical = item->offset / io_alignment * io_alignment;
    const size_t requested =
        (item->offset + item->bytes - physical + io_alignment - 1) /
        io_alignment * io_alignment;
    const size_t capacity = item->allocation_bytes ? item->allocation_bytes
                                                   : cache_capacity(requested);
    auto *buffer = acquire_backing(layout, capacity, scan_window, window);
    if (!buffer) {
      item->refs.store(kUnloaded, std::memory_order_release);
      return nullptr;
    }
    install(*item, buffer, item->offset - physical, false);
    if (!read_data(physical, requested, buffer->data,
                   item->offset + item->bytes - physical)) {
      chunk_read_error = IndexError_ReadData;
      retire(*item);
      return nullptr;
    }
    publish(*item);
    return item;
  }
  // Fixed-size readers prepay for backing, not for an exclusive read
  // permit. Transfer the mapping without holding a lock during I/O.
  std::unique_ptr<WorkspaceBuffer> take_reserved() {
    std::lock_guard<std::mutex> lock(wait_mutex);
    if (reserved.empty()) return {};
    auto result = std::move(reserved.back());
    reserved.pop_back();
    return result;
  }
  void release_buffer(std::unique_ptr<WorkspaceBuffer> &buffer) noexcept {
    if (buffer && buffer->reserved) {
      std::lock_guard<std::mutex> lock(wait_mutex);
      reserved.emplace_back(std::move(buffer));
    } else {
      buffer.reset();
    }
  }
  // One aligned region per result, shared by all missing runs and any
  // subsequent coalescing. A busy scratch slot never blocks another read.
  uint8_t *read_buffer(Lease &lease, size_t bytes) {
    if (lease.buffer) return lease.buffer->data;
    if (lease.arena.data()) return static_cast<uint8_t *>(lease.arena.data());
    bytes = AlignPage(bytes);
    if (!adaptive) {
      lease.buffer = take_reserved();
      if (lease.buffer) return lease.buffer->data;
    }
    // Bypass-only readers must not register an idle scratch cache.
    if (cache_limit && bytes <= ReusableReadScratch::kMaxBytes) {
      try {
        lease.arena = read_scratch.acquire_slice_arena(
            bytes, io_alignment, [&] {
              auto backing = std::allocate_shared<WorkspaceBuffer>(
                  ailego::OptionalBudgetedAllocator<WorkspaceBuffer>{},
                  workspace_bytes, bytes, false);
              return MemoryBlock::MakeSharedView(backing->data, backing);
            });
        return static_cast<uint8_t *>(lease.arena.data());
      } catch (const std::bad_alloc &) {
        // Only mandatory admission may reclaim or wait for budget. Do it
        // outside the reusable scratch cache's locks.
      }
    }
    lease.buffer =
        std::make_unique<WorkspaceBuffer>(workspace_bytes, bytes, true);
    return lease.buffer->data;
  }
  PostingWorkspace *acquire_posting(size_t bytes) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
    for (;;) {
      PostingWorkspace *fit = nullptr, *fallback = nullptr;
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
      if (auto *candidate = fit ? fit : fallback) {
        bool expected = false;
        if (candidate->busy.compare_exchange_strong(expected, true,
                                                    std::memory_order_acquire))
          return candidate;
        continue;
      }
      workspace_waits.fetch_add(1, std::memory_order_relaxed);
      std::unique_lock<std::mutex> lock(wait_mutex);
      if (std::chrono::steady_clock::now() >= deadline) return nullptr;
      changed.wait_for(lock, std::chrono::milliseconds(1));
    }
  }
  bool ensure_workspace(PostingWorkspace &view, size_t bytes,
                        bool required = true) {
    if (view.workspace && view.workspace->bytes >= bytes) return true;
    if (!adaptive) {
      if (bytes > max_read_bytes + 2 * ailego::MemoryHelper::PageSize())
        return false;
      if (!view.workspace) view.workspace = take_reserved();
      if (view.workspace) return true;
    }
    // Preserve the smaller stream buffer if an optional upgrade fails.
    // A required allocation can reclaim its own old backing first.
    if (required && view.workspace) {
      view.capacity.store(0, std::memory_order_relaxed);
      view.workspace.reset();
    }
    try {
      view.workspace =
          std::make_unique<WorkspaceBuffer>(workspace_bytes, bytes, required);
      view.capacity.store(view.workspace->bytes, std::memory_order_relaxed);
      return true;
    } catch (const std::bad_alloc &) {
      return false;
    }
  }
  std::shared_ptr<Lease> lease(Segment::ScatterBlock &out,
                               PostingWorkspace *view, Entry *single = nullptr) {
    try {
      auto result = std::dynamic_pointer_cast<Lease>(out.workspace);
      if (result) {
        result->owner = shared_from_this();
        result->view = view;
        result->single = single;
      } else {
        result = std::allocate_shared<Lease>(ailego::BudgetedAllocator<Lease>{},
                                             shared_from_this(), view, single);
        out.workspace = result;
      }
      return result;
    } catch (...) {
      if (view) view->busy.store(false, std::memory_order_release);
      if (single) unpin(*single);
      throw;
    }
  }
  size_t scatter(size_t offset, size_t len, Segment::ScatterBlock &out,
                 Layout *layout = nullptr, bool scan_windows = false) {
    out.reset();
    if (!len || offset > file_size || len > file_size - offset) return 0;
    if (len > (adaptive ? (1UL << 30) : max_read_bytes)) {
      chunk_read_error = IndexError_NoMemory;
      return 0;
    }
    // Large contiguous model reads need a single owned region. Pinning all
    // pages and then coalescing would require the same bytes a second time.
    if (adaptive && !layout && len > max_read_bytes) {
      auto owner = lease(out, nullptr);
      out.lease = owner;
      auto *data = read_buffer(*owner, len);
      const size_t got = meta_file.read(static_cast<ssize_t>(offset),
                                        data, len);
      io_calls.fetch_add(1, std::memory_order_relaxed);
      io_bytes.fetch_add(got, std::memory_order_relaxed);
      if (got != len) {
        out.reset();
        return 0;
      }
      out.spans.push_back({data, len});
      out.size = len;
      return len;
    }
    const auto locate = [&](size_t position) -> Entry * {
      return layout ? layout->find(position)
                    : entry(position / chunk_bytes, cache_limit != 0);
    };
    auto *first = locate(offset);
    const bool single = first && len <= first->bytes - (offset - first->offset);
    // A point read must not load an entire scan window. A full-window miss
    // that cannot get contiguous backing uses the ordinary shared page cache.
    if (single) {
      Entry *item = first;
      // Point lookups can reuse a resident posting list or join a prefetch.
      // On a cold miss, read only the requested pages of a large list.
      const bool point = layout && adaptive && len < first->bytes &&
                         first->bytes > max_read_bytes && len <= max_read_bytes;
      if (point || (scan_windows && len != first->bytes)) {
        if (!cached(first, layout, false, nullptr, true))
          return scatter(offset, len, out);
      } else {
        item = cached(first, layout, scan_windows);
      }
      if (item) {
        out.lease = lease(out, nullptr, item);
        out.spans.push_back(
            {item->data.load(std::memory_order_relaxed) + offset - item->offset,
             len});
        out.size = len;
        return len;
      }
    }
    if (scan_windows) return scatter(offset, len, out);
    auto owner = lease(out, nullptr);
    out.lease = owner;
    out.spans.reserve(single ? 1 : len / chunk_bytes + 2);
    const size_t physical_base = offset / io_alignment * io_alignment;
    size_t run_first = 0, run_end = 0;
    const auto finish_run = [&]() {
      if (run_first == run_end) return true;
      auto *data = read_buffer(*owner, len + offset % io_alignment);
      const size_t begin = run_first, end = run_end;
      const size_t physical = begin / io_alignment * io_alignment;
      const size_t requested =
          (end - physical + io_alignment - 1) / io_alignment * io_alignment;
      auto *destination = data + (physical - physical_base);
      if (!read_data(physical, requested, destination, end - physical))
        return false;
      out.spans.push_back({destination + begin - physical, end - begin});
      run_first = run_end = 0;
      return true;
    };
    for (size_t begin = offset; begin < offset + len;) {
      Entry *source = locate(begin);
      const size_t end =
          source
              ? std::min(source->offset + source->bytes, offset + len)
              : std::min((begin / chunk_bytes + 1) * chunk_bytes, offset + len);
      Entry *item = single ? nullptr : cached(source, layout);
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
        out.spans.push_back(
            {item->data.load(std::memory_order_relaxed) + begin - item->offset,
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
    out.size = len;
    return len;
  }

  bool is_dead_block(ailego::eviction_key_t key,
                     ailego::version_t generation) override {
    if (generation != version) return true;
    auto *item = reinterpret_cast<Entry *>(key);
    return !item || !item->queued.load(std::memory_order_relaxed);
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
      if (!item.referenced.exchange(false, std::memory_order_relaxed) &&
          !item.priority.exchange(0, std::memory_order_relaxed)) {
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

  ailego::File data_file, meta_file;
  size_t file_size{0}, chunk_bytes{0}, max_read_bytes{0}, wait_ms{0};
  size_t stream_bytes{0};
  size_t io_alignment{1};
  size_t index_offset{0}, metadata_charge{0}, cache_limit{0};
  size_t chunks{0}, table_count{0};
  uint32_t file_magic{0};
  std::string path;
  IndexUnpacker::SegmentMap segments;
  std::unique_ptr<MetadataCharge> metadata_owner;
  std::unique_ptr<std::atomic<TableSegment *>[]> table;
  std::unique_ptr<Layout> layouts;
  // All live leases retain State. Destroy idle backing before its counter.
  std::atomic<size_t> workspace_bytes{0};
  ReusableReadScratch read_scratch;
  ailego::BudgetedVector<std::unique_ptr<WorkspaceBuffer>> reserved;
  std::vector<std::unique_ptr<PostingWorkspace>> views;
  // Bounded, precharged descriptors. The slot is held only during read();
  // returned MemoryBlocks independently retain reader leases and page pins.
  std::vector<std::unique_ptr<ReadSlot>> read_slots;
  std::mutex table_mutex, wait_mutex;
  std::condition_variable changed, loaded;
  std::mutex load_mutex;
  bool registered{false}, adaptive{false};
  ailego::version_t version{0};
  Range *victims{nullptr};
  size_t victim_index{0};
  std::atomic<size_t> cache_bytes{0}, table_metadata{0};
  std::atomic<uint64_t> hits{0}, misses{0}, fills{0}, replacements{0};
  std::atomic<uint64_t> io_calls{0}, io_bytes{0}, copied{0}, workspace_waits{0};
  std::atomic<uint64_t> trims{0};
  std::atomic<bool> prefetch_enabled{true};
  std::atomic<uint64_t> prefetch_submitted{0}, prefetch_consumed{0},
      prefetch_failed{0};
  std::atomic<uint64_t> prefetch_wait_ns{0}, prefetch_peak_requests{0},
      prefetch_peak_bytes{0};
  std::atomic<uint64_t> backing_reuses{0}, backing_reuse_scans{0};
  std::atomic<size_t> prefetch_pending_requests{0}, prefetch_pending_bytes{0};
  std::atomic<uint64_t> prefetch_read_bytes{0}, prefetch_submit_batches{0};
#if defined(__linux__) && !defined(__ANDROID__)
  std::atomic<uint64_t> next_prefetch_requester{1};
  std::unique_ptr<ReadAhead> read_ahead;
#endif
};

class ChunkReadStorage::ReadSegment final : public ChunkReadSegment,
                                            public IndexScanWindows {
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
  bool prefetch_enabled() const override {
#if defined(__linux__) && !defined(__ANDROID__)
    return layout_ && state_->read_ahead && state_->prefetch_enabled.load();
#else
    return false;
#endif
  }
  void submit_prefetch(PostingWindow &window) override {
#if defined(__linux__) && !defined(__ANDROID__)
    if (window.prepared) state_->read_ahead->submit(window);
#else
    (void)window;
#endif
  }
  void release_prefetch(uint64_t requester = 0) override {
#if defined(__linux__) && !defined(__ANDROID__)
    if (state_->read_ahead &&
        state_->prefetch_pending_requests.load(std::memory_order_acquire))
      state_->read_ahead->release_prefetch(requester ? requester
                                                     : prefetch_requester_);
#else
    (void)requester;
#endif
  }
  void prefetch(size_t offset, size_t len, CachePriority priority) override {
    (void)try_prefetch(offset, len, priority);
  }
  bool try_prefetch(size_t offset, size_t len, CachePriority priority,
                    PostingWindow *window = nullptr) override {
    if (offset > size_ || len > size_ - offset) return false;
#if defined(__linux__) && !defined(__ANDROID__)
    if (prefetch_enabled())
      return state_->read_ahead->hint(offset_ + offset, len, layout_,
                                      priority != CachePriority::kLow,
                                      prefetch_requester_, window);
#else
    (void)offset;
    (void)len;
    (void)priority;
    (void)window;
#endif
    return true;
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
    auto layout = std::make_unique<State::Layout>(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
      layout->entries[i].offset = offset_ + chunks[i].offset;
      layout->entries[i].bytes = chunks[i].size;
      layout->entries[i].filter_readmission = true;
      const size_t prefix = layout->entries[i].offset % state_->io_alignment;
      const size_t allocation =
          state_->cache_capacity(AlignPage(prefix + chunks[i].size));
      layout->entries[i].allocation_bytes = allocation;
      layout->add_reuse_entry(i, State::reuse_class(allocation));
      // Registered adaptive chunks reuse charged backing at every size. A
      // first-revisit transient returns its mapping to the generic idle pool,
      // where pressure may unmap it before another same-sized read arrives.
      // Metadata pages retain their ordinary admission policy.
      if (state_->adaptive) layout->entries[i].filter_readmission = false;
    }
    std::lock_guard<std::mutex> lock(state_->table_mutex);
    const size_t charged = layout->charge.bytes;
    auto *published = layout.get();
    state_->add_range(layout->range, layout->entries.get(), layout->size);
    layout->next = std::move(state_->layouts);
    state_->layouts = std::move(layout);
    state_->table_metadata.fetch_add(charged);
    layout_ = published;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  int open_posting(size_t offset, size_t len, size_t block_bytes,
                   size_t batch_blocks, PostingScan &scan,
                   const PostingWindow *window) override try {
    scan = {};
    if (!layout_ || !len || !block_bytes || !batch_blocks || offset > size_ ||
        len > size_ - offset)
      return IndexError_InvalidArgument;
    auto *item = layout_->find(offset_ + offset);
    if (!item || item->offset != offset_ + offset || item->bytes != len)
      return IndexError_InvalidFormat;
    scan.blocks_per_batch = batch_blocks;
    chunk_read_error = IndexError_NoMemory;
    if (read_impl(offset, scan.whole, len, item, window) == len) return 0;
    if (chunk_read_error != IndexError_NoMemory) return chunk_read_error;

    // An optional whole-chain miss must never wait for a chain-sized
    // mandatory allocation. Only the smallest scoring unit can wait.
    const auto page = ailego::MemoryHelper::PageSize();
    size_t n = std::min(
        batch_blocks, std::max(size_t{1}, state_->stream_bytes / block_bytes));
    auto request = [&](size_t count) {
      return (count > len / block_bytes ? len : count * block_bytes) + 2 * page;
    };
    if (block_bytes > (1UL << 30)) return IndexError_InvalidFormat;
    auto *view = state_->acquire_posting(request(n));
    if (!view) return IndexError_NoMemory;
    ScatterBlock holder;
    auto owner = state_->lease(holder, view);
    // A pinned local cache or size-class padding can prevent admission even
    // when the exact aligned range fits. Borrow only spare space, using the
    // same execution view as the streaming fallback.
    auto &pool = Pool::get_instance();
    if (state_->adaptive && len <= (1UL << 30) &&
        pool.can_reuse_cache_backing()) {
      const size_t prefix = item->offset % state_->io_alignment;
      const size_t need = prefix + len;
      const size_t bytes = AlignPage(need);
      if (bytes <= state_->cache_limit &&
          (view->capacity.load(std::memory_order_relaxed) >= bytes ||
           !pool.cache_allocation_shortfall(bytes)) &&
          state_->ensure_workspace(*view, bytes, /*required=*/false)) {
        auto *data = view->workspace->data;
        const size_t requested = state_->io_alignment == 1 ? need : bytes;
        if (!state_->read_data(item->offset - prefix, requested, data, need))
          return IndexError_ReadData;
        owner->retain();
        scan.whole =
            MemoryBlock::MakeReusedScratch(data + prefix, owner, false);
        return 0;
      }
    }
    scan.workspace = std::move(owner);
    while (!state_->ensure_workspace(*view, request(n), n == 1)) {
      if (n == 1) {
        scan.workspace.reset();
        return IndexError_NoMemory;
      }
      n /= 2;
    }
    scan.blocks_per_batch = n;
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int read_stream(const PostingScan &scan, size_t offset, size_t bytes,
                  ScatterBlock &out) override try {
    out.reset();
    if (!scan.workspace || scan.workspace.use_count() != 1 || offset > size_ ||
        bytes > size_ - offset || !bytes)
      return IndexError_InvalidArgument;
    auto *lease = dynamic_cast<State::Lease *>(scan.workspace.get());
    if (!lease || !lease->view || lease->owner.get() != state_.get())
      return IndexError_InvalidArgument;
    auto &workspace = *lease->view->workspace;
    const size_t pos = offset_ + offset, prefix = pos % state_->io_alignment;
    const size_t need = prefix + bytes;
    const size_t requested = state_->io_alignment == 1 ? need : AlignPage(need);
    if (requested > workspace.bytes ||
        !state_->read_data(pos - prefix, requested, workspace.data, need))
      return IndexError_ReadData;
    out.spans.push_back({workspace.data + prefix, bytes});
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
                   State::Entry *posting,
                   const PostingWindow *window = nullptr) {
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
    if (posting) {
      auto *item = state_->cached(posting, layout_, false, window);
      if (!item) return 0;
      block.lease = state_->lease(block, nullptr, item);
    } else {
      got = read_scatter(offset, block, len);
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
    if (posting) return publish(posting->data.load(std::memory_order_relaxed));
    if (block.spans.size() == 1)
      return publish(const_cast<uint8_t *>(block.spans.front().data));
    const size_t prefix = (offset_ + offset) % state_->io_alignment;
    uint8_t *destination;
    try {
      destination = state_->read_buffer(*owner, got + prefix) + prefix;
    } catch (const std::bad_alloc &) {
      chunk_read_error = IndexError_NoMemory;
      return 0;
    }
    size_t copied = 0;
    for (const auto &span : block.spans) {
      std::memmove(destination + copied, span.data, span.size);
      copied += span.size;
    }
    state_->copied.fetch_add(got, std::memory_order_relaxed);
    return publish(destination);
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
    auto clone = std::make_shared<ReadSegment>(*this);
#if defined(__linux__) && !defined(__ANDROID__)
    clone->prefetch_requester_ = next_prefetch_requester();
#endif
    return clone;
  }

 private:
#if defined(__linux__) && !defined(__ANDROID__)
  uint64_t next_prefetch_requester() const {
    return state_->next_prefetch_requester.fetch_add(1,
                                                     std::memory_order_relaxed);
  }
#endif
  size_t read_scatter_block(size_t offset, ScatterBlock &out, size_t len) const
      try {
    chunk_read_error = IndexError_ReadData;
    if (offset > capacity()) {
      out.reset();
      return 0;
    }
    return state_->scatter(offset_ + offset, std::min(len, capacity() - offset),
                           out, layout_, scan_windows_);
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
#if defined(__linux__) && !defined(__ANDROID__)
  uint64_t prefetch_requester_{next_prefetch_requester()};
#endif
};

ChunkReadStorage::ChunkReadStorage()
    : chunk_bytes_(ailego::MemoryHelper::PageSize()) {}
ChunkReadStorage::~ChunkReadStorage() = default;
int ChunkReadStorage::init(const ailego::Params &params) {
  params.get(CHUNK_READ_STORAGE_CHUNK_BYTES, &chunk_bytes_);
  params.get(CHUNK_READ_STORAGE_CACHE_BYTES, &cache_bytes_);
  params.get(CHUNK_READ_STORAGE_MAX_READ_BYTES, &max_read_bytes_);
  params.get(CHUNK_READ_STORAGE_WORKSPACE_COUNT, &workspace_count_);
  params.get(CHUNK_READ_STORAGE_WAIT_MS, &wait_ms_);
  params.get(CHUNK_READ_STORAGE_DIRECT_IO, &direct_io_);
  params.get(CHUNK_READ_STORAGE_ADAPTIVE, &adaptive_);
  params.get(CHUNK_READ_STORAGE_PREFETCH_DEPTH, &prefetch_depth_);
  params.get(CHUNK_READ_STORAGE_PREFETCH_BYTES, &prefetch_bytes_);
  params.get(BUFFER_READ_STORAGE_HEADER_OFFSET, &header_offset_);
  params.get(BUFFER_READ_STORAGE_FOOTER_OFFSET, &footer_offset_);
  params.get(BUFFER_READ_STORAGE_CHECKSUM_VALIDATION, &checksum_);
  const size_t page = ailego::MemoryHelper::PageSize();
  if (!chunk_bytes_) chunk_bytes_ = page;
  if (chunk_bytes_ < page || chunk_bytes_ % page ||
      (chunk_bytes_ & (chunk_bytes_ - 1)) || workspace_count_ == 0 ||
      workspace_count_ > 1024 || max_read_bytes_ == 0 ||
      max_read_bytes_ > (1UL << 30) || chunk_bytes_ > (64UL << 20) ||
      wait_ms_ > 60000 || prefetch_depth_ > 64 ||
      prefetch_bytes_ > (768UL << 20))
    return IndexError_InvalidArgument;
  return 0;
}
int ChunkReadStorage::open(const std::string &path, bool) {
  try {
    auto candidate = std::make_shared<State>();
    if (!candidate->initialize(
            path, chunk_bytes_, cache_bytes_, max_read_bytes_, workspace_count_,
            wait_ms_, direct_io_, adaptive_, prefetch_depth_, prefetch_bytes_))
      return IndexError_OpenFile;
    size_t end = 0;
    if (!ResolveOffset(candidate->file_size, header_offset_, false,
                       &candidate->index_offset) ||
        !ResolveOffset(candidate->file_size, footer_offset_, true, &end) ||
        candidate->index_offset >= end)
      return IndexError_InvalidArgument;
    const size_t container_size = end - candidate->index_offset;
    State::PostingWorkspace view;
    bool metadata_no_memory = false;
    auto read = [&](size_t offset, const void **data, size_t length) {
      if (offset > container_size || length > container_size - offset)
        return size_t{0};
      if (!candidate->ensure_workspace(view, length)) {
        metadata_no_memory = true;
        return size_t{0};
      }
      *data = view.workspace->data;
      return candidate->meta_file.read(
          static_cast<ssize_t>(candidate->index_offset + offset),
          view.workspace->data, length);
    };
    IndexUnpacker unpacker;
    if (!unpacker.unpack(read, container_size, checksum_))
      return metadata_no_memory ? IndexError_NoMemory : IndexError_UnpackIndex;
    candidate->release_buffer(view.workspace);
    size_t estimated = 0;
    for (const auto &item : unpacker.segments()) {
      const auto &meta = item.second;
      if (meta.data_offset() > container_size ||
          meta.data_size() > container_size - meta.data_offset() ||
          meta.padding_size() >
              container_size - meta.data_offset() - meta.data_size())
        return IndexError_InvalidLength;
      estimated += 512 + item.first.size();
      if (estimated > kMetadataReserve) return IndexError_NoMemory;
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
  return MemoryBlock::MBT_SHARED_SCRATCH;
}
std::string ChunkReadStorage::file_path() const {
  return state_ ? state_->path : std::string{};
}
void ChunkReadStorage::enable_prefetch(bool enabled) {
  if (state_) state_->prefetch_enabled.store(enabled);
}
ChunkReadStorage::Stats ChunkReadStorage::stats() const {
  Stats result;
  if (!state_) return result;
  auto &s = *state_;
  result.cache_hits = s.hits.load();
  result.cache_misses = s.misses.load();
  result.fills = s.fills.load();
  result.replacements = s.replacements.load();
  result.io_calls = s.io_calls.load();
  result.io_bytes = s.io_bytes.load();
  result.copied_bytes = s.copied.load();
  result.workspace_waits = s.workspace_waits.load();
  result.trims = s.trims.load();
  result.cache_bytes = s.cache_bytes.load();
  result.workspace_bytes = s.workspace_bytes.load();
  result.metadata_bytes = s.metadata_charge + s.table_metadata.load();
  result.prefetch_submitted = s.prefetch_submitted.load();
  result.prefetch_consumed = s.prefetch_consumed.load();
  result.prefetch_failed = s.prefetch_failed.load();
  result.prefetch_wait_ns = s.prefetch_wait_ns.load();
  result.prefetch_peak_requests = s.prefetch_peak_requests.load();
  result.prefetch_peak_bytes = s.prefetch_peak_bytes.load();
  result.prefetch_pending_requests = s.prefetch_pending_requests.load();
  result.prefetch_pending_bytes = s.prefetch_pending_bytes.load();
  result.prefetch_read_bytes = s.prefetch_read_bytes.load();
  result.prefetch_submit_batches = s.prefetch_submit_batches.load();
  result.backing_reuses = s.backing_reuses.load();
  result.backing_reuse_scans = s.backing_reuse_scans.load();
#if defined(__linux__) && !defined(__ANDROID__)
  if (s.read_ahead) {
    result.prefetch_depth = s.read_ahead->depth;
    result.prefetch_limit_bytes = s.read_ahead->byte_limit;
    result.metadata_bytes +=
        s.read_ahead->charge->bytes +
        (s.read_ahead->ring_charge ? s.read_ahead->ring_charge->bytes : 0);
  }
#endif
  return result;
}
INDEX_FACTORY_REGISTER_STORAGE(ChunkReadStorage);
}  // namespace core
}  // namespace zvec
