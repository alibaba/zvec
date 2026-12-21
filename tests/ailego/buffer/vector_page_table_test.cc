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

// Tests for the buffer-pool optimizations:
//   1. CLOCK second-chance eviction (access-aware, data-correct under pressure)
//   2. Background evictor (proactive reclaim down to the low watermark)
//   3. Sharded free-list correctness under concurrent access
//   4. Reclaimable 4 MiB-aligned slab allocation
//   5. Observability counters (hit / miss / evict / second_chance / stats)

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/buffer/external_cache.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include "pool_payload_budget.h"

#if defined(_MSC_VER)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#else
#include <sys/mman.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <unistd.h>
#endif

#if defined(__linux__) && !defined(__ANDROID__)
#include <unistd.h>
#include <ailego/io/libaio_loader.h>
#endif

namespace zvec::ailego {
#if defined(__linux__) && !defined(__ANDROID__)
struct VecBufferPoolAioTestPeer {
  static bool load(VecBufferPool &pool, const block_id_t *pages, size_t count) {
    // Exercise libaio even on hosts that normally select io_uring.
    pool.aio_enabled_ = true;
    pool.io_backend_type_ = IOBackendType::kLibAio;
    return pool.load_pages_aio(pages, count, VecBufferPool::kLowPriority);
  }
};
#endif

struct VecBufferPoolTestPeer {
  static int swap_fd(VecBufferPool &pool, int next_fd) {
    int prev = pool.fd_;
    pool.fd_ = next_fd;
    return prev;
  }
  static int writeback_error(const VecBufferPool &pool) {
    return pool.writeback_error();
  }
  static char *acquire(VecBufferPool &pool, block_id_t page_id, int retry,
                       bool *allocation_failed) {
    return pool.acquire_buffer(page_id, retry, /*record_reuse=*/true,
                               allocation_failed);
  }
};

struct QueueResidentSampleTestPeer {
  static bool configure_rss_pressure(MemoryLimitPool &pool) {
    static constexpr size_t kLimit = 64UL << 20;
    // Every sample includes the initial pool metadata. Keep newly allocated
    // pages and slab headers charged against the remaining eight pages.
    static std::atomic<size_t> owned{0};
    owned.store(pool.committed());
    return pool.process_rss_.configure(
        kLimit, nullptr, nullptr, 0, +[]() -> ProcessRssBudget::ResidentSample {
          return {kLimit - 8 * kVectorPageSize, owned.load()};
        });
  }
  static void refresh_rss(MemoryLimitPool &pool) {
    pool.process_rss_.refresh(true);
  }
  static void stop_background() {
    MemoryLimitPool::get_instance().stop_background_evictor();
  }
  static auto hold_page_capacity(MemoryLimitPool &pool) {
    // Model a competing request reserving all remaining page headroom.
    // wait_for_available counts the wait before taking capacity_mutex_.
    // Restore headroom before unlocking so the timed wait cannot expire
    // while the test thread is descheduled.
    std::unique_lock<std::mutex> lock(pool.capacity_mutex_);
    const size_t bytes = pool.available();
    pool.native_waiting_bytes_.fetch_add(bytes);
    return ScopeGuard::Make([&pool, bytes, lock = std::move(lock)] {
      pool.native_waiting_bytes_.fetch_sub(bytes);
    });
  }
  static bool init_background_pool(size_t bytes) {
    auto &pool = MemoryLimitPool::get_instance();
    std::promise<bool> prepared;
    auto ready = prepared.get_future();
    std::promise<void> start;
    // Warm the actual maintenance thread while the pool is disabled. A
    // temporary producer cannot prepay this thread's hash-table growth.
    std::thread worker([&pool, prepared = std::move(prepared),
                        go = start.get_future()]() mutable {
      auto &queue = BlockEvictionQueue::get_instance();
      bool ok = true;
      for (size_t i = 0; i < BlockEvictionQueue::kQueueCount; ++i) {
        if (!queue.add_single_block({}, static_cast<int>(i))) ok = false;
      }
      prepared.set_value(ok);
      go.wait();
      pool.background_evict_loop();
    });
    // init() includes all warmed queue metadata in the native budget. Replace
    // its idle worker before any page owner is created, preserving this
    // prepared thread's producer identities for the real reclaim loop.
    const bool ok =
        ready.get() && PoolPayloadBudget::get_instance().init(bytes) == 0;
    pool.stop_background_evictor();
    pool.bg_running_.store(ok);
    pool.bg_thread_ = std::move(worker);
    start.set_value();
    return ok;
  }
};
}  // namespace zvec::ailego

using namespace zvec::ailego;

namespace zvec::ailego {

struct VectorPageTableTestPeer {
  static void evict_loaded(VectorPageTable &table) {
    table.force_evict_all_loaded(/*discard_dirty=*/false);
  }

  // Model clean-only reclaim's transition before it checks for a concurrent
  // rewrite, without sleeps or changing production thread scheduling.
  static bool begin_clean_reclaim(VectorPageTable &table, block_id_t id) {
    int released = 0;
    return table.entry_at(id).ref_count.compare_exchange_strong(
        released, VectorPageTable::kEvictingRefCount);
  }

  static void abort_clean_reclaim(VectorPageTable &table, block_id_t id) {
    table.entry_at(id).ref_count.store(0, std::memory_order_release);
  }

  // Model a release thread descheduled between decrementing ref_count to 0 and
  // entering the fallback requeue path.
  static int drop_pin_only(VectorPageTable &table, block_id_t id) {
    return table.entry_at(id).ref_count.fetch_sub(1, std::memory_order_seq_cst);
  }

  static bool resume_fallback_requeue(VectorPageTable &table, block_id_t id,
                                      bool from_recovery) {
    bool recovery_needed = false;
    return table.try_requeue_released_block(
        id, from_recovery ? &recovery_needed : nullptr);
  }

  static int ref_count(const VectorPageTable &table, block_id_t id) {
    return table.entry_at(id).ref_count.load(std::memory_order_acquire);
  }

  static int unloaded_ref_count() {
    return VectorPageTable::kUnloadedRefCount;
  }

  static bool in_evict_queue(const VectorPageTable &table, block_id_t id) {
    return table.entry_at(id).in_evict_queue.load(std::memory_order_acquire);
  }

  static bool eviction_recovery_needed(const VectorPageTable &table) {
    return table.eviction_recovery_needed_.load(std::memory_order_acquire);
  }
};

// Model a waiter descheduled between joining a load and consuming its result.
// This makes eviction-before-wakeup deterministic, without sleeps or changing
// production thread scheduling. The normal single-flight test covers cv wait.
struct ExternalCacheTestPeer {
  template <typename Cache>
  static auto register_waiter(Cache &cache, size_t key) {
    std::unique_lock<std::shared_mutex> lock(cache.mutex_);
    auto &entry = cache.table_.at(key);
    assert(entry.loading);
    ++entry.load_state->waiters;
    return entry.load_state;
  }

  template <typename Cache, typename State>
  static auto finish_waiting(Cache &cache, size_t key, const State &state) {
    std::unique_lock<std::shared_mutex> lock(cache.mutex_);
    return cache.finish_waiting(key, state, lock);
  }

  template <typename Cache>
  static size_t loader_slot_waiters(Cache &cache) {
    std::shared_lock<std::shared_mutex> lock(cache.mutex_);
    return cache.loader_slot_waiters_;
  }
};

}  // namespace zvec::ailego

namespace {

// Create a backing file of `num_pages` pages, page p filled with byte (p &
// 0xff) so page content can be verified after arbitrary eviction/reload.
std::string MakeBackingFile(size_t num_pages) {
  static std::atomic<uint64_t> seq{0};
  const size_t ps = kVectorPageSize;
  std::string path = "vpt_test_" + std::to_string(seq.fetch_add(1)) + ".bin";
  std::remove(path.c_str());
  FILE *f = std::fopen(path.c_str(), "wb");
  EXPECT_NE(f, nullptr);
  std::vector<char> page(ps);
  for (size_t p = 0; p < num_pages; ++p) {
    std::memset(page.data(), static_cast<int>(p & 0xff), ps);
    EXPECT_EQ(std::fwrite(page.data(), 1, ps, f), ps);
  }
  std::fclose(f);
  return path;
}

// Verify that a page-sized buffer holds the expected fill byte.
void ExpectPageContent(const char *buf, size_t page_id) {
  const size_t ps = kVectorPageSize;
  char expected = static_cast<char>(page_id & 0xff);
  ASSERT_EQ(buf[0], expected) << "page " << page_id << " head mismatch";
  ASSERT_EQ(buf[ps - 1], expected) << "page " << page_id << " tail mismatch";
}


class BufferPoolTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Stop the previous test's reclaimer even when the next test uses the
    // same budget. Bounded recycling can leave stale queue entries behind.
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(0));
    auto &queue = BlockEvictionQueue::get_instance();
    BlockEvictionQueue::BlockType stale;
    while (queue.evict_single_block(stale)) {
    }
    queue.cleanup_dead_entries(std::numeric_limits<size_t>::max());
  }

  void init_pool(size_t capacity_pages) {
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                     capacity_pages * kVectorPageSize +
                     slab_headers_for_pages(capacity_pages)));
  }
  static size_t slab_headers_for_pages(size_t capacity_pages) {
    const size_t pages_per_slab =
        PoolPayloadBudget::slab_size() / kVectorPageSize - 1;
    return ((capacity_pages + pages_per_slab - 1) / pages_per_slab) *
           kVectorPageSize;
  }
  void init_vec_pool(size_t capacity_pages, size_t file_pages,
                     bool writable = false, size_t workspace_metadata = 0) {
    size_t metadata =
        VecBufferPool::metadata_bytes_for_page_count(file_pages, writable);
#if defined(__linux__) && !defined(__ANDROID__)
    if (writable && current_io_backend_type() == IOBackendType::kIoUring)
      metadata += VecBufferPool::kWritebackBatchPages * kVectorPageSize;
#endif
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                     capacity_pages * kVectorPageSize +
                     slab_headers_for_pages(capacity_pages) + metadata +
                     workspace_metadata));
  }
  void init_background_vec_pool(size_t capacity_pages, size_t file_pages) {
    ASSERT_TRUE(QueueResidentSampleTestPeer::init_background_pool(
        capacity_pages * kVectorPageSize + kVectorPageSize +
        VecBufferPool::metadata_bytes_for_page_count(file_pages, false)));
  }
  void init_table_pool(size_t capacity_pages, size_t entry_num) {
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                     capacity_pages * kVectorPageSize +
                     slab_headers_for_pages(capacity_pages) +
                     VectorPageTable::metadata_bytes_for_entries(entry_num)));
  }
  void TearDown() override {
    for (const auto &p : files_) std::remove(p.c_str());
    files_.clear();
  }
  std::string new_file(size_t num_pages) {
    files_.push_back(MakeBackingFile(num_pages));
    return files_.back();
  }
  std::vector<std::string> files_;
};

struct SizedCachePayload {
  std::shared_ptr<std::vector<char>> data;
};

struct SizedCacheLoader {
  using Value = std::shared_ptr<std::vector<char>>;

  bool load(size_t bytes, SizedCachePayload &payload, size_t &size) {
    payload.data = std::make_shared<std::vector<char>>(bytes);
    size = bytes;
    return true;
  }

  Value value(const SizedCachePayload &payload) const {
    return payload.data;
  }

  void clear(SizedCachePayload &payload) const {
    payload.data.reset();
  }
};

using SizedExternalCache =
    ExternalCache<size_t, SizedCachePayload, SizedCacheLoader,
                  std::hash<size_t>, std::equal_to<size_t>>;

struct EmptyValueLoader {
  using Value = std::shared_ptr<std::vector<char>>;

  bool load(size_t bytes, SizedCachePayload &payload, size_t &size) {
    payload.data = std::make_shared<std::vector<char>>(bytes);
    size = bytes;
    return true;
  }

  Value value(const SizedCachePayload &) const {
    return nullptr;
  }

  void clear(SizedCachePayload &payload) const {
    payload.data.reset();
  }
};

using EmptyValueExternalCache =
    ExternalCache<size_t, SizedCachePayload, EmptyValueLoader,
                  std::hash<size_t>, std::equal_to<size_t>>;

struct BlockingLoadState {
  std::atomic<size_t> load_calls{0};
  std::atomic<size_t> load_metadata{0};
  std::atomic<size_t> active_loads{0};
  std::atomic<size_t> max_active_loads{0};
  std::atomic<bool> finish{false};
};

struct BlockingLoader {
  using Value = std::shared_ptr<std::vector<char>>;

  bool load(size_t bytes, SizedCachePayload &payload, size_t &size) {
    state->load_metadata.store(
        PoolPayloadBudget::get_instance().metadata_used(),
        std::memory_order_relaxed);
    state->load_calls.fetch_add(1, std::memory_order_release);
    const size_t active =
        state->active_loads.fetch_add(1, std::memory_order_acq_rel) + 1;
    size_t observed = state->max_active_loads.load(std::memory_order_relaxed);
    while (observed < active &&
           !state->max_active_loads.compare_exchange_weak(
               observed, active, std::memory_order_relaxed)) {
    }
    while (!state->finish.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    payload.data = std::make_shared<std::vector<char>>(bytes);
    size = bytes;
    state->active_loads.fetch_sub(1, std::memory_order_release);
    return true;
  }

  Value value(const SizedCachePayload &payload) const {
    return payload.data;
  }

  void clear(SizedCachePayload &payload) const {
    payload.data.reset();
  }

  std::shared_ptr<BlockingLoadState> state;
};

using BlockingExternalCache =
    ExternalCache<size_t, SizedCachePayload, BlockingLoader, std::hash<size_t>,
                  std::equal_to<size_t>>;

struct ThrowingCachePayload {
  ThrowingCachePayload() {
    const size_t current = ++construction_count;
    if (throw_on_construction != 0 && current == throw_on_construction) {
      throw std::runtime_error("injected payload construction failure");
    }
  }

  std::shared_ptr<std::vector<char>> data;
  static size_t construction_count;
  static size_t throw_on_construction;
};

size_t ThrowingCachePayload::construction_count = 0;
size_t ThrowingCachePayload::throw_on_construction = 0;

struct ThrowingCacheLoader {
  using Value = std::shared_ptr<std::vector<char>>;

  bool load(size_t bytes, ThrowingCachePayload &payload, size_t &size) {
    payload.data = std::make_shared<std::vector<char>>(bytes);
    size = bytes;
    return true;
  }

  Value value(const ThrowingCachePayload &payload) const {
    return payload.data;
  }

  void clear(ThrowingCachePayload &payload) const {
    payload.data.reset();
  }
};

using ThrowingExternalCache =
    ExternalCache<size_t, ThrowingCachePayload, ThrowingCacheLoader,
                  std::hash<size_t>, std::equal_to<size_t>>;

class AlwaysDeadOwner : public EvictableBlockOwner {
 public:
  AlwaysDeadOwner() {
    BlockEvictionQueue::get_instance().set_valid(this);
  }

  ~AlwaysDeadOwner() override {
    BlockEvictionQueue::get_instance().set_invalid(this);
  }

  bool is_dead_block(eviction_key_t, version_t) override {
    ++dead_checks;
    return true;
  }

  bool evict_block(eviction_key_t) override {
    return false;
  }

  size_t dead_checks{0};
};

version_t FindLiveVersion(SizedExternalCache &cache, eviction_key_t owner_key) {
  constexpr version_t kMaxProbe = 1UL << 20;
  for (version_t version = 1; version < kMaxProbe; ++version) {
    if (!cache.is_dead_block(owner_key, version)) {
      return version;
    }
  }
  return 0;
}

}  // namespace

TEST_F(BufferPoolTest, HeapAllocatedOwnersPreserveCacheLineAlignment) {
  auto table = std::make_unique<VectorPageTable>();
  auto shared_table = std::make_shared<VectorPageTable>();
  EXPECT_EQ(0U,
            reinterpret_cast<uintptr_t>(table.get()) % AILEGO_CACHE_LINE_SIZE);
  EXPECT_EQ(0U, reinterpret_cast<uintptr_t>(shared_table.get()) %
                    AILEGO_CACHE_LINE_SIZE);
  EXPECT_EQ(0U, reinterpret_cast<uintptr_t>(&MemoryLimitPool::get_instance()) %
                    AILEGO_CACHE_LINE_SIZE);
}

TEST_F(BufferPoolTest, AdmissionControlRejectsFirstColdMissAfterPressure) {
  init_vec_pool(/*capacity_pages=*/1, /*file_pages=*/4);
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);

  // Fill-before-pressure remains unchanged.
  EXPECT_TRUE(pool.should_admit_page(1));
  EXPECT_EQ(pool.stats().admission_rejected, 0u);

  char *page = pool.acquire_buffer(0, 10);
  ASSERT_NE(page, nullptr);

  EXPECT_FALSE(pool.should_admit_page(1));
  EXPECT_TRUE(pool.should_admit_page(1));
  EXPECT_FALSE(pool.is_page_resident(1));
  pool.page_table_.release_block(0);

  const auto stats = pool.stats();
  EXPECT_EQ(stats.admission_rejected, 1u);
  EXPECT_EQ(stats.admission_admitted, 1u);
}

TEST_F(BufferPoolTest, BulkReadDoesNotAdmitFirstTouchScanUnderPressure) {
  constexpr size_t kFilePages = 5;
  init_vec_pool(/*capacity_pages=*/1, /*file_pages=*/kFilePages);
  std::string file = new_file(kFilePages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  // Hold the only cache page so the four-page range takes the bulk cold-read
  // path while the pool is under pressure.
  char *pinned = pool.acquire_buffer(/*block_id=*/0, 10);
  ASSERT_NE(nullptr, pinned);
  auto release_pin = ScopeGuard::Make(
      [&pool] { pool.page_table_.release_block(/*block_id=*/0); });

  // This test supplies its own destination: align it for Linux O_DIRECT so
  // reading does not require a second, budgeted page while the only cache
  // page is pinned. Scope guards also release both resources on ASSERT exit.
  const size_t bytes = 4 * kVectorPageSize;
  char *data = static_cast<char *>(File::MemoryMap(bytes, 0));
  ASSERT_NE(nullptr, data);
  auto unmap = ScopeGuard::Make([&] { File::MemoryUnmap(data, bytes); });
  ASSERT_TRUE(handle.read_range(kVectorPageSize, bytes, data));
  for (size_t page = 1; page < kFilePages; ++page) {
    ExpectPageContent(data + (page - 1) * kVectorPageSize, page);
    EXPECT_FALSE(pool.is_page_resident(page));
  }

  const auto stats = pool.stats();
  EXPECT_EQ(4u, stats.admission_rejected);
}

TEST_F(BufferPoolTest, WritableBypassPreservesDirtyPagesWithoutAdmission) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2, /*writable=*/true,
                sizeof(MemoryLimitPool::WorkspaceBuffer));
  VecBufferPool pool(new_file(/*num_pages=*/2), /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  char *page = pool.acquire_buffer(0, 0);
  ASSERT_NE(nullptr, page);

  // Pin the dirty page and leave one page for admitted O_DIRECT scratch. The
  // second page must bypass admission without losing the first page's bytes.
  const std::string changed(64, 'X');
  EXPECT_EQ(0, pool.write_range(kVectorPageSize - changed.size(),
                                changed.size(), changed.data()));
  std::array<char, 128> result{};
  const auto before = pool.stats();
  EXPECT_TRUE(pool.read_range_bypass(kVectorPageSize - changed.size(),
                                     result.size(), result.data()));
  EXPECT_EQ(changed, std::string(result.data(), changed.size()));
  EXPECT_EQ(std::string(64, '\1'), std::string(result.data() + 64, 64));
  EXPECT_FALSE(pool.is_page_resident(1));
  EXPECT_EQ(1u, pool.stats().bypass_io_requests - before.bypass_io_requests);
  EXPECT_EQ(64u, pool.stats().bypass_bytes - before.bypass_bytes);
  EXPECT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(1));
  EXPECT_TRUE(pool.page_table_.cancel_block_load(1));
  pool.page_table_.release_block(0);
}

TEST_F(BufferPoolTest, OversizedScanRequiresReuseBeforeAdmittingPages) {
  constexpr size_t kBudget = 256UL << 20;
  auto &memory = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory.init(kBudget));
  const std::string path = new_file(5);
  File file;
  ASSERT_TRUE(file.open(path.c_str(), /*rdonly=*/false, /*direct=*/false));
  ASSERT_TRUE(file.truncate(MemoryLimitPool::get_instance().capacity() +
                            kVectorPageSize));
  file.close();

  VecBufferPool pool(path, /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  ASSERT_FALSE(MemoryLimitPool::get_instance().under_cache_pressure());
  auto handle = pool.get_handle();
  std::vector<char> short_read(2 * kVectorPageSize);
  std::vector<char> bulk_read(4 * kVectorPageSize);
  for (size_t pass = 0; pass < 3; ++pass) {
    ASSERT_TRUE(handle.read_range(kVectorPageSize, short_read.size(),
                                  short_read.data()));
    ASSERT_TRUE(handle.read_range(8 * kVectorPageSize, bulk_read.size(),
                                  bulk_read.data()));
    ExpectPageContent(short_read.data(), 1);
    ExpectPageContent(short_read.data() + kVectorPageSize, 2);
    EXPECT_TRUE(std::all_of(bulk_read.begin(), bulk_read.end(),
                            [](char byte) { return byte == 0; }));
    EXPECT_EQ(pass == 2, pool.is_page_resident(1));
    EXPECT_EQ(pass == 2, pool.is_page_resident(8));
  }
}

TEST_F(BufferPoolTest, RequiredWriteUsesRssRoomWhileOptionalPinBypasses) {
  constexpr size_t kCapacityPages = 32;
  // The fixed RSS sample represents a writable pool without the optional
  // kernel ring, whose separately budgeted backing is absent from that sample.
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   kCapacityPages * kVectorPageSize +
                   slab_headers_for_pages(kCapacityPages) +
                   VecBufferPool::metadata_bytes_for_page_count(2, true)));
  QueueResidentSampleTestPeer::stop_background();
  VecBufferPool pool(new_file(2), /*writable=*/true);
  ASSERT_EQ(0, pool.init());

  auto &memory = MemoryLimitPool::get_instance();
  auto restore =
      ScopeGuard::Make([&] { memory.configure_process_rss_limit(0); });
  ASSERT_TRUE(QueueResidentSampleTestPeer::configure_rss_pressure(memory));
  ASSERT_TRUE(memory.under_process_rss_pressure());
  auto handle = pool.get_handle();
  size_t page_id = 0;
  char *optional = handle.get_single_page(kVectorPageSize, 1, page_id);
  if (optional) handle.release_one(page_id);
  EXPECT_EQ(nullptr, optional);
  char original = 0;
  ASSERT_TRUE(handle.read_range_bypass(kVectorPageSize, 1, &original));
  EXPECT_EQ(1, original);
  EXPECT_FALSE(pool.is_page_resident(1));

  // Exercise a sample boundary even when the test runs in one refresh period.
  QueueResidentSampleTestPeer::refresh_rss(memory);
  ASSERT_TRUE(memory.under_process_rss_pressure());
  ASSERT_EQ(0, pool.write_range(kVectorPageSize, 1, "w"));
  char result = 0;
  ASSERT_TRUE(handle.read_range_bypass(kVectorPageSize, 1, &result));
  EXPECT_EQ('w', result);
  EXPECT_EQ(0, pool.flush_all());
}

TEST_F(BufferPoolTest, RequiredPageRetriesAfterItsLastWait) {
  using namespace std::chrono_literals;
  init_vec_pool(/*capacity_pages=*/8, /*file_pages=*/1, /*writable=*/true);
  QueueResidentSampleTestPeer::stop_background();
  VecBufferPool pool(new_file(1), /*writable=*/true);
  ASSERT_EQ(0, pool.init());

  auto &memory = MemoryLimitPool::get_instance();
  const auto before = memory.stats();
  std::future<bool> required;
  {
    auto pressure = QueueResidentSampleTestPeer::hold_page_capacity(memory);
    required = std::async(std::launch::async, [&] {
      char *page = pool.acquire_buffer(0, /*retry=*/1);
      if (page) pool.get_handle().release_one(0);
      return page != nullptr;
    });
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (memory.stats().capacity_waits == before.capacity_waits &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    ASSERT_GT(memory.stats().capacity_waits, before.capacity_waits);
  }
  EXPECT_TRUE(required.get());
  const auto after = memory.stats();
  EXPECT_EQ(before.capacity_waits + 1, after.capacity_waits);
  EXPECT_EQ(before.capacity_wait_timeouts, after.capacity_wait_timeouts);
}

TEST_F(BufferPoolTest, WritableBypassJoinsConcurrentLoadBeforeReading) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/1, /*writable=*/true);
  VecBufferPool pool(new_file(/*num_pages=*/1), /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(0));
  char *page = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, page));
  std::memset(page, 'Y', kVectorPageSize);

  std::atomic<bool> started{false};
  char result = 0;
  bool read_ok = false;
  std::thread reader([&] {
    started.store(true, std::memory_order_release);
    read_ok = pool.read_range_bypass(0, 1, &result);
  });
  while (!started.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  EXPECT_NE(nullptr, pool.page_table_.publish_claimed_block(0, page, 0));
  pool.page_table_.mark_dirty(0);
  reader.join();
  EXPECT_TRUE(read_ok);
  EXPECT_EQ('Y', result);
  pool.page_table_.release_block(0);
}

TEST_F(BufferPoolTest, ShortReadDoesNotEvictHotPageOnFirstTouch) {
  constexpr size_t kFilePages = 3;
  constexpr size_t kCapacity = 256UL * 1024UL * 1024UL;
  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory_pool.init(kCapacity));
  // Isolate foreground admission from independent background eviction.
  QueueResidentSampleTestPeer::stop_background();
  std::string file = new_file(kFilePages);

  size_t charged_metadata = 0;
  {
    VecBufferPool pool(file, /*writable=*/false);
    ASSERT_EQ(pool.init(), 0);
    auto handle = pool.get_handle();

    const size_t reserve = memory_pool.page_admission_reserve();
    ASSERT_EQ(MemoryLimitPool::get_instance().capacity() / 16, reserve);
    ASSERT_LT(memory_pool.used() + kVectorPageSize, kCapacity - reserve);
    charged_metadata =
        kCapacity - reserve - memory_pool.used() - 2 * kVectorPageSize;
    ASSERT_TRUE(memory_pool.try_charge_metadata(charged_metadata));

    char *hot = pool.acquire_buffer(/*block_id=*/0, 10);
    ASSERT_NE(nullptr, hot);
    pool.page_table_.release_block(/*block_id=*/0);

    std::vector<char> data(2 * kVectorPageSize);
    ASSERT_TRUE(handle.read_range(kVectorPageSize, data.size(), data.data()));
    ExpectPageContent(data.data(), /*page=*/1);
    ExpectPageContent(data.data() + kVectorPageSize, /*page=*/2);

    EXPECT_TRUE(pool.is_page_resident(0));
    EXPECT_FALSE(pool.is_page_resident(1));
    EXPECT_FALSE(pool.is_page_resident(2));
    const auto stats = pool.stats();
    EXPECT_EQ(2u, stats.admission_rejected);
    EXPECT_EQ(2u, stats.bypass_reads);
  }
  memory_pool.release_metadata(charged_metadata);
}

TEST_F(BufferPoolTest, BypassRecheckRecognizesResidencyActivity) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2);
  std::string file = new_file(/*num_pages=*/2);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  EXPECT_FALSE(pool.should_join_cache_path(1));

  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(1));
  EXPECT_TRUE(pool.should_join_cache_path(1));
  ASSERT_TRUE(pool.page_table_.cancel_block_load(1));
  EXPECT_FALSE(pool.should_join_cache_path(1));

  char *page = pool.acquire_buffer(1, 10);
  ASSERT_NE(page, nullptr);
  EXPECT_TRUE(pool.should_join_cache_path(1));
  pool.page_table_.release_block(1);
}

TEST_F(BufferPoolTest, ResidentOnlyAcquirePreservesTransitionStates) {
  init_vec_pool(/*capacity_pages=*/1, /*file_pages=*/1);
  std::string file = new_file(/*num_pages=*/1);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);

  // The resident-only fast path must not claim or pin an unloaded page.
  EXPECT_EQ(nullptr, pool.try_acquire_buffer(/*page_id=*/0));
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(/*block_id=*/0));

  // Observing an in-flight page must leave ownership with the loader.
  EXPECT_EQ(nullptr, pool.try_acquire_buffer(/*page_id=*/0));
  EXPECT_EQ(VectorPageTable::LoadClaimResult::kLoading,
            pool.page_table_.try_claim_block_load(/*block_id=*/0));
  ASSERT_TRUE(pool.page_table_.cancel_block_load(/*block_id=*/0));

  char *loaded = pool.acquire_buffer(/*page_id=*/0, /*retry=*/10);
  ASSERT_NE(nullptr, loaded);
  char *resident = pool.try_acquire_buffer(/*page_id=*/0);
  EXPECT_EQ(loaded, resident);
  if (resident != nullptr) {
    pool.page_table_.release_block(/*block_id=*/0);
  }
  pool.page_table_.release_block(/*block_id=*/0);
}

// Reads remain correct across a working set larger than the cache.
TEST_F(BufferPoolTest, DataCorrectUnderEviction) {
  const size_t num_pages = 64;
  init_vec_pool(/*capacity_pages=*/16,
                /*file_pages=*/num_pages);  // 4x smaller than working set
  std::string file = new_file(num_pages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  std::vector<char> buf(kVectorPageSize);
  for (int iter = 0; iter < 3; ++iter) {
    for (size_t p = 0; p < num_pages; ++p) {
      ASSERT_TRUE(
          handle.read_range(p * kVectorPageSize, kVectorPageSize, buf.data()));
      ExpectPageContent(buf.data(), p);
    }
  }

  VecBufferPool::Stats s = pool.stats();
  EXPECT_GT(s.hit + s.miss, 0u);
  EXPECT_GT(s.miss, 0u);  // capacity < working set => guaranteed misses
}

// A page encountered by the evictor while pinned stays registered with the
// queue and becomes reclaimable after its final release.  This exercises the
// install-time queue registration used to keep release_block() free of the
// steady-state in_evict_queue CAS.
TEST_F(BufferPoolTest, PinnedEvictionBecomesReclaimableAfterRelease) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2);
  std::string file = new_file(/*num_pages=*/2);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  size_t page_id = 0;
  char *page = handle.get_single_page(/*file_offset=*/0, /*len=*/1, page_id);
  ASSERT_NE(page, nullptr);
  EXPECT_EQ(page_id, 0u);

  // The active pin prevents eviction, but the failed attempt must not make
  // the page depend on a release-side CAS to become eligible again.
  EXPECT_FALSE(pool.page_table_.evict_block(page_id));
  handle.release_one(page_id);
  EXPECT_TRUE(pool.page_table_.evict_block(page_id));
  EXPECT_FALSE(pool.page_table_.is_loaded(page_id));
  page = handle.get_single_page(0, 1, page_id);
  ASSERT_NE(nullptr, page);
  ExpectPageContent(page, 0);
  handle.release_one(page_id);
}

// A stale eviction item must not become valid again when a later page table
// reuses the same owner address. Version zero represents an entry issued by a
// different/legacy owner generation; the current resident page must survive.
TEST_F(BufferPoolTest, StaleOwnerGenerationIsDead) {
  init_table_pool(/*capacity_pages=*/2, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0),
            buffer);
  table.release_block(/*block_id=*/0);

  EXPECT_TRUE(table.is_dead_block(/*block_id=*/0, /*stale version=*/0));
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
}

TEST_F(BufferPoolTest, ForceEvictUnloadedPageDoesNotEnqueueDeadItem) {
  init_table_pool(/*capacity_pages=*/0, /*entry_num=*/1);
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));
  EXPECT_FALSE(table.force_evict_block(/*block_id=*/0));
  EXPECT_FALSE(queue.evict_single_block(item));
}

TEST_F(BufferPoolTest, ConcurrentInstallPublishesOneResidentBuffer) {
  constexpr size_t kThreadCount = 16;
  init_table_pool(/*capacity_pages=*/kThreadCount, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  std::array<char *, kThreadCount> input{};
  std::array<char *, kThreadCount> result{};
  for (char *&buffer : input) {
    ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
        kVectorPageSize, buffer));
    ASSERT_NE(nullptr, buffer);
  }

  std::atomic<size_t> ready{0};
  std::atomic<bool> start{false};
  std::vector<std::thread> workers;
  workers.reserve(kThreadCount);
  for (size_t i = 0; i < kThreadCount; ++i) {
    workers.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      result[i] = table.set_block_acquired(/*block_id=*/0, input[i],
                                           /*file_offset=*/0);
    });
  }
  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }

  ASSERT_NE(nullptr, result[0]);
  for (char *buffer : result) {
    EXPECT_EQ(result[0], buffer);
    table.release_block(/*block_id=*/0);
  }
  EXPECT_EQ(kVectorPageSize,
            PoolPayloadBudget::get_instance().stats().page_used);
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest, PageLoadClaimCoalescesConcurrentWaiters) {
  constexpr size_t kThreadCount = 16;
  init_table_pool(/*capacity_pages=*/1, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(/*block_id=*/0));

  std::atomic<size_t> observed_loading{0};
  std::atomic<size_t> completed{0};
  std::atomic<size_t> succeeded{0};
  std::atomic<bool> release{false};
  std::array<std::thread, kThreadCount> workers;
  for (auto &worker : workers) {
    worker = std::thread([&] {
      EXPECT_EQ(VectorPageTable::LoadClaimResult::kLoading,
                table.try_claim_block_load(/*block_id=*/0));
      observed_loading.fetch_add(1, std::memory_order_release);
      const bool stable = table.wait_for_block_transition(/*block_id=*/0);
      EXPECT_TRUE(stable);
      char *page = stable ? table.acquire_block(/*block_id=*/0) : nullptr;
      EXPECT_NE(nullptr, page);
      if (page != nullptr && page[0] == static_cast<char>(0x5a)) {
        succeeded.fetch_add(1, std::memory_order_release);
      }
      completed.fetch_add(1, std::memory_order_release);
      while (!release.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (page != nullptr) {
        table.release_block(/*block_id=*/0);
      }
    });
  }

  while (observed_loading.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  std::memset(buffer, 0x5a, kVectorPageSize);
  ASSERT_EQ(buffer, table.publish_claimed_block(/*block_id=*/0, buffer,
                                                /*file_offset=*/0));

  while (completed.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  EXPECT_EQ(kThreadCount, succeeded.load(std::memory_order_acquire));
  table.release_block(/*block_id=*/0);
  release.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }
  // The background reclaimer may win the eviction claim but spend the
  // page's CLOCK second chance instead of reclaiming it. Retry after each
  // transition while keeping the final unloaded-state checks strict.
  for (size_t attempt = 0;
       attempt < 32 && table.has_residency_activity(/*block_id=*/0);
       ++attempt) {
    (void)table.force_evict_block(/*block_id=*/0);
    ASSERT_TRUE(table.wait_for_block_transition(/*block_id=*/0));
  }
  EXPECT_FALSE(table.has_residency_activity(/*block_id=*/0));
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest, FailedPageLoadClaimCanBeRetried) {
  // Keep the background reclaimer from racing with the explicit eviction.
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(/*block_id=*/0));
  EXPECT_TRUE(table.cancel_block_load(/*block_id=*/0));
  EXPECT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(/*block_id=*/0));

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.publish_claimed_block(/*block_id=*/0, buffer,
                                                /*file_offset=*/0));
  table.release_block(/*block_id=*/0);
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
}

TEST_F(BufferPoolTest, DirtyFlushFailureKeepsPageResident) {
  // Only this thread should drive eviction and update the flush callback.
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0),
            buffer);
  table.mark_dirty(/*block_id=*/0);
  table.release_block(/*block_id=*/0);

  size_t flush_attempts = 0;
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flush_attempts;
    return -1;
  });
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(1u, flush_attempts);
  EXPECT_TRUE(table.is_loaded(/*block_id=*/0));
  EXPECT_TRUE(table.is_block_dirty(/*block_id=*/0));
  EXPECT_EQ(kVectorPageSize,
            PoolPayloadBudget::get_instance().stats().page_used);

  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flush_attempts;
    return 0;
  });
  EXPECT_TRUE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(2u, flush_attempts);
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_FALSE(table.is_block_dirty(/*block_id=*/0));
}

TEST_F(BufferPoolTest, SynchronousEvictionWriteFailureRecordsErrorAndRecovers) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   2 * kVectorPageSize +
                   VecBufferPool::metadata_bytes_for_page_count(2, true)));
  QueueResidentSampleTestPeer::stop_background();
  const auto path = new_file(2);
  VecBufferPool pool(path, /*writable=*/true);
  pool.discard_on_close();
  ASSERT_EQ(0, pool.init());

  const char page0_val = 'X';
  ASSERT_EQ(0, pool.write_range(0, 1, &page0_val));
  {
    // Fill any remaining slack so acquiring page 1 must evict dirty page 0.
    MemoryReservation filler;
    const size_t slack = MemoryLimitPool::get_instance().available();
    if (slack > 0) {
      filler.add(slack);
    }

    // Force synchronous dirty eviction on page 0 to fail when acquiring page 1.
    const int saved_fd = VecBufferPoolTestPeer::swap_fd(pool, -1);
    auto restore_fd = ScopeGuard::Make([&] {
      if (pool.file_descriptor() == -1) {
        VecBufferPoolTestPeer::swap_fd(pool, saved_fd);
      }
    });
    bool allocation_failed = true;
    const auto start = std::chrono::steady_clock::now();
    char *page1 = VecBufferPoolTestPeer::acquire(
        pool, /*page_id=*/1, /*retry=*/50, &allocation_failed);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start)
            .count();
    EXPECT_EQ(nullptr, page1);
    EXPECT_FALSE(allocation_failed);
    EXPECT_NE(0, VecBufferPoolTestPeer::writeback_error(pool));
    EXPECT_GT(pool.stats().writeback_failures, 0u);
    EXPECT_LT(elapsed_ms, 1000);

    // Dirty page 0 must remain resident and intact for recovery.
    char read_back = 0;
    ASSERT_TRUE(pool.read_range_bypass(0, 1, &read_back));
    EXPECT_EQ(page0_val, read_back);

    // Restore backing fd: flush_all() clears the error and persists page 0.
    VecBufferPoolTestPeer::swap_fd(pool, saved_fd);
    ASSERT_EQ(0, pool.flush_all());
    EXPECT_EQ(0, VecBufferPoolTestPeer::writeback_error(pool));
  }

  const char page1_val = 'Y';
  ASSERT_EQ(0, pool.write_range(kVectorPageSize, 1, &page1_val));
  ASSERT_EQ(0, pool.flush_all());

  // Check the backing file directly. A one-byte O_DIRECT read of an evicted
  // page would require extra alignment scratch from the constrained pool.
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
      std::fopen(path.c_str(), "rb"), &std::fclose);
  ASSERT_NE(nullptr, file);
  EXPECT_EQ(page0_val, std::fgetc(file.get()));
  ASSERT_EQ(0, std::fseek(file.get(), static_cast<long>(kVectorPageSize),
                          SEEK_SET));
  EXPECT_EQ(page1_val, std::fgetc(file.get()));
}

TEST_F(BufferPoolTest, WritablePoolCanFlushWithoutOptionalIoUringStaging) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   2 * kVectorPageSize +
                   VecBufferPool::metadata_bytes_for_page_count(1, true)));
  const auto path = new_file(1);
  VecBufferPool pool(path, /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  EXPECT_EQ(0u, pool.stats().writeback_io_staging_bytes);

  const char value = 'A';
  ASSERT_EQ(0, pool.write_range(0, 1, &value));
  ASSERT_EQ(0, pool.flush_all());
  std::unique_ptr<FILE, decltype(&std::fclose)> file(
      std::fopen(path.c_str(), "rb"), &std::fclose);
  ASSERT_NE(nullptr, file);
  EXPECT_EQ(value, std::fgetc(file.get()));
}

TEST_F(BufferPoolTest, ConcurrentWritablePressureUsesBackgroundWriteback) {
  constexpr size_t kFilePages = 64;
  constexpr size_t kThreadCount = 8;
  // Keep enough headroom that all writer threads cannot pin every cache slot
  // at once. The file is still much larger than the pool, so the test retains
  // sustained writeback pressure without depending on scheduler fairness.
  constexpr size_t kCapacityPages = kThreadCount * 2;
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(
                   (kCapacityPages + 1) * kVectorPageSize +
                   PoolPayloadBudget::storage_metadata_bytes(kFilePages)));
  // BufferStorage creates a small metadata-only file and grows it as segments
  // are appended. Exercise that path instead of opening a pre-sized file.
  std::string file = new_file(/*num_pages=*/1);

  VecBufferPool::Stats final_stats;
  {
    VecBufferPool pool(file, /*writable=*/true);
    ASSERT_EQ(0, pool.init());
    ASSERT_TRUE(pool.extend_file(kFilePages * kVectorPageSize));

    std::atomic<size_t> next_page{0};
    std::atomic<size_t> failures{0};
    std::vector<std::thread> writers;
    writers.reserve(kThreadCount);
    for (size_t thread_id = 0; thread_id < kThreadCount; ++thread_id) {
      writers.emplace_back([&, thread_id] {
        std::vector<char> payload(kVectorPageSize,
                                  static_cast<char>(thread_id + 1));
        while (true) {
          const size_t page_id =
              next_page.fetch_add(1, std::memory_order_relaxed);
          if (page_id >= kFilePages) {
            break;
          }
          std::fill(payload.begin(), payload.end(),
                    static_cast<char>(page_id + 1));
          if (pool.write_range(page_id * kVectorPageSize, kVectorPageSize,
                               payload.data()) != 0) {
            failures.fetch_add(1, std::memory_order_relaxed);
            break;
          }
        }
      });
    }
    for (auto &writer : writers) {
      writer.join();
    }

    EXPECT_EQ(0u, failures.load(std::memory_order_relaxed));
    EXPECT_EQ(0, pool.flush_all());
    final_stats = pool.stats();
    EXPECT_GT(final_stats.writeback_requests, 0u);
    EXPECT_GT(final_stats.writeback_batches, 0u);
    EXPECT_GT(final_stats.writeback_pages, 0u);
    EXPECT_EQ(0u, final_stats.writeback_failures);
    EXPECT_EQ(0u, final_stats.writeback_pending);
    EXPECT_GT(final_stats.evict, 0u);
#if defined(__linux__)
    if (current_io_backend_type() == IOBackendType::kIoUring) {
      EXPECT_GT(final_stats.writeback_aio_batches, 0u);
      EXPECT_GT(final_stats.writeback_aio_pages, 0u);
      EXPECT_EQ(0u, final_stats.writeback_aio_fallbacks);
    }
#endif
  }

  FILE *input = std::fopen(file.c_str(), "rb");
  ASSERT_NE(nullptr, input);
  std::vector<char> page(kVectorPageSize);
  for (size_t page_id = 0; page_id < kFilePages; ++page_id) {
    ASSERT_EQ(0, std::fseek(input, static_cast<long>(page_id * kVectorPageSize),
                            SEEK_SET));
    ASSERT_EQ(kVectorPageSize,
              std::fread(page.data(), 1, kVectorPageSize, input));
    EXPECT_EQ(static_cast<char>(page_id + 1), page.front());
    EXPECT_EQ(static_cast<char>(page_id + 1), page.back());
  }
  std::fclose(input);
}

TEST_F(BufferPoolTest, ExternalReadReleasesClaimWhenReclaimThrows) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  ASSERT_TRUE(pool.cache_enabled());
  QueueResidentSampleTestPeer::stop_background();

  auto &memory = PoolPayloadBudget::get_instance();
  std::array<char *, 4> held{};
  const auto release = ScopeGuard::Make([&] {
    for (char *buffer : held) {
      if (buffer) memory.release_buffer(buffer, kVectorPageSize);
    }
  });
  for (char *&buffer : held)
    ASSERT_TRUE(memory.try_acquire_buffer(kVectorPageSize, buffer));

  class FailingReclaimer final : public EvictableBlockOwner {
   public:
    bool is_dead_block(eviction_key_t, version_t) override {
      return false;
    }
    bool evict_block(eviction_key_t) override {
      throw std::bad_alloc();
    }
  } reclaimer;
  auto &queue = BlockEvictionQueue::get_instance();
  queue.set_valid(&reclaimer);
  const auto remove_owner =
      ScopeGuard::Make([&] { queue.set_invalid(&reclaimer); });
  BlockEvictionQueue::BlockType item;
  item.owner = &reclaimer;
  ASSERT_TRUE(queue.add_single_block(item, 0));
  char *claimed = nullptr;
  EXPECT_THROW(pool.claim_read_page(0, claimed), std::bad_alloc);
  EXPECT_EQ(nullptr, claimed);
  EXPECT_FALSE(pool.should_join_cache_path(0));

  memory.release_buffer(std::exchange(held.back(), nullptr), kVectorPageSize);
  ASSERT_EQ(VecBufferPool::ReadPageClaim::kClaimed,
            pool.claim_read_page(0, claimed));
  pool.cancel_read_page(0, claimed);
}

#if defined(__APPLE__)
TEST_F(BufferPoolTest, BatchReadRollsBackPinsAndClaimsWhenReclaimThrows) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/3);
  VecBufferPool pool(new_file(3), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  ASSERT_TRUE(pool.cache_enabled());
  QueueResidentSampleTestPeer::stop_background();

  const block_id_t hot = 0;
  ASSERT_NE(nullptr, pool.acquire_buffer(hot, 1));
  pool.release_pages(&hot, 1);

  auto &memory = PoolPayloadBudget::get_instance();
  std::array<char *, 2> held{};
  const auto release = ScopeGuard::Make([&] {
    for (char *buffer : held) {
      if (buffer) memory.release_buffer(buffer, kVectorPageSize);
    }
  });
  for (char *&buffer : held)
    ASSERT_TRUE(memory.try_acquire_buffer(kVectorPageSize, buffer));
  const auto used_before = memory.stats().page_used;

  class FailingReclaimer final : public EvictableBlockOwner {
   public:
    bool is_dead_block(eviction_key_t, version_t) override {
      return false;
    }
    bool evict_block(eviction_key_t) override {
      throw std::bad_alloc();
    }
  } reclaimer;
  auto &queue = BlockEvictionQueue::get_instance();
  queue.set_valid(&reclaimer);
  const auto remove_owner =
      ScopeGuard::Make([&] { queue.set_invalid(&reclaimer); });
  BlockEvictionQueue::BlockType item;
  item.owner = &reclaimer;
  ASSERT_TRUE(queue.add_single_block(item, 0));

  // The batch pins the hit and allocates the first cold page before reclaim.
  const std::array<block_id_t, 3> ids{hot, 1, 2};
  std::array<char *, 3> pages{};
  EXPECT_THROW(pool.acquire_pages(ids.data(), ids.size(), pages.data()),
               std::bad_alloc);
  EXPECT_EQ((std::array<char *, 3>{}), pages);
  EXPECT_EQ(used_before, memory.stats().page_used);
  ASSERT_FALSE(pool.should_join_cache_path(1));
  ASSERT_FALSE(pool.should_join_cache_path(2));
  EXPECT_TRUE(pool.page_table_.force_evict_block(hot));

  for (char *&buffer : held)
    memory.release_buffer(std::exchange(buffer, nullptr), kVectorPageSize);
  ASSERT_TRUE(pool.acquire_pages(ids.data(), ids.size(), pages.data()));
  for (size_t i = 0; i < ids.size(); ++i) ExpectPageContent(pages[i], ids[i]);
  pool.release_pages(ids.data(), ids.size());
}
#endif

TEST_F(BufferPoolTest, ExternalReadReleasesInstallPinOnQueueLogFailure) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  ASSERT_TRUE(pool.cache_enabled());

  class FailingLogger final : public Logger {
   public:
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (std::strstr(format, "invalid eviction priority"))
        throw std::bad_alloc();
    }
  };

  // Reject enqueue exactly as on queue allocation failure, then inject an
  // allocation error in the diagnostic after the page has been published.
  const std::vector<char> data(kVectorPageSize, 0x37);
  auto &memory = PoolPayloadBudget::get_instance();
  const auto used = memory.stats().page_used;
  char *claimed = nullptr;
  ASSERT_EQ(VecBufferPool::ReadPageClaim::kClaimed,
            pool.claim_read_page(0, claimed));
  pool.page_table_.set_evict_priority(0, std::numeric_limits<uint8_t>::max());
  auto prior = LoggerBroker::Register(std::make_shared<FailingLogger>());
  const auto restore =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });
  EXPECT_NO_THROW(pool.complete_read_page(0, claimed, data.data()));
  // The normal queue-failure recovery evicts an unpinned clean page.
  EXPECT_FALSE(pool.should_join_cache_path(0));
  EXPECT_EQ(used, memory.stats().page_used);
  pool.page_table_.set_evict_priority(0, 0);
  ASSERT_EQ(VecBufferPool::ReadPageClaim::kClaimed,
            pool.claim_read_page(0, claimed));
  pool.complete_read_page(0, claimed, data.data());
  char *resident = pool.try_acquire_buffer(0);
  ASSERT_EQ(claimed, resident);
  EXPECT_EQ(0, std::memcmp(resident, data.data(), data.size()));
  const block_id_t page = 0;
  pool.release_pages(&page, 1);
}

TEST_F(BufferPoolTest, RecoversDirtyPageAfterQueueRegistrationFailure) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType discarded;
  // Earlier tests can leave stale global queue entries. batch_recycle(1)
  // intentionally has a bounded scan and must reach this test's page.
  while (queue.evict_single_block(discarded)) {
  }

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  size_t flush_attempts = 0;
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flush_attempts;
    return -1;
  });

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0),
            buffer);
  table.mark_dirty(/*block_id=*/0);
  // The failed priority rewrite attempts eviction once. When the queue
  // empties, the same batch runs one recovery pass and retries the flush.
  table.set_evict_priority(/*block_id=*/0, std::numeric_limits<uint8_t>::max());
  table.release_block(/*block_id=*/0);
  EXPECT_EQ(0u, queue.batch_recycle(1));
  EXPECT_EQ(2u, flush_attempts);
  EXPECT_TRUE(table.is_loaded(/*block_id=*/0));
  EXPECT_TRUE(table.is_block_dirty(/*block_id=*/0));

  table.set_evict_priority(/*block_id=*/0, 0);
  EXPECT_EQ(1u, table.recover_eviction_queue());
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flush_attempts;
    return 0;
  });
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_EQ(3u, flush_attempts);
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest, DestructionWaitsForInFlightEvictionBeforeFreeingPages) {
  init_vec_pool(/*capacity_pages=*/512, /*file_pages=*/1, /*writable=*/true);
  QueueResidentSampleTestPeer::stop_background();
  auto pool = std::make_unique<VecBufferPool>(new_file(1), /*writable=*/true);
  ASSERT_EQ(0, pool->init());
  // Exercise a synchronous flush inside eviction, with its owner still held.
  pool->page_table_.set_writeback_callback({});
  const block_id_t page_id = 0;
  char *page = nullptr;
  ASSERT_TRUE(pool->acquire_pages(&page_id, 1, &page));
  pool->page_table_.mark_dirty(page_id);
  pool->release_pages(&page_id, 1);

  std::promise<void> eviction_entered;
  auto entered = eviction_entered.get_future();
  std::promise<void> finish_eviction;
  auto finish = finish_eviction.get_future();
  std::atomic<bool> first_flush{true};
  pool->page_table_.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    if (first_flush.exchange(false)) {
      eviction_entered.set_value();
      finish.wait();
    }
    // Failed eviction retains the page, so teardown must still free it.
    return -1;
  });
  auto eviction = std::async(std::launch::async, [] {
    return BlockEvictionQueue::get_instance().batch_recycle(1);
  });
  const auto ready = entered.wait_for(std::chrono::seconds(5));
  if (ready != std::future_status::ready) {
    finish_eviction.set_value();
    eviction.wait();
    FAIL() << "eviction did not reach the flush callback";
  }

  std::promise<void> destruction_started;
  auto started = destruction_started.get_future();
  auto destruction = std::async(std::launch::async, [&] {
    destruction_started.set_value();
    pool.reset();
  });
  started.wait();
  EXPECT_EQ(std::future_status::timeout,
            destruction.wait_for(std::chrono::milliseconds(100)));
  finish_eviction.set_value();
  EXPECT_EQ(0u, eviction.get());
  destruction.get();

  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
  EXPECT_EQ(0, PoolPayloadBudget::get_instance().init(0));
}

TEST_F(BufferPoolTest, MetadataIsCountedAndReleasedWithPool) {
  constexpr size_t kPageCount = 2;
  const size_t expected_metadata =
      VecBufferPool::metadata_bytes_for_page_count(kPageCount);
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/kPageCount);
  std::string file = new_file(kPageCount);

  {
    VecBufferPool pool(file, /*writable=*/false);
    ASSERT_EQ(pool.init(), 0);
    const auto stats = PoolPayloadBudget::get_instance().stats();
    EXPECT_EQ(expected_metadata, stats.metadata_used);
    EXPECT_EQ(expected_metadata, stats.used);
    EXPECT_EQ(0u, stats.page_used);
  }

  const auto stats = PoolPayloadBudget::get_instance().stats();
  EXPECT_EQ(0u, stats.metadata_used);
  EXPECT_EQ(0u, stats.used);
}

TEST_F(BufferPoolTest, FixedMetadataStaysCompactAndReadOnlyAvoidsPageLocks) {
  constexpr size_t kOneSegmentPages = 16UL * 1024UL;
  const size_t page_table_bytes = VectorPageTable::metadata_bytes_for_entries(
      kOneSegmentPages, false, true);
  const size_t read_only_bytes =
      VecBufferPool::metadata_bytes_for_page_count(kOneSegmentPages);
  const size_t writable_bytes = VecBufferPool::metadata_bytes_for_page_count(
      kOneSegmentPages, /*writable=*/true);

  EXPECT_EQ(page_table_bytes, read_only_bytes);
  EXPECT_LT(read_only_bytes, 1UL * 1024UL * 1024UL);
  const size_t expected_writable_bytes =
      BudgetedMappedBuffer::mapping_size(VecBufferPool::kMutexBucketCount *
                                         sizeof(std::shared_mutex)) +
      VecBufferPool::kWritebackBatchPages * kVectorPageSize;
  EXPECT_EQ(expected_writable_bytes +
                VectorPageTable::metadata_bytes_for_entries(kOneSegmentPages),
            writable_bytes);

  init_pool(/*capacity_pages=*/8);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  const auto stats = pool.stats();
  EXPECT_EQ(VectorPageTable::metadata_bytes_for_entries(1, false, true),
            stats.page_table_metadata_bytes);
  EXPECT_EQ(0u, stats.page_lock_metadata_bytes);
  auto handle = pool.get_handle();
  size_t id = 0;
  char *data = handle.get_single_page(0, 1, id);
  ASSERT_NE(nullptr, data);
  EXPECT_EQ(0, data[0]);
  handle.release_one(id);
}

TEST_F(BufferPoolTest, ReadOnlyMetadataReloadKeepsOneLoadedLinkAcrossSegments) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(16UL << 20));
  constexpr size_t count = 16384 + 3;
  VectorPageTable table;
  ASSERT_TRUE(table.init(count, false, true));
  EXPECT_FALSE(table.extend(count + 1));
  EXPECT_FALSE(table.init(count, false, false));
  const size_t cold = table.metadata_bytes();
  EXPECT_LT(cold, VectorPageTable::metadata_bytes_for_entries(count, false));
  size_t flushes = 0;
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flushes;
    return 0;
  });
  const block_id_t ids[]{0, 16383, 16384, count - 1};
  for (size_t pass = 0; pass < 4; ++pass) {
    for (auto id : ids) {
      char *buffer = nullptr;
      ASSERT_TRUE(MemoryLimitPool::get_instance().try_acquire_buffer(
          kVectorPageSize, buffer));
      std::memset(buffer, static_cast<int>(id & 255), kVectorPageSize);
      ASSERT_EQ(buffer,
                table.set_block_acquired(id, buffer, id * kVectorPageSize));
      EXPECT_TRUE(table.is_ever_loaded(id));
      table.mark_dirty(id);
      EXPECT_FALSE(table.is_block_dirty(id));
      EXPECT_FALSE(table.try_mark_writeback_pending(id));
      EXPECT_EQ(0, table.flush_block(id));
      table.release_block(id);
    }
    const auto residents = table.resident_pages_by_priority();
    EXPECT_EQ(4u,
              std::accumulate(residents.begin(), residents.end(), size_t{0}));
    VectorPageTableTestPeer::evict_loaded(table);
    for (auto id : ids) EXPECT_FALSE(table.is_loaded(id));
    EXPECT_FALSE(table.is_ever_loaded(1));
  }
  EXPECT_EQ(0u, flushes);
}

TEST_F(BufferPoolTest, EmptyPageTableChargesDirectoryOnFirstExtend) {
  const size_t first_segment_bytes =
      VectorPageTable::metadata_bytes_for_entries(1);
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(first_segment_bytes));

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().metadata_used());
  ASSERT_TRUE(table.extend(/*new_entry_num=*/1));
  EXPECT_EQ(first_segment_bytes,
            PoolPayloadBudget::get_instance().metadata_used());
  ASSERT_TRUE(table.rollback_extend(/*old_entry_num=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().metadata_used());
}

TEST_F(BufferPoolTest, WritablePoolReportsPageLockMetadata) {
  init_vec_pool(/*capacity_pages=*/1, /*file_pages=*/1, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(pool.init(), 0);

  const auto stats = pool.stats();
  EXPECT_EQ(BudgetedMappedBuffer::mapping_size(
                VecBufferPool::kMutexBucketCount * sizeof(std::shared_mutex)),
            stats.page_lock_metadata_bytes);
  EXPECT_EQ(VecBufferPool::kWritebackBatchPages * kVectorPageSize,
            stats.writeback_staging_bytes);
  EXPECT_EQ(VecBufferPool::metadata_bytes_for_page_count(
                /*page_count=*/1, /*writable=*/true),
            stats.page_table_metadata_bytes + stats.page_lock_metadata_bytes +
                stats.writeback_staging_bytes);
}

TEST_F(BufferPoolTest, FailedPageTableExtendLeavesStateUnchanged) {
  constexpr size_t kSecondSegmentEntry = 16UL * 1024UL + 1;
  init_table_pool(/*capacity_pages=*/0, /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));
  const size_t metadata_before =
      PoolPayloadBudget::get_instance().metadata_used();

  EXPECT_FALSE(table.extend(kSecondSegmentEntry));
  EXPECT_EQ(1u, table.entry_num());
  EXPECT_EQ(metadata_before, PoolPayloadBudget::get_instance().metadata_used());
}

TEST_F(BufferPoolTest, FailedFileExtendDoesNotGrowBackingFile) {
  constexpr size_t kSecondSegmentEntry = 16UL * 1024UL + 1;
  init_vec_pool(/*capacity_pages=*/1, /*file_pages=*/1, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);

  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(pool.init(), 0);
  const size_t old_size = pool.file_size();
  const size_t old_entries = pool.page_table_.entry_num();
  EXPECT_FALSE(pool.extend_file(kSecondSegmentEntry * kVectorPageSize));
  EXPECT_EQ(old_size, pool.file_size());
  EXPECT_EQ(old_entries, pool.page_table_.entry_num());

  FILE *backing = std::fopen(file.c_str(), "rb");
  ASSERT_NE(nullptr, backing);
  ASSERT_EQ(0, std::fseek(backing, 0, SEEK_END));
  EXPECT_EQ(static_cast<long>(old_size), std::ftell(backing));
  std::fclose(backing);
}

TEST_F(BufferPoolTest, ExtendFileRoundsUpToHostPageSize) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(0, pool.init());

  // An index written with a smaller format page size (e.g. 4 KiB) requests
  // growth that is not aligned to this host's page size. Appends and
  // directory splits on such files must still succeed.
  ASSERT_TRUE(pool.extend_file(kVectorPageSize + 1));
  EXPECT_EQ(2 * kVectorPageSize, pool.file_size());

  std::vector<char> payload(kVectorPageSize, static_cast<char>(0x5a));
  EXPECT_EQ(0,
            pool.write_range(kVectorPageSize, kVectorPageSize, payload.data()));
  EXPECT_EQ(0, pool.flush_all());
}

TEST_F(BufferPoolTest, FlushAllDoesNotSkipDirtyPageInTransition) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/1, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(0, pool.init());

  // Simulate a dirty page whose acquisition is blocked by an in-flight
  // transition: flush must not mistake it for an already persisted page.
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(/*block_id=*/0));
  pool.page_table_.mark_dirty(/*block_id=*/0);

  std::atomic<bool> done{false};
  std::atomic<int> rc{0};
  std::thread flusher([&] {
    rc.store(pool.flush_all(), std::memory_order_release);
    done.store(true, std::memory_order_release);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  // Before the fix, flush_all skipped the dirty page and returned 0 at once.
  EXPECT_FALSE(done.load(std::memory_order_acquire));

  // Settle the transition without publishing a clean page. The page is still
  // dirty and unpinnable, so the flush must fail loudly instead of reporting
  // success with stale bytes on disk.
  ASSERT_TRUE(pool.page_table_.cancel_block_load(/*block_id=*/0));
  flusher.join();
  EXPECT_TRUE(done.load(std::memory_order_acquire));
  EXPECT_NE(0, rc.load(std::memory_order_acquire));
  pool.page_table_.clear_dirty(/*block_id=*/0);
}

TEST_F(BufferPoolTest, MetadataRangesChargeOnlyWhileRegistered) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2, /*writable=*/true);
  const auto &budget = PoolPayloadBudget::get_instance();
  const size_t baseline = budget.external_used();
  VecBufferPool pool(new_file(2), /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  EXPECT_EQ(baseline, budget.external_used());

  pool.register_metadata_range(0, kVectorPageSize);
  EXPECT_EQ(baseline, budget.external_used());

  const size_t directory_size = kVectorPageSize / 4;
  pool.register_metadata_range(0, directory_size);
  const size_t one_range = budget.external_used();
  EXPECT_GT(one_range, baseline);
  pool.register_metadata_range(kVectorPageSize, directory_size);
  const size_t two_ranges = budget.external_used();
  EXPECT_GT(two_ranges, one_range);
  pool.register_metadata_range(kVectorPageSize, directory_size);
  EXPECT_EQ(two_ranges, budget.external_used());

  pool.unregister_metadata_range(0);
  EXPECT_EQ(one_range, budget.external_used());
  pool.unregister_metadata_range(kVectorPageSize);
  EXPECT_EQ(baseline, budget.external_used());
}

TEST_F(BufferPoolTest, SharedPageFirstLoadPreservesDirectory) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  ASSERT_TRUE(pool.extend_file(2 * kVectorPageSize));
  // A directory smaller than the host page shares it with segment data.
  const size_t directory_size = kVectorPageSize / 4;
  pool.register_metadata_range(kVectorPageSize, directory_size);
  std::vector<char> header(64);
  for (size_t i = 0; i < header.size(); ++i) {
    header[i] = static_cast<char>(i + 1);
  }
  ASSERT_EQ(0, pool.write_meta(kVectorPageSize, header.size(), header.data()));
  // The first segment write must load the directory from disk instead of
  // zero-filling the newly extended page.
  ASSERT_EQ(0, pool.write_range(kVectorPageSize + directory_size, 5, "chunk"));
  ASSERT_EQ(0, pool.flush_all());

  std::vector<char> on_disk(kVectorPageSize);
  FILE *input = std::fopen(file.c_str(), "rb");
  ASSERT_NE(nullptr, input);
  ASSERT_EQ(0, std::fseek(input, static_cast<long>(kVectorPageSize), SEEK_SET));
  ASSERT_EQ(kVectorPageSize,
            std::fread(on_disk.data(), 1, on_disk.size(), input));
  std::fclose(input);
  EXPECT_EQ(0, std::memcmp(on_disk.data(), header.data(), header.size()));
  EXPECT_EQ(0, std::memcmp(on_disk.data() + directory_size, "chunk", 5));
}

TEST_F(BufferPoolTest, SharedPageWritebackSkipsStaleDirectory) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/1, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  // The directory and data are both inside the first host page.
  const size_t directory_size = kVectorPageSize / 4;
  const size_t data_offset = kVectorPageSize / 2;
  pool.register_metadata_range(0, directory_size);
  const std::vector<char> old_header(64, 'o');
  const std::vector<char> new_header(64, 'n');
  ASSERT_EQ(0, pool.write_meta(0, old_header.size(), old_header.data()));
  // Cache the page with the old directory and dirty its data bytes.
  ASSERT_EQ(0, pool.write_range(data_offset, 5, "chunk"));
  // An in-place append publishes a new directory through write_meta().
  ASSERT_EQ(0, pool.write_meta(0, new_header.size(), new_header.data()));
  // Data writeback must not flush the stale cached directory back.
  ASSERT_EQ(0, pool.flush_all());

  std::vector<char> on_disk(kVectorPageSize);
  FILE *input = std::fopen(file.c_str(), "rb");
  ASSERT_NE(nullptr, input);
  ASSERT_EQ(kVectorPageSize,
            std::fread(on_disk.data(), 1, on_disk.size(), input));
  std::fclose(input);
  EXPECT_EQ(0,
            std::memcmp(on_disk.data(), new_header.data(), new_header.size()));
  EXPECT_EQ(0, std::memcmp(on_disk.data() + data_offset, "chunk", 5));
}

TEST_F(BufferPoolTest, MixedBatchFlushesOrdinaryAndSharedPages) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/3, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);
  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(0, pool.init());
  ASSERT_TRUE(pool.extend_file(3 * kVectorPageSize));
  const size_t directory_size = kVectorPageSize / 4;
  pool.register_metadata_range(kVectorPageSize, directory_size);
  const std::vector<char> header(64, 'h');
  ASSERT_EQ(0, pool.write_meta(kVectorPageSize, header.size(), header.data()));
  // Ordinary pages around one directory-sharing page, all dirty in one batch.
  ASSERT_EQ(0, pool.write_range(0, 5, "page0"));
  ASSERT_EQ(0, pool.write_range(kVectorPageSize + directory_size, 5, "chunk"));
  ASSERT_EQ(0, pool.write_range(2 * kVectorPageSize, 5, "page2"));
  ASSERT_EQ(0, pool.flush_all());

  std::vector<char> on_disk(3 * kVectorPageSize);
  FILE *input = std::fopen(file.c_str(), "rb");
  ASSERT_NE(nullptr, input);
  ASSERT_EQ(on_disk.size(),
            std::fread(on_disk.data(), 1, on_disk.size(), input));
  std::fclose(input);
  EXPECT_EQ(0, std::memcmp(on_disk.data(), "page0", 5));
  EXPECT_EQ(0, std::memcmp(on_disk.data() + kVectorPageSize, header.data(),
                           header.size()));
  EXPECT_EQ(0, std::memcmp(on_disk.data() + kVectorPageSize + directory_size,
                           "chunk", 5));
  EXPECT_EQ(0, std::memcmp(on_disk.data() + 2 * kVectorPageSize, "page2", 5));
}

TEST_F(BufferPoolTest, ExternalReservationSharesThePageBudget) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/4);

  ASSERT_TRUE(memory_pool.try_charge_external(3 * kVectorPageSize));
  EXPECT_EQ(3 * kVectorPageSize, memory_pool.used());
  EXPECT_EQ(3 * kVectorPageSize, memory_pool.external_used());
  EXPECT_EQ(0u, memory_pool.stats().page_used);

  char *page = nullptr;
  ASSERT_TRUE(memory_pool.try_acquire_buffer(kVectorPageSize, page));
  ASSERT_NE(nullptr, page);
  auto shared = memory_pool.stats();
  EXPECT_EQ(kVectorPageSize, shared.page_used);
  EXPECT_EQ(3 * kVectorPageSize, shared.external_used);
  EXPECT_FALSE(memory_pool.try_charge_external(1));

  memory_pool.release_buffer(page, kVectorPageSize);
  memory_pool.release_external(3 * kVectorPageSize);
  EXPECT_EQ(0u, memory_pool.used());
  EXPECT_EQ(0u, memory_pool.external_used());
}

TEST_F(BufferPoolTest, PageAdmissionLeavesRoomForExternalCache) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  constexpr size_t kCapacity = 512UL * 1024UL * 1024UL;
  ASSERT_EQ(0, memory_pool.init(kCapacity));
  const size_t reserve = memory_pool.page_admission_reserve();
  ASSERT_EQ(32UL * 1024UL * 1024UL, reserve);

  ASSERT_TRUE(memory_pool.try_charge_metadata(kCapacity - reserve));
  char *page = nullptr;
  EXPECT_FALSE(memory_pool.try_acquire_buffer(kVectorPageSize, page));
  EXPECT_EQ(nullptr, page);
  EXPECT_TRUE(memory_pool.try_charge_external(reserve));

  memory_pool.release_external(reserve);
  memory_pool.release_metadata(kCapacity - reserve);
  EXPECT_EQ(0u, memory_pool.used());
}

TEST_F(BufferPoolTest, ReadOnlyMissEvictsAtPageAdmissionLimit) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  constexpr size_t kCapacity = 256UL * 1024UL * 1024UL;
  ASSERT_EQ(0, memory_pool.init(kCapacity));
  const size_t reserve = memory_pool.page_admission_reserve();
  ASSERT_EQ(MemoryLimitPool::get_instance().capacity() / 16, reserve);

  std::string file = new_file(/*num_pages=*/2);
  const size_t pool_metadata =
      VecBufferPool::metadata_bytes_for_page_count(/*page_count=*/2,
                                                   /*writable=*/false);
  ASSERT_LT(pool_metadata + kVectorPageSize, kCapacity - reserve);
  const size_t charged_metadata =
      kCapacity - reserve - pool_metadata - 2 * kVectorPageSize;
  ASSERT_TRUE(memory_pool.try_charge_metadata(charged_metadata));

  {
    VecBufferPool pool(file, /*writable=*/false);
    ASSERT_EQ(0, pool.init());

    char *first = pool.acquire_buffer(/*page_id=*/0);
    ASSERT_NE(nullptr, first);
    ExpectPageContent(first, /*page_id=*/0);
    pool.page_table_.release_block(/*block_id=*/0);

    // The reserved headroom means the process-wide pool is not full, but the
    // next page allocation has reached its page-specific admission limit.
    EXPECT_FALSE(memory_pool.is_full());
    EXPECT_TRUE(memory_pool.under_cache_pressure());
    char *second = pool.acquire_buffer(/*page_id=*/1, /*retry=*/50);
    ASSERT_NE(nullptr, second);
    ExpectPageContent(second, /*page_id=*/1);
    EXPECT_GT(pool.stats().evict, 0u);
    pool.page_table_.release_block(/*block_id=*/1);
  }

  memory_pool.release_metadata(charged_metadata);
  EXPECT_EQ(0u, memory_pool.used());
}

TEST_F(BufferPoolTest, TinyBufferDoesNotPoisonThePageFreeList) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory_pool.init(3 * kVectorPageSize + 123));

  char *tiny = nullptr;
  ASSERT_TRUE(memory_pool.try_acquire_buffer(1, tiny));
  ASSERT_NE(nullptr, tiny);
  memory_pool.release_buffer(tiny, 1);
  EXPECT_EQ(0u, memory_pool.committed());

  char *page = nullptr;
  ASSERT_TRUE(memory_pool.try_acquire_buffer(kVectorPageSize, page));
  ASSERT_NE(nullptr, page);
  memory_pool.release_buffer(page, kVectorPageSize);
  EXPECT_EQ(1u, memory_pool.stats().free_buffers);
}

TEST_F(BufferPoolTest, RejectsReinitializationWhileMemoryIsActive) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/4);
  const size_t original_capacity = memory_pool.capacity();

  ASSERT_TRUE(memory_pool.try_charge_external(kVectorPageSize));
  EXPECT_EQ(0, memory_pool.init(original_capacity));
  EXPECT_EQ(kVectorPageSize, memory_pool.external_used());
  EXPECT_NE(0, memory_pool.init(8 * kVectorPageSize));
  EXPECT_EQ(original_capacity, memory_pool.capacity());
  EXPECT_EQ(kVectorPageSize, memory_pool.used());
  EXPECT_EQ(kVectorPageSize, memory_pool.external_used());

  memory_pool.release_external(kVectorPageSize);
  ASSERT_EQ(0, memory_pool.init(8 * kVectorPageSize));
  EXPECT_EQ(8 * kVectorPageSize, memory_pool.capacity());
}

TEST_F(BufferPoolTest, AllocationReclaimKeepsUnneededCacheEntries) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/64);
  SizedExternalCache cache;
  // Stay below the background watermark and isolate foreground admission.
  // Six pages of missing capacity can be satisfied by any one old entry.
  for (size_t pages : {8u, 9u, 10u, 11u}) {
    const size_t bytes = pages * kVectorPageSize;
    auto value = cache.acquire(bytes);
    ASSERT_NE(nullptr, value);
    cache.release(bytes);
  }
  ASSERT_EQ(4u, cache.entry_count());
  EXPECT_EQ(1u, BlockEvictionQueue::get_instance().reclaim_for_allocation(
                    6 * kVectorPageSize));
  EXPECT_EQ(3u, cache.entry_count());
  auto value = cache.acquire(32 * kVectorPageSize);
  ASSERT_NE(nullptr, value);
  EXPECT_LE(memory_pool.committed(), memory_pool.capacity());
  cache.release(32 * kVectorPageSize);
}

TEST_F(BufferPoolTest, ExternalCacheRejectsOversizedEntryAndReleasesOnDestroy) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, memory_pool.init(2 * kVectorPageSize));

  {
    SizedExternalCache cache;
    EXPECT_EQ(nullptr, cache.acquire(3 * kVectorPageSize));
    EXPECT_EQ(0u, cache.entry_count());
    EXPECT_EQ(0u, memory_pool.used());

    auto value = cache.acquire(kVectorPageSize);
    ASSERT_NE(nullptr, value);
    EXPECT_GT(memory_pool.metadata_used(), 0u);
    EXPECT_EQ(kVectorPageSize + memory_pool.metadata_used(),
              memory_pool.used());
    cache.release(kVectorPageSize);
  }

  EXPECT_EQ(0u, memory_pool.used());
  EXPECT_EQ(0u, memory_pool.committed());
}

TEST_F(BufferPoolTest, ExternalCacheHoldsSharedSlotThroughCompletion) {
  auto &pool = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(2 * kVectorPageSize));
  SizedExternalCache cache(/*max_concurrent_loads=*/1);
  bool fail = true;
  size_t expected_bytes = 0;
  size_t releases = 0;
  auto acquire_slot = [&] {
    if (fail) throw std::runtime_error("injected slot failure");
    return ScopeGuard::Make([&] {
      // The guard runs outside the cache lock, after rollback or publication.
      EXPECT_EQ(expected_bytes, pool.external_used());
      EXPECT_EQ(expected_bytes ? 1u : 0u, cache.entry_count());
      if (expected_bytes) {
        auto published = cache.retain(kVectorPageSize);
        EXPECT_NE(published, nullptr);
        if (published) cache.release(kVectorPageSize);
      }
      ++releases;
    });
  };

  EXPECT_THROW(cache.acquire(kVectorPageSize, acquire_slot),
               std::runtime_error);
  ASSERT_EQ(0u, cache.entry_count());
  EXPECT_EQ(0u, releases);

  fail = false;
  EXPECT_EQ(nullptr, cache.acquire(3 * kVectorPageSize, acquire_slot));
  EXPECT_EQ(1u, releases);
  expected_bytes = kVectorPageSize;
  ASSERT_NE(nullptr, cache.acquire(kVectorPageSize, acquire_slot));
  EXPECT_EQ(2u, releases);
  // A resident hit must not consult the limiter.
  fail = true;
  ASSERT_NE(nullptr, cache.acquire(kVectorPageSize, acquire_slot));
  cache.release(kVectorPageSize);
  cache.release(kVectorPageSize);
}

TEST_F(BufferPoolTest, ExternalCachePreservesPrechargedPayloadOwnership) {
  using Payload = std::shared_ptr<BudgetedMappedBuffer>;
  struct Loader {
    using Value = Payload;

    bool load(size_t bytes, Payload &payload, size_t &size) const {
      payload = std::make_shared<BudgetedMappedBuffer>();
      if (!payload->try_resize(bytes)) return false;
      size = payload->mapped_size();
      payload->data()[0] = 'x';
      return true;
    }
    Value value(const Payload &payload) const {
      return payload;
    }
    void clear(Payload &payload) const {
      payload.reset();
    }
  };

  using Cache = ExternalCache<size_t, Payload, Loader, std::hash<size_t>,
                              std::equal_to<size_t>, true>;
  init_pool(/*capacity_pages=*/8);
  QueueResidentSampleTestPeer::stop_background();
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t baseline = pool.external_used();
  Payload value;
  {
    Cache cache;
    value = cache.acquire(kVectorPageSize);
    ASSERT_NE(nullptr, value);
    EXPECT_EQ(baseline + value->mapped_size(), pool.external_used());
    cache.release(kVectorPageSize);
  }
  EXPECT_EQ('x', value->data()[0]);
  EXPECT_EQ(baseline + value->mapped_size(), pool.external_used());
  value.reset();
  EXPECT_EQ(baseline, pool.external_used());
}

TEST_F(BufferPoolTest,
       ExternalCacheReclaimsEntryAfterQueueRegistrationFailure) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  // Keep usage below the background high watermark so only the simulated
  // enqueue-failure callback can reclaim this entry during the assertion.
  init_pool(/*capacity_pages=*/2);

  SizedExternalCache cache;
  auto value = cache.acquire(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  cache.release(kVectorPageSize);
  EXPECT_EQ(kVectorPageSize, memory_pool.external_used());

  constexpr eviction_key_t kOwnerKey = 1;
  version_t version = FindLiveVersion(cache, kOwnerKey);
  ASSERT_NE(0u, version);
  cache.eviction_requeue_failed(kOwnerKey, version);
  EXPECT_EQ(0u, memory_pool.external_used());
  EXPECT_EQ(0u, cache.entry_count());
  EXPECT_EQ(nullptr, cache.retain(kVectorPageSize));
}

TEST_F(BufferPoolTest, ExternalCacheReusesOneQueueMembershipAcrossHits) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/4);

  SizedExternalCache cache;
  auto value = cache.acquire(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  cache.release(kVectorPageSize);

  constexpr eviction_key_t kOwnerKey = 1;
  const version_t version = FindLiveVersion(cache, kOwnerKey);
  ASSERT_NE(0u, version);

  // Repeated 0 -> 1 -> 0 transitions must keep using the existing logical
  // queue item. Generating a new version/item for every hit lets stale queue
  // nodes grow without bound while usage remains below the low watermark.
  for (size_t i = 0; i < 10000; ++i) {
    value = cache.retain(kVectorPageSize);
    ASSERT_NE(nullptr, value);
    cache.release(kVectorPageSize);
  }
  EXPECT_FALSE(cache.is_dead_block(kOwnerKey, version));

  EXPECT_EQ(1u, BlockEvictionQueue::get_instance().batch_recycle(1));
  EXPECT_EQ(0u, memory_pool.external_used());
  EXPECT_EQ(0u, cache.entry_count());
  EXPECT_EQ(nullptr, cache.retain(kVectorPageSize));
}

TEST_F(BufferPoolTest, PinnedExternalCacheEntryStaysQueuedForLaterEviction) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/4);

  SizedExternalCache cache;
  auto value = cache.acquire(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  cache.release(kVectorPageSize);

  value = cache.retain(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  EXPECT_EQ(0u, BlockEvictionQueue::get_instance().batch_recycle(1));
  EXPECT_EQ(kVectorPageSize, memory_pool.external_used());

  cache.release(kVectorPageSize);
  EXPECT_EQ(1u, BlockEvictionQueue::get_instance().batch_recycle(1));
  EXPECT_EQ(0u, memory_pool.external_used());
  EXPECT_EQ(0u, cache.entry_count());
}

TEST_F(BufferPoolTest, ConcurrentLoadsUseSingleFlight) {
  constexpr size_t kThreadCount = 16;
  init_pool(/*capacity_pages=*/4);
  auto state = std::make_shared<BlockingLoadState>();
  BlockingExternalCache cache(BlockingLoader{state});
  std::atomic<size_t> acquired{0};
  std::atomic<bool> release{false};

  std::array<std::thread, kThreadCount> workers;
  for (auto &worker : workers) {
    worker = std::thread([&] {
      auto value = cache.acquire(kVectorPageSize);
      EXPECT_NE(nullptr, value);
      acquired.fetch_add(1, std::memory_order_release);
      while (!release.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      cache.release(kVectorPageSize);
    });
  }
  while (state->load_calls.load(std::memory_order_acquire) == 0) {
    std::this_thread::yield();
  }
  EXPECT_EQ(1u, cache.entry_count());
  auto waiter = ExternalCacheTestPeer::register_waiter(cache, kVectorPageSize);
  state->finish.store(true, std::memory_order_release);
  while (acquired.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  EXPECT_EQ(1u, state->load_calls.load(std::memory_order_acquire));
  EXPECT_EQ(kVectorPageSize, PoolPayloadBudget::get_instance().external_used());
  release.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }
  // Keep one registered waiter descheduled after every real caller leaves.
  EXPECT_FALSE(cache.evict_block(/*owner_key=*/1));
  EXPECT_EQ(kVectorPageSize, PoolPayloadBudget::get_instance().external_used());
  auto value =
      ExternalCacheTestPeer::finish_waiting(cache, kVectorPageSize, waiter);
  ASSERT_NE(nullptr, value);
  EXPECT_EQ(kVectorPageSize, value->size());
  value.reset();
  cache.release(kVectorPageSize);
  EXPECT_EQ(1u, BlockEvictionQueue::get_instance().batch_recycle(1));
  EXPECT_EQ(0u, cache.entry_count());
}

TEST_F(BufferPoolTest, DistinctExternalCacheLoadsAreConcurrentByDefault) {
  constexpr size_t kThreadCount = 2;
  init_pool(/*capacity_pages=*/4);
  auto state = std::make_shared<BlockingLoadState>();
  BlockingExternalCache cache(BlockingLoader{state});
  std::array<std::shared_ptr<std::vector<char>>, kThreadCount> values;
  const std::array<size_t, kThreadCount> keys = {kVectorPageSize,
                                                 kVectorPageSize + 1};

  std::array<std::thread, kThreadCount> workers;
  for (size_t i = 0; i < kThreadCount; ++i) {
    workers[i] = std::thread([&, i] { values[i] = cache.acquire(keys[i]); });
  }

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (state->load_calls.load(std::memory_order_acquire) != kThreadCount &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  const size_t concurrent_loads =
      state->load_calls.load(std::memory_order_acquire);
  state->finish.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }

  EXPECT_EQ(kThreadCount, concurrent_loads);
  EXPECT_EQ(kThreadCount,
            state->max_active_loads.load(std::memory_order_acquire));
  for (size_t i = 0; i < kThreadCount; ++i) {
    ASSERT_NE(nullptr, values[i]);
    cache.release(keys[i]);
  }
}

TEST_F(BufferPoolTest, DistinctExternalCacheLoadsRespectInflightLimit) {
  constexpr size_t kThreadCount = 2;
  init_pool(/*capacity_pages=*/4);
  auto state = std::make_shared<BlockingLoadState>();
  BlockingExternalCache cache(BlockingLoader{state},
                              /*max_concurrent_loads=*/1);
  std::atomic<size_t> ready{0};
  std::atomic<bool> start{false};
  std::array<std::shared_ptr<std::vector<char>>, kThreadCount> values;
  const std::array<size_t, kThreadCount> keys = {kVectorPageSize,
                                                 kVectorPageSize + 1};

  std::array<std::thread, kThreadCount> workers;
  for (size_t i = 0; i < kThreadCount; ++i) {
    workers[i] = std::thread([&, i] {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      values[i] = cache.acquire(keys[i]);
    });
  }
  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);
  while (state->load_calls.load(std::memory_order_acquire) == 0) {
    std::this_thread::yield();
  }
  state->finish.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }

  EXPECT_EQ(kThreadCount, state->load_calls.load(std::memory_order_acquire));
  EXPECT_EQ(1u, state->max_active_loads.load(std::memory_order_acquire));
  for (size_t i = 0; i < kThreadCount; ++i) {
    ASSERT_NE(nullptr, values[i]);
    cache.release(keys[i]);
  }
}

#if GTEST_HAS_DEATH_TEST && !defined(__ANDROID__) && \
    (!defined(__APPLE__) || !TARGET_OS_IPHONE)
TEST_F(BufferPoolTest, ExternalCacheSlotWakeupDoesNotStrandWaiters) {
  const auto run = [this] {
    // Bound the child process even if a worker never wakes up.
    std::thread([] {
      std::this_thread::sleep_for(std::chrono::seconds(30));
      std::_Exit(1);
    }).detach();

    init_pool(/*capacity_pages=*/16);
    if (HasFatalFailure()) return 2;
    auto state = std::make_shared<BlockingLoadState>();
    BlockingExternalCache cache(BlockingLoader{state},
                                /*max_concurrent_loads=*/1);
    const size_t key_a = kVectorPageSize;
    const size_t key_b = kVectorPageSize + 1;
    const size_t key_c = kVectorPageSize + 2;
    // Three loads must wake four queued callers, including three for key B.
    const std::array<size_t, 5> keys = {key_a, key_b, key_b, key_b, key_c};
    const auto acquire = [&cache](size_t key) {
      if (!cache.acquire(key)) std::_Exit(3);
    };
    std::array<std::thread, keys.size()> workers;
    workers.front() = std::thread(acquire, keys.front());
    while (state->load_calls.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    for (size_t i = 1; i < keys.size(); ++i) {
      workers[i] = std::thread(acquire, keys[i]);
    }
    while (ExternalCacheTestPeer::loader_slot_waiters(cache) != keys.size() - 1) {
      std::this_thread::yield();
    }

    state->finish.store(true, std::memory_order_release);
    for (auto &worker : workers) worker.join();
    for (size_t key : keys) cache.release(key);
    return 0;
  };

  // Re-exec so the child does not inherit locks from other threads.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(std::_Exit(run()), testing::ExitedWithCode(0), "");
}
#endif

TEST_F(BufferPoolTest, WaitingExternalLoadRechecksCapacityBeforeLoading) {
  auto &pool = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(2 * kVectorPageSize));
  size_t metadata = 0;
  {
    // Measure peak in-flight metadata, before successful publication releases
    // the synchronization state. First payload + load metadata must fit.
    auto state = std::make_shared<BlockingLoadState>();
    state->finish.store(true, std::memory_order_relaxed);
    BlockingExternalCache probe(BlockingLoader{state});
    ASSERT_NE(nullptr, probe.acquire(1));
    metadata = state->load_metadata.load(std::memory_order_relaxed);
    probe.release(1);
  }
  ASSERT_EQ(0, pool.init(kVectorPageSize + metadata));
  auto state = std::make_shared<BlockingLoadState>();
  BlockingExternalCache cache(BlockingLoader{state},
                              /*max_concurrent_loads=*/1);
  std::shared_ptr<std::vector<char>> first_value;
  std::shared_ptr<std::vector<char>> second_value;

  std::thread first([&] { first_value = cache.acquire(kVectorPageSize); });
  while (state->load_calls.load(std::memory_order_acquire) == 0) {
    std::this_thread::yield();
  }
  std::thread second(
      [&] { second_value = cache.acquire(kVectorPageSize + 1); });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  state->finish.store(true, std::memory_order_release);
  first.join();
  second.join();

  ASSERT_NE(nullptr, first_value);
  EXPECT_EQ(nullptr, second_value);
  EXPECT_EQ(1u, state->load_calls.load(std::memory_order_acquire));
  cache.release(kVectorPageSize);
}

TEST_F(BufferPoolTest, ThrowingPayloadConstructorDoesNotClaimLoaderSlot) {
  init_pool(/*capacity_pages=*/2);
  ThrowingCachePayload::construction_count = 0;
  ThrowingCachePayload::throw_on_construction = 2;
  ThrowingExternalCache cache(/*max_concurrent_loads=*/1);

  EXPECT_THROW(cache.acquire(kVectorPageSize), std::runtime_error);
  ASSERT_EQ(0u, cache.entry_count());

  ThrowingCachePayload::throw_on_construction = 0;
  auto value = cache.acquire(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  cache.release(kVectorPageSize);
}

TEST_F(BufferPoolTest, EmptyLoaderValueRollsBackChargeAndPlaceholder) {
  init_pool(/*capacity_pages=*/2);
  EmptyValueExternalCache cache;

  EXPECT_THROW(cache.acquire(kVectorPageSize), std::runtime_error);
  EXPECT_EQ(0u, cache.entry_count());
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().external_used());

  // The failed placeholder and single-flight state must not poison retries.
  EXPECT_THROW(cache.acquire(kVectorPageSize), std::runtime_error);
  EXPECT_EQ(0u, cache.entry_count());
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().external_used());
}

TEST_F(BufferPoolTest, BatchRecycleBoundsStaleQueueScanning) {
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType discarded;
  while (queue.evict_single_block(discarded)) {
  }

  AlwaysDeadOwner owner;
  BlockEvictionQueue::BlockType stale;
  stale.owner = &owner;
  stale.version = 1;
  for (size_t i = 0; i < 64; ++i) {
    stale.owner_key = i;
    ASSERT_TRUE(queue.add_single_block(stale, 0));
  }

  EXPECT_EQ(0u, queue.batch_recycle(1));
  // A one-item reclaim has 20 attempts split across the occupied tiers.
  constexpr size_t kAttempts = 20;
  EXPECT_EQ(kAttempts, owner.dead_checks);
  EXPECT_EQ(64u - kAttempts, queue.stats().approximate_queue_sizes[0]);
  while (queue.evict_single_block(discarded)) {
  }
  owner.dead_checks = 0;
  for (size_t priority = 0; priority < BlockEvictionQueue::kQueueCount;
       ++priority) {
    for (size_t i = 0; i < 64; ++i) {
      stale.owner_key = priority * 64 + i;
      ASSERT_TRUE(queue.add_single_block(stale, static_cast<int>(priority)));
    }
  }
  EXPECT_EQ(0u, queue.batch_recycle(1));
  constexpr size_t kPerTierAttempts =
      kAttempts / BlockEvictionQueue::kQueueCount;
  EXPECT_EQ(kPerTierAttempts * BlockEvictionQueue::kQueueCount,
            owner.dead_checks);
  for (auto remaining : queue.stats().approximate_queue_sizes) {
    EXPECT_EQ(64u - kPerTierAttempts, remaining);
  }

  queue.set_invalid(&owner);
  while (queue.evict_single_block(discarded)) {
  }
}

TEST_F(BufferPoolTest, HighCardinalityEvictionRemovesKeyMetadata) {
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(/*capacity_pages=*/8);
  SizedExternalCache cache;

  for (size_t key = 1; key <= 256; ++key) {
    auto value = cache.acquire(kVectorPageSize);
    ASSERT_NE(nullptr, value) << "key=" << key;
    cache.release(kVectorPageSize);
  }
  for (size_t attempt = 0; memory_pool.external_used() != 0 && attempt < 256;
       ++attempt) {
    BlockEvictionQueue::get_instance().batch_recycle(64);
  }
  EXPECT_EQ(0u, memory_pool.external_used());
  EXPECT_EQ(0u, cache.entry_count());
}

TEST_F(BufferPoolTest, OwningHandleRejectsNullPool) {
  EXPECT_THROW(
      {
        VecBufferPoolHandle handle(std::shared_ptr<VecBufferPool>{});
        (void)handle;
      },
      std::invalid_argument);
}

TEST_F(BufferPoolTest, ExternalCacheRejectsStaleItemAfterAddressReuse) {
  init_pool(/*capacity_pages=*/4);
  alignas(SizedExternalCache) unsigned char storage[sizeof(SizedExternalCache)];
  constexpr eviction_key_t kOwnerKey = 1;

  auto *first = new (storage) SizedExternalCache();
  auto first_value = first->acquire(kVectorPageSize);
  if (first_value == nullptr) {
    first->~SizedExternalCache();
    FAIL() << "failed to populate first cache";
  }
  first->release(kVectorPageSize);
  version_t stale_version = FindLiveVersion(*first, kOwnerKey);
  first->~SizedExternalCache();
  ASSERT_NE(0u, stale_version);

  auto *second = new (storage) SizedExternalCache();
  auto second_value = second->acquire(kVectorPageSize);
  if (second_value == nullptr) {
    second->~SizedExternalCache();
    FAIL() << "failed to populate replacement cache";
  }
  second->release(kVectorPageSize);
  version_t current_version = FindLiveVersion(*second, kOwnerKey);

  EXPECT_NE(0u, current_version);
  EXPECT_NE(stale_version, current_version);
  EXPECT_TRUE(second->is_dead_block(kOwnerKey, stale_version));
  second->~SizedExternalCache();
}

TEST_F(BufferPoolTest, ExternalCacheUsesExplicitHotEvictionPriority) {
  init_pool(/*capacity_pages=*/2);
  SizedExternalCache cache;
  auto value = cache.acquire(kVectorPageSize);
  ASSERT_NE(nullptr, value);
  EXPECT_EQ(BlockEvictionQueue::kExplicitHotPriority,
            cache.eviction_priority(/*owner_key=*/1));
  cache.release(kVectorPageSize);
}

TEST_F(BufferPoolTest, ExternalReservationTrimsRetainedPageBuffers) {
  constexpr size_t kCapacityPages = 4;
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_pool(kCapacityPages);

  std::vector<char *> pages;
  for (size_t i = 0; i < kCapacityPages; ++i) {
    char *page = nullptr;
    ASSERT_TRUE(memory_pool.try_acquire_buffer(kVectorPageSize, page));
    pages.push_back(page);
  }
  for (char *page : pages) {
    memory_pool.release_buffer(page, kVectorPageSize);
  }

  PoolPayloadBudget::PoolStats cached = memory_pool.stats();
  EXPECT_EQ(0u, cached.used);
  EXPECT_EQ(kCapacityPages * kVectorPageSize, cached.committed);
  EXPECT_EQ(kCapacityPages, cached.free_buffers);
  EXPECT_EQ(1u, cached.slab_count);
  const uint64_t reclaimed_before = cached.slab_reclaimed_pages;

  ASSERT_TRUE(
      memory_pool.try_charge_external(kCapacityPages * kVectorPageSize));
  PoolPayloadBudget::PoolStats charged = memory_pool.stats();
  EXPECT_EQ(kCapacityPages * kVectorPageSize, charged.used);
  EXPECT_EQ(kCapacityPages * kVectorPageSize, charged.committed);
  EXPECT_EQ(0u, charged.page_used);
  EXPECT_EQ(kCapacityPages * kVectorPageSize, charged.external_used);
  EXPECT_EQ(0u, charged.free_buffers);
  EXPECT_EQ(1u, charged.slab_count);
  EXPECT_GE(charged.slab_reclaimed_pages, reclaimed_before + kCapacityPages);

  memory_pool.release_external(kCapacityPages * kVectorPageSize);
  EXPECT_EQ(0u, memory_pool.used());
  EXPECT_EQ(0u, memory_pool.committed());

  pages.clear();
  for (size_t i = 0; i < kCapacityPages; ++i) {
    char *page = nullptr;
    ASSERT_TRUE(memory_pool.try_acquire_buffer(kVectorPageSize, page));
    ASSERT_NE(nullptr, page);
    std::memset(page, static_cast<int>(i + 1), kVectorPageSize);
    EXPECT_EQ(static_cast<char>(i + 1), page[0]);
    EXPECT_EQ(static_cast<char>(i + 1), page[kVectorPageSize - 1]);
    pages.push_back(page);
  }
  EXPECT_EQ(kCapacityPages * kVectorPageSize, memory_pool.committed());
  for (char *page : pages) {
    memory_pool.release_buffer(page, kVectorPageSize);
  }
}

TEST_F(BufferPoolTest, LargeExternalReservationReclaimsMultipleBatches) {
  constexpr size_t kCapacityPages = 512;
  constexpr size_t kExternalPages = 400;
  auto &memory_pool = PoolPayloadBudget::get_instance();
  init_vec_pool(kCapacityPages, /*file_pages=*/kCapacityPages);
  std::string file = new_file(kCapacityPages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  for (size_t page = 0; page < kCapacityPages; ++page) {
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
  }

  ASSERT_TRUE(
      memory_pool.try_charge_external(kExternalPages * kVectorPageSize));
  EXPECT_LE(memory_pool.used(), memory_pool.capacity());
  memory_pool.release_external(kExternalPages * kVectorPageSize);
}

TEST_F(BufferPoolTest, PriorityChangeMigratesQueuedPageBeforeEviction) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/2);
  std::string file = new_file(/*num_pages=*/2);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  ASSERT_TRUE(handle.read_range(kVectorPageSize, kVectorPageSize, data.data()));

  ASSERT_TRUE(pool.set_page_priority(0, VecBufferPool::kHighPriority));
  ASSERT_TRUE(pool.set_page_priority(1, VecBufferPool::kLowPriority));
  ASSERT_EQ(1u, BlockEvictionQueue::get_instance().batch_recycle(1));

  EXPECT_TRUE(pool.is_page_resident(0));
  EXPECT_FALSE(pool.is_page_resident(1));
}

TEST_F(BufferPoolTest, DominantProtectedQueueReceivesAgingSamples) {
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  BlockEvictionQueue::BlockType block;
  for (size_t i = 0; i < 64; ++i) {
    ASSERT_TRUE(
        queue.add_single_block(block, BlockEvictionQueue::kProbationPriority));
  }
  for (size_t i = 0; i < 256; ++i) {
    ASSERT_TRUE(
        queue.add_single_block(block, BlockEvictionQueue::kProtectedPriority));
  }

  const uint64_t aging_before = queue.stats().protected_aging_dequeues;
  // Small explicit batches keep their default policy, while a caller can
  // enable one protected sample independently of its reclaim budget.
  (void)queue.batch_recycle(/*count=*/1);
  EXPECT_EQ(aging_before, queue.stats().protected_aging_dequeues);
  (void)queue.batch_recycle(/*count=*/0, /*age_protected=*/true);
  EXPECT_EQ(aging_before, queue.stats().protected_aging_dequeues);
  (void)queue.batch_recycle(/*count=*/1, /*age_protected=*/true);
  EXPECT_EQ(aging_before + 1, queue.stats().protected_aging_dequeues);
  (void)queue.batch_recycle(/*count=*/7, /*age_protected=*/true);
  EXPECT_EQ(aging_before + 2, queue.stats().protected_aging_dequeues);
  (void)queue.batch_recycle(/*count=*/8, /*age_protected=*/false);
  EXPECT_EQ(aging_before + 2, queue.stats().protected_aging_dequeues);
  (void)queue.batch_recycle(/*count=*/8);
  EXPECT_EQ(aging_before + 3, queue.stats().protected_aging_dequeues);

  while (queue.evict_single_block(item)) {
  }
}

TEST_F(BufferPoolTest, ReadOnlyPoolDefersAdaptivePriorityUntilPressure) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/1);
  std::string file = new_file(/*num_pages=*/1);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));

  EXPECT_EQ(VecBufferPool::kLowPriority, pool.page_table_.eviction_priority(0));
  EXPECT_EQ(0u,
            pool.stats().priority_promotions[VecBufferPool::kNormalPriority]);
}

TEST_F(BufferPoolTest, ReusedReadOnlyPagePromotesAfterPressure) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/4);
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);

  for (size_t page = 0; page < 3; ++page) {
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
  }
  ASSERT_GT(pool.stats().evict, 0u);

  // Keep the target pinned until the policy assertions finish. Otherwise the
  // background CLOCK can demote it between reads or before the assertions.
  size_t pinned_page_id = 0;
  ASSERT_NE(nullptr,
            handle.get_single_page(0, kVectorPageSize, pinned_page_id));
  auto release_pin = ScopeGuard::Make(
      [&handle, pinned_page_id] { handle.release_one(pinned_page_id); });
  ASSERT_TRUE(PoolPayloadBudget::get_instance().under_cache_pressure());

  // Reuse promotion is sampled under pressure. Any run of 16 hits contains a
  // policy sample regardless of the thread-local cursor's starting phase.
  for (size_t i = 0; i < 16; ++i) {
    ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  }
  EXPECT_EQ(VecBufferPool::kNormalPriority,
            pool.page_table_.eviction_priority(0));
  const auto stats = pool.stats();
  EXPECT_EQ(1u, stats.priority_promotions[VecBufferPool::kNormalPriority]);
}

TEST_F(BufferPoolTest, DestructionReleasesPagesDuringConcurrentEviction) {
  constexpr size_t kPages = 8;
  init_vec_pool(/*capacity_pages=*/64, /*file_pages=*/kPages);
  const std::string file = new_file(kPages);
  std::atomic<bool> stop{false};
  std::thread evictor([&] {
    while (!stop.load(std::memory_order_acquire)) {
      BlockEvictionQueue::get_instance().batch_recycle(64);
      std::this_thread::yield();
    }
  });
  auto join_evictor = ScopeGuard::Make([&] {
    stop.store(true, std::memory_order_release);
    evictor.join();
  });

  for (size_t iteration = 0; iteration < 256; ++iteration) {
    SCOPED_TRACE(iteration);
    {
      VecBufferPool pool(file, /*writable=*/false);
      ASSERT_EQ(0, pool.init());
      auto handle = pool.get_handle();
      std::array<block_id_t, kPages> ids;
      std::array<char *, kPages> pages;
      for (size_t page = 0; page < kPages; ++page) {
        ids[page] = page;
      }
      ASSERT_TRUE(handle.acquire_pages(ids.data(), kPages, pages.data()));
      for (size_t page = 0; page < kPages; ++page) {
        ExpectPageContent(pages[page], page);
        pool.page_table_.promote_evict_priority(page,
                                                VecBufferPool::kNormalPriority);
      }
      // Release the pins together so teardown overlaps CLOCK's second chance.
      handle.release_pages(ids.data(), kPages);
    }
    // A CLOCK pass may spare a page. Destruction must still release all page
    // charges. Process-wide queue and slab metadata can remain allocated.
    ASSERT_EQ(0u, MemoryLimitPool::get_instance().stats().page_used);
  }
}

// Keep one resident page below the background-reclaim high watermark so these
// tests can advance the CLOCK/ghost policy deterministically by hand.
constexpr size_t kManualEvictionCapacityPages = 2;

TEST_F(BufferPoolTest, ProtectedPageAgesThroughProbationBeforeEviction) {
  init_table_pool(/*capacity_pages=*/kManualEvictionCapacityPages,
                  /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer,
            table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0));
  table.release_block(/*block_id=*/0);

  ASSERT_TRUE(table.promote_evict_priority(
      /*block_id=*/0, VectorPageTable::kNormalPriority));
  ASSERT_EQ(VectorPageTable::kNormalPriority,
            table.eviction_priority(/*owner_key=*/0));

  // One CLOCK turn consumes recent activity and the next demotes the page.
  // Demotion itself is the probation turn; no unconditional extra second
  // chance is added under pressure.
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(VectorPageTable::kNormalPriority,
            table.eviction_priority(/*owner_key=*/0));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(VectorPageTable::kLowPriority,
            table.eviction_priority(/*owner_key=*/0));
  EXPECT_TRUE(table.evict_block(/*block_id=*/0));

  const auto stats = table.stats();
  EXPECT_EQ(1u, stats.priority_promotions[VectorPageTable::kNormalPriority]);
  EXPECT_EQ(1u, stats.priority_demotions[VectorPageTable::kLowPriority]);
  EXPECT_EQ(1u, stats.evictions_by_priority[VectorPageTable::kLowPriority]);
}

TEST_F(BufferPoolTest, EvictedHotPageGetsProtectedGhostAdmission) {
  init_table_pool(/*capacity_pages=*/kManualEvictionCapacityPages,
                  /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer,
            table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0));
  table.release_block(/*block_id=*/0);

  ASSERT_TRUE(table.promote_evict_priority(
      /*block_id=*/0, VectorPageTable::kNormalPriority));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));  // consume reference
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));  // remember and demote
  ASSERT_TRUE(table.evict_block(/*block_id=*/0));
  ASSERT_EQ(1u, table.stats().ghost_hot_marks);

  char *reloaded = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, reloaded));
  ASSERT_EQ(reloaded, table.set_block_acquired(/*block_id=*/0, reloaded,
                                               /*offset=*/0));
  EXPECT_EQ(VectorPageTable::kNormalPriority,
            table.eviction_priority(/*owner_key=*/0));
  EXPECT_EQ(1u, table.stats().ghost_hot_hits);
  table.release_block(/*block_id=*/0);
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
}

TEST_F(BufferPoolTest, UnusedGhostAdmissionDoesNotRenewItself) {
  init_table_pool(/*capacity_pages=*/kManualEvictionCapacityPages,
                  /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  auto load_page = [&table] {
    char *buffer = nullptr;
    EXPECT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
        kVectorPageSize, buffer));
    if (buffer == nullptr) return false;
    char *installed =
        table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0);
    EXPECT_EQ(buffer, installed);
    if (installed == nullptr) return false;
    table.release_block(/*block_id=*/0);
    return true;
  };

  ASSERT_TRUE(load_page());
  ASSERT_TRUE(table.promote_evict_priority(
      /*block_id=*/0, VectorPageTable::kNormalPriority));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  ASSERT_TRUE(table.evict_block(/*block_id=*/0));

  ASSERT_TRUE(load_page());
  ASSERT_EQ(VectorPageTable::kNormalPriority,
            table.eviction_priority(/*owner_key=*/0));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  EXPECT_FALSE(table.evict_block(/*block_id=*/0));
  ASSERT_TRUE(table.evict_block(/*block_id=*/0));

  ASSERT_TRUE(load_page());
  EXPECT_EQ(VectorPageTable::kLowPriority,
            table.eviction_priority(/*owner_key=*/0));
  const auto stats = table.stats();
  EXPECT_EQ(1u, stats.ghost_hot_marks);
  EXPECT_EQ(1u, stats.ghost_hot_hits);
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
}

TEST_F(BufferPoolTest, ReusedGhostAdmissionRenewsHotHistory) {
  init_table_pool(/*capacity_pages=*/kManualEvictionCapacityPages,
                  /*entry_num=*/1);
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  auto load_page = [&table] {
    char *buffer = nullptr;
    EXPECT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
        kVectorPageSize, buffer));
    if (buffer == nullptr) return false;
    char *installed =
        table.set_block_acquired(/*block_id=*/0, buffer, /*offset=*/0);
    EXPECT_EQ(buffer, installed);
    if (installed == nullptr) return false;
    table.release_block(/*block_id=*/0);
    return true;
  };
  auto age_and_evict = [&table] {
    EXPECT_FALSE(table.evict_block(/*block_id=*/0));
    EXPECT_FALSE(table.evict_block(/*block_id=*/0));
    return table.evict_block(/*block_id=*/0);
  };

  ASSERT_TRUE(load_page());
  ASSERT_TRUE(table.promote_evict_priority(
      /*block_id=*/0, VectorPageTable::kNormalPriority));
  ASSERT_TRUE(age_and_evict());

  ASSERT_TRUE(load_page());
  // Validate the ghost admission through the sampled reuse path.
  for (size_t i = 0; i < 16; ++i) {
    char *reused = table.acquire_block(/*block_id=*/0);
    ASSERT_NE(nullptr, reused);
    table.release_block(/*block_id=*/0);
  }
  ASSERT_TRUE(age_and_evict());

  ASSERT_TRUE(load_page());
  EXPECT_EQ(VectorPageTable::kNormalPriority,
            table.eviction_priority(/*owner_key=*/0));
  const auto stats = table.stats();
  EXPECT_EQ(2u, stats.ghost_hot_marks);
  EXPECT_EQ(2u, stats.ghost_hot_hits);
  EXPECT_TRUE(table.force_evict_block(/*block_id=*/0));
}

TEST_F(BufferPoolTest, ReusedPageSurvivesContinuousColdStream) {
  constexpr size_t kFilePages = 32;
  // Keep three resident pages at the low watermark of a four-page pool.
  // Reclaim one page explicitly per cold read so background scheduling cannot
  // change the policy assertions below.
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/kFilePages);
  std::string file = new_file(kFilePages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  auto &queue = BlockEvictionQueue::get_instance();

  for (size_t page = 1; page <= 3; ++page) {
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
  }
  ASSERT_EQ(1u, queue.batch_recycle(1));
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  ASSERT_TRUE(
      ::zvec::ailego::PoolPayloadBudget::get_instance().under_cache_pressure());
  // Cover the thread-local sampling phase before testing retention. The hot
  // page remains unpinned during every eviction in the cold stream.
  for (size_t i = 0; i < 16; ++i) {
    ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  }
  ASSERT_EQ(VecBufferPool::kNormalPriority,
            pool.page_table_.eviction_priority(0));

  for (size_t page = 4; page < kFilePages; ++page) {
    ASSERT_EQ(1u, queue.batch_recycle(1));
    ASSERT_TRUE(pool.is_page_resident(0));
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
    ExpectPageContent(data.data(), page);
    ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
    ExpectPageContent(data.data(), 0);
  }

  const auto stats = pool.stats();
  EXPECT_EQ(kFilePages, stats.miss);
  EXPECT_GT(stats.priority_promotions[VecBufferPool::kNormalPriority], 0u);
  EXPECT_GT(stats.evictions_by_priority[VecBufferPool::kLowPriority], 0u);
  EXPECT_EQ(0u, stats.evictions_by_priority[VecBufferPool::kNormalPriority]);
}

TEST_F(BufferPoolTest, WritablePoolDoesNotAdaptReadPriority) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/1, /*writable=*/true);
  std::string file = new_file(/*num_pages=*/1);

  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));

  EXPECT_EQ(VecBufferPool::kLowPriority, pool.page_table_.eviction_priority(0));
  EXPECT_EQ(0u,
            pool.stats().priority_promotions[VecBufferPool::kNormalPriority]);
}

TEST_F(BufferPoolTest, WritablePrefetchUsesClaimedLoadPath) {
  constexpr size_t kPageCount = 2;
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/kPageCount,
                /*writable=*/true);
  std::string file = new_file(kPageCount);

  VecBufferPool pool(file, /*writable=*/true);
  ASSERT_EQ(pool.init(), 0);

  pool.prefetch_pages(/*first_page=*/0, /*page_count=*/kPageCount,
                      VecBufferPool::kHighPriority);

  EXPECT_EQ(kPageCount, pool.stats().miss);
  for (block_id_t page_id = 0; page_id < kPageCount; ++page_id) {
    char *page = pool.try_acquire_buffer(page_id);
    ASSERT_NE(nullptr, page);
    ExpectPageContent(page, page_id);
    EXPECT_EQ(VecBufferPool::kHighPriority,
              pool.page_table_.eviction_priority(page_id));
    pool.page_table_.release_block(page_id);
  }
}

TEST_F(BufferPoolTest, BypassReadDoesNotAdmitPage) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/4);
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  ASSERT_TRUE(
      handle.read_range_bypass(kVectorPageSize, kVectorPageSize, data.data()));

  ExpectPageContent(data.data(), 1);
  EXPECT_FALSE(pool.is_page_resident(1));
  auto stats = pool.stats();
  EXPECT_EQ(1u, stats.bypass_reads);
  EXPECT_EQ(kVectorPageSize, stats.bypass_bytes);
  EXPECT_EQ(1u, stats.bypass_io_requests);
  EXPECT_EQ(0u, stats.miss);
}

TEST_F(BufferPoolTest, OptionalPreparationIsSequentialCorrectAndIdempotent) {
  init_vec_pool(/*capacity_pages=*/128, /*file_pages=*/32);
  VecBufferPool pool(new_file(32), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  const auto prepared = pool.prepare_pages_if_fits(2, 16);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kComplete, prepared.status);
  EXPECT_EQ(16u, prepared.pages_loaded);
  EXPECT_EQ(16 * kVectorPageSize, prepared.bytes_read);
  EXPECT_FALSE(pool.is_page_resident(0));
  EXPECT_FALSE(pool.is_page_resident(18));
  auto handle = pool.get_handle();
  std::vector<char> page(kVectorPageSize);
  for (size_t id = 2; id < 18; ++id) {
    EXPECT_TRUE(pool.is_page_resident(id));
    ASSERT_TRUE(
        handle.read_range(id * kVectorPageSize, page.size(), page.data()));
    ExpectPageContent(page.data(), id);
  }
  const auto again = pool.prepare_pages_if_fits(2, 16);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kComplete, again.status);
  EXPECT_EQ(0u, again.pages_loaded);
  EXPECT_EQ(0u, again.bytes_read);
}

TEST_F(BufferPoolTest, OptionalPreparationSkipsWithoutEvictingResidentPages) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/64);
  VecBufferPool pool(new_file(64), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  ASSERT_TRUE(handle.read_range(0, data.size(), data.data()));
  const auto evicted = pool.stats().evict;
  const auto prepared = pool.prepare_pages_if_fits(1, 63);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped, prepared.status);
  EXPECT_EQ(0u, prepared.bytes_read);
  EXPECT_EQ(evicted, pool.stats().evict);
  EXPECT_TRUE(pool.is_page_resident(0));
  EXPECT_FALSE(pool.is_page_resident(1));
}

TEST_F(BufferPoolTest, OptionalPreparationRejectsWritableAndInvalidRanges) {
  init_vec_pool(/*capacity_pages=*/128, /*file_pages=*/32, /*writable=*/true);
  VecBufferPool writable(new_file(32), /*writable=*/true);
  ASSERT_EQ(0, writable.init());
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped,
            writable.prepare_pages_if_fits(0, 2).status);
  VecBufferPool read_only(new_file(32), /*writable=*/false);
  ASSERT_EQ(0, read_only.init());
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped,
            read_only.prepare_pages_if_fits(31, 2).status);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped,
            read_only.prepare_pages_if_fits(0, SIZE_MAX).status);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped,
            read_only.prepare_pages_if_fits(SIZE_MAX, 1).status);
}

TEST_F(BufferPoolTest, ConcurrentOptionalPreparationsShareOneBudget) {
  constexpr size_t pages = 1024;
  const size_t metadata = VecBufferPool::metadata_bytes_for_page_count(pages);
  // One file plus its temporary read buffer must fit below the background
  // reclaim watermark. A second file plus scratch must still be refused.
  // Otherwise a slow reader races normal background eviction, rather than
  // testing the shared optional-preparation admission decision.
  ASSERT_EQ(0,
            PoolPayloadBudget::get_instance().init(
                (2 * pages + pages / 2 + 64) * kVectorPageSize + 2 * metadata));
  VecBufferPool a(new_file(pages), /*writable=*/false);
  VecBufferPool b(new_file(pages), /*writable=*/false);
  ASSERT_EQ(0, a.init());
  ASSERT_EQ(0, b.init());
  std::atomic<int> ready{0};
  std::array<VecBufferPool::PrepareResult, 2> results;
  auto run = [&](VecBufferPool &pool, size_t slot) {
    ready.fetch_add(1);
    while (ready.load() != 2) std::this_thread::yield();
    results[slot] = pool.prepare_pages_if_fits(0, pages);
  };
  std::thread x(run, std::ref(a), 0), y(run, std::ref(b), 1);
  x.join();
  y.join();
  EXPECT_EQ(pages, results[0].pages_loaded + results[1].pages_loaded);
  EXPECT_EQ(
      1, int(results[0].status == VecBufferPool::PrepareStatus::kComplete) +
             int(results[1].status == VecBufferPool::PrepareStatus::kComplete));
  EXPECT_EQ(0u, a.stats().evict + b.stats().evict);
  EXPECT_LE(MemoryLimitPool::get_instance().used(),
            MemoryLimitPool::get_instance().capacity());
}

TEST_F(BufferPoolTest, OptionalPreparationYieldsToProcessPressure) {
  init_vec_pool(/*capacity_pages=*/128, /*file_pages=*/32);
  VecBufferPool pool(new_file(32), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  auto &memory = MemoryLimitPool::get_instance();
  ASSERT_TRUE(memory.configure_process_rss_limit(1UL << 30));
  memory.set_memory_pressure(ProcessRssBudget::PressureLevel::kCritical);
  const auto prepared = pool.prepare_pages_if_fits(0, 32);
  memory.set_memory_pressure(ProcessRssBudget::PressureLevel::kNormal);
  EXPECT_TRUE(memory.configure_process_rss_limit(0));
  EXPECT_EQ(VecBufferPool::PrepareStatus::kSkipped, prepared.status);
  EXPECT_EQ(0u, prepared.bytes_read);
}

TEST_F(BufferPoolTest, OptionalPreparationPreservesAnotherReadersLoadClaim) {
  init_vec_pool(/*capacity_pages=*/128, /*file_pages=*/32);
  VecBufferPool pool(new_file(32), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            pool.page_table_.try_claim_block_load(0));
  const auto prepared = pool.prepare_pages_if_fits(0, 16);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kPressure, prepared.status);
  EXPECT_EQ(15u, prepared.pages_loaded);
  EXPECT_TRUE(pool.page_table_.cancel_block_load(0));
  const auto finished = pool.prepare_pages_if_fits(0, 16);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kComplete, finished.status);
  EXPECT_EQ(1u, finished.pages_loaded);
}

TEST_F(BufferPoolTest, OptionalPreparationReportsReadFailureWithoutPublishing) {
  init_vec_pool(/*capacity_pages=*/128, /*file_pages=*/32);
  const std::string file = new_file(32);
  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  FILE *truncated = std::fopen(file.c_str(), "wb");
  ASSERT_NE(nullptr, truncated);
  std::fclose(truncated);
  const auto prepared = pool.prepare_pages_if_fits(0, 16);
  EXPECT_EQ(VecBufferPool::PrepareStatus::kReadError, prepared.status);
  EXPECT_EQ(0u, prepared.pages_loaded);
  EXPECT_EQ(0u, prepared.bytes_read);
  EXPECT_FALSE(pool.is_page_resident(0));
}

TEST_F(BufferPoolTest, ReadAndPrefetchRangesRejectOverflow) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2);
  std::string file = new_file(/*num_pages=*/2);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);

  EXPECT_FALSE(
      handle.read_range(std::numeric_limits<size_t>::max(), 2, data.data()));
  EXPECT_FALSE(handle.read_range(pool.file_size() - 1, 2, data.data()));
  handle.prefetch_range(std::numeric_limits<size_t>::max(),
                        std::numeric_limits<size_t>::max());
  EXPECT_EQ(0u, pool.stats().miss);
}

#if defined(__linux__)
TEST_F(BufferPoolTest, AioAdmissionUsesFreeCapacityBeforeEviction) {
  init_vec_pool(/*capacity_pages=*/8, /*file_pages=*/4);
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  if (!pool.aio_enabled()) {
    GTEST_SKIP() << "no asynchronous backend is available";
  }
  EXPECT_EQ(current_io_backend_type(), pool.io_backend_type());
  EXPECT_NE(IOBackendType::kPread, pool.io_backend_type());

  char *resident = pool.acquire_buffer(/*page_id=*/0);
  ASSERT_NE(nullptr, resident);
  pool.page_table_.release_block(/*block_id=*/0);
  const uint64_t evictions_before = pool.stats().evict;

  pool.prefetch_pages_aio(/*first_page=*/1, /*page_count=*/2);

  EXPECT_TRUE(pool.is_page_resident(0));
  EXPECT_TRUE(pool.is_page_resident(1));
  EXPECT_TRUE(pool.is_page_resident(2));
  EXPECT_EQ(evictions_before, pool.stats().evict);
}
#endif

// Scattered acquisition is storage-level functionality: it preserves caller
// order, deduplicates cold I/O internally, and still returns one independent
// pin for every occurrence of a duplicate page id.
#if defined(__linux__) && !defined(__ANDROID__)
namespace {
struct BatchReadAioState {
  bool partial_submit{false};
  bool fail_wait{false};
  bool duplicate_completion{false};
  std::function<void()> before_completion;
  std::array<struct iocb *, 2> submitted{};
  size_t accepted{0};
};

thread_local BatchReadAioState *batch_read_aio = nullptr;

int BatchReadSubmit(io_context_t, long count, struct iocb *requests[]) {
  if (count < 1 || count > 2) return -EINVAL;
  auto &state = *batch_read_aio;
  state.accepted = state.partial_submit ? 1 : static_cast<size_t>(count);
  std::copy_n(requests, state.accepted, state.submitted.begin());
  return static_cast<int>(state.accepted);
}

int BatchReadGetEvents(io_context_t, long, long, struct io_event *events,
                       struct timespec *) {
  auto &state = *batch_read_aio;
  // Allocation shortage and partial submission have both cancelled page 1
  // before reaching this point. Hold this batch until a new loader owns it.
  if (state.before_completion) state.before_completion();
  if (state.fail_wait) return -EIO;
  for (size_t i = 0; i < state.accepted; ++i) {
    auto *request = state.submitted[state.duplicate_completion ? 0 : i];
    events[i] = {};
    events[i].data = request->data;
    events[i].obj = request;
    events[i].res = ::pread(request->aio_fildes, request->u.c.buf,
                            request->u.c.nbytes, request->u.c.offset);
  }
  return static_cast<int>(state.accepted);
}

void ExpectFailedBatchPreservesNewLoader(VecBufferPool &pool,
                                         bool partial_submit,
                                         bool fail_wait = false) {
  auto &loader = LibAioLoader::Instance();
  if (!loader.load()) {
    GTEST_SKIP() << "libaio is unavailable";
  }
  char *retry_buffer = nullptr;
  ASSERT_TRUE(MemoryLimitPool::get_instance().try_acquire_buffer(
      kVectorPageSize, retry_buffer));

  std::promise<void> start_retry;
  auto start = start_retry.get_future();
  std::promise<void> retry_claimed;
  auto claimed = retry_claimed.get_future();
  std::promise<void> finish_retry;
  auto finish = finish_retry.get_future();
  std::once_flag start_once;
  auto allow_retry = [&] {
    std::call_once(start_once, [&] { start_retry.set_value(); });
  };
  std::thread retry([&] {
    start.wait();
    const auto claim = pool.page_table_.try_claim_block_load(1);
    EXPECT_EQ(VectorPageTable::LoadClaimResult::kClaimed, claim);
    retry_claimed.set_value();
    // Keep the replacement claim in kLoading until the failed batch and
    // its cleanup guard have both exited.
    finish.wait();
    if (claim != VectorPageTable::LoadClaimResult::kClaimed) {
      MemoryLimitPool::get_instance().release_buffer(retry_buffer,
                                                     kVectorPageSize);
      return;
    }
    EXPECT_EQ(static_cast<ssize_t>(kVectorPageSize),
              ::pread(pool.file_descriptor(), retry_buffer, kVectorPageSize,
                      kVectorPageSize));
    char *installed = pool.page_table_.publish_claimed_block(1, retry_buffer,
                                                             kVectorPageSize);
    EXPECT_EQ(retry_buffer, installed);
    if (installed) {
      ExpectPageContent(installed, 1);
      pool.page_table_.release_block(1);
    }
  });

  BatchReadAioState state;
  state.partial_submit = partial_submit;
  state.fail_wait = fail_wait;
  state.before_completion = [&] {
    allow_retry();
    EXPECT_EQ(std::future_status::ready,
              claimed.wait_for(std::chrono::seconds(5)));
  };
  const auto original_submit = loader.io_submit;
  const auto original_getevents = loader.io_getevents;
  loader.io_submit = BatchReadSubmit;
  loader.io_getevents = BatchReadGetEvents;
  bool loaded = true;
  // A fresh thread owns the real libaio context; join also destroys that
  // context before restoring the process-wide function pointers.
  std::thread batch([&] {
    batch_read_aio = &state;
    const std::array<block_id_t, 2> pages{{0, 1}};
    loaded = VecBufferPoolAioTestPeer::load(pool, pages.data(), pages.size());
    batch_read_aio = nullptr;
  });
  batch.join();
  loader.io_submit = original_submit;
  loader.io_getevents = original_getevents;
  EXPECT_FALSE(loaded);
  EXPECT_EQ(1u, state.accepted);
  allow_retry();  // Also release the worker if setup failed unexpectedly.
  claimed.wait();
  EXPECT_TRUE(pool.page_table_.has_residency_activity(1));
  finish_retry.set_value();
  retry.join();
}
}  // namespace

TEST_F(BufferPoolTest, AioPartialSubmitDoesNotCancelReplacementLoad) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  QueueResidentSampleTestPeer::stop_background();
  ExpectFailedBatchPreservesNewLoader(pool, /*partial_submit=*/true);
}

TEST_F(BufferPoolTest, AioAllocationShortageDoesNotCancelReplacementLoad) {
  // The retry buffer consumes one of two available pages. The first batch
  // can allocate only page 0 and must release its claim on page 1.
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  QueueResidentSampleTestPeer::stop_background();
  ExpectFailedBatchPreservesNewLoader(pool, /*partial_submit=*/false);
}

TEST_F(BufferPoolTest, AioWaitFailureDoesNotCancelReplacementLoad) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  QueueResidentSampleTestPeer::stop_background();
  ExpectFailedBatchPreservesNewLoader(pool, /*partial_submit=*/true,
                                      /*fail_wait=*/true);
}

TEST_F(BufferPoolTest, AioDuplicateCompletionDoesNotPublishOrPoisonRetry) {
  auto &loader = LibAioLoader::Instance();
  if (!loader.load()) GTEST_SKIP() << "libaio is unavailable";
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/2);
  VecBufferPool pool(new_file(2), /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  QueueResidentSampleTestPeer::stop_background();

  BatchReadAioState state;
  state.duplicate_completion = true;
  const auto original_submit = loader.io_submit;
  const auto original_getevents = loader.io_getevents;
  loader.io_submit = BatchReadSubmit;
  loader.io_getevents = BatchReadGetEvents;
  std::thread batch([&] {
    batch_read_aio = &state;
    const std::array<block_id_t, 2> pages{{0, 1}};
    EXPECT_FALSE(
        VecBufferPoolAioTestPeer::load(pool, pages.data(), pages.size()));
    EXPECT_FALSE(pool.is_page_resident(0));
    EXPECT_FALSE(pool.is_page_resident(1));
    state.duplicate_completion = false;
    EXPECT_TRUE(
        VecBufferPoolAioTestPeer::load(pool, pages.data(), pages.size()));
    EXPECT_TRUE(pool.is_page_resident(0));
    EXPECT_TRUE(pool.is_page_resident(1));
    batch_read_aio = nullptr;
  });
  batch.join();
  loader.io_submit = original_submit;
  loader.io_getevents = original_getevents;
}
#endif

TEST_F(BufferPoolTest, BatchAcquireScatteredPagesWithDuplicates) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/32);
  std::string file = new_file(/*num_pages=*/32);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  const block_id_t page_ids[] = {7, 1, 7, 31, 0, 16};
  char *pages[sizeof(page_ids) / sizeof(page_ids[0])] = {};
  constexpr size_t count = sizeof(page_ids) / sizeof(page_ids[0]);

  ASSERT_TRUE(handle.acquire_pages(page_ids, count, pages));
  for (size_t i = 0; i < count; ++i) {
    ASSERT_NE(pages[i], nullptr);
    ExpectPageContent(pages[i], page_ids[i]);
  }
  EXPECT_EQ(pages[0], pages[2]);

  handle.release_pages(page_ids, count);
  for (block_id_t page_id : page_ids) {
    EXPECT_TRUE(pool.page_table_.is_released(page_id));
  }
}

TEST_F(BufferPoolTest, ConcurrentBatchLoadsPopulateEachPageOnce) {
  static constexpr size_t kPageCount = 128;
  constexpr size_t kThreadCount = 8;
  std::string file = new_file(kPageCount);
  // SetUp leaves a zero-capacity pool. Producers can reuse old queue blocks
  // there, but allocating a new producer must wait for a real warmup budget.
  init_vec_pool(/*capacity_pages=*/4096, /*file_pages=*/kPageCount);
  ASSERT_FALSE(HasFatalFailure());

  VecBufferPool pool(file, /*writable=*/false);
  // The handle only references the pool; workers wait until init completes.
  auto handle = pool.get_handle();
  std::array<block_id_t, kPageCount> page_ids{};
  for (size_t i = 0; i < kPageCount; ++i) {
    page_ids[i] = static_cast<block_id_t>(i);
  }

  std::atomic<size_t> ready{0};
  std::atomic<size_t> warmed{0};
  std::atomic<bool> start{false};
  std::atomic<bool> cancelled{false};
  std::atomic<size_t> succeeded{0};
  std::atomic<size_t> loaded{0};
  std::array<std::thread, kThreadCount> workers;
  auto join_workers = ScopeGuard::Make([&] {
    cancelled.store(true, std::memory_order_release);
    start.store(true, std::memory_order_release);
    for (auto &worker : workers)
      if (worker.joinable()) worker.join();
  });
  for (auto &worker : workers) {
    worker = std::thread([&] {
      std::array<char *, kPageCount> pages{};
      bool producer_ready = true;
      auto &queue = BlockEvictionQueue::get_instance();
      for (size_t i = 0; i < BlockEvictionQueue::kQueueCount; ++i)
        producer_ready =
            queue.add_single_block({}, static_cast<int>(i)) && producer_ready;
      if (producer_ready) warmed.fetch_add(1, std::memory_order_release);
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      if (cancelled.load(std::memory_order_acquire)) return;
      const bool acquired =
          handle.acquire_pages(page_ids.data(), page_ids.size(), pages.data());
      if (acquired) {
        bool valid = true;
        for (size_t i = 0; i < kPageCount; ++i) {
          valid = valid && pages[i] != nullptr &&
                  pages[i][0] == static_cast<char>(i & 0xff);
        }
        if (valid) succeeded.fetch_add(1, std::memory_order_release);
      }
      loaded.fetch_add(1, std::memory_order_release);
      // Keep the shared pages pinned until every caller has finished loading.
      // Eviction after an early release is valid, but not a single-flight bug.
      while (loaded.load(std::memory_order_acquire) != kThreadCount) {
        std::this_thread::yield();
      }
      if (acquired) handle.release_pages(page_ids.data(), page_ids.size());
    });
  }
  while (ready.load(std::memory_order_acquire) != kThreadCount) {
    std::this_thread::yield();
  }
  ASSERT_EQ(kThreadCount, warmed.load(std::memory_order_acquire));
  // Include all live producers in the queue baseline before assigning the
  // payload allowance. Otherwise lazy producer registration can evict the
  // first batch between population and pinning, which is valid cache pressure.
  init_vec_pool(/*capacity_pages=*/4096, /*file_pages=*/kPageCount);
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_EQ(pool.init(), 0);
  start.store(true, std::memory_order_release);
  for (auto &worker : workers) {
    worker.join();
  }

  EXPECT_EQ(kThreadCount, succeeded.load(std::memory_order_acquire));
  const auto stats = pool.stats();
  EXPECT_EQ(kPageCount, stats.miss);
  EXPECT_EQ(0u, stats.evict);
}

TEST_F(BufferPoolTest, BatchMissesRemainProbationUntilLaterReuse) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/4);
  // Check miss/reuse priorities with foreground eviction. Background reclaim
  // could evict the populated miss before acquire_pages obtains its pin.
  QueueResidentSampleTestPeer::stop_background();
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  for (size_t page = 2; page < 4; ++page) {
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
  }
  ASSERT_TRUE(handle.read_range(0, kVectorPageSize, data.data()));
  ASSERT_GT(pool.stats().evict, 0u);

  const block_id_t page_ids[] = {1};
  char *pages[1] = {};

  ASSERT_TRUE(handle.acquire_pages(page_ids, 1, pages));
  // Retain the initial miss pin through the probation assertion and the
  // later sampled reuse promotion.
  auto release_pin = ScopeGuard::Make(
      [&handle, &page_ids] { handle.release_pages(page_ids, 1); });
  ASSERT_TRUE(PoolPayloadBudget::get_instance().under_cache_pressure());
  EXPECT_EQ(VecBufferPool::kLowPriority, pool.page_table_.eviction_priority(1));

  for (size_t i = 0; i < 16; ++i) {
    ASSERT_TRUE(handle.acquire_pages(page_ids, 1, pages));
    handle.release_pages(page_ids, 1);
  }
  EXPECT_EQ(VecBufferPool::kNormalPriority,
            pool.page_table_.eviction_priority(1));
}

TEST_F(BufferPoolTest, BatchAcquireRollsBackPinsOnInvalidPage) {
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/4);
  std::string file = new_file(/*num_pages=*/4);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  const block_id_t page_ids[] = {1, 4};
  char *pages[2] = {};
  EXPECT_FALSE(handle.acquire_pages(page_ids, 2, pages));
  EXPECT_EQ(pages[0], nullptr);
  EXPECT_EQ(pages[1], nullptr);
  EXPECT_TRUE(pool.page_table_.is_released(1));
}

#if defined(__APPLE__)
TEST_F(BufferPoolTest, DarwinBypassDrainsShortBatchBeforeRetry) {
  init_vec_pool(/*capacity_pages=*/16, /*file_pages=*/4);
  const std::string file = new_file(/*num_pages=*/4);
  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(0, pool.init());
  std::array<char, 71> short_read{}, good_read{};
  const VecBufferPool::ReadRange ranges[] = {
      {3 * kVectorPageSize, short_read.size(), short_read.data()},
      {kVectorPageSize + 17, good_read.size(), good_read.data()}};
  ASSERT_EQ(0, ::truncate(file.c_str(), 3 * kVectorPageSize));
  EXPECT_FALSE(pool.read_ranges_bypass(ranges, 2));
  // A failed first request must not return while later destinations are used.
  EXPECT_EQ(std::string(good_read.size(), '\1'),
            std::string(good_read.data(), good_read.size()));
  ASSERT_EQ(0, ::truncate(file.c_str(), 4 * kVectorPageSize));
  ASSERT_TRUE(pool.read_ranges_bypass(ranges, 2));
  EXPECT_EQ(std::string(short_read.size(), '\0'),
            std::string(short_read.data(), short_read.size()));
}

#endif

// ---------------------------------------------------------------------------
// 2. Re-touching a small hot set under memory pressure should trigger the CLOCK
//    second-chance path (pages spared instead of evicted) and keep them hot.
// ---------------------------------------------------------------------------
TEST_F(BufferPoolTest, SecondChanceKeepsHotSet) {
  const size_t num_pages = 128;
  init_vec_pool(/*capacity_pages=*/32, /*file_pages=*/num_pages);
  std::string file = new_file(num_pages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  std::vector<char> buf(kVectorPageSize);
  auto read_page = [&](size_t p) {
    ASSERT_TRUE(
        handle.read_range(p * kVectorPageSize, kVectorPageSize, buf.data()));
    ExpectPageContent(buf.data(), p);
  };

  // Keep a small hot set (0..7) genuinely hot by re-touching it frequently
  // during the cold scan so its reuse distance stays below the pool capacity
  // (32).  A plain round-by-round scan touches every page once per round
  // (reuse distance 128 >> capacity): the hot set is evicted before it can be
  // re-hit, which is correct scan-resistant behavior but never exercises the
  // second-chance path.  Interleaving creates real reuse -- the hot pages
  // stay resident (hits) and carry a set reference bit when the evictor
  // reaches them, so it spares them (second chance).
  for (int round = 0; round < 20; ++round) {
    for (size_t c = 8; c < num_pages; ++c) {
      read_page(c);                                   // cold churn
      if ((c & 7u) == 0u) {                           // every 8 cold pages...
        for (size_t h = 0; h < 8; ++h) read_page(h);  // ...re-touch hot set
      }
    }
  }

  VecBufferPool::Stats s = pool.stats();
  EXPECT_GT(s.hit, 0u);
  EXPECT_GT(s.evict, 0u);

  // The workload above intentionally leaves eviction scheduling
  // nondeterministic. Pin one resident page while setting its CLOCK bit so
  // either this thread or the background reclaimer must consume a second
  // chance after the pin is released.
  const block_id_t hot_page = 0;
  char *hot_buffer = nullptr;
  ASSERT_TRUE(handle.acquire_pages(&hot_page, 1, &hot_buffer));
  ASSERT_NE(nullptr, hot_buffer);
  pool.page_table_.set_evict_priority(hot_page, VecBufferPool::kLowPriority);
  ASSERT_TRUE(pool.page_table_.promote_evict_priority(
      hot_page, VecBufferPool::kNormalPriority));
  const uint64_t second_chance_before = pool.stats().second_chance;
  handle.release_pages(&hot_page, 1);
  (void)pool.page_table_.evict_block(hot_page);
  ASSERT_TRUE(pool.page_table_.wait_for_block_transition(hot_page));
  EXPECT_GT(pool.stats().second_chance, second_chance_before);
}

// ---------------------------------------------------------------------------
// 3. The background evictor should proactively reclaim resident-but-released
//    pages down to the low watermark (75%) without any foreground eviction.
// ---------------------------------------------------------------------------
TEST_F(BufferPoolTest, BackgroundReclaimsToLowWatermark) {
  const size_t cap_pages = 64;
  const size_t num_pages = 64;
  init_vec_pool(cap_pages, /*file_pages=*/num_pages);
  std::string file = new_file(num_pages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();

  // Read every page individually so each becomes resident then released,
  // filling the pool close to capacity.
  std::vector<char> buf(kVectorPageSize);
  for (size_t p = 0; p < num_pages; ++p) {
    ASSERT_TRUE(
        handle.read_range(p * kVectorPageSize, kVectorPageSize, buf.data()));
  }

  auto &mp = PoolPayloadBudget::get_instance();
  const size_t low = cap_pages * kVectorPageSize / 4 * 3;  // 75% page budget
  // Poll up to ~2s for the background thread to reclaim down to the low mark.
  for (int i = 0; i < 200 && mp.stats().page_used > low + kVectorPageSize;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_LE(mp.stats().page_used, low + kVectorPageSize);
  EXPECT_GT(mp.stats().bg_evicted_buffers, 0u);
}

TEST_F(BufferPoolTest, BackgroundReclaimPreservesTinyWorkingSet) {
  constexpr size_t kCapacityPages = 3;
  init_background_vec_pool(kCapacityPages, /*file_pages=*/kCapacityPages);
  std::string file = new_file(kCapacityPages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const uint64_t evicted_before = memory_pool.stats().bg_evicted_buffers;

  // The first two pages are released before the third allocation triggers
  // reclaim. A fixed 64-page batch would evict both (and possibly the third),
  // although freeing one page is enough to reach the 2.25-page low watermark.
  std::vector<char> data(kVectorPageSize);
  for (size_t page = 0; page < kCapacityPages; ++page) {
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
    ExpectPageContent(data.data(), page);
  }

  // Observe completion of the batch, not just its first buffer release.
  for (int i = 0;
       i < 200 && memory_pool.stats().bg_evicted_buffers == evicted_before;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto stats = memory_pool.stats();
  EXPECT_EQ(1u, stats.bg_evicted_buffers - evicted_before);
  EXPECT_EQ(2 * kVectorPageSize, stats.page_used);
}

TEST_F(BufferPoolTest, SmallBackgroundReclaimAgesDominantProtectedQueue) {
  constexpr size_t kProtectedPages = 12;
  constexpr size_t kFilePages = kProtectedPages + 1;
  init_background_vec_pool(/*capacity_pages=*/16, /*file_pages=*/kFilePages);
  std::string file = new_file(kFilePages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  auto handle = pool.get_handle();
  std::vector<char> data(kVectorPageSize);
  // Fill exactly to the low watermark with protected pages. Set priorities
  // before loading so their queue entries already have the right priority.
  for (size_t page = 0; page < kProtectedPages; ++page) {
    ASSERT_TRUE(pool.set_page_priority(page, VecBufferPool::kNormalPriority));
    ASSERT_TRUE(handle.read_range(page * kVectorPageSize, kVectorPageSize,
                                  data.data()));
  }

  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  auto &queue = BlockEvictionQueue::get_instance();
  const uint64_t aging_before = queue.stats().protected_aging_dequeues;
  const uint64_t evicted_before = memory_pool.stats().bg_evicted_buffers;
  // One probation page exceeds the low watermark by exactly one page.
  ASSERT_TRUE(handle.read_range(kProtectedPages * kVectorPageSize,
                                kVectorPageSize, data.data()));
  ExpectPageContent(data.data(), kProtectedPages);
  for (int i = 0;
       i < 200 && memory_pool.stats().bg_evicted_buffers == evicted_before;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  EXPECT_EQ(aging_before + 1, queue.stats().protected_aging_dequeues);
  EXPECT_EQ(1u, pool.stats().priority_demotions[VecBufferPool::kLowPriority]);
  const auto stats = memory_pool.stats();
  EXPECT_EQ(1u, stats.bg_evicted_buffers - evicted_before);
  EXPECT_EQ(kProtectedPages * kVectorPageSize, stats.page_used);
}

TEST_F(BufferPoolTest, BackgroundBacksOffWhenAllPagesArePinned) {
  constexpr size_t kPageCount = 4;
  init_vec_pool(/*capacity_pages=*/kPageCount, /*file_pages=*/kPageCount);
  std::string file = new_file(kPageCount);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);
  std::vector<char *> pinned(kPageCount, nullptr);
  for (size_t page = 0; page < kPageCount; ++page) {
    pinned[page] = pool.acquire_buffer(page);
    ASSERT_NE(nullptr, pinned[page]);
  }

  auto &memory_pool = PoolPayloadBudget::get_instance();
  const uint64_t sleeps_before = memory_pool.stats().bg_no_progress_sleeps;
  for (int i = 0;
       i < 200 && memory_pool.stats().bg_no_progress_sleeps == sleeps_before;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_GT(memory_pool.stats().bg_no_progress_sleeps, sleeps_before);

  for (size_t page = 0; page < kPageCount; ++page) {
    pool.page_table_.release_block(page);
  }
}

// ---------------------------------------------------------------------------
// 4. Concurrent random reads across many threads exercise the sharded
// free-list,
//    concurrent acquire/release/evict and the background thread simultaneously.
//    All reads must return correct data with no crash or corruption.
// ---------------------------------------------------------------------------
TEST_F(BufferPoolTest, ConcurrentRandomReads) {
  const size_t num_pages = 256;
  init_vec_pool(/*capacity_pages=*/48, /*file_pages=*/num_pages);
  std::string file = new_file(num_pages);

  VecBufferPool pool(file, /*writable=*/false);
  ASSERT_EQ(pool.init(), 0);

  const int kThreads = 8;
  const int kIters = 3000;
  std::atomic<bool> failed{false};
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      std::mt19937 rng(static_cast<uint32_t>(t + 1));
      std::uniform_int_distribution<size_t> dist(0, num_pages - 1);
      auto handle = pool.get_handle();
      std::vector<char> buf(kVectorPageSize);
      for (int i = 0; i < kIters && !failed.load(); ++i) {
        size_t p = dist(rng);
        if (!handle.read_range(p * kVectorPageSize, kVectorPageSize,
                               buf.data())) {
          failed.store(true);
          break;
        }
        char expected = static_cast<char>(p & 0xff);
        if (buf[0] != expected || buf[kVectorPageSize - 1] != expected) {
          failed.store(true);
          break;
        }
      }
    });
  }
  for (auto &th : threads) th.join();
  EXPECT_FALSE(failed.load());
}

// ---------------------------------------------------------------------------
// 5. Sharded PoolPayloadBudget: allocate/free correctness and stats accounting.
// ---------------------------------------------------------------------------
TEST_F(BufferPoolTest, ShardedPoolAllocFreeAccounting) {
  const size_t cap_pages = 32;
  init_pool(cap_pages);
  auto &mp = PoolPayloadBudget::get_instance();

  std::vector<char *> bufs;
  // Acquire up to capacity.
  for (size_t i = 0; i < cap_pages; ++i) {
    char *b = nullptr;
    ASSERT_TRUE(mp.try_acquire_buffer(kVectorPageSize, b));
    ASSERT_NE(b, nullptr);
    bufs.push_back(b);
  }
  // Pool is full now: further acquire must fail.
  char *overflow = nullptr;
  EXPECT_FALSE(mp.try_acquire_buffer(kVectorPageSize, overflow));
  EXPECT_EQ(mp.used(), cap_pages * kVectorPageSize);

  // Release everything back to the shards.
  for (char *b : bufs) mp.release_buffer(b, kVectorPageSize);
  EXPECT_EQ(mp.used(), 0u);
  EXPECT_EQ(mp.committed(), cap_pages * kVectorPageSize);

  // Re-acquire should now be served from shard free-lists (no new slab carve).
  PoolPayloadBudget::PoolStats before = mp.stats();
  char *b = nullptr;
  ASSERT_TRUE(mp.try_acquire_buffer(kVectorPageSize, b));
  PoolPayloadBudget::PoolStats after = mp.stats();
  EXPECT_GT(after.alloc_from_freelist, before.alloc_from_freelist);
  mp.release_buffer(b, kVectorPageSize);
}

TEST_F(BufferPoolTest, SlabBaseIsFourMiBAlignedAndPagesAreDirectIoAligned) {
  constexpr size_t kPages = 8;
  init_pool(kPages);
  auto &mp = PoolPayloadBudget::get_instance();

  std::vector<char *> pages;
  uintptr_t slab_base = 0;
  for (size_t i = 0; i < kPages; ++i) {
    char *page = nullptr;
    ASSERT_TRUE(mp.try_acquire_buffer(kVectorPageSize, page));
    ASSERT_NE(nullptr, page);
    const uintptr_t address = reinterpret_cast<uintptr_t>(page);
    EXPECT_EQ(0u, address % PoolPayloadBudget::page_buffer_size());
    const uintptr_t current_slab =
        address & ~(PoolPayloadBudget::slab_alignment() - 1);
    EXPECT_EQ(0u, current_slab % PoolPayloadBudget::slab_alignment());
    EXPECT_GE(address - current_slab, PoolPayloadBudget::page_buffer_size());
    if (slab_base == 0) {
      slab_base = current_slab;
    } else {
      EXPECT_EQ(slab_base, current_slab);
    }
    pages.push_back(page);
  }

  const auto allocated = mp.stats();
  EXPECT_EQ(1u, allocated.slab_count);
  EXPECT_GE(allocated.slab_mapped_bytes, PoolPayloadBudget::slab_size());
  EXPECT_EQ(PoolPayloadBudget::page_buffer_size(), allocated.slab_header_bytes);
  for (char *page : pages) {
    mp.release_buffer(page, kVectorPageSize);
  }
}

TEST_F(BufferPoolTest, ReinitializationReleasesSlabMappings) {
  init_pool(/*capacity_pages=*/4);
  auto &mp = PoolPayloadBudget::get_instance();

  char *page = nullptr;
  ASSERT_TRUE(mp.try_acquire_buffer(kVectorPageSize, page));
  mp.release_buffer(page, kVectorPageSize);
  ASSERT_EQ(1u, mp.stats().slab_count);

  ASSERT_EQ(0, mp.init(8 * kVectorPageSize));
  const auto reinitialized = mp.stats();
  EXPECT_EQ(0u, reinitialized.used);
  EXPECT_EQ(0u, reinitialized.committed);
  EXPECT_EQ(0u, reinitialized.free_buffers);
  EXPECT_EQ(0u, reinitialized.slab_count);
  EXPECT_EQ(0u, reinitialized.slab_mapped_bytes);
  EXPECT_EQ(0u, reinitialized.slab_header_bytes);
}

TEST_F(BufferPoolTest, StagedWriteCallbackThrowReleasesPinsAndPreservesBytes) {
  constexpr size_t kPages = 2;
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/kPages, /*writable=*/true);
  QueueResidentSampleTestPeer::stop_background();
  VecBufferPool pool(new_file(kPages), true);
  ASSERT_EQ(0, pool.init());
  auto handle = pool.get_handle();
  auto &queue = BlockEvictionQueue::get_instance();

  // Single-page staged write: throwing in on_prepared must return kNoMemory,
  // leave original bytes untouched, and release the acquired page pin so the
  // page can be reclaimed.
  {
    const char replacement = 'Z';
    const VecBufferWriteFragment single_write{0, 1, &replacement};
    EXPECT_EQ(PageWriteStatus::kNoMemory,
              handle.write_fragments_status_staged(
                  &single_write, 1, [] { throw std::bad_alloc(); }));
    char actual = 0;
    ASSERT_TRUE(pool.read_range_bypass(0, 1, &actual));
    EXPECT_EQ(0, actual);
    for (int pass = 0; pass < 8 && pool.page_table_.is_loaded(0); ++pass) {
      queue.batch_recycle(4, /*age_protected=*/true);
    }
    EXPECT_FALSE(pool.page_table_.is_loaded(0));
  }

  // Two-page staged write: same cancellation guarantee across both pages.
  {
    std::array<char, 32> replacement;
    replacement.fill('W');
    const VecBufferWriteFragment cross_write{
        kVectorPageSize - 16, replacement.size(), replacement.data()};
    EXPECT_EQ(PageWriteStatus::kNoMemory,
              handle.write_fragments_status_staged(
                  &cross_write, 1, [] { throw std::bad_alloc(); }));
    char page0_tail = 0;
    char page1_head = 0;
    ASSERT_TRUE(pool.read_range_bypass(kVectorPageSize - 1, 1, &page0_tail));
    ASSERT_TRUE(pool.read_range_bypass(kVectorPageSize, 1, &page1_head));
    EXPECT_EQ(0, page0_tail);
    EXPECT_EQ(1, page1_head);
    for (int pass = 0; pass < 8 && (pool.page_table_.is_loaded(0) ||
                                    pool.page_table_.is_loaded(1));
         ++pass) {
      queue.batch_recycle(4, /*age_protected=*/true);
    }
    EXPECT_FALSE(pool.page_table_.is_loaded(0));
    EXPECT_FALSE(pool.page_table_.is_loaded(1));
  }
}

TEST_F(BufferPoolTest, CrossPageWriteAdmissionFailurePreservesAllBytes) {
  constexpr size_t pages = 2;
  init_vec_pool(/*capacity_pages=*/4, /*file_pages=*/pages, /*writable=*/true);
  VecBufferPool pool(new_file(pages), true);
  ASSERT_EQ(0, pool.init());
  auto &budget = MemoryLimitPool::get_instance();
  char *first = pool.acquire_buffer(0, 0);
  ASSERT_NE(nullptr, first);
  auto restore_pressure = ScopeGuard::Make([&] {
    budget.set_memory_pressure(ProcessRssBudget::PressureLevel::kNormal);
  });
  budget.set_memory_pressure(ProcessRssBudget::PressureLevel::kCritical);
  std::array<char, 32> value;
  value.fill('X');
  const VecBufferWriteFragment writes[] = {
      {kVectorPageSize - 16, value.size(), value.data()}};
  auto handle = pool.get_handle();
  EXPECT_NE(PageWriteStatus::kOk, handle.write_fragments_status(writes, 1));
  EXPECT_EQ(0, first[kVectorPageSize - 1]);
  // Refuse growth directly, without testing the mandatory-read retry timer.
  budget.set_memory_pressure(ProcessRssBudget::PressureLevel::kNormal);
  std::array<char, 16> old_second;
  ASSERT_TRUE(pool.read_range_bypass(kVectorPageSize, old_second.size(),
                                     old_second.data()));
  EXPECT_EQ(1, old_second[0]);
  ASSERT_EQ(PageWriteStatus::kOk, handle.write_fragments_status(writes, 1));
  EXPECT_EQ('X', first[kVectorPageSize - 1]);
  // Verify the preserved public write_fragments(...) entrypoints work as well.
  value.fill('Y');
  EXPECT_EQ(0, handle.write_fragments(writes, 1));
  EXPECT_EQ('Y', first[kVectorPageSize - 1]);
  pool.page_table_.release_block(0);
  std::array<char, 32> actual;
  ASSERT_TRUE(pool.read_range_bypass(kVectorPageSize - 16, actual.size(),
                                     actual.data()));
  EXPECT_EQ(value, actual);
}

TEST_F(BufferPoolTest, AbortedCleanReclaimKeepsDirtyPageInEvictionQueue) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType stale;
  while (queue.evict_single_block(stale)) {
  }

  size_t persisted = 0;
  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));
  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  std::memset(buffer, 0x5a, kVectorPageSize);
  ASSERT_EQ(buffer, table.set_block_acquired(0, buffer, 0));
  table.mark_dirty(0);
  table.release_block(0);
  table.set_flush_callback(
      [&](block_id_t id, char *data, size_t size, size_t offset) {
        EXPECT_EQ(0u, id);
        EXPECT_EQ(0u, offset);
        EXPECT_EQ(kVectorPageSize, size);
        EXPECT_EQ(0x5a, static_cast<unsigned char>(data[0]));
        EXPECT_EQ(0x5a, static_cast<unsigned char>(data[size - 1]));
        ++persisted;
        return 0;
      });

  ASSERT_TRUE(VectorPageTableTestPeer::begin_clean_reclaim(table, 0));
  bool transitioning = true;
  auto restore = ScopeGuard::Make([&] {
    if (transitioning) VectorPageTableTestPeer::abort_clean_reclaim(table, 0);
  });
  // Foreground reclaim consumes the queue item while writeback owns the
  // transition. A concurrent rewrite makes clean-only reclaim abandon it.
  EXPECT_EQ(0u, queue.batch_recycle(1));
  EXPECT_TRUE(table.is_loaded(0));
  EXPECT_TRUE(table.is_block_dirty(0));
  VectorPageTableTestPeer::abort_clean_reclaim(table, 0);
  transitioning = false;

  // The released page must remain reachable, persist its bytes, and refund
  // its payload through ordinary reclaim without an explicit force-evict.
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_EQ(1u, persisted);
  EXPECT_FALSE(table.is_loaded(0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest,
       LastReleaseInterleavedWithEvictionDoesNotRequeueUnloadedPage) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  for (const bool from_recovery : {false, true}) {
    char *buffer = nullptr;
    ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
        kVectorPageSize, buffer));
    ASSERT_EQ(buffer, table.set_block_acquired(/*block_id=*/0, buffer,
                                               /*file_offset=*/0));

    // Release decrements ref_count 1 -> 0 and pauses before checking
    // in_evict_queue; another thread evicts the page in that window.
    EXPECT_EQ(1, VectorPageTableTestPeer::drop_pin_only(table, /*id=*/0));
    EXPECT_EQ(1u, queue.batch_recycle(1));
    EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
    EXPECT_EQ(VectorPageTableTestPeer::unloaded_ref_count(),
              VectorPageTableTestPeer::ref_count(table, /*id=*/0));
    EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));

    // Delayed fallback requeue (release or recovery) must observe the unloaded
    // state via temporary-pin CAS failure and exit without touching the queue.
    EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
        table, /*id=*/0, from_recovery));
    EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
    EXPECT_EQ(VectorPageTableTestPeer::unloaded_ref_count(),
              VectorPageTableTestPeer::ref_count(table, /*id=*/0));
    EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
    EXPECT_FALSE(queue.evict_single_block(item));
    EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
  }
}

TEST_F(BufferPoolTest,
       DelayedReleaseAfterEvictAndReloadDoesNotCreateDuplicateQueueEntry) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  auto count_table_queue_entries = [&](VectorPageTable &target,
                                       block_id_t block_id) {
    size_t matches = 0;
    BlockEvictionQueue::BlockType popped;
    while (queue.evict_single_block(popped)) {
      if (popped.owner == &target && popped.owner_key == block_id) {
        ++matches;
      }
    }
    return matches;
  };

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  // Generation 1: last release drops ref_count 1 -> 0, then pauses while the
  // page is evicted and reloaded.
  char *buf1 = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buf1));
  ASSERT_EQ(buf1, table.set_block_acquired(/*block_id=*/0, buf1, 0));
  EXPECT_EQ(1, VectorPageTableTestPeer::drop_pin_only(table, /*id=*/0));
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));

  // Generation 2: reload while pinned, then release to ref_count == 0 (ABA).
  char *buf2 = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buf2));
  ASSERT_EQ(buf2, table.set_block_acquired(/*block_id=*/0, buf2, 0));

  // Delayed release while gen 2 is pinned must bail out without duplicating.
  EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
      table, /*id=*/0, /*from_recovery=*/false));
  EXPECT_EQ(1, VectorPageTableTestPeer::ref_count(table, /*id=*/0));

  // Delayed release/recovery after gen 2 drops to ref_count == 0 acquires the
  // temporary pin, sees in_evict_queue == true, and releases the temporary pin
  // without enqueuing a second record.
  table.release_block(/*block_id=*/0);
  EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
      table, /*id=*/0, /*from_recovery=*/false));
  EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
      table, /*id=*/0, /*from_recovery=*/true));
  EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_EQ(1u, count_table_queue_entries(table, /*block_id=*/0));
  EXPECT_TRUE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);

  // Generation 3: delayed release arriving during kLoadingRefCount must not
  // mutate in_evict_queue or add a duplicate entry ahead of publication.
  ASSERT_EQ(VectorPageTable::LoadClaimResult::kClaimed,
            table.try_claim_block_load(/*block_id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
      table, /*id=*/0, /*from_recovery=*/false));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  char *buf3 = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buf3));
  ASSERT_EQ(buf3, table.publish_claimed_block(/*block_id=*/0, buf3, 0));
  table.release_block(/*block_id=*/0);
  EXPECT_EQ(1u, count_table_queue_entries(table, /*block_id=*/0));
  EXPECT_TRUE(table.evict_block(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

#if GTEST_HAS_DEATH_TEST && !defined(__ANDROID__) && \
    (!defined(__APPLE__) || !TARGET_OS_IPHONE)
TEST_F(BufferPoolTest, RecoveryHonorsSharedPageAndByteBudgets) {
  // Start without preallocated queue producers. Reserve all data buffers
  // before publication so even valid priorities need unavailable metadata.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  const auto run = [](bool foreground) {
    constexpr size_t kPages = 8;
    auto &memory = MemoryLimitPool::get_instance();
    auto &queue = BlockEvictionQueue::get_instance();
    ASSERT_EQ(0, memory.init(memory.queue_allocated() +
                             2 * VectorPageTable::metadata_bytes_for_entries(
                                     kPages / 2) +
                             (kPages + 1) * kVectorPageSize));
    QueueResidentSampleTestPeer::stop_background();
    bool fail = true;
    size_t writes = 0;
    VectorPageTable tables[2];
    for (auto &table : tables) {
      ASSERT_TRUE(table.init(kPages / 2));
      table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
        if (fail) return -1;
        ++writes;
        return 0;
      });
    }
    std::array<char *, kPages> buffers{};
    ASSERT_EQ(kPages, memory.batch_acquire_buffers(kVectorPageSize,
                                                   buffers.data(), kPages));
    for (size_t i = 0; i < kPages; ++i) {
      auto &table = tables[i % 2];
      const auto id = i / 2;
      ASSERT_EQ(buffers[i], table.set_block_acquired(id, buffers[i], 0));
      table.mark_dirty(id);
      table.release_block(id);
      ASSERT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, id));
    }
    ASSERT_EQ(kPages * kVectorPageSize, memory.stats().page_used);
    fail = false;
    if (foreground) {
      ASSERT_TRUE(memory.is_page_full());
      queue.recycle();
      EXPECT_FALSE(memory.is_page_full());
    } else {
      EXPECT_EQ(1u, queue.batch_recycle(1));
    }
    EXPECT_EQ(1u, writes);
    EXPECT_EQ(7 * kVectorPageSize, memory.stats().page_used);
    EXPECT_EQ(2u, queue.reclaim_for_allocation(kVectorPageSize + 1));
    EXPECT_EQ(3u, writes);
    EXPECT_EQ(5 * kVectorPageSize, memory.stats().page_used);
    EXPECT_EQ(3u, queue.batch_recycle(3));
    EXPECT_EQ(6u, writes);
    EXPECT_EQ(2u, queue.batch_recycle(kPages));
    EXPECT_EQ(kPages, writes);
    EXPECT_EQ(0u, memory.stats().page_used);
  };
  for (bool foreground : {false, true}) {
    ASSERT_EXIT(
        {
          run(foreground);
          std::_Exit(HasFailure() ? 1 : 0);
        },
        testing::ExitedWithCode(0), "")
        << "foreground=" << foreground;
  }
}

TEST_F(BufferPoolTest, DirtyReleaseMakesProgressWithNoQueueMemory) {
  // Re-exec for each mode. PoolPayloadBudget and earlier tests preallocate
  // producer metadata that would let enqueue succeed even at full capacity.
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  const auto run = [](bool async) {
    auto &memory = MemoryLimitPool::get_instance();
    const size_t metadata =
        VecBufferPool::metadata_bytes_for_page_count(2, /*writable=*/true);
    // One slab header and one data page leave no room for a queue producer.
    ASSERT_EQ(0, memory.init(memory.queue_allocated() + metadata +
                             2 * kVectorPageSize));
    // Keep recovery from winning the temporary pin before release retries.
    // The pool's writeback worker is independent of the global evictor.
    QueueResidentSampleTestPeer::stop_background();
    const auto path = MakeBackingFile(2);
    auto cleanup = ScopeGuard::Make([&] { std::remove(path.c_str()); });
    VecBufferPool pool(path, /*writable=*/true);
    if (!async) pool.discard_on_close();
    ASSERT_EQ(0, pool.init());
    const auto before = memory.stats().high_watermark_hits;
    auto handle = pool.get_handle();
    ASSERT_EQ(PageWriteStatus::kOk, handle.write_range_status(0, 1, "X"));
    // Both the initial registration and the last release hit the budget.
    ASSERT_GE(memory.stats().high_watermark_hits - before, 2u);
    ASSERT_EQ(PageWriteStatus::kOk,
              handle.write_range_status(kVectorPageSize, 1, "Y"));
    EXPECT_FALSE(pool.page_table_.is_loaded(0));
    EXPECT_EQ(async, pool.stats().writeback_requests > 0);
    EXPECT_EQ(0u, pool.stats().writeback_failures);
    std::unique_ptr<FILE, decltype(&std::fclose)> input(
        std::fopen(path.c_str(), "rb"), &std::fclose);
    ASSERT_NE(nullptr, input);
    EXPECT_EQ('X', std::fgetc(input.get()));
  };
  for (bool async : {false, true}) {
    ASSERT_EXIT(
        {
          run(async);
          std::_Exit(HasFailure() ? 1 : 0);
        },
        testing::ExitedWithCode(0), "")
        << "async=" << async;
  }
}
#endif

TEST_F(BufferPoolTest, FailedPriorityRewriteSharesBudgetWithRecovery) {
  init_vec_pool(/*capacity_pages=*/2, /*file_pages=*/1, /*writable=*/false,
                VectorPageTable::metadata_bytes_for_entries(2));
  QueueResidentSampleTestPeer::stop_background();
  VecBufferPool reader(new_file(1), /*writable=*/false);
  ASSERT_EQ(0, reader.init());
  auto prior = LoggerBroker::Register(nullptr);
  const auto restore =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });
  auto &queue = BlockEvictionQueue::get_instance();
  auto &memory = MemoryLimitPool::get_instance();
  constexpr auto rejected = std::numeric_limits<uint8_t>::max();
  enum class Path {
    kBatch,
    kBytes,
    kForeground,
    kReadClaim,
    kInactive,
    kClock
  };
  for (auto path : {Path::kBatch, Path::kBytes, Path::kForeground,
                    Path::kReadClaim, Path::kInactive, Path::kClock}) {
    SCOPED_TRACE(static_cast<int>(path));
    VectorPageTable table;
    ASSERT_TRUE(table.init(2));
    bool fail = true;
    size_t writes = 0;
    table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
      if (fail) return -1;
      ++writes;
      return 0;
    });

    // Page 0 has a queue item. Reject page 1's registration and fail its
    // first flush so the same pass also has a recovery candidate.
    if (path == Path::kInactive)
      table.set_evict_priority(0, VectorPageTable::kHighPriority);
    table.set_evict_priority(1, rejected);
    for (block_id_t id = 0; id < 2; ++id) {
      char *buffer = nullptr;
      ASSERT_TRUE(memory.try_acquire_buffer(kVectorPageSize, buffer));
      ASSERT_EQ(buffer, table.set_block_acquired(id, buffer, 0));
      table.mark_dirty(id);
      table.release_block(id);
    }
    ASSERT_TRUE(VectorPageTableTestPeer::in_evict_queue(table, 0));
    ASSERT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, 1));
    ASSERT_TRUE(memory.is_page_full());
    if (path == Path::kClock) {
      ASSERT_TRUE(
          table.promote_evict_priority(0, VectorPageTable::kHighPriority));
    }
    table.set_evict_priority(0, rejected);
    fail = false;
    if (path == Path::kForeground) {
      queue.recycle();
      EXPECT_FALSE(memory.is_page_full());
    } else if (path == Path::kReadClaim) {
      char *claimed = nullptr;
      ASSERT_EQ(VecBufferPool::ReadPageClaim::kClaimed,
                reader.claim_read_page(0, claimed));
      reader.cancel_read_page(0, claimed);
    } else if (path == Path::kBytes) {
      EXPECT_EQ(1u, queue.reclaim_for_allocation(1));
    } else {
      EXPECT_EQ(1u, queue.batch_recycle(1, path == Path::kInactive));
    }
    EXPECT_EQ(1u, writes);
    EXPECT_EQ(kVectorPageSize, memory.stats().page_used);
    EXPECT_EQ(1u, queue.batch_recycle(1));
    EXPECT_EQ(2u, writes);
    EXPECT_EQ(0u, memory.stats().page_used);
  }
}

TEST_F(BufferPoolTest, PinnedQueueDoesNotStarveRecoveryAtScanLimit) {
  // Both recycle() and batch_recycle(1) scan at most 20 items. The pinned
  // pages alone can fill that sample even with two CLOCK turns per page.
  constexpr size_t kPinned = 12;
  init_table_pool(kPinned + 1, kPinned + 1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  auto &memory = MemoryLimitPool::get_instance();
  for (bool foreground : {false, true}) {
    SCOPED_TRACE(foreground);
    VectorPageTable table;
    ASSERT_TRUE(table.init(kPinned + 1));
    for (block_id_t id = 0; id <= kPinned; ++id) {
      char *buffer = nullptr;
      ASSERT_TRUE(memory.try_acquire_buffer(kVectorPageSize, buffer));
      ASSERT_EQ(buffer, table.set_block_acquired(id, buffer, 0));
    }
    // Reject the priority rewrite and the CLOCK requeue of the only
    // released page. Every other popped item goes back to the same queue.
    table.release_block(0);
    ASSERT_TRUE(
        table.promote_evict_priority(0, VectorPageTable::kHighPriority));
    table.set_evict_priority(0, std::numeric_limits<uint8_t>::max());
    ASSERT_TRUE(memory.is_page_full());
    if (foreground) {
      queue.recycle();
    } else {
      EXPECT_EQ(1u, queue.batch_recycle(1));
    }
    EXPECT_EQ(1u, table.stats().second_chance);
    EXPECT_FALSE(table.is_loaded(0));
    EXPECT_FALSE(memory.is_page_full());
    EXPECT_EQ(kPinned * kVectorPageSize, memory.stats().page_used);
    for (block_id_t id = 1; id <= kPinned; ++id) table.release_block(id);
    EXPECT_EQ(kPinned, queue.batch_recycle(kPinned + 1));
  }
}

TEST_F(BufferPoolTest, RecoverySharesBudgetWithCacheAndRequeuedPages) {
  init_table_pool(/*capacity_pages=*/32, /*entry_num=*/4);
  QueueResidentSampleTestPeer::stop_background();
  auto prior = LoggerBroker::Register(nullptr);
  const auto restore =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });
  auto &queue = BlockEvictionQueue::get_instance();
  auto &memory = PoolPayloadBudget::get_instance();
  VectorPageTable table;
  ASSERT_TRUE(table.init(4));
  bool fail = true;
  size_t writes = 0;
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    if (fail) return -1;
    ++writes;
    return 0;
  });
  for (block_id_t id = 0; id < 4; ++id) {
    table.set_evict_priority(id, std::numeric_limits<uint8_t>::max());
    char *buffer = nullptr;
    ASSERT_TRUE(memory.try_acquire_buffer(kVectorPageSize, buffer));
    ASSERT_EQ(buffer, table.set_block_acquired(id, buffer, 0));
    table.mark_dirty(id);
    table.release_block(id);
  }

  // One cache item covers three pages of the byte request. Only one of the
  // four unqueued pages may be reclaimed even though three count slots remain.
  SizedExternalCache cache;
  ASSERT_NE(nullptr, cache.acquire(3 * kVectorPageSize));
  cache.release(3 * kVectorPageSize);
  fail = false;
  EXPECT_EQ(2u, queue.reclaim_for_allocation(4 * kVectorPageSize));
  EXPECT_EQ(0u, cache.entry_count());
  EXPECT_EQ(1u, writes);
  EXPECT_EQ(3 * kVectorPageSize, memory.stats().page_used);

  // Recovery walks the loaded list newest first. Requeue two pages, evict
  // the oldest directly, then spend just one slot on the new queue entries.
  table.set_evict_priority(2, 0);
  table.set_evict_priority(1, 0);
  EXPECT_EQ(2u, queue.batch_recycle(2));
  EXPECT_FALSE(table.is_loaded(0));
  EXPECT_EQ(3u, writes);
  EXPECT_EQ(kVectorPageSize, memory.stats().page_used);
  EXPECT_EQ(1u, queue.batch_recycle(2));
  EXPECT_EQ(4u, writes);
  EXPECT_EQ(0u, memory.stats().page_used);
}

TEST_F(BufferPoolTest, LastReleaseAfterRecoveryHandsOffTemporaryPin) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  VectorPageTable table;
  ASSERT_TRUE(table.init(1));
  table.set_evict_priority(0, std::numeric_limits<uint8_t>::max());
  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.set_block_acquired(0, buffer, 0));
  ASSERT_EQ(1, VectorPageTableTestPeer::drop_pin_only(table, 0));

  // Acquire a real pin inside the failed enqueue, while recovery owns the
  // temporary pin and membership is still true. No production hook is needed.
  class PinOnFailure final : public Logger {
   public:
    explicit PinOnFailure(VectorPageTable &table) : table_(table) {}
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (!std::strstr(format, "invalid eviction priority")) return;
      EXPECT_TRUE(VectorPageTableTestPeer::in_evict_queue(table_, 0));
      std::promise<char *> pinned;
      auto ready = pinned.get_future();
      reader = std::thread([this, pin = std::move(pinned)]() mutable {
        char *page = table_.acquire_block(0, /*record_reuse=*/false);
        table_.set_evict_priority(0, 0);
        pin.set_value(page);
        // Avoid an acquire/release handoff that would publish the membership
        // removal to the reader independently of the page-table protocol.
        while (!resume.load(std::memory_order_relaxed))
          std::this_thread::yield();
        if (page) table_.release_block(0);
      });
      EXPECT_NE(nullptr, ready.get());
      EXPECT_EQ(2, VectorPageTableTestPeer::ref_count(table_, 0));
    }

    std::atomic<bool> resume{false};
    std::thread reader;

   private:
    VectorPageTable &table_;
  };
  auto logger = std::make_shared<PinOnFailure>(table);
  {
    auto prior = LoggerBroker::Register(logger);
    const auto restore =
        ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });
    EXPECT_EQ(0u, table.recover_eviction_queue());
  }
  ASSERT_TRUE(logger->reader.joinable());
  EXPECT_EQ(1, VectorPageTableTestPeer::ref_count(table, 0));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, 0));
  EXPECT_TRUE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  // A second scan consumes the flag while the other pin is still held.
  EXPECT_EQ(0u, table.recover_eviction_queue());
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  logger->resume.store(true, std::memory_order_relaxed);
  logger->reader.join();
  EXPECT_TRUE(VectorPageTableTestPeer::in_evict_queue(table, 0));
  EXPECT_EQ(1u, BlockEvictionQueue::get_instance().batch_recycle(1));
  EXPECT_FALSE(table.is_loaded(0));
}

TEST_F(BufferPoolTest, ReleaseRequeueFailureRecoversWithoutRecursion) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  class QuietLogger final : public Logger {
   public:
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *, va_list) override {}
  };
  auto prior = LoggerBroker::Register(std::make_shared<QuietLogger>());
  const auto restore_logger =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));

  size_t flush_attempts = 0;
  bool fail_flush = true;
  table.set_flush_callback([&](block_id_t, char *data, size_t, size_t) {
    EXPECT_EQ('X', data[0]);
    ++flush_attempts;
    return fail_flush ? -1 : 0;
  });

  // Dirty page fails install-time queue registration, then fails fallback
  // requeue during release_block(). It must not recurse or discard dirty data,
  // and must preserve the recovery flag for recover_eviction_queue().
  table.set_evict_priority(/*block_id=*/0, std::numeric_limits<uint8_t>::max());
  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.set_block_acquired(/*block_id=*/0, buffer, 0));
  buffer[0] = 'X';
  table.mark_dirty(/*block_id=*/0);
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  table.release_block(/*block_id=*/0);
  EXPECT_EQ(1u, flush_attempts);
  EXPECT_TRUE(table.is_loaded(/*block_id=*/0));
  EXPECT_TRUE(table.is_block_dirty(/*block_id=*/0));
  EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  // Recovery failure also leaves ref_count at 0 and keeps recovery armed.
  EXPECT_EQ(0u, table.recover_eviction_queue());
  EXPECT_EQ(2u, flush_attempts);
  EXPECT_TRUE(table.is_block_dirty(0));
  EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  // A successful retry must reclaim the page even while enqueue still fails.
  // Direct reclaim adds no queue entry to the recovery count.
  fail_flush = false;
  EXPECT_EQ(0u, table.recover_eviction_queue());
  EXPECT_EQ(3u, flush_attempts);
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  EXPECT_FALSE(queue.evict_single_block(item));
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);

  // If recovery scans while an unqueued page is pinned, the subsequent final
  // release_block() still re-enqueues it so the page is never stranded.
  table.set_evict_priority(/*block_id=*/0, std::numeric_limits<uint8_t>::max());
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.set_block_acquired(/*block_id=*/0, buffer, 0));
  EXPECT_EQ(0u, table.recover_eviction_queue());
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  table.set_evict_priority(/*block_id=*/0, 0);
  table.release_block(/*block_id=*/0);
  EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest, AbortedCleanReclaimRearmsRecoveryForUnqueuedDirtyPage) {
  init_table_pool(/*capacity_pages=*/16, /*entry_num=*/1);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType item;
  while (queue.evict_single_block(item)) {
  }

  class QuietLogger final : public Logger {
   public:
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *, va_list) override {}
  };
  auto prior = LoggerBroker::Register(std::make_shared<QuietLogger>());
  const auto restore_logger =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });

  VectorPageTable table;
  ASSERT_TRUE(table.init(/*entry_num=*/1));
  size_t flush_attempts = 0;
  table.set_flush_callback([&](block_id_t, char *, size_t, size_t) {
    ++flush_attempts;
    return 0;
  });

  // 1. Page fails install-time queue registration, is marked dirty while
  // pinned, and a recovery pass consumes eviction_recovery_needed_ before the
  // final release drops ref_count to 0.
  table.set_evict_priority(/*block_id=*/0, std::numeric_limits<uint8_t>::max());
  char *buffer = nullptr;
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.set_block_acquired(/*block_id=*/0, buffer, 0));
  table.mark_dirty(/*block_id=*/0);
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_EQ(0u, table.recover_eviction_queue());
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  // Restore valid priority and model the race: final release decrements
  // ref_count 1 -> 0, reclaim_clean_block() wins 0 -> kEvictingRefCount before
  // release's temporary-pin CAS runs, then reclaim_clean_block() sees the
  // page is dirty and rolls ref_count back to 0.
  table.set_evict_priority(/*block_id=*/0, 0);
  EXPECT_EQ(1, VectorPageTableTestPeer::drop_pin_only(table, /*id=*/0));
  ASSERT_TRUE(VectorPageTableTestPeer::begin_clean_reclaim(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::resume_fallback_requeue(
      table, /*id=*/0, /*from_recovery=*/false));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  VectorPageTableTestPeer::abort_clean_reclaim(table, /*id=*/0);

  // Production reclaim_clean_block() aborts on the dirty page and must re-arm
  // eviction_recovery_needed_ because the page is not in the eviction queue.
  EXPECT_FALSE(table.reclaim_clean_block(/*block_id=*/0));
  EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_TRUE(VectorPageTableTestPeer::eviction_recovery_needed(table));

  // Ordinary queue reclamation must recover, flush, and evict the page with no
  // stranded memory.
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_EQ(1u, flush_attempts);
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);

  // 2. When a dirty page is already in the eviction queue, an aborted
  // reclaim_clean_block() must not spuriously arm eviction_recovery_needed_.
  ASSERT_TRUE(PoolPayloadBudget::get_instance().try_acquire_buffer(
      kVectorPageSize, buffer));
  ASSERT_EQ(buffer, table.set_block_acquired(/*block_id=*/0, buffer, 0));
  table.mark_dirty(/*block_id=*/0);
  table.release_block(/*block_id=*/0);
  EXPECT_TRUE(VectorPageTableTestPeer::in_evict_queue(table, /*id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  EXPECT_FALSE(table.reclaim_clean_block(/*block_id=*/0));
  EXPECT_FALSE(VectorPageTableTestPeer::eviction_recovery_needed(table));
  EXPECT_EQ(1u, queue.batch_recycle(1));
  EXPECT_EQ(2u, flush_attempts);
  EXPECT_FALSE(table.is_loaded(/*block_id=*/0));
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferPoolTest,
       ConcurrentReleaseEvictReloadAndRecoverHasNoLeakOrStranding) {
  constexpr size_t kPages = 4;
  constexpr size_t kLoaderThreads = 4;
  constexpr size_t kEvictorThreads = 2;
  constexpr size_t kIterationsPerLoader = 2000;

  init_table_pool(/*capacity_pages=*/32, /*entry_num=*/kPages);
  QueueResidentSampleTestPeer::stop_background();
  auto &queue = BlockEvictionQueue::get_instance();
  BlockEvictionQueue::BlockType stale;
  while (queue.evict_single_block(stale)) {
  }

  class QuietLogger final : public Logger {
   public:
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *, va_list) override {}
  };
  auto prior = LoggerBroker::Register(std::make_shared<QuietLogger>());
  const auto restore_logger =
      ScopeGuard::Make([&] { LoggerBroker::Register(std::move(prior)); });

  VectorPageTable table;
  ASSERT_TRUE(table.init(kPages));
  table.set_flush_callback(
      [](block_id_t, char *, size_t, size_t) { return 0; });

  std::atomic<bool> stop_evictors{false};
  std::atomic<size_t> content_mismatches{0};
  std::vector<std::thread> loaders;
  loaders.reserve(kLoaderThreads);
  for (size_t tid = 0; tid < kLoaderThreads; ++tid) {
    loaders.emplace_back([&, tid] {
      std::mt19937 rng(static_cast<uint32_t>(0x1234u + tid));
      for (size_t iter = 0; iter < kIterationsPerLoader; ++iter) {
        const block_id_t page_id = rng() % kPages;
        const char expected_byte = static_cast<char>(0x20 + page_id);
        char *buf = table.acquire_block(page_id);
        if (buf == nullptr) {
          switch (table.try_claim_block_load(page_id)) {
            case VectorPageTable::LoadClaimResult::kClaimed: {
              char *fresh = nullptr;
              if (PoolPayloadBudget::get_instance().try_acquire_buffer(
                      kVectorPageSize, fresh)) {
                std::memset(fresh, expected_byte, kVectorPageSize);
                buf = table.publish_claimed_block(page_id, fresh,
                                                  page_id * kVectorPageSize);
              } else {
                table.cancel_block_load(page_id);
              }
              break;
            }
            case VectorPageTable::LoadClaimResult::kResident:
              buf = table.acquire_block(page_id);
              break;
            case VectorPageTable::LoadClaimResult::kLoading:
            case VectorPageTable::LoadClaimResult::kEvicting:
              std::this_thread::yield();
              break;
          }
        }
        if (buf != nullptr) {
          if (buf[0] != expected_byte ||
              buf[kVectorPageSize - 1] != expected_byte) {
            content_mismatches.fetch_add(1, std::memory_order_relaxed);
          }
          if ((iter & 7u) == 0u) {
            table.mark_dirty(page_id);
          }
          // Periodically force queue insertion failures so release_block()
          // fallback and recover_eviction_queue() race with eviction/reload.
          if ((iter & 15u) == 0u) {
            table.set_evict_priority(page_id,
                                     std::numeric_limits<uint8_t>::max());
          } else if ((iter & 15u) == 3u) {
            table.set_evict_priority(page_id, 0);
          }
          table.release_block(page_id);
        }
      }
    });
  }

  std::vector<std::thread> evictors;
  evictors.reserve(kEvictorThreads);
  for (size_t tid = 0; tid < kEvictorThreads; ++tid) {
    evictors.emplace_back([&, tid] {
      size_t step = tid;
      while (!stop_evictors.load(std::memory_order_acquire)) {
        const block_id_t page_id = step++ % kPages;
        (void)queue.batch_recycle(2, /*age_protected=*/true);
        (void)table.reclaim_clean_block(page_id);
        (void)table.recover_eviction_queue();
      }
    });
  }

  for (auto &loader : loaders) {
    loader.join();
  }
  stop_evictors.store(true, std::memory_order_release);
  for (auto &evictor : evictors) {
    evictor.join();
  }

  EXPECT_EQ(0u, content_mismatches.load(std::memory_order_relaxed));
  for (block_id_t p = 0; p < kPages; ++p) {
    table.set_evict_priority(p, 0);
    EXPECT_TRUE(table.is_released(p)) << "page " << p << " leaked a pin";
    if (table.is_loaded(p)) {
      EXPECT_EQ(0, VectorPageTableTestPeer::ref_count(table, p));
    } else {
      EXPECT_EQ(VectorPageTableTestPeer::unloaded_ref_count(),
                VectorPageTableTestPeer::ref_count(table, p));
      EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, p));
    }
  }

  // Every remaining resident page must be reclaimable via normal recovery and
  // queue eviction without force_evict_block().
  for (int pass = 0; pass < 32; ++pass) {
    (void)table.recover_eviction_queue();
    (void)queue.batch_recycle(kPages * 4, /*age_protected=*/true);
    bool any_loaded = false;
    for (block_id_t p = 0; p < kPages; ++p) {
      if (table.is_loaded(p)) {
        any_loaded = true;
      }
    }
    if (!any_loaded) {
      break;
    }
  }

  for (block_id_t p = 0; p < kPages; ++p) {
    EXPECT_FALSE(table.is_loaded(p)) << "page " << p << " was stranded";
    EXPECT_FALSE(VectorPageTableTestPeer::in_evict_queue(table, p));
    EXPECT_EQ(VectorPageTableTestPeer::unloaded_ref_count(),
              VectorPageTableTestPeer::ref_count(table, p));
  }
  EXPECT_EQ(0u, PoolPayloadBudget::get_instance().stats().page_used);
}
