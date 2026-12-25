// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <core/utility/chunk_read_storage.h>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>

#if defined(__linux__) && !defined(__ANDROID__)
#include <unistd.h>
#include <future>
#include <ailego/io/libaio_loader.h>

namespace zvec::ailego {
struct MemoryLimitPoolTestPeer {
  static void start_background(MemoryLimitPool &pool) {
    pool.start_background_evictor();
  }
  static void stop_background(MemoryLimitPool &pool) {
    pool.stop_background_evictor();
  }
  static void set_workspace_waiting(MemoryLimitPool &pool, size_t bytes) {
    pool.native_waiting_bytes_.store(bytes, std::memory_order_relaxed);
    pool.mandatory_waiters_.store(bytes != 0, std::memory_order_relaxed);
  }
};
}  // namespace zvec::ailego

namespace zvec::core {
namespace {
class ChunkReadPrefetchTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(32UL << 20));
    ailego::MemoryLimitPoolTestPeer::stop_background(pool);
    ASSERT_TRUE(pool.configure_process_rss_limit(0));
    payload.resize(32 * page);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
    ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
    ASSERT_EQ(0, dumper->close());
    storage = std::make_shared<ChunkReadStorage>();
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 4 * page);
    params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{4});
    params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{3});
    params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 6 * page);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    segment =
        std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
    ASSERT_NE(nullptr, segment);
    ChunkReadSegment::ReadChunks chunks;
    for (size_t offset = 0; offset < payload.size(); offset += page)
      chunks.push_back({offset, page});
    ASSERT_EQ(0, segment->set_read_chunks(chunks));
    if (storage->stats().prefetch_depth == 0)
      GTEST_SKIP() << "Native direct AIO unavailable; ordinary reader tests "
                      "cover fallback";
    ASSERT_EQ(3u, storage->stats().prefetch_depth);
  }
  void TearDown() override {
    segment.reset();
    storage.reset();
    EXPECT_EQ(0u, pool.speculative_bytes());
    EXPECT_EQ(0u, pool.evictable_cache_used());
    ailego::BlockEvictionQueue::get_instance().cleanup_dead_entries(
        std::numeric_limits<size_t>::max());
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0, pool.init(0));
    std::remove(path);
  }
  void reclaim_all() {
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (size_t i = 0; i < 256 && storage->stats().cache_bytes; ++i)
      queue.reclaim_for_allocation(page);
  }
  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  size_t page = ailego::MemoryLimitPool::page_buffer_size();
  const char *path = "chunk-read-prefetch-test.bin";
  std::vector<char> payload;
  std::shared_ptr<ChunkReadStorage> storage;
  std::shared_ptr<ChunkReadSegment> segment;
};

TEST_F(ChunkReadPrefetchTest, CompletedPlanDoesNotPinOrCountAsReuse) {
  ASSERT_TRUE(segment->try_prefetch(0, 3 * page));
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  EXPECT_EQ(0u, pool.speculative_bytes());
  segment->prefetch(0, 3 * page, IndexStorage::Segment::CachePriority::kNormal);
  segment->release_prefetch();
  EXPECT_EQ(0u, pool.speculative_bytes());
  ASSERT_EQ(0u, storage->stats().prefetch_consumed);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page, segment->read(0, block, page));
  EXPECT_EQ(1u, storage->stats().prefetch_consumed);
  EXPECT_EQ(0u, storage->stats().cache_hits);
  EXPECT_TRUE(segment->try_prefetch(0, page));
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  block.reset();
  ASSERT_EQ(page, segment->read(0, block, page));
  EXPECT_EQ(1u, storage->stats().prefetch_consumed);
  EXPECT_EQ(1u, storage->stats().cache_hits);
  block.reset();
  reclaim_all();
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}

TEST_F(ChunkReadPrefetchTest, DemandDoesNotCancelOtherClonesPlans) {
  auto other = std::dynamic_pointer_cast<ChunkReadSegment>(segment->clone());
  ASSERT_TRUE(segment->try_prefetch(0, 3 * page));
  EXPECT_FALSE(other->try_prefetch(
      3 * page, page, IndexStorage::Segment::CachePriority::kNormal));
  other->release_prefetch();
  EXPECT_EQ(3u, storage->stats().prefetch_pending_requests);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page, segment->read(0, block, page));
  EXPECT_EQ(3u, storage->stats().prefetch_submitted);
  segment->release_prefetch();
  EXPECT_EQ(0u, pool.speculative_bytes());
}

TEST_F(ChunkReadPrefetchTest, UnrelatedHitDoesNotWaitForCompletionDriver) {
  IndexStorage::MemoryBlock hot;
  ASSERT_EQ(page, segment->read(0, hot, page));
  hot.reset();
  ASSERT_TRUE(segment->try_prefetch(page, page));
  auto &aio = LibAioLoader::Instance();
  static aio_getevents_fn original;
  static std::atomic<bool> paused, resume;
  original = aio.io_getevents;
  paused = false;
  resume = false;
  auto restore = ailego::ScopeGuard::Make([&] { aio.io_getevents = original; });
  aio.io_getevents = [](io_context_t ctx, long min, long n, io_event *events,
                        timespec *timeout) {
    if (min) {
      paused = true;
      while (!resume.load()) std::this_thread::yield();
    }
    return original(ctx, min, n, events, timeout);
  };
  auto cold = std::async(std::launch::async, [&] {
    IndexStorage::MemoryBlock block;
    return segment->read(page, block, page);
  });
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!paused && std::chrono::steady_clock::now() < deadline)
    std::this_thread::yield();
  EXPECT_TRUE(paused);
  auto hit = std::async(std::launch::async, [&] {
    segment->try_prefetch(0, page);
    return segment->read(0, hot, page);
  });
  EXPECT_EQ(std::future_status::ready, hit.wait_for(std::chrono::seconds(2)));
  resume = true;
  EXPECT_EQ(page, cold.get());
  EXPECT_EQ(page, hit.get());
  EXPECT_EQ(2u, storage->stats().io_calls);
}

TEST_F(ChunkReadPrefetchTest, FailedReapDoesNotStrandNextDemandRead) {
  using Priority = IndexStorage::Segment::CachePriority;
  ASSERT_TRUE(segment->try_prefetch(0, page, Priority::kNormal));
  ASSERT_EQ(1u, storage->stats().prefetch_submitted);
  auto &aio = LibAioLoader::Instance();
  const auto original = aio.io_getevents;
  auto restore = ailego::ScopeGuard::Make([&] { aio.io_getevents = original; });
  aio.io_getevents = [](io_context_t, long, long, io_event *, timespec *) {
    return -EIO;
  };

  EXPECT_FALSE(segment->try_prefetch(page, page));
  EXPECT_EQ(1u, storage->stats().prefetch_failed);
  EXPECT_EQ(0u, pool.speculative_bytes());
  // A prepared plan without a live context would make demand spin forever.
  ASSERT_EQ(0u, storage->stats().prefetch_pending_requests);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_bytes);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page, segment->read(page, block, page));
  EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + page, page));
}

TEST_F(ChunkReadPrefetchTest,
       FailedOrPartialSubmissionRefundsOnlyRejectedSuffix) {
  auto &aio = LibAioLoader::Instance();
  static aio_submit_fn original;
  original = aio.io_submit;
  auto restore = ailego::ScopeGuard::Make([&] { aio.io_submit = original; });
  aio.io_submit = [](io_context_t ctx, long, iocb **ios) {
    return original(ctx, 1, ios);
  };
  using Priority = IndexStorage::Segment::CachePriority;
  ASSERT_TRUE(segment->try_prefetch(0, 3 * page, Priority::kNormal));
  EXPECT_EQ(1u, storage->stats().prefetch_submitted);
  EXPECT_EQ(1u, storage->stats().prefetch_pending_requests);
  EXPECT_EQ(2 * page, pool.speculative_bytes());
  segment->release_prefetch();
  EXPECT_EQ(0u, pool.speculative_bytes());
  aio.io_submit = [](io_context_t, long, iocb **) { return -EAGAIN; };
  ASSERT_TRUE(segment->try_prefetch(page, 2 * page, Priority::kNormal));
  EXPECT_EQ(0u, pool.speculative_bytes());
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page, segment->read(page, block, page));
  EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + page, page));
}

TEST_F(ChunkReadPrefetchTest, SharedQuotaCoversMultipleReadersUntilHarvest) {
  using Priority = IndexStorage::Segment::CachePriority;
  auto second = std::make_shared<ChunkReadStorage>();
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{3});
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  ASSERT_EQ(0, second->init(params));
  ASSERT_EQ(0, second->open(path, false));
  auto other =
      std::dynamic_pointer_cast<ChunkReadSegment>(second->get("payload"));
  ChunkReadSegment::ReadChunks chunks{{0, page}};
  ASSERT_EQ(0, other->set_read_chunks(chunks));
  const auto used = pool.used();
  const size_t limit = pool.capacity() / 4 * 3;
  ASSERT_TRUE(pool.try_reserve_speculative(limit - 2 * page));
  auto refund = ailego::ScopeGuard::Make(
      [&] { pool.release_speculative(limit - 2 * page); });
  EXPECT_EQ(used, pool.used());
  ASSERT_TRUE(segment->try_prefetch(0, page, Priority::kNormal));
  EXPECT_EQ(limit, pool.speculative_bytes());
  other->prefetch(0, page, Priority::kNormal);
  EXPECT_EQ(0u, second->stats().prefetch_submitted);
  segment->release_prefetch();
  other->prefetch(0, page, Priority::kNormal);
  EXPECT_EQ(1u, second->stats().prefetch_submitted);
  other->release_prefetch();
  EXPECT_EQ(limit - 2 * page, pool.speculative_bytes());
}

TEST_F(ChunkReadPrefetchTest, WorkspaceCanHarvestCompletedSpeculation) {
  using Priority = IndexStorage::Segment::CachePriority;
  ASSERT_TRUE(segment->try_prefetch(0, 3 * page, Priority::kNormal));
  ASSERT_EQ(6 * page, pool.speculative_bytes());
  const auto charge = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_external(charge));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(charge); });
  // Withhold completions past the pool's first 100 ms no-progress check.
  // No other entry is queued and publishing the result refunds no bytes.
  auto &aio = LibAioLoader::Instance();
  static aio_getevents_fn original;
  original = aio.io_getevents;
  static std::atomic<bool> resume;
  resume = false;
  auto restore = ailego::ScopeGuard::Make([&] { aio.io_getevents = original; });
  aio.io_getevents = [](io_context_t ctx, long min, long n, io_event *events,
                        timespec *timeout) {
    return resume.load() ? original(ctx, min, n, events, timeout) : 0;
  };
  ailego::MemoryLimitPoolTestPeer::start_background(pool);
  auto stop = ailego::ScopeGuard::Make(
      [&] { ailego::MemoryLimitPoolTestPeer::stop_background(pool); });
  auto request = std::async(std::launch::async, [&] {
    return pool.try_acquire_workspace_buffer(page, true);
  });
  EXPECT_EQ(std::future_status::timeout,
            request.wait_for(std::chrono::milliseconds(175)));
  resume = true;
  auto *workspace = request.get();
  ASSERT_NE(nullptr, workspace);
  EXPECT_EQ(0u, pool.speculative_bytes());
  EXPECT_TRUE(pool.release_workspace_buffer(workspace));
}

TEST_F(ChunkReadPrefetchTest, JoinsReadsAndBoundsCountAndBytes) {
  segment->prefetch(0, payload.size());
  for (size_t i = 0; i < payload.size(); i += page) {
    segment->prefetch(i, payload.size() - i);
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(64u, segment->read(i + 17, block, 64));
    ASSERT_EQ(0, std::memcmp(block.data(), payload.data() + i + 17, 64));
  }
  const auto stats = storage->stats();
  EXPECT_EQ(32u, stats.io_calls);
  EXPECT_EQ(32u, stats.prefetch_submitted);
  EXPECT_EQ(32u, stats.prefetch_consumed);
  EXPECT_EQ(0u, stats.prefetch_failed);
  EXPECT_LE(stats.prefetch_peak_requests, 3u);
  EXPECT_LE(stats.prefetch_peak_bytes, 6 * page);
  EXPECT_GT(stats.prefetch_peak_requests, 1u);
  EXPECT_EQ(0u, stats.prefetch_pending_requests);
  EXPECT_EQ(0u, stats.prefetch_pending_bytes);
}

TEST_F(ChunkReadPrefetchTest,
       FullQueueReportsBackpressureAndRefillsAfterConsume) {
  size_t next = 0;
  for (size_t current = 0; current < payload.size(); current += page) {
    while (next < payload.size() && segment->try_prefetch(next, page))
      next += page;
    if (current == 0) {
      EXPECT_EQ(3 * page, next);
      EXPECT_FALSE(segment->try_prefetch(next, page));
    }
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(64u, segment->read(current + 17, block, 64));
    EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + current + 17, 64));
  }
  const auto stats = storage->stats();
  EXPECT_EQ(payload.size(), next);
  EXPECT_EQ(32u, stats.prefetch_submitted);
  EXPECT_EQ(32u, stats.prefetch_consumed);
  EXPECT_EQ(32u, stats.io_calls);
  EXPECT_LE(stats.prefetch_peak_requests, 3u);
  EXPECT_LE(stats.prefetch_peak_bytes, 6 * page);
  EXPECT_EQ(0u, stats.prefetch_pending_requests);
  EXPECT_EQ(0u, stats.prefetch_failed);
}

TEST_F(ChunkReadPrefetchTest, ReleasingPreparedHintsKeepsOtherReaderHints) {
  auto other = std::dynamic_pointer_cast<ChunkReadSegment>(segment->clone());
  ASSERT_NE(nullptr, other);
  ASSERT_TRUE(segment->try_prefetch(0, page));
  ASSERT_TRUE(segment->try_prefetch(page, page));
  ASSERT_TRUE(other->try_prefetch(2 * page, page));
  ASSERT_FALSE(other->try_prefetch(3 * page, page));
  EXPECT_EQ(0u, storage->stats().prefetch_submitted);

  segment->release_prefetch();
  EXPECT_EQ(1u, storage->stats().prefetch_pending_requests);
  EXPECT_TRUE(other->try_prefetch(3 * page, page));
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, other->read(2 * page + 17, block, 64));
  EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + 2 * page + 17, 64));
  other->release_prefetch();
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_bytes);
  block.reset();
  reclaim_all();
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}

TEST_F(ChunkReadPrefetchTest, ReleasingSubmittedHintsMakesBackingEvictable) {
  using Priority = IndexStorage::Segment::CachePriority;
  ASSERT_TRUE(segment->try_prefetch(0, 3 * page, Priority::kNormal));
  ASSERT_GT(storage->stats().prefetch_submitted, 0u);
  ASSERT_GT(storage->stats().prefetch_pending_requests, 0u);

  segment->release_prefetch();
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_bytes);
  reclaim_all();
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}

TEST_F(ChunkReadPrefetchTest, OversizedHintFallsBackWithoutBlockingNextChunk) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 2 * page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  chunks.push_back({0, 4 * page});
  chunks.push_back({4 * page, page});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  EXPECT_FALSE(segment->try_prefetch(0, 4 * page));
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(4 * page, segment->read(0, block, 4 * page));
  EXPECT_EQ(0, std::memcmp(block.data(), payload.data(), 4 * page));
  block.reset();
  ASSERT_TRUE(segment->try_prefetch(4 * page, page));
  ASSERT_EQ(page, segment->read(4 * page, block, page));
  EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + 4 * page, page));
  EXPECT_EQ(1u, storage->stats().prefetch_submitted);
  EXPECT_LE(storage->stats().prefetch_peak_bytes, 2 * page);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
}

TEST_F(ChunkReadPrefetchTest, FirstPrefetchAfterEvictionReadmitsOnce) {
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, segment->read(17, block, 64));
  block.reset();
  reclaim_all();
  ASSERT_EQ(0u, storage->stats().cache_bytes);
  const auto before = storage->stats();
  segment->prefetch(0, page);
  ASSERT_EQ(64u, segment->read(17, block, 64));
  ASSERT_EQ(0, std::memcmp(block.data(), payload.data() + 17, 64));
  block.reset();
  const auto reloaded = storage->stats();
  EXPECT_EQ(before.prefetch_submitted + 1, reloaded.prefetch_submitted);
  EXPECT_EQ(before.replacements + 1, reloaded.replacements);
  EXPECT_EQ(before.fills + 1, reloaded.fills);
  EXPECT_GT(reloaded.cache_bytes, 0u);
  EXPECT_EQ(0u, pool.speculative_bytes());
  segment->prefetch(0, page);
  ASSERT_EQ(64u, segment->read(17, block, 64));
  block.reset();
  EXPECT_EQ(reloaded.io_calls, storage->stats().io_calls);
  EXPECT_EQ(reloaded.fills, storage->stats().fills);
}

TEST_F(ChunkReadPrefetchTest, ByteLimitIncludesPhysicalAlignmentPadding) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 3 * page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  for (size_t i = 0; i < payload.size(); i += page) chunks.push_back({i, page});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  segment->prefetch(0, payload.size());
  const size_t alignment_padding = segment->data_offset() % page ? page : 0;
  const size_t maximum =
      std::min<size_t>(3, 3 * page / (page + alignment_padding));
  EXPECT_EQ(maximum, storage->stats().prefetch_peak_requests);
  EXPECT_LE(storage->stats().prefetch_peak_bytes, 3 * page);
}

TEST_F(ChunkReadPrefetchTest,
       SmallAdaptiveListRetainsBackingThroughAllBatchesAndReadmission) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 2 * payload.size());
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  chunks.push_back({0, payload.size()});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  IndexStorage::MemoryBlock whole;
  ASSERT_EQ(payload.size(), segment->read(0, whole, payload.size()));
  whole.reset();
  reclaim_all();
  ASSERT_EQ(0u, storage->stats().cache_bytes);
  const auto before = storage->stats();
  segment->prefetch(0, payload.size());
  ASSERT_EQ(payload.size(), segment->read(0, whole, payload.size()));
  for (size_t offset = 0; offset < payload.size(); offset += page) {
    ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(page);
    ASSERT_EQ(0, std::memcmp(static_cast<const char *>(whole.data()) + offset,
                             payload.data() + offset, page));
  }
  EXPECT_EQ(before.io_calls + 1, storage->stats().io_calls);
  EXPECT_EQ(before.fills + 1, storage->stats().fills);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  whole.reset();
  EXPECT_GT(storage->stats().cache_bytes, 0u);
}

TEST_F(ChunkReadPrefetchTest, DifferentSmallLengthsReuseResidentBacking) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const size_t first = 17 * page, second = 19 * page;
  payload.resize(2 * (first + second));
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 128 * page);
  params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{2});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  chunks.push_back({0, first});
  chunks.push_back({first, second});
  chunks.push_back({first + second, first});
  chunks.push_back({2 * first + second, second});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  segment->prefetch(0, first + second);
  IndexStorage::MemoryBlock a, b;
  ASSERT_EQ(first, segment->read(0, a, first));
  ASSERT_EQ(second, segment->read(first, b, second));
  const void *pa = a.data(), *pb = b.data();
  ASSERT_NE(pa, pb);
  a.reset();
  b.reset();
  const size_t pressure = pool.capacity() - pool.used() - 2 * page;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  const auto before = storage->stats();
  segment->prefetch(first + second, first + second);
  ASSERT_EQ(first, segment->read(first + second, a, first));
  ASSERT_EQ(second, segment->read(2 * first + second, b, second));
  EXPECT_TRUE(a.data() == pa || a.data() == pb);
  EXPECT_TRUE(b.data() == pa || b.data() == pb);
  EXPECT_NE(a.data(), b.data());
  EXPECT_EQ(0, std::memcmp(a.data(), payload.data() + first + second, first));
  EXPECT_EQ(0,
            std::memcmp(b.data(), payload.data() + 2 * first + second, second));
  EXPECT_EQ(before.backing_reuses + 2, storage->stats().backing_reuses);
  EXPECT_LE(storage->stats().backing_reuse_scans - before.backing_reuse_scans,
            32u);
  EXPECT_LE(pool.used(), pool.capacity());
}

TEST_F(ChunkReadPrefetchTest, FullBudgetRejectsPrefetchAndRefundsQuota) {
  const size_t remaining = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_external(remaining));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(remaining); });
  const auto before = storage->stats();
  ASSERT_TRUE(segment->try_prefetch(
      page, page, IndexStorage::Segment::CachePriority::kNormal));
  const auto after = storage->stats();
  EXPECT_EQ(before.prefetch_submitted, after.prefetch_submitted);
  EXPECT_EQ(0u, after.prefetch_pending_requests);
  EXPECT_EQ(0u, after.prefetch_pending_bytes);
  EXPECT_EQ(0u, pool.speculative_bytes());
  EXPECT_LE(pool.used(), pool.capacity());
}

TEST_F(ChunkReadPrefetchTest, EveryHotListSurvivesOnePassCacheChurn) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  // Eight repeatedly scanned lists and room for two cold lists, including
  // each unaligned direct read's physical prefix. This is a unit fixture.
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 20 * page);
  params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{3});
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, 6 * page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  for (size_t offset = 0; offset < payload.size(); offset += page)
    chunks.push_back({offset, page});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  const auto read_list = [&](size_t index) {
    segment->prefetch(index * page, page);
    IndexStorage::MemoryBlock block;
    EXPECT_EQ(page, segment->read(index * page, block, page));
    if (block.data())
      EXPECT_EQ(0,
                std::memcmp(block.data(), payload.data() + index * page, page));
  };
  for (size_t pass = 0; pass < 3; ++pass)
    for (size_t hot = 0; hot < 8; ++hot) read_list(hot);
  uint64_t hot_read_bytes = 0;
  for (size_t cold = 8; cold < 32; ++cold) {
    read_list(cold);
    const auto before = storage->stats().io_bytes;
    for (size_t hot = 0; hot < 8; ++hot) read_list(hot);
    hot_read_bytes += storage->stats().io_bytes - before;
  }
  EXPECT_EQ(0u, hot_read_bytes);
  EXPECT_LE(storage->stats().cache_bytes, 20 * page);
  EXPECT_LE(pool.used(), pool.capacity());
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
}

TEST_F(ChunkReadPrefetchTest, DifferentListLengthsShareChargedCapacityClasses) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const size_t first = 5UL << 20, second = 9UL << 20;
  payload.resize(2 * (first + second));
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{24UL << 20});
  params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{2});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  chunks.push_back({0, first});
  chunks.push_back({first, second});
  chunks.push_back({first + second, first});
  chunks.push_back({2 * first + second, second});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  segment->prefetch(0, payload.size());
  IndexStorage::MemoryBlock a, b;
  ASSERT_EQ(first, segment->read(0, a, first));
  ASSERT_EQ(second, segment->read(first, b, second));
  const void *pa = a.data(), *pb = b.data();
  EXPECT_NE(pa, pb);  // a live chain's backing cannot be recycled
  EXPECT_EQ(0, std::memcmp(pa, payload.data(), first));
  EXPECT_EQ(0, std::memcmp(pb, payload.data() + first, second));
  const size_t first_capacity =
      segment->data_offset() % page ? 6UL << 20 : first;
  const size_t second_capacity = 10UL << 20;
  EXPECT_EQ(first_capacity + second_capacity,
            storage->stats().prefetch_peak_bytes);
  EXPECT_EQ(first_capacity + second_capacity, storage->stats().cache_bytes);
  EXPECT_EQ(1u, storage->stats().prefetch_submit_batches);
  a.reset();
  b.reset();
  // Leave descriptor headroom but no room for another payload. Both new
  // lists must take over cold same-class buffers without unmap/remap.
  const size_t pressure = pool.capacity() - pool.used() - (1UL << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  segment->prefetch(first + second, first + second);
  ASSERT_EQ(first, segment->read(first + second, a, first));
  ASSERT_EQ(second, segment->read(2 * first + second, b, second));
  const void *pc = a.data(), *pd = b.data();
  EXPECT_NE(pc, pd);
  EXPECT_EQ(pa, pc);
  EXPECT_EQ(pb, pd);
  EXPECT_EQ(2u, storage->stats().backing_reuses);
  EXPECT_EQ(0, std::memcmp(pc, payload.data() + first + second, first));
  EXPECT_EQ(0, std::memcmp(pd, payload.data() + 2 * first + second, second));
  EXPECT_LE(pool.used(), pool.capacity());
  a.reset();
  b.reset();
  reclaim_all();
  ASSERT_EQ(0u, storage->stats().cache_bytes);
  segment->prefetch(0, first);
  ASSERT_EQ(first, segment->read(0, a, first));
  EXPECT_EQ(0, std::memcmp(a.data(), payload.data(), first));
  a.reset();
  // Large-chain admission remains enabled after eviction even though the
  // layout no longer has a uniform longest-list capacity.
  EXPECT_EQ(first_capacity, storage->stats().cache_bytes);
}

TEST_F(ChunkReadPrefetchTest, SizeClassesRespectWindowAndRetainPinnedChains) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const size_t list_bytes = (5UL << 20) + page;
  payload.resize(4 * list_bytes);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{13UL << 20});
  params.set(CHUNK_READ_STORAGE_PREFETCH_DEPTH, size_t{3});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  for (size_t i = 0; i < 4; ++i) chunks.push_back({i * list_bytes, list_bytes});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  segment->prefetch(0, payload.size());
  EXPECT_EQ(2u, storage->stats().prefetch_pending_requests);
  EXPECT_EQ(12UL << 20, storage->stats().prefetch_peak_bytes);
  IndexStorage::MemoryBlock held, other;
  ASSERT_EQ(list_bytes, segment->read(0, held, list_bytes));
  ASSERT_EQ(list_bytes, segment->read(list_bytes, other, list_bytes));
  other.reset();
  const size_t pressure = pool.capacity() - pool.used() - (1UL << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  for (size_t i = 2; i < 4; ++i) {
    segment->prefetch(i * list_bytes, list_bytes);
    ASSERT_EQ(list_bytes, segment->read(i * list_bytes, other, list_bytes));
    EXPECT_NE(held.data(), other.data());
    EXPECT_EQ(0, std::memcmp(other.data(), payload.data() + i * list_bytes,
                             list_bytes));
    EXPECT_EQ(0, std::memcmp(held.data(), payload.data(), list_bytes));
    other.reset();
  }
  EXPECT_EQ(2u, storage->stats().backing_reuses);
  EXPECT_EQ(12UL << 20, storage->stats().cache_bytes);
  EXPECT_LE(pool.used(), pool.capacity());
}

TEST_F(ChunkReadPrefetchTest, CacheHandoffYieldsToWaitingWorkspace) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const size_t list_bytes = (5UL << 20) + page;
  payload.resize(3 * list_bytes);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{13UL << 20});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  for (size_t i = 0; i < 3; ++i) chunks.push_back({i * list_bytes, list_bytes});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  segment->prefetch(0, 2 * list_bytes);
  for (size_t i = 0; i < 2; ++i) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(list_bytes, segment->read(i * list_bytes, block, list_bytes));
  }
  const size_t pressure = pool.capacity() - pool.used() - (1UL << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ailego::MemoryLimitPoolTestPeer::set_workspace_waiting(pool, page);
  auto clear_waiter = ailego::ScopeGuard::Make(
      [&] { ailego::MemoryLimitPoolTestPeer::set_workspace_waiting(pool, 0); });
  segment->prefetch(2 * list_bytes, list_bytes);
  EXPECT_EQ(0u, storage->stats().backing_reuses);
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  EXPECT_LT(storage->stats().cache_bytes, 12UL << 20);
}

TEST_F(ChunkReadPrefetchTest, ReopenedLongerListKeepsOldVersionLeaseValid) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const auto write_version = [&](size_t bytes, size_t multiplier) {
    payload.resize(bytes);
    for (size_t i = 0; i < bytes; ++i)
      payload[i] = char((i * multiplier + 13) % 251);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(bytes, dumper->write(payload.data(), bytes));
    ASSERT_EQ(0, dumper->append("payload", bytes, 0, 0));
    ASSERT_EQ(0, dumper->close());
  };
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{24UL << 20});
  ASSERT_EQ(0, storage->init(params));
  write_version(5UL << 20, 1);
  const auto old_payload = payload;
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(0, segment->set_read_chunks({{0, payload.size()}}));
  segment->prefetch(0, payload.size());
  IndexStorage::MemoryBlock old_version;
  ASSERT_EQ(payload.size(), segment->read(0, old_version, payload.size()));
  const void *old_data = old_version.data();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const char *previous = "chunk-read-prefetch-previous-version.bin";
  ASSERT_EQ(0, std::rename(path, previous));
  auto remove_previous =
      ailego::ScopeGuard::Make([&] { std::remove(previous); });
  write_version(9UL << 20, 7);
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(0, segment->set_read_chunks({{0, payload.size()}}));
  segment->prefetch(0, payload.size());
  IndexStorage::MemoryBlock new_version;
  ASSERT_EQ(payload.size(), segment->read(0, new_version, payload.size()));
  EXPECT_NE(old_data, new_version.data());
  EXPECT_EQ(0, std::memcmp(new_version.data(), payload.data(), payload.size()));
  EXPECT_EQ(0, std::memcmp(old_data, old_payload.data(), old_payload.size()));
  EXPECT_EQ(10UL << 20, storage->stats().cache_bytes);
  EXPECT_LE(pool.used(), pool.capacity());
}

TEST_F(ChunkReadPrefetchTest, OversizedListFallsBackToBoundedReads) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::BlockEvictionQueue::get_instance().cleanup_dead_entries(
      std::numeric_limits<size_t>::max());
  payload.resize(40UL << 20);  // larger than the entire shared pool
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{4UL << 20});
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{2UL << 20});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(0, segment->set_read_chunks({{0, payload.size()}}));
  segment->prefetch(0, payload.size());
  EXPECT_EQ(0u, storage->stats().prefetch_pending_requests);
  const size_t step = 16 * page;
  for (size_t offset = 0; offset < payload.size(); offset += step) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(step, segment->read(offset, block, step));
    ASSERT_EQ(0, std::memcmp(block.data(), payload.data() + offset, step));
    ASSERT_LE(pool.used(), pool.capacity());
  }
  EXPECT_LE(storage->stats().workspace_bytes, 1UL << 20);
}

TEST_F(ChunkReadPrefetchTest, ConcurrentLargeListsAndReclamationPreservePins) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  const size_t list_bytes = (5UL << 20) + page;
  payload.resize(4 * list_bytes);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_PREFETCH_BYTES, size_t{13UL << 20});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ChunkReadSegment::ReadChunks chunks;
  for (size_t i = 0; i < 4; ++i) chunks.push_back({i * list_bytes, list_bytes});
  ASSERT_EQ(0, segment->set_read_chunks(chunks));
  const size_t pressure = pool.capacity() - pool.used() - (15UL << 20);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  std::atomic<bool> correct{true}, finished{false};
  std::thread reclaimer([&] {
    while (!finished.load()) {
      ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(page);
      std::this_thread::yield();
    }
  });
  std::vector<std::thread> readers;
  for (size_t t = 0; t < 4; ++t)
    readers.emplace_back([&, t] {
      for (size_t i = 0; i < 16; ++i) {
        const size_t offset = ((i + t) % 4) * list_bytes;
        segment->prefetch(offset, list_bytes);
        IndexStorage::MemoryBlock block;
        if (segment->read(offset + 17, block, 64) != 64) {
          correct = false;
          return;
        }
        auto held = block;
        block.reset();
        std::this_thread::yield();
        if (std::memcmp(held.data(), payload.data() + offset + 17, 64))
          correct = false;
      }
    });
  for (auto &reader : readers) reader.join();
  finished = true;
  reclaimer.join();
  EXPECT_TRUE(correct.load());
  EXPECT_LE(pool.used(), pool.capacity());
  EXPECT_LE(storage->stats().prefetch_peak_bytes, 13UL << 20);
}

TEST_F(ChunkReadPrefetchTest, ConcurrentOverlappingHintsPreserveReaders) {
  std::atomic<bool> correct{true};
  std::atomic<bool> finished{false};
  std::thread reclaimer([&] {
    while (!finished.load()) {
      ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(page);
      std::this_thread::yield();
    }
  });
  std::vector<std::thread> readers;
  for (size_t t = 0; t < 8; ++t)
    readers.emplace_back([&, t] {
      for (size_t i = 0; i < 64; ++i) {
        const size_t offset = ((i + t) % 32) * page;
        segment->prefetch(offset, std::min(3 * page, payload.size() - offset));
        IndexStorage::MemoryBlock block;
        if (segment->read(offset + 17, block, 64) != 64) {
          correct = false;
          return;
        }
        auto copy = block;
        block.reset();
        if (std::memcmp(copy.data(), payload.data() + offset + 17, 64))
          correct = false;
      }
    });
  for (auto &reader : readers) reader.join();
  finished = true;
  reclaimer.join();
  EXPECT_TRUE(correct.load());
  EXPECT_LE(storage->stats().prefetch_peak_requests, 3u);
  EXPECT_LE(storage->stats().prefetch_peak_bytes, 6 * page);
}

TEST_F(ChunkReadPrefetchTest, RetainedReadAndPendingIoSurviveClose) {
  segment->prefetch(0, 3 * page);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, segment->read(17, block, 64));
  auto retained = block;
  block.reset();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  storage.reset();
  EXPECT_EQ(0, std::memcmp(retained.data(), payload.data() + 17, 64));
  retained.reset();
  EXPECT_EQ(0u, pool.evictable_cache_used());
}

TEST_F(ChunkReadPrefetchTest, ShortReadReleasesBackingAndReportsFailure) {
  ASSERT_EQ(0, ::truncate(path, 0));
  segment->prefetch(0, page);
  IndexStorage::MemoryBlock block;
  EXPECT_EQ(0u, segment->read(17, block, 64));
  EXPECT_GT(storage->stats().prefetch_failed, 0u);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}
}  // namespace
}  // namespace zvec::core
#endif
