// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <core/utility/chunk_read_storage.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_scan_windows.h>

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

namespace zvec::ailego {
struct MemoryLimitPoolTestPeer {
  static void stop_background(MemoryLimitPool &pool) {
    pool.stop_background_evictor();
  }
  static ProcessRssBudget::ResidentSample resident(bool background) {
    return background ? MemoryLimitPool::read_background_resident_sample()
                      : MemoryLimitPool::read_slab_resident_sample();
  }
};
}  // namespace zvec::ailego
namespace zvec::core {
namespace {
class ChunkReadLeaseReuseTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(32UL << 20));
    ailego::MemoryLimitPoolTestPeer::stop_background(pool);
    ASSERT_TRUE(pool.configure_process_rss_limit(0));
    payload.resize(8 * page);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
    ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
    ASSERT_EQ(0, dumper->close());
    storage = std::make_shared<ChunkReadStorage>();
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_CHUNK_BYTES, page);
    params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 4 * page);
    params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{2});
    params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
  }
  void TearDown() override {
    segment.reset();
    storage.reset();
    EXPECT_EQ(0u, pool.evictable_cache_used());
    ailego::BlockEvictionQueue::get_instance().cleanup_dead_entries(
        std::numeric_limits<size_t>::max());
    EXPECT_EQ(0, pool.init(0));
    std::remove(path);
  }
  void check(const IndexStorage::MemoryBlock &block, size_t offset,
             size_t size) {
    EXPECT_EQ(0, std::memcmp(block.data(), payload.data() + offset, size));
  }
  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  size_t page = ailego::MemoryLimitPool::page_buffer_size();
  const char *path = "chunk-read-lease-reuse-test.bin";
  std::vector<char> payload;
  std::shared_ptr<ChunkReadStorage> storage;
  IndexStorage::Segment::Pointer segment;
};
TEST_F(ChunkReadLeaseReuseTest, PointReadDoesNotLoadAnEntireColdPostingList) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, reader->read(page + 17, block, 64));
  check(block, page + 17, 64);
  EXPECT_LT(storage->stats().io_bytes, payload.size());
  ASSERT_EQ(payload.size(), reader->read(0, block, payload.size()));
  const auto before = storage->stats().io_bytes;
  ASSERT_EQ(64u, reader->read(5 * page + 17, block, 64));
  check(block, 5 * page + 17, 64);
  EXPECT_EQ(before, storage->stats().io_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, PostingUsesTemporaryWholeReadWithPinnedCache) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
  params.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 5 * page);
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  const size_t offset = 4 * page + 17, length = payload.size() - offset;
  ASSERT_EQ(0, reader->set_read_chunks({{0, 3 * page}, {offset, length}}));
  IndexStorage::MemoryBlock pinned;
  ASSERT_EQ(3 * page, reader->read(0, pinned, 3 * page));

  // Size the ordinary read workspace before measuring the posting lease.
  auto keys = storage->get("payload");
  ASSERT_NE(nullptr, keys);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page + 1, keys->read(0, block, page + 1));
  block.reset();
  const auto before = storage->stats();
  ASSERT_GT(before.cache_bytes, 0u);
  PostingScan scan;
  ASSERT_EQ(0, reader->open_posting(offset, length, page, 1, scan));
  ASSERT_NE(nullptr, scan.whole.data());
  EXPECT_FALSE(scan.workspace);
  check(scan.whole, offset, length);
  EXPECT_EQ(before.io_calls + 1, storage->stats().io_calls);
  EXPECT_EQ(before.cache_bytes, storage->stats().cache_bytes);
  EXPECT_GE(storage->stats().workspace_bytes, length);
  auto copy = scan.whole;
  scan = {};
  check(copy, offset, length);
  // Reading keys must not wait on, or overwrite, the retained posting.
  ASSERT_EQ(page + 1, keys->read(0, block, page + 1));
  check(block, 0, page + 1);
  check(copy, offset, length);
  block.reset();
  copy.reset();
  EXPECT_LE(storage->stats().workspace_bytes, before.workspace_bytes);
  check(pinned, 0, 3 * page);
}

TEST_F(ChunkReadLeaseReuseTest, PostingReusesStreamWorkspaceUnderPressure) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 2 * page);
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 4 * page);
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  ASSERT_EQ(0u, storage->stats().workspace_bytes);
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));
  const void *first = nullptr;
  auto read_batch = [&](size_t offset) {
    PostingScan scan;
    ASSERT_EQ(0, reader->open_posting(0, payload.size(), page, 4, scan));
    ASSERT_FALSE(scan.whole.data());
    ASSERT_EQ(4u, scan.blocks_per_batch);
    IndexStorage::Segment::ScatterBlock batch;
    ASSERT_EQ(0, reader->read_stream(scan, offset, 4 * page, batch));
    ASSERT_EQ(1u, batch.spans.size());
    if (!first) first = batch.spans.front().data;
    EXPECT_EQ(first, batch.spans.front().data);
    EXPECT_EQ(0, std::memcmp(first, payload.data() + offset, 4 * page));
  };
  ASSERT_NO_FATAL_FAILURE(read_batch(0));
  const auto before = storage->stats();
  ASSERT_GT(before.workspace_bytes, 0u);
  // Leave room for the next lease and spans, but not a new stream buffer.
  const auto available = pool.available();
  ASSERT_GT(available, page);
  const size_t pressure = available - page;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_NO_FATAL_FAILURE(read_batch(4 * page));
  EXPECT_EQ(before.workspace_bytes, storage->stats().workspace_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, PostingMissStreamsWithoutReclaimingWholeList) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 2 * page);
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 2 * page);
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));
  PostingScan scan;
  ASSERT_EQ(0, reader->open_posting(0, payload.size(), page, 8, scan));
  ASSERT_FALSE(scan.whole.data());
  ASSERT_EQ(2u, scan.blocks_per_batch);
  ASSERT_EQ(0u, storage->stats().io_calls);
  const void *first = nullptr;
  for (size_t off = 0; off < payload.size(); off += 2 * page) {
    IndexStorage::Segment::ScatterBlock batch;
    ASSERT_EQ(0, reader->read_stream(scan, off, 2 * page, batch));
    ASSERT_EQ(1u, batch.spans.size());
    if (!first) first = batch.spans[0].data;
    EXPECT_EQ(first, batch.spans[0].data);
    EXPECT_EQ(0, std::memcmp(first, payload.data() + off, 2 * page));
  }
  EXPECT_EQ(4u, storage->stats().io_calls);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, SynchronousMissReplacesFullLocalCache) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 2 * page);
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(
      0, reader->set_read_chunks({{0, page}, {page, page}, {2 * page, page}}));
  IndexStorage::MemoryBlock held, block;
  ASSERT_EQ(page, reader->read(0, held, page));
  ASSERT_EQ(page, reader->read(page, block, page));
  const auto *previous = block.data();
  block.reset();
  ASSERT_EQ(page, reader->read(2 * page, block, page));
  EXPECT_EQ(previous, block.data());
  const auto calls = storage->stats().io_calls;
  block.reset();
  ASSERT_EQ(page, reader->read(2 * page, block, page));
  EXPECT_EQ(calls, storage->stats().io_calls);
  EXPECT_EQ(1u, storage->stats().backing_reuses);
  check(held, 0, page);
  check(block, 2 * page, page);
}

TEST_F(ChunkReadLeaseReuseTest, SynchronousReplacementAcrossTableAndLayout) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 2 * page);
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment = storage->get("payload");
  auto lists =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_EQ(0, lists->set_read_chunks({{3 * page, 2 * page}}));

  IndexStorage::MemoryBlock block;
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_EQ(32u, segment->read(i * page, block, 32));
    check(block, i * page, 32);
    block.reset();
  }
  EXPECT_EQ(2 * page, storage->stats().cache_bytes);
  const auto calls = storage->stats().io_calls;
  ASSERT_EQ(32u, segment->read(2 * page, block, 32));
  EXPECT_EQ(calls, storage->stats().io_calls);
  block.reset();

  // The larger request must retire both pages. The next point read can
  // then replace that list even though it has no Layout of its own.
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_EQ(2 * page, lists->read(3 * page, block, 2 * page));
    check(block, 3 * page, 2 * page);
    block.reset();
  }
  EXPECT_EQ(calls + 1, storage->stats().io_calls);
  ASSERT_EQ(32u, segment->read(0, block, 32));
  EXPECT_EQ(page, storage->stats().cache_bytes);
  check(block, 0, 32);
}

TEST_F(ChunkReadLeaseReuseTest, ScanWindowsShareFullAndTailReadsAcrossClones) {
  constexpr size_t offset = 64;
  const size_t window = 3 * page;
  const size_t tail = page + 97;
  auto *scan = dynamic_cast<IndexScanWindows *>(segment.get());
  ASSERT_NE(nullptr, scan);
  scan->hint_scan_windows(offset, window + tail, window);
  EXPECT_EQ(0u, storage->stats().io_bytes);
  auto reader = segment->clone();
  IndexStorage::MemoryBlock block, retained;
  ASSERT_EQ(1u, reader->read(offset, block, 1));
  EXPECT_LT(storage->stats().io_bytes, window);
  ASSERT_EQ(window, segment->read(offset, retained, window));
  ASSERT_EQ(tail, reader->read(offset + window, block, tail));
  check(block, offset + window, tail);
  const auto before = storage->stats();
  ASSERT_EQ(window, reader->read(offset, block, window));
  EXPECT_EQ(retained.data(), block.data());
  check(block, offset, window);
  ASSERT_EQ(tail, segment->read(offset + window, block, tail));
  EXPECT_EQ(before.io_bytes, storage->stats().io_bytes);
  EXPECT_EQ(0u, storage->stats().copied_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, EvictedScanWindowUsesPagesUntilBudgetRecovers) {
  const size_t window = 3 * page;
  auto *scan = dynamic_cast<IndexScanWindows *>(segment.get());
  ASSERT_NE(nullptr, scan);
  scan->hint_scan_windows(0, window, window);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(window, segment->read(0, block, window));
  const size_t cold_io = storage->stats().io_bytes;
  block.reset();
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (size_t i = 0; i < 16 && storage->stats().cache_bytes; ++i)
    queue.reclaim_for_allocation(page);
  ASSERT_EQ(0u, storage->stats().cache_bytes);
  // Retain the first two pages across budget admission. Only the missing
  // suffix of the window should cause file I/O.
  IndexStorage::MemoryBlock first_page, second_page;
  ASSERT_EQ(1u, segment->read(0, first_page, 1));
  ASSERT_EQ(1u, segment->read(page, second_page, 1));
  // Allow two missing pages, a contiguous result and its descriptors. The
  // remaining budget still cannot cover the rest of the eight-page file.
  const size_t remaining = window + 3 * page;
  ASSERT_GT(pool.available(), remaining);
  const size_t reserved = pool.available() - remaining;
  ASSERT_TRUE(pool.try_charge_external(reserved));
  {
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(reserved); });
    const auto before = storage->stats();
    ASSERT_LT(pool.prefetch_available(),
              segment->data_offset() + payload.size() - before.cache_bytes);
    ASSERT_EQ(window, segment->read(0, block, window));
    check(block, 0, window);
    EXPECT_LT(storage->stats().io_bytes - before.io_bytes, cold_io);
    EXPECT_GT(storage->stats().copied_bytes, before.copied_bytes);
  }
  block.reset();
  const auto copied = storage->stats().copied_bytes;
  ASSERT_EQ(window, segment->read(0, block, window));
  check(block, 0, window);
  EXPECT_EQ(copied, storage->stats().copied_bytes);
}
TEST_F(ChunkReadLeaseReuseTest, NestedReadsDoNotBorrowPostingSlots) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
  params.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));

  IndexStorage::MemoryBlock first, next;
  ASSERT_EQ(64u, reader->read(17, first, 64));
  IndexStorage::Segment::ScatterBlock mixed, batch;
  ASSERT_EQ(96u, reader->read_scatter(page - 32, mixed, 96));
  ASSERT_EQ(1u, mixed.spans.size());
  auto lease = mixed.lease;
  const auto *bytes = mixed.spans.front().data;
  mixed.reset();
  PostingScan scan;
  ASSERT_EQ(0, reader->open_posting(0, payload.size(), page, 1, scan));
  ASSERT_EQ(0, reader->read_stream(scan, 0, page, batch));
  ASSERT_EQ(64u, reader->read(page + 9, next, 64));
  std::array<char, 32> copied;
  ASSERT_EQ(copied.size(),
            reader->fetch(2 * page, copied.data(), copied.size()));
  EXPECT_EQ(0, std::memcmp(copied.data(), payload.data() + 2 * page,
                           copied.size()));
  EXPECT_EQ(0u, storage->stats().workspace_waits);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  reader.reset();
  ASSERT_EQ(0, storage->close());
  check(first, 17, 64);
  check(next, page + 9, 64);
  EXPECT_EQ(0, std::memcmp(bytes, payload.data() + page - 32, 96));
  EXPECT_EQ(0, std::memcmp(batch.spans.front().data, payload.data(), page));
}

TEST_F(ChunkReadLeaseReuseTest, OrdinaryScratchReusesOnlyReleasedBacking) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, page);
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
  params.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  const size_t len = 2 * page;
  IndexStorage::MemoryBlock first, second;
  ASSERT_EQ(len, segment->read(0, first, len));
  const void *original = first.data();
  auto retained = first;
  first.reset();
  ASSERT_EQ(len, segment->read(page, second, len));
  EXPECT_NE(original, second.data());
  check(retained, 0, len);
  retained.reset();
  // No cache admission or eviction between releasing and borrowing the arena.
  const size_t remaining = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_external(remaining));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(remaining); });
  ASSERT_EQ(len, segment->read(3 * page, first, len));
  EXPECT_EQ(original, first.data());
  check(first, 3 * page, len);
  check(second, page, len);
  EXPECT_EQ(0u, storage->stats().workspace_waits);
}

TEST_F(ChunkReadLeaseReuseTest, WarmHitReusesChargedDescriptorAtFullBudget) {
  IndexStorage::MemoryBlock block, other;
  ASSERT_EQ(64u, segment->read(32, block, 64));
  ASSERT_EQ(64u, segment->read(page + 48, other, 64));
  block.reset();
  other.reset();
  const size_t remaining = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_external(remaining));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(remaining); });
  const auto io_calls = storage->stats().io_calls;
  for (size_t i = 0; i < 16; ++i) {
    ASSERT_EQ(64u, segment->read(32, block, 64));
    ASSERT_EQ(64u, segment->read(page + 48, other, 64));
    check(block, 32, 64);
    check(other, page + 48, 64);
    block.reset();
    other.reset();
  }
  EXPECT_EQ(io_calls, storage->stats().io_calls);
}
TEST_F(ChunkReadLeaseReuseTest, ColdReadRefusalReportsNoMemoryAndAllowsRetry) {
  IndexStorage::Segment::ScatterBlock block;
  std::array<char, 64> copied{};
  {
    const size_t remaining = pool.available();
    ASSERT_TRUE(pool.try_charge_external(remaining));
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(remaining); });
    EXPECT_EQ(0u, segment->read_scatter(32, block, copied.size()));
    EXPECT_EQ(IndexError_NoMemory, segment->read_error());
    EXPECT_EQ(0u, block.size);
    EXPECT_EQ(0u, segment->fetch(32, copied.data(), copied.size()));
    EXPECT_EQ(IndexError_NoMemory, segment->read_error());
  }
  ASSERT_EQ(copied.size(), segment->fetch(32, copied.data(), copied.size()));
  EXPECT_EQ(0, std::memcmp(copied.data(), payload.data() + 32, copied.size()));
}
TEST_F(ChunkReadLeaseReuseTest, CopiesAndMovesSurviveReuseAndStorageClose) {
  IndexStorage::MemoryBlock first, second;
  ASSERT_EQ(64u, segment->read(32, first, 64));
  auto retained = first;
  first.reset();
  ASSERT_EQ(64u, segment->read(page + 48, second, 64));
  auto moved = std::move(second);
  auto copy = moved;
  moved.reset();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  storage.reset();
  check(retained, 32, 64);
  check(copy, page + 48, 64);
  retained.reset();
  copy.reset();
}
TEST_F(ChunkReadLeaseReuseTest, CachedDescriptorDoesNotRetainReaderPins) {
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, segment->read(32, block, 64));
  auto retained = block;
  block.reset();
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (size_t i = 0; i < 8; ++i) queue.reclaim_for_allocation(page);
  EXPECT_GT(storage->stats().cache_bytes, 0u);
  check(retained, 32, 64);
  retained.reset();
  for (size_t i = 0; i < 16 && storage->stats().cache_bytes; ++i)
    queue.reclaim_for_allocation(page);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
}
TEST_F(ChunkReadLeaseReuseTest, ReusesSlotAfterLastCopyDropsOnAnotherThread) {
  // Keep the other slot occupied and leave no budget for a new descriptor.
  IndexStorage::MemoryBlock first, occupied;
  ASSERT_EQ(64u, segment->read(32, first, 64));
  ASSERT_EQ(64u, segment->read(page + 48, occupied, 64));
  auto last = first;
  first.reset();
  const size_t remaining = pool.capacity() - pool.used();
  ASSERT_TRUE(pool.try_charge_external(remaining));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(remaining); });
  const auto io_calls = storage->stats().io_calls;

  // Schedule reuse without supplying the synchronization that the slot
  // itself must provide between the last release and the next read.
  std::atomic<bool> dropped{false};
  std::thread releaser([&] {
    last.reset();
    dropped.store(true, std::memory_order_relaxed);
  });
  while (!dropped.load(std::memory_order_relaxed)) std::this_thread::yield();
  IndexStorage::MemoryBlock next;
  const auto bytes = segment->read(96, next, 64);
  releaser.join();

  ASSERT_EQ(64u, bytes);
  check(next, 96, 64);
  check(occupied, page + 48, 64);
  EXPECT_EQ(io_calls, storage->stats().io_calls);
}
TEST_F(ChunkReadLeaseReuseTest, ConcurrentReadersUseIndependentLeases) {
  std::atomic<bool> correct{true};
  std::vector<std::thread> readers;
  for (size_t t = 0; t < 8; ++t)
    readers.emplace_back([&, t] {
      for (size_t i = 0; i < 64; ++i) {
        const size_t offset = (t % 4) * page + (i * 17) % 256;
        IndexStorage::MemoryBlock block;
        if (segment->read(offset, block, 64) != 64) {
          correct = false;
          return;
        }
        auto retained = block;
        block.reset();
        if (std::memcmp(retained.data(), payload.data() + offset, 64))
          correct = false;
      }
    });
  for (auto &reader : readers) reader.join();
  EXPECT_TRUE(correct.load());
}

#if (defined(__linux__) && !defined(__ANDROID__)) || \
    (defined(__APPLE__) && TARGET_OS_OSX)
TEST_F(ChunkReadLeaseReuseTest, WorkspaceWitnessFollowsEscapedReadAndUnmap) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  storage.reset();
  storage = std::make_shared<ChunkReadStorage>();
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 4 * page);
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{2});
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  // Keep a separate read alive while measuring the second mapping.
  IndexStorage::MemoryBlock preceding;
  ASSERT_EQ(1u, segment->read(0, preceding, 1));
  const auto before = ailego::MemoryLimitPoolTestPeer::resident(false);
  const auto background_before =
      ailego::MemoryLimitPoolTestPeer::resident(true);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(4 * page, segment->read(0, block, 4 * page));
  check(block, 0, 4 * page);
  const auto touched = ailego::MemoryLimitPoolTestPeer::resident(false);
  const auto background = ailego::MemoryLimitPoolTestPeer::resident(true);
  EXPECT_GE(touched.owned_resident, before.owned_resident + 4 * page);
  EXPECT_GE(background.owned_resident,
            background_before.owned_resident + 4 * page);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  preceding.reset();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  storage.reset();
  // The escaped block still owns the workspace after its storage is closed.
  check(block, 0, 4 * page);
  EXPECT_GE(ailego::MemoryLimitPoolTestPeer::resident(false).owned_resident,
            4 * page);
  const size_t external = pool.external_used();
  block.reset();
  EXPECT_LT(pool.external_used(), external);
  EXPECT_LE(ailego::MemoryLimitPoolTestPeer::resident(false).owned_resident +
                4 * page,
            touched.owned_resident);
  EXPECT_LE(
      ailego::MemoryLimitPoolTestPeer::resident(true).owned_resident + 4 * page,
      background.owned_resident);
}
#endif
}  // namespace
}  // namespace zvec::core
