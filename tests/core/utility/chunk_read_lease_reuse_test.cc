// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <core/utility/chunk_read_storage.h>
#include <core/utility/utility_params.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_format.h>
#include <zvec/core/framework/index_segment_storage.h>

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
struct ChunkReadStorageTestPeer {
  static void set_posting_epoch(ChunkReadStorage &storage, uint64_t epoch) {
    storage.set_posting_epoch_for_test(epoch);
  }
};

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
    params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, 4 * page);
    params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{2});
    params.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
  }
  void open_sparse_cache(size_t count) {
    segment.reset();
    ASSERT_EQ(0, storage->close());
    payload.resize(count * page);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = char(i % 251);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
    ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
    ASSERT_EQ(0, dumper->close());
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 16 * page);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
  }
  // Keep the fixture's header and write the directory after a sparse payload.
  // Even the >1 GiB case only needs to read a stream window.
  void open_large_postings(size_t bytes, size_t budget, size_t cache) {
    const size_t start = segment->data_offset();
    segment.reset();
    ASSERT_EQ(0, storage->close());
    ASSERT_EQ(0, pool.init(budget));
    ailego::MemoryLimitPoolTestPeer::stop_background(pool);
    ailego::File file;
    ASSERT_TRUE(file.open(path, false, false));
    ASSERT_TRUE(file.truncate(start));
    IndexFormat::SegmentMetaBuffer directory(2);
    ASSERT_TRUE(directory.append("payload", bytes, 0, 0));
    ASSERT_TRUE(directory.append("IndexVersion", 4, 28, 0));
    directory.resize(ailego_align(directory.size(), 32));
    IndexFormat::MetaFooter footer;
    IndexFormat::SetupMetaFooter(&footer);
    footer.segment_count = 2;
    footer.segments_meta_crc = directory.crc();
    footer.segments_meta_size = directory.size();
    footer.content_size = bytes + 32;
    const size_t end = start + footer.content_size;
    footer.total_size = end + directory.size() + sizeof(footer);
    IndexFormat::UpdateMetaFooter(&footer, 0);
    ASSERT_EQ(4u, file.write(start + bytes, "test", 4));
    ASSERT_EQ(directory.size(),
              file.write(end, directory.data(), directory.size()));
    ASSERT_EQ(sizeof(footer),
              file.write(end + directory.size(), &footer, sizeof(footer)));
    file.close();
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_CACHE_BYTES, cache);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    segment = storage->get("payload");
    ASSERT_NE(nullptr, segment);
  }
  void check_large_posting_epoch(uint64_t first, uint64_t gap, bool recent) {
    constexpr size_t len = 160UL << 20;
    ASSERT_NO_FATAL_FAILURE(open_large_postings(2 * len, 384UL << 20, len));
    auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
    ASSERT_TRUE(reader);
    ASSERT_EQ(0, reader->set_read_chunks({{0, len}, {len, len}}));
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(0, len, page, page, scan));
    ASSERT_EQ(len, storage->stats().cache_bytes);

    // The local cache holds one posting. Only a recent miss may replace it.
    ChunkReadStorageTestPeer::set_posting_epoch(*storage, first - 1);
    ASSERT_EQ(0, reader->open_range(len, len, page, page, scan));
    ASSERT_TRUE(scan.workspace);
    if (gap > 1)
      ChunkReadStorageTestPeer::set_posting_epoch(*storage, first + gap - 1);
    ASSERT_EQ(0, reader->open_range(len, len, page, page, scan));
    if (!recent) {
      ASSERT_TRUE(scan.workspace);
      EXPECT_EQ(0u, storage->stats().backing_reuses);
      ASSERT_EQ(0, reader->open_range(len, len, page, page, scan));
    }
    ASSERT_TRUE(scan.whole.data());
    EXPECT_EQ(1u, storage->stats().backing_reuses);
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

TEST_F(ChunkReadLeaseReuseTest, EmbeddedContainerOffsets) {
  const size_t original = segment->data_offset();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::File file;
  ASSERT_TRUE(file.open(path, false, false));
  const size_t size = file.size();
  std::vector<char> wrapped(17 + size + 23);
  ASSERT_EQ(size, file.read(0, wrapped.data() + 17, size));
  ASSERT_EQ(wrapped.size(), file.write(0, wrapped.data(), wrapped.size()));
  file.close();

  ailego::Params params;
  params.set(BUFFER_READ_STORAGE_HEADER_OFFSET, int64_t{17});
  params.set(BUFFER_READ_STORAGE_FOOTER_OFFSET, int64_t{-23});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  EXPECT_EQ(original + 17, segment->data_offset());
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(page, segment->read(page - 7, block, page));
  check(block, page - 7, page);

  params.set(BUFFER_READ_STORAGE_HEADER_OFFSET,
             std::numeric_limits<int64_t>::min());
  ASSERT_EQ(0, storage->init(params));
  EXPECT_EQ(IndexError_InvalidArgument, storage->open(path, false));
}

TEST_F(ChunkReadLeaseReuseTest, RejectsSegmentPaddingBeyondContainer) {
  const size_t payload_end = segment->data_offset() + segment->data_size();
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::File file;
  ASSERT_TRUE(file.open(path, false, false));
  IndexFormat::MetaFooter footer;
  const size_t end = file.size() - sizeof(footer);
  ASSERT_EQ(sizeof(footer), file.read(end, &footer, sizeof(footer)));
  std::vector<char> directory(footer.segments_meta_size);
  const size_t start = end - directory.size();
  ASSERT_EQ(directory.size(),
            file.read(start, directory.data(), directory.size()));
  IndexFormat::SegmentMeta meta;
  ASSERT_GE(directory.size(), sizeof(meta));
  std::memcpy(&meta, directory.data(), sizeof(meta));
  meta.padding_size = file.size() - payload_end + 1;
  std::memcpy(directory.data(), &meta, sizeof(meta));
  // Keep both checksums valid so unpacking reaches the segment range check.
  footer.segments_meta_crc =
      ailego::Crc32c::Hash(directory.data(), directory.size(), 0);
  IndexFormat::UpdateMetaFooter(&footer, 0);
  ASSERT_EQ(directory.size(),
            file.write(start, directory.data(), directory.size()));
  ASSERT_EQ(sizeof(footer), file.write(end, &footer, sizeof(footer)));
  file.close();
  EXPECT_EQ(IndexError_UnpackIndex, storage->open(path, false));
}

TEST_F(ChunkReadLeaseReuseTest, StreamWindowIsBoundedByTheRegisteredRange) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  const size_t start = page + 17, length = page / 2;
  ASSERT_EQ(0, reader->set_read_chunks({{start, length}}));
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(start, length, page, 4 * page, scan));
  ASSERT_TRUE(scan.workspace);
  EXPECT_EQ(length, scan.window_bytes);
  IndexStorage::Segment::ScatterBlock out;
  EXPECT_EQ(IndexError_InvalidArgument,
            reader->read_stream(scan, start - 1, length, out));
  EXPECT_EQ(IndexError_InvalidArgument,
            reader->read_stream(scan, start + 1, length, out));
  ASSERT_EQ(0, reader->read_stream(scan, start, length, out));
  ASSERT_EQ(1u, out.spans.size());
  EXPECT_EQ(0, std::memcmp(payload.data() + start, out.spans[0].data, length));
}

TEST_F(ChunkReadLeaseReuseTest, UnalignedCachedPostingAndStreamTail) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  for (bool direct : {false, true}) {
    SCOPED_TRACE(direct);
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_DIRECT_IO, direct);
    params.set(CHUNK_READ_STORAGE_CACHE_BYTES, 2 * page);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    auto reader =
        std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
    ASSERT_NE(nullptr, reader);
    const size_t start = page + 17, length = payload.size() - start;
    ASSERT_EQ(0, reader->set_read_chunks({{17, page}, {start, length}}));
    RangeScan cached, stream;
    EXPECT_EQ(IndexError_InvalidArgument,
              reader->open_range(start, length, page, page - 1, stream));
    EXPECT_EQ(ailego::MemoryLimitPool::workspace_buffer_charge(
                  direct ? 2 * page - 1 : page),
              reader->workspace_charge(page));
    ASSERT_EQ(0, reader->open_range(17, page, page, page, cached));
    ASSERT_NE(nullptr, cached.whole.data());
    EXPECT_GT(storage->stats().cache_bytes, 0u);
    check(cached.whole, 17, page);
    ASSERT_EQ(0, reader->open_range(start, length, page, page, stream));
    ASSERT_TRUE(stream.workspace);
    IndexStorage::Segment::ScatterBlock tail;
    EXPECT_EQ(IndexError_InvalidArgument,
              reader->read_stream(stream, start, page + 1, tail));
    const size_t offset = start + 6 * page, bytes = payload.size() - offset;
    ASSERT_EQ(0, reader->read_stream(stream, offset, bytes, tail));
    ASSERT_EQ(1u, tail.spans.size());
    ASSERT_EQ(bytes, tail.spans.front().size);
    EXPECT_EQ(0, std::memcmp(tail.spans.front().data, payload.data() + offset,
                             bytes));
    if (!direct) EXPECT_EQ(page + bytes, storage->stats().io_bytes);

    // Coalesce a cached prefix and a missing run from the next posting.
    IndexStorage::MemoryBlock mixed;
    ASSERT_EQ(2 * page, reader->read(31, mixed, 2 * page));
    check(mixed, 31, 2 * page);
    EXPECT_EQ(2 * page, storage->stats().copied_bytes);
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(ChunkReadLeaseReuseTest, OpenSizesSlotsIndependentlyOfBuildPressure) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{64});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  const auto metadata = storage->stats().metadata_bytes;
  EXPECT_LT(metadata, 128UL << 10);
  ASSERT_EQ(0, storage->close());
  const auto pressure = pool.available() - (512UL << 10);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_EQ(0, storage->open(path, false));
  EXPECT_EQ(metadata, storage->stats().metadata_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, WholePostingCacheRespectsSharedWatermark) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  constexpr size_t mib = 1UL << 20;
  payload.resize(13 * mib + page);
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(payload.size(), dumper->write(payload.data(), payload.size()));
  ASSERT_EQ(0, dumper->append("payload", payload.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(
      0, reader->set_read_chunks({{page, 4 * mib}, {page + 4 * mib, 9 * mib}}));
  segment = storage->get("payload");
  IndexStorage::MemoryBlock hot;
  ASSERT_EQ(1u, segment->read(0, hot, 1));
  hot.reset();
  const auto cached = storage->stats().cache_bytes;
  ASSERT_EQ(page, cached);
  // A list above the former 8 MiB limit is cached on its first read.
  {
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(page + 4 * mib, 9 * mib, page, 2 * page,
                                    scan));
    ASSERT_NE(nullptr, scan.whole.data());
    EXPECT_GT(storage->stats().cache_bytes, cached);
    const auto calls = storage->stats().io_calls;
    ASSERT_EQ(0, reader->open_range(page + 4 * mib, 9 * mib, page, 2 * page,
                                    scan));
    EXPECT_EQ(calls, storage->stats().io_calls);
  }
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 8; ++i) queue.reclaim_for_allocation(pool.capacity());
  ASSERT_EQ(1u, segment->read(0, hot, 1));
  hot.reset();
  ASSERT_EQ(cached, storage->stats().cache_bytes);
  // This list fits below capacity, but cannot pass the high watermark even
  // if all cache is evicted. Repeated misses must leave the hot page alone.
  const size_t pressure = pool.available() - 4 * mib - mib / 4;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_LT(pool.cache_payload_limit(), 4 * mib);
  for (int i = 0; i < 3; ++i) {
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(page, 4 * mib, page, 2 * page, scan));
    ASSERT_TRUE(scan.workspace);
    EXPECT_EQ(cached, storage->stats().cache_bytes);
  }
  const auto calls = storage->stats().io_calls;
  ASSERT_EQ(1u, segment->read(0, hot, 1));
  EXPECT_EQ(calls, storage->stats().io_calls);
}

TEST_F(ChunkReadLeaseReuseTest, At128MiBReplacementAndTemporaryWholeStillWork) {
  constexpr size_t len = 128UL << 20;
  ASSERT_NO_FATAL_FAILURE(open_large_postings(2 * len, 3 * len, len));
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_TRUE(reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, len}, {len, len}}));
  RangeScan scan, temporary;
  ASSERT_EQ(0, reader->open_range(0, len, page, page, scan));
  ASSERT_EQ(len, storage->stats().cache_bytes);
  scan = {};
  ASSERT_EQ(0, reader->open_range(len, len, page, page, scan));
  ASSERT_TRUE(scan.whole.data());
  EXPECT_EQ(1u, storage->stats().backing_reuses);
  // The only cache backing is now pinned. Spare pool capacity permits
  // a temporary whole read at the limit.
  ASSERT_EQ(0, reader->open_range(0, len, page, page, temporary));
  ASSERT_TRUE(temporary.whole.data());
  EXPECT_EQ(len, storage->stats().workspace_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, LargePostingRequiresRecentMissAtLocalLimit) {
  const size_t len = (128UL << 20) + page;
  constexpr size_t bypass = 200UL << 20;
  ASSERT_NO_FATAL_FAILURE(open_large_postings(2 * len + bypass, 384UL << 20,
                                             192UL << 20));
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_TRUE(reader);
  ASSERT_EQ(0, reader->set_read_chunks(
                   {{0, len}, {len, len}, {2 * len, bypass}}));
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(0, len, page, 2 * page, scan));
  ASSERT_TRUE(scan.whole.data());
  const auto before = storage->stats();
  ASSERT_GE(before.cache_bytes, len);
  ASSERT_EQ(0u, pool.cache_allocation_shortfall(before.cache_bytes));
  auto stream = [&] {
    ASSERT_EQ(0, reader->open_range(len, len, page, 2 * page, scan));
    ASSERT_TRUE(scan.workspace);
    EXPECT_FALSE(scan.whole.data());
    EXPECT_EQ(before.cache_bytes, storage->stats().cache_bytes);
    EXPECT_EQ(0u, storage->stats().backing_reuses);
    EXPECT_LE(storage->stats().workspace_bytes, 2 * page);
  };
  ASSERT_NO_FATAL_FAILURE(stream());
  // Both hits and bypasses count toward the 1024-scan aging window.
  for (int i = 0; i < 1023; ++i) {
    ASSERT_EQ(0, reader->open_range(0, len, page, 2 * page, scan));
    ASSERT_TRUE(scan.whole.data());
  }
  ASSERT_EQ(0, reader->open_range(2 * len, bypass, page, 2 * page, scan));
  ASSERT_TRUE(scan.workspace);
  ASSERT_NO_FATAL_FAILURE(stream());
  EXPECT_EQ(before.io_calls, storage->stats().io_calls);
  ASSERT_EQ(0, reader->open_range(len, len, page, 2 * page, scan));
  ASSERT_TRUE(scan.whole.data());
  EXPECT_EQ(1u, storage->stats().backing_reuses);
  EXPECT_EQ(before.io_calls + 1, storage->stats().io_calls);

  // Replacing this posting and returning immediately must start a new
  // probation period, even though the last admission was recent.
  ASSERT_EQ(0, reader->open_range(0, len, page, page, scan));
  ASSERT_TRUE(scan.workspace);
  ASSERT_EQ(0, reader->open_range(0, len, page, page, scan));
  ASSERT_TRUE(scan.whole.data());
  ASSERT_EQ(0, reader->open_range(len, len, page, page, scan));
  EXPECT_TRUE(scan.workspace);
}

TEST_F(ChunkReadLeaseReuseTest, LargePostingMissAt32BitWrapIsNotLost) {
  // The first miss has zero low bits, but is not the no-history sentinel.
  check_large_posting_epoch(uint64_t{1} << 32, 1, /*recent=*/true);
}

TEST_F(ChunkReadLeaseReuseTest, LargePostingMissExpiresAfter32BitCycle) {
  // Truncating the elapsed scans to 32 bits would make this look consecutive.
  check_large_posting_epoch(42, (uint64_t{1} << 32) + 1, /*recent=*/false);
}

TEST_F(ChunkReadLeaseReuseTest, LargePostingMissAtWindowLimitIsRecent) {
  check_large_posting_epoch((uint64_t{1} << 32) - 1, 1024, /*recent=*/true);
}

TEST_F(ChunkReadLeaseReuseTest, LargePostingFirstMissPreservesSharedCache) {
  // Different size classes force global reclaim instead of backing reuse.
  constexpr size_t small = 32UL << 20, len = 160UL << 20;
  ASSERT_NO_FATAL_FAILURE(
      open_large_postings(small + len, 256UL << 20, 256UL << 20));
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_TRUE(reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, small}, {small, len}}));
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (size_t i = 0; i < queue.kQueueCount; ++i)
    ASSERT_TRUE(queue.add_single_block({}, static_cast<int>(i)));
  auto reclaim = [&] {
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
  };
  reclaim();
  const auto metadata = pool.metadata_used();
  const auto external = pool.external_used();
  // At 144 MiB replacement is feasible. At 120 MiB even reclaiming the
  // whole cache is insufficient. At 132 MiB only the watermark rules it out.
  for (size_t free_mib : {144, 120, 132}) {
    SCOPED_TRACE(free_mib);
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(0, small, page, page, scan));
    ASSERT_TRUE(scan.whole.data());
    scan = {};
    const auto before = storage->stats();
    ASSERT_EQ(small, before.cache_bytes);
    size_t pressure = pool.available() - (free_mib << 20);
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    ASSERT_GT(pool.cache_allocation_shortfall(len), 0u);
    ASSERT_EQ(free_mib != 120,
              pool.available() + pool.evictable_cache_used() >= len);
    ASSERT_EQ(free_mib == 144, pool.cache_payload_limit() >= len);
    ASSERT_EQ(0, reader->open_range(small, len, page, page, scan));
    ASSERT_TRUE(scan.workspace);
    EXPECT_EQ(before.cache_bytes, storage->stats().cache_bytes);
    EXPECT_EQ(before.io_calls, storage->stats().io_calls);
    EXPECT_EQ(before.trims, storage->stats().trims);

    // Recover just enough to permit replacement, never a free admission.
    if (free_mib < 144) {
      const size_t recovered = (144 - free_mib) << 20;
      pool.release_external(recovered);
      pressure -= recovered;
    }
    ASSERT_GT(pool.cache_allocation_shortfall(len), 0u);
    ASSERT_GE(pool.cache_payload_limit(), len);
    ASSERT_EQ(0, reader->open_range(small, len, page, page, scan));
    ASSERT_TRUE(scan.whole.data());
    EXPECT_EQ(len, storage->stats().cache_bytes);
    EXPECT_GT(storage->stats().trims, before.trims);
    ASSERT_EQ(0, reader->open_range(small, len, page, page, scan));
    ASSERT_TRUE(scan.whole.data());
    EXPECT_EQ(before.io_calls + 1, storage->stats().io_calls);
    scan = {};
    reclaim();
    EXPECT_EQ(0u, storage->stats().cache_bytes);
    EXPECT_EQ(0u, storage->stats().workspace_bytes);
    EXPECT_EQ(metadata, pool.metadata_used());
    EXPECT_EQ(external + pressure, pool.external_used());
  }
}

TEST_F(ChunkReadLeaseReuseTest, AboveOneGiBAlwaysStreams) {
  const size_t len = (1UL << 30) + page;
  constexpr size_t budget = 1536UL << 20;
  ASSERT_NO_FATAL_FAILURE(open_large_postings(len, budget, budget));
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_TRUE(reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, len}}));
  for (int i = 0; i < 2; ++i) {
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(0, len, page, 2 * page, scan));
    ASSERT_TRUE(scan.workspace);
    EXPECT_FALSE(scan.whole.data());
    EXPECT_EQ(0u, storage->stats().cache_bytes);
    EXPECT_LE(storage->stats().workspace_bytes, 2 * page);
    IndexStorage::Segment::ScatterBlock batch;
    ASSERT_EQ(0, reader->read_stream(scan, len - page, page, batch));
    ASSERT_EQ(1u, batch.spans.size());
    EXPECT_EQ(page, batch.spans.front().size);
  }
}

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
  EXPECT_EQ(block.type_, storage->memory_block_type());
  EXPECT_EQ(page, storage->stats().cache_bytes);
  auto held = block;
  EXPECT_LT(storage->stats().io_bytes, payload.size());
  // A single wide vector can exceed the adaptive page-read limit.
  const auto cold = storage->stats().io_bytes;
  ASSERT_EQ(2 * page, reader->read(3 * page, block, 2 * page));
  check(block, 3 * page, 2 * page);
  EXPECT_EQ(2 * page, storage->stats().io_bytes - cold);
  ASSERT_EQ(payload.size(), reader->read(0, block, payload.size()));
  check(held, page + 17, 64);
  EXPECT_EQ(payload.size() + page, storage->stats().cache_bytes);
  held.reset();
  EXPECT_EQ(payload.size(), storage->stats().cache_bytes);
  const auto before = storage->stats().io_bytes;
  ASSERT_EQ(2 * page, reader->read(3 * page, block, 2 * page));
  check(block, 3 * page, 2 * page);
  ASSERT_EQ(64u, reader->read(5 * page + 17, block, 64));
  check(block, 5 * page + 17, 64);
  EXPECT_EQ(before, storage->stats().io_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, CrossPagePointReadCanReclaimItsSourcePages) {
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));
  const size_t offset = 2 * page - reader->data_offset() - 32;
  IndexStorage::MemoryBlock block;
  // Warm both pages of a row in a posting larger than the read window.
  ASSERT_EQ(1u, reader->read(offset, block, 1));
  ASSERT_EQ(1u, reader->read(offset + 32, block, 1));
  block.reset();
  ASSERT_EQ(2 * page, storage->stats().cache_bytes);

  // The result fits only if its own source pages remain reclaimable.
  const size_t pressure = pool.available() - page / 2;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_EQ(64u, reader->read(offset, block, 64));
  check(block, offset, 64);
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 8; ++i) queue.reclaim_for_allocation(2 * page);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  check(block, offset, 64);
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
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(offset, length, page, page, scan));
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
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(0, payload.size(), page, 4 * page, scan));
    ASSERT_FALSE(scan.whole.data());
    ASSERT_EQ(4 * page, scan.window_bytes);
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

TEST_F(ChunkReadLeaseReuseTest, ReclaimOnlyIdlePostingWorkspaces) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_TRUE(reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, payload.size()}}));
  RangeScan first, second;
  ASSERT_EQ(0, reader->open_range(0, payload.size(), page, 2 * page, first));
  ASSERT_EQ(0, reader->open_range(0, payload.size(), page, 2 * page, second));
  IndexStorage::Segment::ScatterBlock batch;
  ASSERT_EQ(0, reader->read_stream(first, 0, 2 * page, batch));
  ASSERT_EQ(1u, batch.spans.size());
  first = {};
  second = {};
  // The batch outlives the scan. Only the second slot is idle.
  auto reclaim = [&] {
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (int i = 0; i < 8; ++i) queue.reclaim_for_allocation(4 * page);
  };
  ASSERT_EQ(4 * page, storage->stats().workspace_bytes);
  reclaim();
  ASSERT_EQ(2 * page, storage->stats().workspace_bytes);
  EXPECT_EQ(0, std::memcmp(batch.spans.front().data, payload.data(), 2 * page));
  batch.reset();
  reclaim();
  EXPECT_EQ(0u, storage->stats().workspace_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, ShortPostingFitsOneAlignedPage) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  params.set(CHUNK_READ_STORAGE_DIRECT_IO, true);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  auto reader =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, reader);
  // The posting occupies the middle half of a single physical page.
  const size_t offset = page + page / 4 - reader->data_offset() % page;
  const size_t length = page / 2;
  ASSERT_EQ(0, reader->set_read_chunks({{offset, length}}));
  const size_t room = page + page / 2;
  ASSERT_GT(pool.available(), room);
  const size_t pressure = pool.available() - room;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(offset, length, page, page, scan));
  ASSERT_EQ(length, scan.window_bytes);
  EXPECT_EQ(page, storage->stats().workspace_bytes);
  IndexStorage::Segment::ScatterBlock batch;
  for (size_t skip : {size_t{0}, length / 2}) {
    const size_t n = length - skip;
    ASSERT_EQ(0, reader->read_stream(scan, offset + skip, n, batch));
    ASSERT_EQ(1u, batch.spans.size());
    EXPECT_EQ(0, std::memcmp(batch.spans[0].data,
                             payload.data() + offset + skip, n));
  }
}

TEST_F(ChunkReadLeaseReuseTest, PostingStreamsFitTightAlignmentBudget) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  for (bool direct : {false, true}) {
    SCOPED_TRACE(direct);
    ailego::Params params;
    params.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
    params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
    params.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
    params.set(CHUNK_READ_STORAGE_DIRECT_IO, direct);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, false));
    auto reader =
        std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
    ASSERT_NE(nullptr, reader);
    // Start on the last byte of a page to require the largest I/O prefix.
    const size_t offset = page - 1 - reader->data_offset() % page;
    const size_t length = 2 * page + 17;
    ASSERT_EQ(0, reader->set_read_chunks({{offset, length}}));
    // One two-block slot and a one-block fallback, plus lease metadata.
    const size_t backing = (direct ? 5 : 3) * page;
    const size_t available = pool.available();
    ASSERT_GT(available, backing + page / 2);
    const size_t pressure = available - backing - page / 2;
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    RangeScan first, second;
    ASSERT_EQ(0, reader->open_range(offset, length, page, 2 * page, first));
    ASSERT_EQ(2 * page, first.window_bytes);
    ASSERT_EQ(0, reader->open_range(offset, length, page, 2 * page, second));
    ASSERT_EQ(page, second.window_bytes);
    EXPECT_LE(storage->stats().workspace_bytes, backing);
    for (const auto *scan : {&first, &second}) {
      const size_t batch = scan->window_bytes;
      for (size_t pos = 0; pos < length; pos += batch) {
        IndexStorage::Segment::ScatterBlock block;
        const size_t n = std::min(batch, length - pos);
        ASSERT_EQ(0, reader->read_stream(*scan, offset + pos, n, block));
        ASSERT_EQ(1u, block.spans.size());
        EXPECT_EQ(0, std::memcmp(block.spans[0].data,
                                 payload.data() + offset + pos, n));
      }
    }
    ASSERT_EQ(0, storage->close());
  }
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
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(0, payload.size(), page, 8 * page, scan));
  ASSERT_FALSE(scan.whole.data());
  ASSERT_EQ(2 * page, scan.window_bytes);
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

TEST_F(ChunkReadLeaseReuseTest, NestedScanHintsTranslateEachSegmentOffset) {
  using Segment = IndexSegmentStorage::Segment;
  const size_t window = 3 * page;
  auto parent = std::make_shared<Segment>(segment, 17, 6 * page, 0, 0);
  Segment child(parent, 31, 4 * page, 0, 0);
  EXPECT_TRUE(SegmentStorageAccess::HasBacking<ChunkReadSegment>(&child));
  size_t offset = 0;
  EXPECT_EQ(nullptr, SegmentStorageAccess::ResolveRange<ChunkReadSegment>(
                         &child, offset, 5 * page));
  Segment overflow(parent, SIZE_MAX - 8, 4 * page, 0, 0);
  offset = 16;
  EXPECT_EQ(nullptr, SegmentStorageAccess::ResolveRange<ChunkReadSegment>(
                         &overflow, offset, window));
  offset = 16;
  auto *scan = SegmentStorageAccess::ResolveRange<ChunkReadSegment>(
      &child, offset, window);
  ASSERT_NE(nullptr, scan);
  EXPECT_EQ(64u, offset);
  scan->hint_scan_windows(offset, window, window);
  EXPECT_EQ(0u, storage->stats().io_bytes);
  IndexStorage::MemoryBlock data;
  ASSERT_EQ(window, child.read(16, data, window));
  check(data, 64, window);
  EXPECT_EQ(1u, storage->stats().fills);
  EXPECT_EQ(0u, storage->stats().copied_bytes);
}

TEST_F(ChunkReadLeaseReuseTest, ScanWindowsShareFullAndTailReadsAcrossClones) {
  constexpr size_t offset = 64;
  const size_t window = 3 * page;
  const size_t tail = page + 97;
  auto *scan = dynamic_cast<ChunkReadSegment *>(segment.get());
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
  auto *scan = dynamic_cast<ChunkReadSegment *>(segment.get());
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
  RangeScan scan;
  ASSERT_EQ(0, reader->open_range(0, payload.size(), page, page, scan));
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

TEST_F(ChunkReadLeaseReuseTest, ReclaimRestoresOpenBudgetAcrossReadSlots) {
  auto reader = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_NE(nullptr, reader);
  ASSERT_EQ(0, reader->set_read_chunks({{0, page}}));
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  // Account for this thread's persistent queue producers before measuring.
  for (size_t i = 0; i < queue.kQueueCount; ++i)
    ASSERT_TRUE(queue.add_single_block({}, static_cast<int>(i)));
  auto reclaim = [&] {
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
    EXPECT_EQ(0u, storage->stats().cache_bytes);
    EXPECT_EQ(0u, storage->stats().workspace_bytes);
  };
  reclaim();
  const auto metadata = pool.metadata_used();
  const auto external = pool.external_used();
  auto check_idle = [&] {
    reclaim();
    EXPECT_EQ(metadata, pool.metadata_used());
    EXPECT_EQ(external, pool.external_used());
  };
  {
    RangeScan scan;
    ASSERT_EQ(0, reader->open_range(0, page, page, page, scan));
    ASSERT_NE(nullptr, scan.whole.data());
    check(scan.whole, 0, page);
  }
  check_idle();

  auto ordinary = storage->get("payload");
  ASSERT_NE(nullptr, ordinary);
  const size_t offset = 2 * page - ordinary->data_offset() % page - 32;
  {
    // Refuse backing after the temporary spans have been admitted.
    const size_t pressure = pool.available() - page / 2;
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    IndexStorage::MemoryBlock refused;
    EXPECT_EQ(0u, ordinary->read(offset, refused, 3 * page));
    EXPECT_EQ(IndexError_NoMemory, ordinary->read_error());
  }
  check_idle();

  for (size_t len : {size_t{32}, page, 3 * page}) {
    SCOPED_TRACE(len);
    {
      // Occupy both preallocated slots and exercise the slotless fallback.
      std::array<IndexStorage::MemoryBlock, 3> blocks;
      for (size_t i = 0; i < blocks.size(); ++i)
        ASSERT_EQ(len, ordinary->read(offset + i * page, blocks[i], len));
      for (size_t i = 0; i < blocks.size(); ++i)
        check(blocks[i], offset + i * page, len);
    }
    check_idle();
  }
}

TEST_F(ChunkReadLeaseReuseTest, OrdinaryGrowthCanReclaimItsOldWorkspace) {
  segment.reset();
  ASSERT_EQ(0, storage->close());
  ailego::Params params;
  params.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
  params.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(path, false));
  segment = storage->get("payload");
  ASSERT_NE(nullptr, segment);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(2 * page, segment->read(0, block, 2 * page));
  block.reset();
  ASSERT_EQ(2 * page, storage->stats().workspace_bytes);

  // A three-page allocation needs the two pages held by the idle view.
  const size_t pressure = pool.available() - 2 * page;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto refund =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_EQ(3 * page, segment->read(page, block, 3 * page));
  check(block, page, 3 * page);
  block.reset();
  EXPECT_EQ(0u, storage->stats().workspace_bytes);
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

TEST_F(ChunkReadLeaseReuseTest, OptionalTablesYieldToMandatoryWorkspace) {
  // Span multiple former 256-page segments with a small local cache.
  ASSERT_NO_FATAL_FAILURE(open_sparse_cache(1025));
  const auto metadata = storage->stats().metadata_bytes;
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  IndexStorage::MemoryBlock block;
  for (size_t i = 0; i <= 1024; i += 32) {
    const size_t offset = i * page + 32;
    ASSERT_EQ(64u, segment->read(offset, block, 64));
    check(block, offset, 64);
    block.reset();
  }
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  EXPECT_EQ(metadata, storage->stats().metadata_bytes);
  // With only the aligned read and descriptor budget left, bypass must work.
  const size_t room = page + page / 2;
  ASSERT_GT(pool.available(), room);
  {
    const size_t pressure = pool.available() - room;
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto refund =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    for (size_t offset : {size_t{32}, page + 32}) {
      ASSERT_EQ(64u, segment->read(offset, block, 64)) << segment->read_error();
      check(block, offset, 64);
      block.reset();
      EXPECT_EQ(metadata, storage->stats().metadata_bytes);
    }
  }
  ASSERT_EQ(64u, segment->read(32, block, 64));
  check(block, 32, 64);
  EXPECT_EQ(metadata, storage->stats().metadata_bytes);
}

TEST_F(ChunkReadLeaseReuseTest,
       PageReusePreservesPinsDuringConcurrentEviction) {
  ASSERT_NO_FATAL_FAILURE(open_sparse_cache(128));
  auto posting =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, posting);
  ASSERT_EQ(0, posting->set_read_chunks({{0, 6 * page}}));
  const auto metadata = storage->stats().metadata_bytes;
  IndexStorage::MemoryBlock held;
  ASSERT_EQ(64u, posting->read(32, held, 64));
  std::atomic<bool> valid{true};
  std::vector<std::thread> workers;
  for (size_t t = 0; t < 4; ++t) {
    workers.emplace_back([&, t] {
      auto reader = storage->get("payload");
      for (size_t i = 0; i < 512; ++i) {
        const size_t offset = ((i * 7 + t * 13) % 128) * page + 32;
        IndexStorage::MemoryBlock block;
        if (reader->read(offset, block, 64) != 64 ||
            std::memcmp(block.data(), payload.data() + offset, 64) != 0)
          valid = false;
        if (i % 16 == 0)
          ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(
              page);
      }
    });
  }
  for (auto &worker : workers) worker.join();
  EXPECT_TRUE(valid);
  EXPECT_GT(storage->stats().replacements, 0u);
  EXPECT_EQ(metadata, storage->stats().metadata_bytes);

  // A whole-list fill supersedes the old page only after its last pin drops.
  auto &queue = ailego::BlockEvictionQueue::get_instance();
  for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
  ASSERT_EQ(page, storage->stats().cache_bytes);
  IndexStorage::MemoryBlock whole;
  ASSERT_EQ(6 * page, posting->read(0, whole, 6 * page));
  check(whole, 0, 6 * page);
  check(held, 32, 64);
  EXPECT_EQ(7 * page, storage->stats().cache_bytes);
  held.reset();
  EXPECT_EQ(6 * page, storage->stats().cache_bytes);
  ASSERT_EQ(0, storage->close());
  check(whole, 0, 6 * page);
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
TEST_F(ChunkReadLeaseReuseTest, ConcurrentReadersShareOnlyIdenticalLayouts) {
  const auto initial = storage->stats().metadata_bytes;
  auto first = std::dynamic_pointer_cast<ChunkReadSegment>(segment);
  ASSERT_NE(nullptr, first);
  ASSERT_EQ(0, first->set_read_chunks({{0, page}, {page, page}}));
  const auto charge = storage->stats().metadata_bytes - initial;
  ASSERT_GT(charge, 0u);

  std::vector<std::thread> readers;
  for (size_t i = 0; i < 8; ++i) {
    readers.emplace_back([&] {
      auto reader =
          std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
      ASSERT_NE(nullptr, reader);
      ASSERT_EQ(0, reader->set_read_chunks({{0, page}, {2 * page, page}}));
    });
  }
  for (auto &reader : readers) reader.join();
  EXPECT_EQ(initial + 2 * charge, storage->stats().metadata_bytes);

  auto longer =
      std::dynamic_pointer_cast<ChunkReadSegment>(storage->get("payload"));
  ASSERT_NE(nullptr, longer);
  ASSERT_EQ(0, longer->set_read_chunks({{0, page}, {2 * page, 2 * page}}));
  RangeScan scan;
  ASSERT_EQ(0, longer->open_range(2 * page, 2 * page, page, page, scan));
  ASSERT_NE(nullptr, scan.whole.data());
  check(scan.whole, 2 * page, 2 * page);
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
