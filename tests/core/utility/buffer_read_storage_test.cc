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

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <limits>
#include <string>
#include <thread>
#include <ailego/pattern/defer.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_format.h>
#include <zvec/core/framework/index_unpacker.h>
#include "utility/reusable_read_scratch.h"
#include "utility/utility_params.h"
#include "../../ailego/buffer/pool_payload_budget.h"

using namespace zvec;
using namespace zvec::core;

namespace {

constexpr size_t kPoolSize = 16UL * 1024UL * 1024UL;

class BufferReadStorageTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(kPoolSize));

    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(dumper, nullptr);
    ASSERT_EQ(0, dumper->create(file_path_));

    // Four native pages force read_range's bulk cold-read path on every
    // platform (macOS commonly uses 16 KiB pages, Linux 4 KiB).
    payload_.resize(4UL * ailego::kVectorPageSize);
    for (size_t i = 0; i < payload_.size(); ++i) {
      payload_[i] = static_cast<char>(i % 251);
    }
    ASSERT_EQ(payload_.size(), dumper->write(payload_.data(), payload_.size()));
    ASSERT_EQ(0, dumper->append("payload", payload_.size(), 0, 0));
    ASSERT_EQ(0, dumper->close());
  }

  void TearDown() override {
    EXPECT_EQ(0u, ailego::PoolPayloadBudget::get_instance().used());
    std::remove(file_path_.c_str());
  }

  IndexStorage::Pointer create_storage(const std::string &warmup_mode) {
    auto storage = IndexFactory::CreateStorage("BufferReadStorage");
    EXPECT_NE(storage, nullptr);
    if (!storage) {
      return nullptr;
    }

    ailego::Params params;
    params.set(BUFFER_READ_STORAGE_WARMUP_MODE, warmup_mode);
    EXPECT_EQ(0, storage->init(params));
    return storage;
  }

  std::string file_path_{"buffer_read_storage_warmup_test_file"};
  std::string payload_;
};

TEST(IndexFormatTest, SectionRangesEndAtTheNextHeaderOrContainerEnd) {
  constexpr size_t start = 32;
  constexpr size_t total = 128;
  IndexFormat::MetaFooter footer{};
  footer.next_meta_header_offset = 96;
  EXPECT_TRUE(footer.contains_range(start, total, 56, 8));
  EXPECT_FALSE(footer.contains_range(start, total, 56, 9));
  EXPECT_FALSE(footer.contains_range(start, total, 65, 0));

  for (size_t next : {start - 1, start, total + 1}) {
    SCOPED_TRACE(next);
    footer.next_meta_header_offset = next;
    EXPECT_FALSE(footer.contains_range(start, total, 0, 1));
  }

  footer.next_meta_header_offset = 0;
  EXPECT_TRUE(footer.contains_range(start, total, 88, 8));
  EXPECT_FALSE(footer.contains_range(start, total, 88, 9));
}

TEST_F(BufferReadStorageTest, PackedLimitsApplyToBothReaders) {
  for (const char *backend : {"BufferReadStorage", "MMapFileReadStorage"}) {
    SCOPED_TRACE(backend);
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_TRUE(storage);
    ailego::Params params;
    params.set(BUFFER_READ_STORAGE_WARMUP_MODE,
               BUFFER_READ_STORAGE_WARMUP_NONE);
    params.set(MMAPFILE_READ_STORAGE_MEMORY_LOCKED, true);
    params.set(MMAPFILE_READ_STORAGE_MEMORY_WARMUP, true);
    const auto packed = IndexUnpacker::Limits::Packed(2, 32, 4096);
    params.set(READ_STORAGE_UNPACK_LIMITS, packed);
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(file_path_, false));

    auto too_few_segments = packed;
    too_few_segments.max_segments = 1;
    auto small_directory = packed;
    small_directory.max_directory_bytes = 1;
    auto small_version = packed;
    small_version.max_version_bytes = 1;
    for (const auto &limits :
         {too_few_segments, small_directory, small_version}) {
      params.set(READ_STORAGE_UNPACK_LIMITS, limits);
      ASSERT_EQ(0, storage->init(params));
      EXPECT_EQ(IndexError_NoMemory, storage->open(file_path_, false));
      auto segment = storage->get("payload");
      ASSERT_TRUE(segment);
      std::array<char, 32> actual{};
      EXPECT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
      EXPECT_EQ(0, std::memcmp(payload_.data(), actual.data(), actual.size()));
    }
    params.set(READ_STORAGE_UNPACK_LIMITS, "invalid");
    EXPECT_EQ(IndexError_InvalidArgument, storage->init(params));
    ASSERT_EQ(0, storage->init({}));
    EXPECT_EQ(0, storage->open(file_path_, false));
  }
}

TEST_F(BufferReadStorageTest, NoneDefersPagePopulationUntilFirstRead) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));

  auto &pool = ailego::PoolPayloadBudget::get_instance();
  EXPECT_EQ(0u, pool.stats().page_used);
  ASSERT_NE(nullptr, storage->vec_buffer_pool());
  EXPECT_TRUE(storage->vec_buffer_pool()->cache_enabled());
  EXPECT_GE(storage->vec_buffer_pool()->file_descriptor(), 0);

  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);
  std::string actual(payload_.size(), '\0');
  ASSERT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(payload_, actual);
  EXPECT_GT(pool.stats().page_used, 0u);
}

TEST_F(BufferReadStorageTest, SequentialPreservesExistingWarmupBehavior) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_SEQUENTIAL);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));

  EXPECT_GT(ailego::PoolPayloadBudget::get_instance().stats().page_used, 0u);

  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);
  std::string actual(payload_.size(), '\0');
  ASSERT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(payload_, actual);
}

TEST_F(BufferReadStorageTest, ResidentScatterReadReturnsPinnedPageSpans) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_SEQUENTIAL);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  const size_t offset = ailego::kVectorPageSize / 2;
  const size_t length = 2 * ailego::kVectorPageSize;
  IndexStorage::Segment::ScatterBlock block;
  ASSERT_EQ(length, segment->read_scatter(offset, block, length));
  EXPECT_GT(block.spans.size(), 1u);
  EXPECT_EQ(length, block.size);
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_UNKNOWN, block.fallback.type_);
  ASSERT_NE(nullptr, block.lease);

  std::string actual;
  actual.reserve(length);
  for (const auto &span : block.spans) {
    actual.append(reinterpret_cast<const char *>(span.data), span.size);
  }
  ASSERT_EQ(length, actual.size());
  EXPECT_EQ(0, std::memcmp(payload_.data() + offset, actual.data(), length));
}

TEST_F(BufferReadStorageTest, ColdScatterReadKeepsContiguousFallback) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  const size_t length = 2 * ailego::kVectorPageSize;
  IndexStorage::Segment::ScatterBlock block;
  ASSERT_EQ(length, segment->read_scatter(0, block, length));
  ASSERT_EQ(1u, block.spans.size());
  EXPECT_EQ(length, block.spans[0].size);
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_REUSABLE_SCRATCH,
            block.fallback.type_);
  EXPECT_EQ(nullptr, block.lease);
  EXPECT_EQ(0, std::memcmp(payload_.data(), block.spans[0].data, length));
}

TEST_F(BufferReadStorageTest, RejectsUnknownWarmupMode) {
  auto storage = IndexFactory::CreateStorage("BufferReadStorage");
  ASSERT_NE(storage, nullptr);

  ailego::Params params;
  params.set(BUFFER_READ_STORAGE_WARMUP_MODE, "unknown");
  EXPECT_EQ(IndexError_InvalidArgument, storage->init(params));
}

TEST_F(BufferReadStorageTest, PoolSmallerThanOnePageFallsBackToBypass) {
  const size_t kTooSmall = ailego::kVectorPageSize - 1;
  ASSERT_EQ(0,
            ::zvec::ailego::PoolPayloadBudget::get_instance().init(kTooSmall));

  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  EXPECT_EQ(
      0u,
      ::zvec::ailego::PoolPayloadBudget::get_instance().stats().metadata_used);
  ASSERT_NE(nullptr, storage->vec_buffer_pool());
  EXPECT_FALSE(storage->vec_buffer_pool()->cache_enabled());
  EXPECT_GE(storage->vec_buffer_pool()->file_descriptor(), 0);

  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);
  std::string actual(payload_.size(), '\0');
  ASSERT_EQ(actual.size(), segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(payload_, actual);
  EXPECT_EQ(
      0u, ::zvec::ailego::PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferReadStorageTest, PoolWithoutRoomForMetadataFallsBackToBypass) {
  ASSERT_EQ(0, ::zvec::ailego::PoolPayloadBudget::get_instance().init(
                   ailego::kVectorPageSize));

  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  EXPECT_EQ(0u,
            ailego::PoolPayloadBudget::get_instance().stats().metadata_used);
  ASSERT_NE(nullptr, storage->vec_buffer_pool());
  EXPECT_FALSE(storage->vec_buffer_pool()->cache_enabled());
  EXPECT_GE(storage->vec_buffer_pool()->file_descriptor(), 0);

  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);
  IndexStorage::MemoryBlock block;
  if (ailego::PoolPayloadBudget::get_instance().available() < 4096) {
    // The segment's scratch-owner control block is charged too. On a 4 KiB
    // native-page platform, this one-page pool cannot also fit a 4 KiB copy.
    EXPECT_EQ(0u, segment->read(0, block, 64));
    EXPECT_EQ(IndexError_NoMemory, segment->read_error());
    EXPECT_EQ(nullptr, block.data());
    return;
  }
  ASSERT_EQ(64u, segment->read(0, block, 64));
  EXPECT_EQ(0, std::memcmp(payload_.data(), block.data(), 64));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH, block.type_);
  EXPECT_EQ(0u, ailego::PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferReadStorageTest, CachePressureFallsBackToOwnedRead) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t external_charge = pool.available() - 4096;
  ASSERT_GT(external_charge, 0u);
  ASSERT_TRUE(pool.try_charge_external(external_charge));
  AILEGO_DEFER([&] { pool.release_external(external_charge); });

  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, segment->read(0, block, 64));
  EXPECT_EQ(0, std::memcmp(payload_.data(), block.data(), 64));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_HEAP_SCRATCH, block.type_);
}

TEST_F(BufferReadStorageTest, MemoryBlockKeepsPoolAliveAfterStorageClose) {
  IndexStorage::MemoryBlock block;
  IndexStorage::MemoryBlock copy;
  {
    auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
    ASSERT_NE(storage, nullptr);
    ASSERT_EQ(0, storage->open(file_path_, false));
    auto segment = storage->get("payload");
    ASSERT_NE(segment, nullptr);
    ASSERT_EQ(64u, segment->read(0, block, 64));
    ASSERT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);
    EXPECT_EQ(0, std::memcmp(payload_.data(), block.data(), 64));
    copy = block;

    ASSERT_EQ(0, storage->close());
    segment.reset();
    storage.reset();
    EXPECT_EQ(0, std::memcmp(payload_.data(), block.data(), 64));
  }
  block.reset();
  EXPECT_EQ(0, std::memcmp(payload_.data(), copy.data(), 64));
  copy.reset();
  EXPECT_EQ(0u, ailego::PoolPayloadBudget::get_instance().stats().page_used);
}

TEST_F(BufferReadStorageTest, BorrowedReadAvoidsOwningHandleOnResidentPage) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  IndexStorage::MemoryBlock block;
  ASSERT_EQ(64u, segment->read_borrowed(0, block, 64));
  EXPECT_EQ(IndexStorage::MemoryBlock::MBT_BUFFERPOOL, block.type_);
  EXPECT_EQ(nullptr, block.buffer_pool_handle_owner_);
  EXPECT_NE(nullptr, block.buffer_pool_handle_);
  EXPECT_EQ(0, std::memcmp(payload_.data(), block.data(), 64));

  // Borrowed blocks must be released while their Segment/storage owner is
  // still alive.
  block.reset();
}

TEST_F(BufferReadStorageTest, CrossPageReadReusesExclusiveScratchAtFullBudget) {
  constexpr size_t kAlign = 4096UL;
  for (bool large : {false, true}) {
    SCOPED_TRACE(large ? "large_shared_copy" : "small_deep_copy");
    size_t length = ailego::kVectorPageSize;
    if (large) {
      if (2 * ailego::kVectorPageSize > ReusableReadScratch::kMaxBytes) {
        continue;
      }
      length = 2 * ailego::kVectorPageSize + 128;
      size_t aligned = (length + (kAlign - 1UL)) & ~(kAlign - 1UL);
      if (aligned > ReusableReadScratch::kMaxBytes) {
        length = 2 * ailego::kVectorPageSize;
        aligned = (length + (kAlign - 1UL)) & ~(kAlign - 1UL);
      }
      if (aligned > ReusableReadScratch::kMaxBytes) continue;
      ASSERT_GE(aligned, 2 * ailego::kVectorPageSize);
      ASSERT_LE(aligned, ReusableReadScratch::kMaxBytes);
    }

    auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_SEQUENTIAL);
    ASSERT_EQ(0, storage->open(file_path_, false));
    auto segment = storage->get("payload");
    const size_t offset =
        large ? 1u : (ailego::kVectorPageSize - segment->data_offset() + 1);
    ASSERT_LE(offset + 7 + length, payload_.size());

    IndexStorage::MemoryBlock block;
    ASSERT_EQ(length, segment->read(offset, block, length));
    ASSERT_EQ(IndexStorage::MemoryBlock::MBT_REUSABLE_SCRATCH, block.type_);
    const void *scratch = block.data();
    EXPECT_TRUE(block.can_reuse_scratch(length, kAlign));

    IndexStorage::MemoryBlock copy;
    if (large) {
      // Shared-copy >=2-page block blocks writable reuse only while a copy is
      // alive, then recovers in-place reuse once the caller is sole reader.
      auto alias = block;
      EXPECT_EQ(scratch, alias.data());
      EXPECT_FALSE(block.can_reuse_scratch(length, kAlign));
      alias.reset();
      EXPECT_TRUE(block.can_reuse_scratch(length, kAlign));
    } else {
      copy = block;
    }

    std::array<IndexStorage::MemoryBlock, 5> pins;
    for (size_t i = 0; i < pins.size(); ++i) {
      ASSERT_EQ(1u, segment->read(std::min(i * ailego::kVectorPageSize,
                                           payload_.size() - 1),
                                  pins[i], 1));
    }
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    ailego::MemoryReservation pressure;
    pressure.add(pool.available());
    const size_t charged = pool.external_used();
    ASSERT_EQ(length, segment->read(offset + 7, block, length));
    EXPECT_EQ(scratch, block.data());
    EXPECT_EQ(charged, pool.external_used());
    EXPECT_EQ(0,
              std::memcmp(payload_.data() + offset + 7, block.data(), length));
    if (!large) {
      EXPECT_EQ(0, std::memcmp(payload_.data() + offset, copy.data(), length));
    }
  }
}

TEST_F(BufferReadStorageTest, MemoryBlockPinsUntilReset) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);
  IndexStorage::MemoryBlock data;
  ASSERT_EQ(64u, segment->read(0, data, 64));
  ASSERT_NE(data.data(), nullptr);
  EXPECT_EQ(0, std::memcmp(payload_.data(), data.data(), 64));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t external_charge = pool.available();
  ASSERT_GT(external_charge, 0u);
  ASSERT_TRUE(pool.try_charge_external(external_charge));
  EXPECT_FALSE(pool.try_charge_external(1));

  IndexStorage::SegmentData copied(0, 64);
  const bool copied_ok = segment->read(&copied, 1);
  // The batch-copy scratch must also be admitted while the page stays pinned.
  EXPECT_FALSE(copied_ok);
  if (copied_ok) {
    EXPECT_EQ(0, std::memcmp(payload_.data(), copied.data, 64));
  }
  EXPECT_EQ(0, std::memcmp(payload_.data(), data.data(), 64));
  data.reset();
  bool charged_after_pin_release = false;
  for (size_t attempt = 0; attempt < 100 && !charged_after_pin_release;
       ++attempt) {
    charged_after_pin_release = pool.try_charge_external(1);
    if (!charged_after_pin_release) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  if (charged_after_pin_release) {
    pool.release_external(1);
  }
  pool.release_external(external_charge);
  EXPECT_TRUE(charged_after_pin_release);
  if (!copied_ok) {
    ASSERT_TRUE(segment->read(&copied, 1));
    EXPECT_EQ(0, std::memcmp(payload_.data(), copied.data, 64));
  }
}

TEST_F(BufferReadStorageTest, MemoryBlockReadsAreIndependentAcrossThreads) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  constexpr size_t kReadSize = 64;
  constexpr size_t kOffsets[] = {0, 127};
  std::atomic<size_t> ready{0};
  std::atomic<bool> failed{false};
  std::array<std::thread, 2> readers;
  for (size_t i = 0; i < readers.size(); ++i) {
    readers[i] = std::thread([&, i] {
      IndexStorage::MemoryBlock data;
      if (segment->read(kOffsets[i], data, kReadSize) != kReadSize ||
          data.data() == nullptr) {
        failed.store(true, std::memory_order_release);
        ready.fetch_add(1, std::memory_order_release);
        return;
      }
      ready.fetch_add(1, std::memory_order_release);
      while (ready.load(std::memory_order_acquire) != readers.size()) {
        std::this_thread::yield();
      }
      if (std::memcmp(data.data(), payload_.data() + kOffsets[i], kReadSize) !=
          0) {
        failed.store(true, std::memory_order_release);
      }
    });
  }
  for (auto &reader : readers) {
    reader.join();
  }
  EXPECT_FALSE(failed.load(std::memory_order_acquire));
}

TEST_F(BufferReadStorageTest, MissingFileReturnsErrorWithoutThrowing) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);

  const std::string missing_path = file_path_ + ".missing";
  std::remove(missing_path.c_str());
  EXPECT_EQ(IndexError_OpenFile, storage->open(missing_path, false));
  EXPECT_TRUE(storage->file_path().empty());
  EXPECT_FALSE(storage->has("payload"));
}

TEST_F(BufferReadStorageTest, FailedReopenPreservesPublishedState) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));

  auto published_segment = storage->get("payload");
  ASSERT_NE(published_segment, nullptr);
  const std::string missing_path = file_path_ + ".missing";
  std::remove(missing_path.c_str());
  EXPECT_EQ(IndexError_OpenFile, storage->open(missing_path, false));

  EXPECT_EQ(file_path_, storage->file_path());
  EXPECT_TRUE(storage->has("payload"));
  std::array<char, 64> actual{};
  EXPECT_EQ(actual.size(),
            published_segment->fetch(0, actual.data(), actual.size()));
  EXPECT_EQ(0, std::memcmp(payload_.data(), actual.data(), actual.size()));
}

TEST_F(BufferReadStorageTest, RejectsOutOfRangeContainerOffset) {
  auto storage = IndexFactory::CreateStorage("BufferReadStorage");
  ASSERT_NE(storage, nullptr);

  ailego::Params params;
  params.set(BUFFER_READ_STORAGE_WARMUP_MODE, BUFFER_READ_STORAGE_WARMUP_NONE);
  params.set(BUFFER_READ_STORAGE_HEADER_OFFSET,
             std::numeric_limits<int64_t>::min());
  ASSERT_EQ(0, storage->init(params));
  EXPECT_EQ(IndexError_InvalidArgument, storage->open(file_path_, false));
}

TEST_F(BufferReadStorageTest, RangeChecksDoNotOverflow) {
  auto storage = create_storage(BUFFER_READ_STORAGE_WARMUP_NONE);
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(file_path_, false));
  auto segment = storage->get("payload");
  ASSERT_NE(segment, nullptr);

  std::string actual(payload_.size() - 1, '\0');
  EXPECT_EQ(actual.size(), segment->fetch(1, actual.data(),
                                          std::numeric_limits<size_t>::max()));
  EXPECT_EQ(payload_.substr(1), actual);

  IndexStorage::SegmentData invalid(std::numeric_limits<size_t>::max(), 2);
  EXPECT_FALSE(segment->read(&invalid, 1));
  segment->prefetch(std::numeric_limits<size_t>::max(),
                    std::numeric_limits<size_t>::max());
}

}  // namespace
