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
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "zvec/core/framework/index_factory.h"
#include "zvec/core/framework/index_helper.h"
#include "zvec/core/framework/index_memory.h"

using namespace zvec;
using namespace zvec::core;

TEST(MemoryDumper, General) {
  std::string file_path = "memory_dumper_test_file";

  auto dumper = IndexFactory::CreateDumper("MemoryDumper");
  ASSERT_TRUE(dumper);

  IndexMeta meta1;
  meta1.set_trainer("index_trainer", 0, ailego::Params());
  ASSERT_EQ(0, dumper->create(file_path));
  EXPECT_EQ(0, IndexHelper::SerializeToDumper(meta1, dumper.get()));

  for (size_t i = 0; i < 10; ++i) {
    std::string hello = "Hello world!!! #" + std::to_string(i);
    EXPECT_EQ(hello.size(), dumper->write(hello.data(), hello.size()));
    EXPECT_EQ(0, dumper->append(std::to_string(i), hello.size(), 0, 0));
  }
  ASSERT_EQ(0, dumper->close());

  auto container = IndexFactory::CreateStorage("MemoryReadStorage");
  ASSERT_TRUE(container);

  ailego::Params params;
  params.set("memory.container.checksum_validation", true);
  ASSERT_EQ(0, container->init(params));

  IndexMeta meta2;
  EXPECT_EQ("", meta2.trainer_name());
  ASSERT_EQ(0, container->open(file_path, false));

  EXPECT_EQ(0, IndexHelper::DeserializeFromStorage(container.get(), &meta2));
  EXPECT_EQ("index_trainer", meta2.trainer_name());

  for (size_t i = 0; i < 10; ++i) {
    auto seg = container->get(std::to_string(i));
    IndexStorage::MemoryBlock data;
    EXPECT_EQ(seg->data_size(), seg->read(0, data, seg->data_size()));

    std::string hello = "Hello world!!! #" + std::to_string(i);
    EXPECT_EQ(hello, std::string((const char *)data.data(), seg->data_size()));
  }
}

TEST(IndexMemoryBlock, FetchRespectsOffsetAndClampsWithoutOverflow) {
  IndexMemory::Block block(0);
  const std::string payload = "0123456789abcdef";
  ASSERT_EQ(payload.size(), block.append(payload.data(), payload.size()));

  // Non-zero offset read returns exact slice.
  std::string out(6, '\0');
  EXPECT_EQ(6u, block.fetch(5, out.data(), out.size()));
  EXPECT_EQ("56789a", out);

  // Tail truncation when off < size && off + len > size.
  out.assign(10, 'Z');
  EXPECT_EQ(4u, block.fetch(12, out.data(), out.size()));
  EXPECT_EQ("cdefZZZZZZ", out);

  // Out-of-range offset and zero-length fetch return 0 without writing.
  EXPECT_EQ(0u, block.fetch(payload.size(), out.data(), 4));
  EXPECT_EQ(0u, block.fetch(payload.size() + 100, out.data(), 4));
  EXPECT_EQ(0u, block.fetch(3, nullptr, 0));

  // SIZE_MAX length must not overflow off + len and must clamp cleanly.
  out.assign(8, 'X');
  EXPECT_EQ(6u,
            block.fetch(10, out.data(), std::numeric_limits<size_t>::max()));
  EXPECT_EQ("abcdefXX", out);
}

TEST(MemoryReadStorage, SegmentFetchClampsToSegmentRegionWithoutOverflow) {
  const std::string file_path = "memory_read_storage_fetch_clamp_test";
  auto dumper = IndexFactory::CreateDumper("MemoryDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(file_path));

  const std::string seg_a(32, 'A');
  const std::string seg_b(32, 'B');
  ASSERT_EQ(seg_a.size(), dumper->write(seg_a.data(), seg_a.size()));
  ASSERT_EQ(0, dumper->append("seg_a", seg_a.size(), 0, 0));
  ASSERT_EQ(seg_b.size(), dumper->write(seg_b.data(), seg_b.size()));
  ASSERT_EQ(0, dumper->append("seg_b", seg_b.size(), 0, 0));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("MemoryReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params()));
  ASSERT_EQ(0, storage->open(file_path, false));

  auto seg = storage->get("seg_a");
  ASSERT_NE(nullptr, seg);
  const size_t region_size = seg->capacity();
  ASSERT_GE(region_size, seg_a.size());

  // Non-zero offset within seg_a.
  std::vector<char> buf(region_size + 32, '\xCC');
  EXPECT_EQ(10u, seg->fetch(7, buf.data(), 10));
  EXPECT_EQ(std::string(10, 'A'), std::string(buf.data(), 10));

  // Oversized length and SIZE_MAX must clamp to region_size - offset and never
  // leak bytes from adjacent seg_b.
  for (size_t req_len :
       {region_size + 32, std::numeric_limits<size_t>::max()}) {
    buf.assign(region_size + 32, '\xCC');
    const size_t offset = 12;
    const size_t expected = region_size - offset;
    EXPECT_EQ(expected, seg->fetch(offset, buf.data(), req_len));
    EXPECT_EQ(std::string(seg_a.size() - offset, 'A'),
              std::string(buf.data(), seg_a.size() - offset));
    for (size_t i = 0; i < expected; ++i) {
      EXPECT_NE('B', buf[i]);
    }
    for (size_t i = expected; i < buf.size(); ++i) {
      EXPECT_EQ('\xCC', buf[i]);
    }
  }

  EXPECT_EQ(0u, seg->fetch(region_size, buf.data(), 16));
  EXPECT_EQ(0u, seg->fetch(region_size + 8, buf.data(),
                           std::numeric_limits<size_t>::max()));
  EXPECT_EQ(0u, seg->fetch(0, nullptr, 0));

  ASSERT_EQ(0, storage->close());
  IndexMemory::Instance()->remove(file_path);
}
