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
#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include "zvec/core/framework/index_factory.h"
#include "zvec/core/framework/index_helper.h"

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

TEST(MemoryDumper, FetchSegmentRanges) {
  const std::string path = "memory_dumper_fetch_segment_ranges";
  auto dumper = IndexFactory::CreateDumper("MemoryDumper");
  ASSERT_TRUE(dumper);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(4u, dumper->write("head", 4));
  ASSERT_EQ(0, dumper->append("first", 4, 0, 0));
  ASSERT_EQ(4u, dumper->write("abcd", 4));
  ASSERT_EQ(4u, dumper->write("efgh", 4));
  ASSERT_EQ(0, dumper->append("second", 8, 0, 0));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("MemoryReadStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->open(path, false));
  auto segment = storage->get("second");
  ASSERT_TRUE(segment);
  char bytes[] = ".....";
  EXPECT_EQ(3u, segment->fetch(4, bytes, 3));
  EXPECT_STREQ("efg..", bytes);
  EXPECT_EQ(4u, segment->fetch(2, bytes, 4));
  EXPECT_STREQ("cdef.", bytes);
  EXPECT_EQ(2u, segment->fetch(6, bytes, std::numeric_limits<size_t>::max()));
  EXPECT_STREQ("ghef.", bytes);
  EXPECT_EQ(0u, segment->fetch(8, bytes, 1));
  EXPECT_EQ(0u, segment->fetch(std::numeric_limits<size_t>::max(), bytes, 2));
  EXPECT_EQ(0u, segment->fetch(1, bytes, 0));
  EXPECT_STREQ("ghef.", bytes);
}
