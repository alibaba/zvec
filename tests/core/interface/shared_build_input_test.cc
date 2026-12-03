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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include "interface/indexes/buffered_input.h"
#include "utility/paged_record_sort.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec {
namespace {

class SharedBuildInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto &pool = ailego::PoolPayloadBudget::get_instance();
    previous_capacity_ = pool.capacity();
    ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    auto directory =
        std::filesystem::path("shared-build-input-" + std::to_string(stamp));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    directory_ = std::move(directory);
  }

  void TearDown() override {
    if (!directory_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(directory_, error);
      EXPECT_FALSE(error);
    }
    EXPECT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(previous_capacity_));
  }

  std::filesystem::path directory_;
  size_t previous_capacity_{0};
};

TEST_F(SharedBuildInputTest, BufferedInputOrdersSparseKeysAndKeepsLatestValue) {
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "input");
  auto input = std::make_shared<core_interface::BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, 2), prefix);
  const std::array<float, 2> first{1.0F, 2.0F};
  const std::array<float, 2> original{4.0F, 5.0F};
  const std::array<float, 2> updated{8.0F, 9.0F};
  ASSERT_EQ(0, input->add(500003, original.data()));
  ASSERT_EQ(0, input->add(2, first.data()));
  ASSERT_EQ(0, input->add(500003, updated.data()));
  EXPECT_EQ(2u, input->count());

  auto unprepared = input->create_iterator();
  ASSERT_NE(nullptr, unprepared);
  EXPECT_FALSE(unprepared->is_valid());
  EXPECT_EQ(core::IndexError_NoReady, unprepared->status());
  EXPECT_EQ(core::IndexError_NoReady, input->status());
  unprepared.reset();
  ASSERT_EQ(0, input->prepare());
  EXPECT_EQ(0, input->status());

  std::string fetched;
  EXPECT_EQ(core::IndexError_NoExist, input->fetch(3, &fetched));
  ASSERT_EQ(0, input->fetch(500003, &fetched));
  ASSERT_EQ(sizeof(updated), fetched.size());
  EXPECT_EQ(0, std::memcmp(updated.data(), fetched.data(), fetched.size()));

  auto reader = input->create_iterator();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(2u, reader->key());
  EXPECT_EQ(0, std::memcmp(first.data(), reader->data(), sizeof(first)));
  reader->next();
  ASSERT_TRUE(reader->is_valid());
  EXPECT_EQ(500003u, reader->key());
  EXPECT_EQ(0, std::memcmp(updated.data(), reader->data(), sizeof(updated)));
  reader->next();
  EXPECT_FALSE(reader->is_valid());
  EXPECT_EQ(0, reader->status());
  reader.reset();
  input->clear();
  EXPECT_EQ(0u, input->count());
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, TemporaryScratchIsDiscardedWithoutPublishing) {
  const auto output = directory_ / "index";
  core::TemporaryBufferStorage::Pointer scratch;
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(
                   ailego::FileHelper::PathToUtf8(output), &scratch));
  const auto private_file = ailego::FileHelper::PathFromUtf8(scratch->path());
  const auto private_directory = private_file.parent_path();
  ASSERT_TRUE(std::filesystem::is_regular_file(private_file));
  EXPECT_FALSE(std::filesystem::exists(output));
  ASSERT_EQ(0, scratch->storage()->append("rows", ailego::kVectorPageSize));
  auto segment = scratch->storage()->get("rows");
  ASSERT_NE(nullptr, segment);
  std::vector<char> row(ailego::kVectorPageSize, 'x');
  ASSERT_EQ(row.size(), segment->write(0, row.data(), row.size()));
  segment.reset();

  auto pool = scratch->storage()->vec_buffer_pool();
  ASSERT_NE(nullptr, pool);
  const auto flushed = pool->stats().dirty_flush;
  ASSERT_EQ(0, scratch->storage()->close());
  EXPECT_EQ(flushed, pool->stats().dirty_flush);
  pool.reset();
  scratch.reset();
  EXPECT_FALSE(std::filesystem::exists(private_directory));
  EXPECT_FALSE(std::filesystem::exists(output));
  EXPECT_TRUE(std::filesystem::is_directory(directory_));
}

TEST_F(SharedBuildInputTest, FailedScratchAdmissionCleansUpBeforeRetry) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, pool.init(512));
  const std::string prefix =
      ailego::FileHelper::PathToUtf8(directory_ / "retry");
  core::TemporaryBufferStorage::Pointer scratch;
  EXPECT_EQ(core::IndexError_NoMemory,
            core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  EXPECT_EQ(nullptr, scratch);
  EXPECT_TRUE(std::filesystem::is_empty(directory_));

  ASSERT_EQ(0, pool.init(64 * 1024 * 1024));
  ASSERT_EQ(0, core::TemporaryBufferStorage::CreateEmpty(prefix, &scratch));
  scratch.reset();
  EXPECT_TRUE(std::filesystem::is_empty(directory_));
}

TEST_F(SharedBuildInputTest, PagedKeyMappingSortsAcrossTileBoundary) {
  constexpr size_t kCount = 4099;
  auto key = [](size_t id) -> uint64_t { return (id * 29 + 17) % 61; };
  core::PagedBuildBuffer mapping;
  ASSERT_EQ(0, core::BuildPagedKeyMapping(
                   kCount,
                   [&](size_t id, uint64_t *out) {
                     *out = key(id);
                     return 0;
                   },
                   &mapping));
  EXPECT_TRUE(mapping.paged());
  EXPECT_EQ(kCount * sizeof(uint32_t), mapping.size());
  std::vector<uint32_t> ids(kCount), expected(kCount);
  ASSERT_EQ(0, mapping.read(0, ids.data(), mapping.size()));
  std::iota(expected.begin(), expected.end(), 0u);
  std::stable_sort(expected.begin(), expected.end(),
                   [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
  EXPECT_EQ(expected, ids);
}

}  // namespace
}  // namespace zvec
