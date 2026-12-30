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
#include <atomic>
#include <chrono>
#include <filesystem>
#include <numeric>
#include <vector>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include "diskann_builder_entity.h"
#include "diskann_key_mapping.h"
#include "diskann_params.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core {
namespace {

class DiskAnnBuilderEntityBufferTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // Stage two writable temporary pools with 1 MiB of resident headroom.
    const size_t metadata =
        ailego::VecBufferPool::metadata_bytes_for_page_count(4096, true, true);
    ailego::PoolPayloadBudget::get_instance().init(2 * metadata +
                                                   1024UL * 1024UL);
  }

  void SetUp() override {
    static std::atomic<size_t> counter{0};
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    directory_ = "diskann_builder_entity_buffer_" + std::to_string(stamp) +
                 "_" + std::to_string(counter.fetch_add(1));
    ASSERT_TRUE(std::filesystem::create_directory(directory_));
  }

  void TearDown() override {
    // The entity owns and removes only its scratch files. No unknown files
    // are removed recursively, even in this test fixture.
    std::error_code error;
    EXPECT_TRUE(std::filesystem::is_empty(directory_, error));
    EXPECT_TRUE(std::filesystem::remove(directory_, error));
  }

  std::string directory_;
};

TEST_F(DiskAnnBuilderEntityBufferTest,
       MetadataPressureFailsCleanlyAndCanRetry) {
  DiskAnnBuilderEntity entity;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, 4);
  ASSERT_EQ(0, entity.init(meta, 8, 16, 0, 1));
  ASSERT_EQ(0, entity.enable_buffered_build(directory_ + "/build"));
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  {
    ASSERT_GT(pool.available(), ailego::kVectorPageSize);
    const size_t reservation = pool.available() - ailego::kVectorPageSize;
    ASSERT_TRUE(pool.try_charge_external(reservation));
    AILEGO_DEFER([&]() { pool.release_external(reservation); });
    EXPECT_EQ(IndexError_NoMemory, entity.reserve_space(8));
    EXPECT_TRUE(entity.buffered_build());
    EXPECT_TRUE(std::filesystem::is_empty(directory_));
  }
  ASSERT_EQ(0, entity.reserve_space(8));
  const float vector[4] = {1, 2, 3, 4};
  ASSERT_EQ(0, entity.add_vector(17, vector));
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, entity.read_vector(0, block));
  EXPECT_FLOAT_EQ(4.0F, static_cast<const float *>(block.data())[3]);
}

TEST_F(DiskAnnBuilderEntityBufferTest, SealedBatchKeepsDuplicateRowsAlive) {
  const size_t dim = 3 * ailego::kVectorPageSize / (4 * sizeof(float));
  DiskAnnBuilderEntity entity;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  ASSERT_EQ(0, entity.init(meta, 8, 16, 0, 1));
  ASSERT_EQ(0, entity.enable_buffered_build(directory_ + "/batch"));
  constexpr size_t kRows = 40;
  ASSERT_EQ(0, entity.reserve_space(kRows));
  std::vector<float> row(dim);
  for (size_t i = 0; i < kRows; ++i) {
    std::iota(row.begin(), row.end(), static_cast<float>(i * dim));
    ASSERT_EQ(0, entity.add_vector(i, row.data()));
  }
  ASSERT_EQ(0, entity.prepare_vectors_for_graph());

  // PQ may consume only the row prefix when the final value is a norm.
  std::vector<float> packed(2 * (dim - 1));
  ASSERT_EQ(0, entity.read_staged_vectors(
                   1, 2, (dim - 1) * sizeof(float),
                   reinterpret_cast<uint8_t *>(packed.data())));
  EXPECT_FLOAT_EQ(static_cast<float>(dim), packed.front());
  EXPECT_FLOAT_EQ(static_cast<float>(2 * dim), packed[dim - 1]);
  EXPECT_FLOAT_EQ(static_cast<float>(3 * dim - 2), packed.back());

  std::array<diskann_id_t, DiskAnnEntity::kVectorReadBatchSize> ids;
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = kRows - 1 - i;
  ids.back() = ids.front();
  std::array<IndexStorage::MemoryBlock, ids.size()> first, second;
  ASSERT_EQ(0, entity.read_vectors(ids.data(), first.data(), ids.size()));
  first.front().reset();
  ASSERT_EQ(0, entity.read_vectors(ids.data(), second.data(), ids.size()));
  for (auto &block : second) block.reset();
  entity.release_vectors();
  for (size_t i = 1; i < ids.size(); ++i) {
    const auto *v = static_cast<const float *>(first[i].data());
    ASSERT_NE(nullptr, v);
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(static_cast<float>(ids[i] * dim + j), v[j]);
    }
  }
}

TEST_F(DiskAnnBuilderEntityBufferTest, PqFallbackHoldsOnlyOneRow) {
  struct LimitedEntity : DiskAnnBuilderEntity {
    mutable std::weak_ptr<float> active;
    mutable size_t batches{0};
    int read_vectors(const diskann_id_t *, IndexStorage::MemoryBlock *,
                     size_t count) const override {
      EXPECT_EQ(kVectorReadBatchSize, count);
      ++batches;
      return IndexError_NoMemory;
    }
    int read_vector(diskann_id_t id,
                    IndexStorage::MemoryBlock &row) const override {
      if (!active.expired()) return IndexError_NoMemory;
      auto value = std::make_shared<float>(static_cast<float>(id));
      active = value;
      row = IndexStorage::MemoryBlock::MakeSharedView(value.get(), value);
      return 0;
    }
  } entity;
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  ASSERT_EQ(0, entity.init(meta, 8, 16, 0, 1));
  ASSERT_EQ(0, entity.enable_buffered_build(directory_ + "/fallback"));
  std::array<float, DiskAnnEntity::kVectorReadBatchSize + 1> output{};
  ASSERT_EQ(0, entity.reserve_space(output.size()));
  for (size_t i = 0; i < output.size(); ++i)
    ASSERT_EQ(0, entity.add_vector(i, &output[i]));
  ASSERT_EQ(0, entity.prepare_vectors_for_graph());
  ASSERT_EQ(0, entity.read_staged_vectors(
                   0, output.size(), sizeof(float),
                   reinterpret_cast<uint8_t *>(output.data())));
  EXPECT_TRUE(entity.active.expired());
  EXPECT_EQ(1u, entity.batches);
  for (size_t i = 0; i < output.size(); ++i)
    EXPECT_EQ(static_cast<float>(i), output[i]);
}

TEST_F(DiskAnnBuilderEntityBufferTest, PqUsesStagedRowsWithoutAnotherPass) {
  struct CountingHolder : MultiPassIndexHolder<IndexMeta::DT_FP32> {
    using MultiPassIndexHolder::MultiPassIndexHolder;
    size_t passes{0};
    IndexHolder::Iterator::Pointer create_iterator() override {
      ++passes;
      return MultiPassIndexHolder::create_iterator();
    }
  };
  IndexMeta meta(IndexMeta::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto holder = std::make_shared<CountingHolder>(16);
  for (size_t i = 0; i < 32; ++i)
    ASSERT_TRUE(holder->emplace(i, ailego::NumericalVector<float>(16, i)));
  ailego::Params params;
  params.set(PARAM_DISKANN_BUILDER_BUFFERED_BUILD, true);
  params.set(PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH, directory_ + "/build");
  params.set(PARAM_DISKANN_BUILDER_THREAD_COUNT, 1U);
  params.set(PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, 4U);
  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(nullptr, builder);
  ASSERT_EQ(0, builder->init(meta, params));
  // A plain holder must not bypass the buffered builder's PQ budget.
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  {
    ASSERT_GT(pool.available(), 4095u);
    const size_t held = pool.available() - 4095;
    ASSERT_TRUE(pool.try_charge_external(held));
    AILEGO_DEFER([&]() { pool.release_external(held); });
    EXPECT_EQ(IndexError_NoMemory, builder->train(holder));
  }
  ASSERT_EQ(0, builder->train(holder));
  holder->passes = 0;
  ASSERT_EQ(0, builder->build(holder));
  EXPECT_EQ(1u, holder->passes);
}

TEST_F(DiskAnnBuilderEntityBufferTest, SmallMultiTileMappingStaysResident) {
  static constexpr size_t count = 4097;
  DiskAnnKeyMapping mapping;
  ASSERT_EQ(0, BuildDiskAnnKeyMapping(
                   count,
                   [](size_t id, uint64_t *out) {
                     *out = count - id;
                     return 0;
                   },
                   &mapping, directory_ + "/unused/build"));
  EXPECT_FALSE(mapping.paged());
  EXPECT_FALSE(std::filesystem::exists(directory_ + "/unused"));
  uint32_t first = 0;
  ASSERT_EQ(0, mapping.read(0, &first, sizeof(first)));
  EXPECT_EQ(count - 1, first);
}

TEST_F(DiskAnnBuilderEntityBufferTest, PagedKeyMappingSortsAcrossTileBoundary) {
  const size_t kCount = ailego::PoolPayloadBudget::get_instance().capacity() /
                            (2 * sizeof(DiskAnnKeyOrderRecord)) +
                        3;
  const auto parent = directory_ + "/keys";
  AILEGO_DEFER([&] { EXPECT_TRUE(std::filesystem::remove(parent)); });
  auto key = [](size_t id) -> uint64_t { return (id * 29 + 17) % 61; };
  DiskAnnKeyMapping mapping;
  ASSERT_EQ(0, BuildDiskAnnKeyMapping(
                   kCount,
                   [&](size_t id, uint64_t *out) {
                     *out = key(id);
                     return 0;
                   },
                   &mapping, parent + "/build"));
  EXPECT_TRUE(mapping.paged());
  EXPECT_TRUE(std::filesystem::is_directory(parent));
  EXPECT_EQ(kCount * sizeof(uint32_t), mapping.size());
  std::vector<uint32_t> ids(kCount), expected(kCount);
  ASSERT_EQ(0, mapping.read(0, ids.data(), mapping.size()));
  std::iota(expected.begin(), expected.end(), 0u);
  std::stable_sort(expected.begin(), expected.end(),
                   [&](uint32_t a, uint32_t b) { return key(a) < key(b); });
  EXPECT_EQ(expected, ids);
}

}  // namespace
}  // namespace zvec::core
