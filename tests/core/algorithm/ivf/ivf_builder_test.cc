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
#include "ivf_builder.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_streamer.h>
#include "algorithm/cluster/cluster_params.h"
#include "utility/budgeted_input_policy.h"
#include "utility/file_dumper_control.h"
#include "ivf_dumper.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

class IVFBuilderTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  void prepare_index_holder(uint32_t base_key, uint32_t num);

  IndexMeta index_meta_;
  Params params_;
  uint32_t dimension_;
  IndexHolder::Pointer holder_;
  IndexThreads::Pointer threads_{};
};

void IVFBuilderTest::SetUp() {
  dimension_ = 8U;

  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_metric("SquaredEuclidean", 0, Params());

  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "8");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  std::mt19937 gen((std::random_device())());
  bool v = std::uniform_int_distribution<size_t>(0, 1)(gen);
  if (v) {
    threads_ = std::make_shared<SingleQueueIndexThreads>();
  }
}

void IVFBuilderTest::TearDown() {}

void IVFBuilderTest::prepare_index_holder(uint32_t base_key, uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = 1.0f * i;
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

TEST_F(IVFBuilderTest, DefaultTrainingDirectoryDoesNotForceOrEnablePaging) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto path = IVFUtility::GenerateRandomPath("ivf-training-hint");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  params_.set(PARAM_IVF_BUILDER_PAGED_BUILD, false);
  params_.set(CLUSTER_DEFAULT_STORAGE_PATH, path + "/scratch");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "OptKmeansCluster");
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  dimension_ = 512;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  // The parent directory is created only on a real spill. The ordinary
  // holder does not request budgeted training on its own.
  for (int mode = 0; mode < 4; ++mode) {
    SCOPED_TRACE(mode);
    prepare_index_holder(100, mode == 1 ? 32 : 4096);
    auto params = params_;
    params.set(CLUSTER_BUDGET_WORKSPACE, mode != 0);
    if (mode == 2) {
      Params child;
      child.set(CLUSTER_BUDGET_WORKSPACE, false);
      params.set(PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1", child);
    }
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    EXPECT_EQ(mode == 3, std::filesystem::is_directory(path));
    ASSERT_NE(nullptr, builder.centroid_index()->data());
  }
}

TEST_F(IVFBuilderTest, PagingOverrideDoesNotLeakToPublishedMetadata) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  prepare_index_holder(100, 64);
  const auto path = IVFUtility::GenerateRandomPath("ivf-no-paged-dump");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, path + ".train");
  params_.set(CLUSTER_DEFAULT_STORAGE_PATH, path + ".default");
  params_.set(PARAM_IVF_BUILDER_PAGED_BUILD, false);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_EQ(0, builder.build(threads_, holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  IndexMeta saved;
  ASSERT_EQ(0, IndexHelper::DeserializeFromStorage(storage.get(), &saved));
  const auto &params = saved.builder_params();
  EXPECT_FALSE(params.has(PARAM_IVF_BUILDER_PAGED_BUILD));
  EXPECT_FALSE(params.has(CLUSTER_DEFAULT_STORAGE_PATH));
  EXPECT_FALSE(params.has(CLUSTER_TRAINING_STORAGE_PATH));
  EXPECT_FALSE(params.has(CLUSTER_BUDGET_WORKSPACE));
}

TEST_F(IVFBuilderTest, FailedAssignmentReleasesConvertedSnapshotForRetry) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 128;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  index_meta_.set_metric("InnerProduct", 0, Params());
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  prepare_index_holder(100, 2048);
  auto builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(nullptr, builder);
  ASSERT_EQ(0, builder->init(index_meta_, params_));
  ASSERT_EQ(0, builder->train(threads_, holder_));

  // Allow one resident snapshot and enough space to retry, but never two.
  const size_t snapshot =
      holder_->count() * (holder_->element_size() + sizeof(uint64_t));
  const size_t room = snapshot + snapshot / 2;
  ASSERT_GT(pool.available(), room);
  MemoryReservation pressure;
  pressure.add(pool.available() - room);
  {
    // Fail the label allocation after the MIPS converter has seen the copy.
    MemoryReservation filler;
    filler.add(pool.available() - snapshot);
    const size_t before = pool.used();
    EXPECT_EQ(IndexError_NoMemory, builder->build(threads_, holder_));
    EXPECT_EQ(before, pool.used());
  }
  ASSERT_EQ(0, builder->build(threads_, holder_));
  EXPECT_EQ(holder_->count(), builder->stats().built_count());
}

TEST_F(IVFBuilderTest, BufferedAssignmentAndDumpRetryAfterBudgetPressure) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  prepare_index_holder(100, 64);
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-buffered-retry");
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  {
    MemoryReservation filler;
    filler.add(pool.available());
    EXPECT_EQ(IndexError_NoMemory, builder.build(threads_, holder_));
  }
  {
    // A sequential holder needs a copy. Small snapshots fit in one window.
    constexpr size_t kRoom = 768UL << 10;
    ASSERT_GT(pool.available(), kRoom);
    MemoryReservation filler;
    filler.add(pool.available() - kRoom);
    ASSERT_EQ(0, builder.build(threads_, holder_));
  }
  holder_.reset();

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  const auto path = IVFUtility::GenerateRandomPath("ivf-budget-retry");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  ASSERT_EQ(0, dumper->create(path));
  {
    MemoryReservation filler;
    filler.add(pool.available());
    EXPECT_EQ(IndexError_NoMemory, builder.dump(dumper));
  }
  ASSERT_EQ(0, dumper->close());
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  EXPECT_EQ(64u, builder.stats().dumped_count());
  ASSERT_EQ(0, dumper->close());
}

TEST_F(IVFBuilderTest, OnlySpilledSnapshotsNeedAMappedInputRow) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // A page-wide row plus its key already spills on 64 KiB page systems.
  IndexMeta small(IndexMeta::DT_FP32, 4);
  IndexMeta input(IndexMeta::DT_FP32, kVectorPageSize / sizeof(float) + 1);
  IVFBuilder::RandomAccessIndexHolder resident(small), spilled(input);
  ASSERT_EQ(0, resident.prepare_snapshot("ivf-resident", 1));
  EXPECT_FALSE(resident.has_buffered_storage());
  const size_t count = kIVFBuildWindowBytes / kVectorPageSize + 1;
  ASSERT_EQ(0, spilled.prepare_snapshot("ivf-spilled", count));
  std::vector<float> row(input.dimension(), 1.0f);
  for (size_t i = 0; i < count; ++i) {
    row.back() = static_cast<float>(i);
    ASSERT_EQ(0, spilled.emplace(i, row.data()));
  }
  ASSERT_EQ(0, spilled.seal());
  ASSERT_TRUE(spilled.has_buffered_storage());
  IVFBuildSnapshot::ReadWindow window;
  const void *data = nullptr;
  const float small_row[] = {1, 2, 3, 4};
  ASSERT_EQ(0, resident.emplace(0, small_row));
  ASSERT_EQ(0, resident.read_element(0, &window, &data));
  EXPECT_EQ(0u, window.buffer.size());
  EXPECT_EQ(0, std::memcmp(small_row, data, sizeof(small_row)));
  ASSERT_EQ(0, spilled.read_element(count - 1, &window, &data));
  EXPECT_GE(window.buffer.size(), input.element_size());
  EXPECT_EQ(0, std::memcmp(row.data(), data, input.element_size()));
}

TEST_F(IVFBuilderTest, SnapshotWindowsPreserveUnalignedKeysAndRows) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t metadata = pool.metadata_used();
  const size_t used = pool.external_used();
  {
    IVFBuilder::RandomAccessIndexHolder small(IndexMeta(IndexMeta::DT_FP32, 2));
    ASSERT_EQ(0, small.prepare_snapshot("ivf-small", 4096));
    EXPECT_FALSE(small.has_buffered_storage());
  }
  // The 20-byte stride splits key 819 across 4 KiB blocks. The final row
  // crosses the 64 KiB write boundary and ends in a partial block.
  constexpr size_t count = 3277;
  constexpr uint64_t base = 1ULL << 48;
  IVFBuilder::RandomAccessIndexHolder rows(IndexMeta(IndexMeta::DT_FP32, 3));
  ASSERT_EQ(0, rows.prepare_snapshot("ivf-rows", count));
  ASSERT_TRUE(rows.has_buffered_storage());
  for (size_t i = 0; i < count; ++i) {
    const float row[] = {float(i), 1.f, -float(i)};
    ASSERT_EQ(0, rows.emplace(base + i, row));
  }
  IVFBuildSnapshot::ReadWindow point;
  uint64_t key = 0;
  ASSERT_EQ(IndexError_NoReady, rows.read_key(0, &point, &key));
  ASSERT_EQ(0, rows.seal());
  EXPECT_EQ(metadata, pool.metadata_used());
  EXPECT_EQ(used, pool.external_used());
  auto scan = rows.create_iterator();
  for (size_t i = 0; i < count; ++i, scan->next()) {
    ASSERT_TRUE(scan->is_valid());
    EXPECT_EQ(base + i, scan->key());
    const auto *data = static_cast<const float *>(scan->data());
    const size_t id = count - i - 1;
    const void *other = nullptr;
    ASSERT_EQ(0, rows.read_row(id, &point, &key, &other));
    EXPECT_EQ(base + id, key);
    EXPECT_EQ(-float(id), static_cast<const float *>(other)[2]);
    EXPECT_EQ(float(i), data[0]);
    EXPECT_EQ(-float(i), data[2]);
  }
  EXPECT_FALSE(scan->is_valid());
  EXPECT_EQ(0, scan->status());
  ASSERT_EQ(0, rows.read_key(819, &point, &key));
  EXPECT_EQ(base + 819, key);
  EXPECT_EQ(IndexError_OutOfRange, rows.read_key(count, &point, &key));

  // The optional I/O window is not a maximum vector width.
  IndexMeta wide(IndexMeta::DT_FP32, kIVFBuildWindowBytes / sizeof(float) + 1);
  IVFBuilder::RandomAccessIndexHolder large(wide);
  ASSERT_EQ(0, large.prepare_snapshot("ivf-large", 1));
  std::vector<float> row(wide.dimension(), 1.f);
  row.back() = 2.f;
  ASSERT_EQ(0, large.emplace(base, row.data()));
  ASSERT_EQ(0, large.seal());
  auto iter = large.create_iterator();
  ASSERT_TRUE(iter->is_valid());
  EXPECT_EQ(base, iter->key());
  EXPECT_EQ(0, std::memcmp(row.data(), iter->data(), wide.element_size()));
}

TEST_F(IVFBuilderTest, PagedOffsetsFitWithinKeyPublicationBudget) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto path = IVFUtility::GenerateRandomPath("ivf-offsets");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  auto sink = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, sink->create(path));
  constexpr size_t count = IVFBuildRecords::kRunSize + 1;
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_major_order(IndexMeta::MO_ROW);
  IVFDumper dump(meta, sink, 1, 32, nullptr, true, count);
  // Enough for a key batch and an external merge but not 4096 offsets.
  constexpr size_t room = 28UL << 10;
  if (pool.workspace_buffer_charge(1) > room) GTEST_SKIP();
  ASSERT_GT(pool.available(), room);
  MemoryReservation filler;
  filler.add(pool.available() - room);
  ASSERT_EQ(0, dump.reserve_keys(count, path));
  const float row[4] = {};
  for (size_t i = 0; i < count; ++i)
    ASSERT_EQ(0, dump.dump_inverted_vector(0, i, row));
  ASSERT_EQ(0, dump.dump_inverted_vector_finished());
  ASSERT_EQ(0, sink->close());
}

TEST_F(IVFBuilderTest, UnsortedDirectKeysReuseMergeBuffer) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr uint32_t count = IVFBuildRecords::kRunSize + 1;
  IVFBuildRecords records;
  ASSERT_EQ(0, records.init(count, "./ivf-direct-keys"));
  std::vector<IVFBuildRecords::Record> rows(count);
  for (uint32_t i = 0; i < count; ++i) rows[i] = {count - i, i};
  ASSERT_EQ(0, records.write(0, rows.data(), count - 1));
  if (!records.direct_io()) GTEST_SKIP();
  {
    IVFBuildRecords::ReadWindow window;
    const IVFBuildRecords::Record *batch = nullptr;
    size_t n = 1;
    EXPECT_EQ(IndexError_NoReady,
              records.read_key_batch(0, &n, &batch, window));
    ASSERT_EQ(0, records.write(count - 1, &rows.back(), 1));
    // No space for another aligned block, even at the last partial read.
    MemoryReservation filler;
    filler.add(pool.available());
    for (size_t i = 0; i < count; i += n) {
      n = std::min<size_t>(1024, count - i);
      ASSERT_EQ(0, records.read_key_batch(i, &n, &batch, window));
      ASSERT_GT(n, 0u);
      for (size_t j = 0; j < n; ++j) ASSERT_EQ(count - i - j, batch[j].key);
    }
  }
  ASSERT_EQ(0, records.sort());
  ASSERT_EQ(0, records.read(0, rows.data(), count));
  for (uint32_t i = 0; i < count; ++i) ASSERT_EQ(count - 1 - i, rows[i].id);
}

TEST_F(IVFBuilderTest, WideSnapshotLeavesRoomForPostingBlock) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 8192;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-wide-snapshot");
  prepare_index_holder(100, 32);
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads, holder_));

  // The rows and a full posting block each need 1 MiB. They cannot both
  // stay resident with the keys, labels and metadata under this limit.
  constexpr size_t kRoom = 2UL << 20;
  ASSERT_GT(pool.available(), kRoom);
  MemoryReservation filler;
  filler.add(pool.available() - kRoom);
  ASSERT_EQ(0, builder.build(threads, holder_));
  holder_.reset();
  const auto path = IVFUtility::GenerateRandomPath("ivf-wide-dump");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  EXPECT_EQ(32u, builder.stats().dumped_count());
  ASSERT_EQ(0, dumper->close());
}

TEST_F(IVFBuilderTest, PagedOriginalVectorsMatchPostingKeys) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t count = 257;
  // Exercise both reads of a spilled snapshot after releasing the input.
  dimension_ = 4096;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  constexpr uint64_t base = uint64_t{1} << 32;
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-paged-originals");
  params_.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, true);
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    auto params = params_;
    if (legacy)
      params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
    auto input =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(dimension_);
    // Descending keys differ from both input ordinals and posting positions.
    for (size_t i = 0; i < count; ++i) {
      input->emplace(base + count - i,
                     NumericalVector<float>(dimension_, float(i) + 0.1f));
    }
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params));
    ASSERT_EQ(0, builder.train(threads_, input));
    ASSERT_EQ(0, builder.build(threads_, input));
    input.reset();

    const auto path = IVFUtility::GenerateRandomPath("ivf-originals");
    auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
    auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));
    auto keys = storage->get(IVF_KEYS_SEG_ID);
    auto mapping = storage->get(IVF_MAPPING_SEG_ID);
    auto features = storage->get(IVF_FEATURES_SEG_ID);
    ASSERT_NE(nullptr, keys);
    ASSERT_NE(nullptr, mapping);
    ASSERT_NE(nullptr, features);
    std::vector<float> row(dimension_);
    const size_t bytes = row.size() * sizeof(float);
    ASSERT_EQ(count * bytes, features->data_size());
    for (size_t i = 0; i < count; ++i) {
      uint32_t pos;
      ASSERT_EQ(sizeof(pos),
                mapping->fetch(i * sizeof(pos), &pos, sizeof(pos)));
      ASSERT_LT(pos, count);
      uint64_t key;
      ASSERT_EQ(sizeof(key), keys->fetch(pos * sizeof(key), &key, sizeof(key)));
      EXPECT_EQ(base + i + 1, key);
      ASSERT_EQ(bytes, features->fetch(pos * bytes, row.data(), bytes));
      EXPECT_EQ(std::vector<float>(dimension_, float(count - 1 - i) + 0.1f),
                row);
    }
  }
}

TEST_F(IVFBuilderTest, BudgetedSegmentMetadataSurvivesChunkReopen) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto path = IVFUtility::GenerateRandomPath("ivf-segments");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  auto file = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, file);
  ASSERT_EQ(0, file->create(path));
  IVFDumper dump(index_meta_, file, 1, 32, nullptr, true, 3);
  ASSERT_EQ(0, dump.reserve_keys(3, ""));
  const uint64_t keys[] = {30, 10, 20};
  const uint32_t mapping[] = {1, 2, 0};
  const std::vector<float> row(dimension_, 1.0f);
  for (auto key : keys)
    ASSERT_EQ(0, dump.dump_inverted_vector(0, key, row.data()));
  ASSERT_EQ(0, dump.dump_inverted_vector_finished());
  // Cross the streaming buffer boundary and leave a partial alignment unit.
  const std::string centroids((64UL << 10) + 3, 'x');
  ASSERT_EQ(0, dump.dump_centroid_index(
                   centroids.size(), [&](size_t off, void *out, size_t n) {
                     std::memcpy(out, centroids.data() + off, n);
                     return 0;
                   }));
  ASSERT_EQ(0, file->close());

  auto storage = IndexFactory::CreateStorage("ChunkReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  size_t total = 0;
  for (const auto &id :
       {IVF_INVERTED_BODY_SEG_ID, IVF_INVERTED_HEADER_SEG_ID,
        IVF_INVERTED_META_SEG_ID, IVF_KEYS_SEG_ID, IVF_MAPPING_SEG_ID,
        IVF_OFFSETS_SEG_ID, IVF_CENTROID_SEG_ID}) {
    SCOPED_TRACE(id);
    auto segment = storage->get(id);
    ASSERT_NE(nullptr, segment);
    const size_t bytes = segment->data_size();
    EXPECT_EQ((32 - bytes % 32) % 32, segment->padding_size());
    total += segment->capacity();
    std::vector<char> data(segment->capacity());
    ASSERT_EQ(data.size(), segment->fetch(0, data.data(), data.size()));
    EXPECT_TRUE(std::all_of(data.begin() + bytes, data.end(),
                            [](char c) { return c == 0; }));
    const bool crc = id == IVF_INVERTED_META_SEG_ID || id == IVF_KEYS_SEG_ID ||
                     id == IVF_MAPPING_SEG_ID || id == IVF_CENTROID_SEG_ID;
    EXPECT_EQ(crc ? Crc32c::Hash(data.data(), bytes) : 0u, segment->data_crc());
    if (id == IVF_KEYS_SEG_ID) {
      ASSERT_EQ(sizeof(keys), bytes);
      EXPECT_EQ(0, std::memcmp(data.data(), keys, bytes));
    } else if (id == IVF_MAPPING_SEG_ID) {
      ASSERT_EQ(sizeof(mapping), bytes);
      EXPECT_EQ(0, std::memcmp(data.data(), mapping, bytes));
    } else if (id == IVF_CENTROID_SEG_ID) {
      ASSERT_EQ(centroids.size(), bytes);
      EXPECT_EQ(0, std::memcmp(data.data(), centroids.data(), bytes));
    }
  }
  EXPECT_EQ(total, dump.dumped_size());
  EXPECT_EQ(0, storage->close());
}

TEST_F(IVFBuilderTest, SegmentFinishFailureDoesNotAdvanceDumpedSize) {
  struct FailingDumper : IndexDumper {
    int init(const Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    int create(const std::string &) override {
      return 0;
    }
    int close() override {
      return 0;
    }
    uint32_t magic() const override {
      return 0;
    }
    size_t write(const void *, size_t n) override {
      return fail_padding && n == 31 ? 0 : n;
    }
    int append(const std::string &, size_t, size_t, uint32_t) override {
      ++appends;
      return IndexError_NoMemory;
    }
    bool fail_padding{true};
    size_t appends{0};
  };
  auto sink = std::make_shared<FailingDumper>();
  IVFDumper dump(index_meta_, sink, 1);
  EXPECT_EQ(IndexError_WriteData, dump.dump_centroid_index("x", 1));
  EXPECT_EQ(0u, sink->appends);
  EXPECT_EQ(0u, dump.dumped_size());
  sink->fail_padding = false;
  EXPECT_EQ(IndexError_NoMemory, dump.dump_centroid_index("x", 1));
  EXPECT_EQ(1u, sink->appends);
  EXPECT_EQ(0u, dump.dumped_size());
}

TEST(IVFCentroidIndexBudget, SmallFlatPackageUsesAvailableHeadroom) {
  if (!StagedPath::supported()) GTEST_SKIP();
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();

  IndexMeta meta(IndexMeta::DT_FP32, 768);
  meta.set_major_order(IndexMeta::MO_ROW);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexCluster::CentroidList centroids;
  std::vector<float> row(meta.dimension());
  for (size_t i = 0; i < 256; ++i) {
    row[0] = static_cast<float>(i);
    centroids.emplace_back(row.data(), meta.element_size());
  }
  const auto prefix = IVFUtility::GenerateRandomPath("ivf-resident-centroids");
  for (bool tight : {false, true}) {
    MemoryReservation filler;
    if (tight) {
      ASSERT_GT(pool.available(), 1UL << 20);
      filler.add(pool.available() - (1UL << 20));
    }
    IVFCentroidIndex index;
    ASSERT_EQ(0, index.init(meta, {}));
    ASSERT_EQ(0, index.build(centroids, true, prefix));
    EXPECT_EQ(!tight, index.data() != nullptr);
    if (!tight) EXPECT_GE(pool.external_used() - baseline, index.size());
    EXPECT_GT(index.size(), 768UL << 10);

    std::vector<float> queries(10 * meta.dimension());
    for (size_t i = 0; i < 10; ++i)
      queries[i * meta.dimension()] = static_cast<float>((79 * i + 9) % 256);
    for (uint32_t count : {10U, 3U}) {
      std::vector<uint32_t> labels(count);
      ASSERT_EQ(
          0, index.search_nearest_centroids(queries.data(), meta.element_size(),
                                            count, labels.data()));
      IndexSearcher::Context::Pointer context;
      for (uint32_t i = 0; i < count; ++i) {
        uint32_t scalar = 0;
        ASSERT_EQ(0, index.search_nearest_centroid(
                         queries.data() + i * meta.dimension(),
                         meta.element_size(), context, &scalar));
        EXPECT_EQ((79 * i + 9) % 256, labels[i]);
        EXPECT_EQ(scalar, labels[i]);
      }
    }
    if (!tight) {
      // Scalar assignment can still read the resident index when the extra
      // batch workspace is denied. Optional work must not stall the builder.
      MemoryReservation pressure;
      pressure.add(pool.available());
      const auto timeouts = pool.stats().capacity_wait_timeouts;
      uint32_t labels[10]{};
      EXPECT_EQ(IndexError_NoMemory,
                index.search_nearest_centroids(
                    queries.data(), meta.element_size(), 10, labels));
      IndexSearcher::Context::Pointer context;
      ASSERT_EQ(0, index.search_nearest_centroid(
                       queries.data(), meta.element_size(), context, labels));
      EXPECT_EQ(9u, labels[0]);
      EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
    }
    EXPECT_LE(pool.committed(), pool.capacity());
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(IVFCentroidIndexBudget, PagedFlatScansFitBelowPackageSize) {
  if (!StagedPath::supported()) GTEST_SKIP();
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  IndexMeta meta(IndexMeta::DT_FP32, 2048);
  meta.set_major_order(IndexMeta::MO_ROW);
  meta.set_metric("SquaredEuclidean", 0, Params());
  IndexCluster::CentroidList centroids;
  std::vector<float> row(meta.dimension());
  for (size_t i = 0; i < 512; ++i) {
    row[0] = static_cast<float>(i);
    centroids.emplace_back(row.data(), meta.element_size());
  }
  IVFCentroidIndex index;
  ASSERT_EQ(0, index.init(meta, {}));
  ASSERT_EQ(0, index.build(centroids, true,
                           IVFUtility::GenerateRandomPath("ivf-paged-scan")));
  ASSERT_EQ(nullptr, index.data());

  // Apply pressure only after building the package. Neither the batch nor
  // its scalar fallback can afford a contiguous 4 MiB feature read.
  constexpr size_t kRoom = 2UL << 20;
  ASSERT_GT(pool.available(), kRoom);
  MemoryReservation pressure;
  pressure.add(pool.available() - kRoom);
  const auto timeouts = pool.stats().capacity_wait_timeouts;
  std::vector<float> queries(3 * meta.dimension());
  queries[meta.dimension()] = 32;
  queries[2 * meta.dimension()] = 511;
  uint32_t labels[3]{};
  ASSERT_EQ(0, index.search_nearest_centroids(queries.data(),
                                              meta.element_size(), 3, labels));
  EXPECT_EQ(0u, labels[0]);
  EXPECT_EQ(32u, labels[1]);
  EXPECT_EQ(511u, labels[2]);
  IndexSearcher::Context::Pointer context;
  uint32_t label = 0;
  ASSERT_EQ(0, index.search_nearest_centroid(row.data(), meta.element_size(),
                                             context, &label));
  EXPECT_EQ(511u, label);
  EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
}

TEST_F(IVFBuilderTest, PagedCentroidPackageSurvivesRepeatedDumps) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 8192;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "48");
  prepare_index_holder(100, 96);
  const auto path = IVFUtility::GenerateRandomPath("ivf-centroid-package");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, path + ".train");
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_GT(builder.centroid_index()->size(), pool.capacity() / 64);
  if (StagedPath::supported())
    EXPECT_EQ(nullptr, builder.centroid_index()->data());
  ASSERT_EQ(0, builder.build(threads_, holder_));
  for (int pass = 0; pass < 2; ++pass) {
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
    auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));
    auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
    ASSERT_EQ(0, streamer->init(index_meta_, {}));
    ASSERT_EQ(0, streamer->open(storage));
    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    for (auto it = holder_->create_iterator(); it->is_valid(); it->next()) {
      const void *row = provider->get_vector(it->key());
      ASSERT_NE(nullptr, row);
      ASSERT_EQ(0, std::memcmp(row, it->data(), holder_->element_size()));
    }
    provider.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

enum class IteratorErrorOperation { kValidity, kKey, kData };

class IteratorErrorHolder : public IndexHolder {
 public:
  IteratorErrorHolder(IndexHolder::Pointer delegate, size_t failed_ordinal,
                      IteratorErrorOperation operation)
      : delegate_(std::move(delegate)),
        failed_ordinal_(failed_ordinal),
        operation_(operation) {}

  size_t count() const override {
    return delegate_->count();
  }
  size_t dimension() const override {
    return delegate_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }
  size_t element_size() const override {
    return delegate_->element_size();
  }
  bool multipass() const override {
    return true;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    return std::make_unique<ErrorIterator>(delegate_->create_iterator(),
                                           failed_ordinal_, operation_);
  }

 private:
  class ErrorIterator : public IndexHolder::Iterator {
   public:
    ErrorIterator(IndexHolder::Iterator::Pointer delegate,
                  size_t failed_ordinal, IteratorErrorOperation operation)
        : delegate_(std::move(delegate)),
          failed_ordinal_(failed_ordinal),
          operation_(operation) {}

    bool is_valid() const override {
      return !failed(IteratorErrorOperation::kValidity) &&
             delegate_->is_valid();
    }
    const void *data() const override {
      return failed(IteratorErrorOperation::kData) ? nullptr
                                                   : delegate_->data();
    }
    uint64_t key() const override {
      return failed(IteratorErrorOperation::kKey)
                 ? std::numeric_limits<uint64_t>::max()
                 : delegate_->key();
    }
    void next() override {
      ++ordinal_;
      delegate_->next();
    }
    int status() const override {
      return status_;
    }

   private:
    bool failed(IteratorErrorOperation operation) const {
      if (operation == operation_ && ordinal_ == failed_ordinal_) {
        status_ = IndexError_ReadData;
      }
      return status_ != 0;
    }
    IndexHolder::Iterator::Pointer delegate_;
    size_t failed_ordinal_;
    IteratorErrorOperation operation_;
    size_t ordinal_{0};
    mutable int status_{0};
  };

  IndexHolder::Pointer delegate_;
  size_t failed_ordinal_;
  IteratorErrorOperation operation_;
};

class SinglePassIteratorErrorHolder : public IteratorErrorHolder {
 public:
  using IteratorErrorHolder::IteratorErrorHolder;

  bool multipass() const override {
    return false;
  }
};

TEST_F(IVFBuilderTest, TwoPassHolderDoesNotExposePartialCacheAfterReadError) {
  prepare_index_holder(0, 8);
  for (auto operation :
       {IteratorErrorOperation::kValidity, IteratorErrorOperation::kKey,
        IteratorErrorOperation::kData}) {
    for (size_t failed_ordinal : {0U, 3U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      auto source = std::make_shared<SinglePassIteratorErrorHolder>(
          holder_, failed_ordinal, operation);
      auto two_pass = IndexHelper::MakeTwoPassHolder(source);
      ASSERT_NE(nullptr, two_pass);
      ASSERT_NE(source.get(), two_pass.get());
      auto first = two_pass->create_iterator();
      ASSERT_NE(nullptr, first);
      size_t read_count = 0;
      for (; first->is_valid(); first->next()) {
        (void)first->key();
        if (first->status() != 0) {
          break;
        }
        (void)first->data();
        if (first->status() != 0) {
          break;
        }
        ++read_count;
      }
      EXPECT_EQ(failed_ordinal, read_count);
      EXPECT_EQ(IndexError_ReadData, first->status());
      first.reset();

      auto second = two_pass->create_iterator();
      ASSERT_NE(nullptr, second);
      // The first pass may have cached a prefix, but it is not a valid input.
      EXPECT_FALSE(second->is_valid());
      EXPECT_EQ(IndexError_ReadData, second->status());
    }
  }
}

TEST_F(IVFBuilderTest, TwoPassHolderKeepsSuccessfulSecondPass) {
  prepare_index_holder(0, 8);
  auto source = std::make_shared<SinglePassIteratorErrorHolder>(
      holder_, holder_->count() + 1, IteratorErrorOperation::kValidity);
  auto two_pass = IndexHelper::MakeTwoPassHolder(source);
  ASSERT_NE(nullptr, two_pass);
  ASSERT_NE(source.get(), two_pass.get());
  for (size_t pass = 0; pass < 2; ++pass) {
    SCOPED_TRACE(pass);
    auto iter = two_pass->create_iterator();
    ASSERT_NE(nullptr, iter);
    size_t read_count = 0;
    for (; iter->is_valid(); iter->next()) {
      EXPECT_EQ(read_count, iter->key());
      const auto *data = static_cast<const float *>(iter->data());
      ASSERT_NE(nullptr, data);
      EXPECT_FLOAT_EQ(static_cast<float>(read_count), data[0]);
      EXPECT_EQ(0, iter->status());
      ++read_count;
    }
    EXPECT_EQ(holder_->count(), read_count);
    EXPECT_EQ(0, iter->status());
  }
}

TEST_F(IVFBuilderTest, MaterializationPreservesIteratorReadError) {
  dimension_ = 16;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  prepare_index_holder(0, 128);
  threads_ = std::make_shared<SingleQueueIndexThreads>(1, false);
  for (auto operation :
       {IteratorErrorOperation::kValidity, IteratorErrorOperation::kKey,
        IteratorErrorOperation::kData}) {
    for (size_t failed_ordinal : {0U, 65U}) {
      SCOPED_TRACE(static_cast<int>(operation));
      SCOPED_TRACE(failed_ordinal);
      IVFBuilder builder;
      ASSERT_EQ(0, builder.init(index_meta_, params_));
      ASSERT_EQ(0, builder.train(threads_, holder_));
      auto failing = std::make_shared<IteratorErrorHolder>(
          holder_, failed_ordinal, operation);
      ASSERT_EQ(IndexError_ReadData, builder.build(threads_, failing));
      // The partial copy must not become a successfully built index.
      EXPECT_EQ(IndexError_Runtime, builder.dump(nullptr));
    }
  }
}

TEST_F(IVFBuilderTest, ConvertedIteratorsPreserveSourceReadError) {
  prepare_index_holder(0, 8);
  for (const char *name : {"HalfFloatConverter", "CosineFp32Converter"}) {
    for (auto operation :
         {IteratorErrorOperation::kValidity, IteratorErrorOperation::kKey,
          IteratorErrorOperation::kData}) {
      for (size_t failed_ordinal : {0U, 3U}) {
        SCOPED_TRACE(name);
        SCOPED_TRACE(static_cast<int>(operation));
        SCOPED_TRACE(failed_ordinal);
        auto converter = IndexFactory::CreateConverter(name);
        ASSERT_NE(nullptr, converter);
        ASSERT_EQ(0, converter->init(index_meta_, Params{}));
        auto failing = std::make_shared<IteratorErrorHolder>(
            holder_, failed_ordinal, operation);
        ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, failing));
        auto converted = converter->result();
        ASSERT_NE(nullptr, converted);
        auto iter = converted->create_iterator();
        ASSERT_NE(nullptr, iter);
        size_t read_count = 0;
        for (; iter->is_valid(); iter->next()) {
          (void)iter->key();
          if (iter->status() != 0) {
            break;
          }
          ASSERT_NE(nullptr, iter->data());
          if (iter->status() != 0) {
            break;
          }
          ++read_count;
        }
        EXPECT_EQ(failed_ordinal, read_count);
        EXPECT_EQ(IndexError_ReadData, iter->status());
        iter->next();
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(IndexError_ReadData, iter->status());
      }
    }
  }
}

// Defer execution until wait_finish() to exercise the worst case: producers
// outrun all consumers. Track how many copied-vector batches remain live.
class DeferredLabelThreads : public IndexThreads {
 public:
  class Group : public IndexThreads::TaskGroup {
   public:
    void submit(ClosureHandler &&task) override {
      tasks_.emplace_back(std::move(task));
      max_pending = std::max(max_pending, tasks_.size());
      ++submitted;
    }
    bool is_finished() const override {
      return tasks_.empty();
    }
    void wait_finish() override {
      for (auto &task : tasks_) {
        task->run();
      }
      tasks_.clear();
    }
    size_t max_pending{0};
    size_t submitted{0};

   private:
    std::vector<ClosureHandler> tasks_;
  };

  size_t count() const override {
    return 1;
  }
  int indexof_this() const override {
    return 0;
  }
  void stop() override {}
  void submit(ClosureHandler &&task) override {
    task->run();
  }
  IndexThreads::TaskGroup::Pointer make_group() override {
    auto group = std::make_shared<Group>();
    groups.emplace_back(group);
    return group;
  }
  std::vector<std::shared_ptr<Group>> groups;
};

TEST_F(IVFBuilderTest, LabelQueueIsBoundedForHighDimensionalVectors) {
  constexpr uint32_t kVectorCount = 4103;
  for (const bool convert : {false, true}) {
    SCOPED_TRACE(convert ? "FP16" : "FP32");
    dimension_ = 1024;
    index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
    params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    params_.set(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT, 8u);
    if (convert) {
      params_.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");
    }
    // Covers multiple byte windows and a final partial batch. The converter
    // also exercises a holder whose iterator reuses a temporary vector.
    // Keep coordinates bounded to avoid native FP16 distance accumulation
    // overflow: this test targets queue memory, not numerical range limits.
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
            dimension_);
    for (uint32_t i = 0; i < kVectorCount; ++i) {
      NumericalVector<float> vec(dimension_);
      for (size_t j = 0; j < dimension_; ++j) {
        vec[j] = static_cast<float>(i) / kVectorCount;
      }
      holder->emplace(i, vec);
    }
    holder_ = std::move(holder);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0,
              builder.train(std::make_shared<SingleQueueIndexThreads>(1, false),
                            holder_));
    auto deferred = std::make_shared<DeferredLabelThreads>();
    ASSERT_EQ(0, builder.build(deferred, holder_));
    ASSERT_FALSE(deferred->groups.empty());
    const auto &group = deferred->groups.front();
    // 4 MiB holds 1024 FP32 vectors or 2048 FP16 vectors at this dimension.
    EXPECT_LE(group->max_pending, convert ? 205u : 103u);
    EXPECT_GT(group->submitted, group->max_pending);
    EXPECT_TRUE(group->is_finished());
    EXPECT_EQ(kVectorCount, builder.stats().built_count());
    auto dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create("label_queue"));
    ASSERT_EQ(0, builder.dump(dumper));
    EXPECT_EQ(kVectorCount, builder.stats().dumped_count());
    ASSERT_EQ(0, dumper->close());
  }
}

TEST_F(IVFBuilderTest, PagedCentroidScansBoundConcurrentLabelBatches) {
  if (!StagedPath::supported()) GTEST_SKIP();
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 8192;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "48");
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-label-scans");
  prepare_index_holder(100, 96);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_EQ(nullptr, builder.centroid_index()->data());

  // One 32-row kernel batch needs a 1 MiB window plus cold-read scratch.
  // Defer execution so every task submitted before the join could overlap.
  struct Workers : DeferredLabelThreads {
    size_t count() const override {
      return 12;
    }
  };
  auto workers = std::make_shared<Workers>();
  ASSERT_EQ(0, builder.build(workers, holder_));
  ASSERT_FALSE(workers->groups.empty());
  const auto &group = workers->groups.front();
  EXPECT_GT(group->max_pending, 0u);
  EXPECT_LE(group->max_pending, 2u);
  EXPECT_GT(group->submitted, group->max_pending);
  EXPECT_EQ(holder_->count(), builder.stats().built_count());
}

// An optional ordinal reader deliberately returns one reused, unaligned
// buffer. The builder must retain the source, not retain these data pointers.
class OrdinalTestHolder : public IndexHolder, public OrdinalAccessHolder {
 public:
  explicit OrdinalTestHolder(IndexHolder::Pointer delegate)
      : delegate_(std::move(delegate)) {
    for (auto iter = delegate_->create_iterator(); iter->is_valid();
         iter->next()) {
      keys_.push_back(iter->key());
      vectors_.emplace_back(static_cast<const char *>(iter->data()),
                            delegate_->element_size());
    }
  }
  size_t count() const override {
    return vectors_.size() + extra_count;
  }
  size_t dimension() const override {
    return delegate_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }
  size_t element_size() const override {
    return delegate_->element_size();
  }
  bool multipass() const override {
    return true;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterations;
    return delegate_->create_iterator();
  }
  class OrdinalReader : public OrdinalAccessHolder::Reader {
   public:
    explicit OrdinalReader(OrdinalTestHolder *owner) : owner_(owner) {}
    int read(size_t id, uint64_t *key, const void **data) override {
      ++owner_->reads;
      if (owner_->before_read) {
        if (int ret = owner_->before_read(id)) return ret;
      }
      if (owner_->read_error) return owner_->read_error;
      if (id >= owner_->vectors_.size()) return IndexError_OutOfRange;
      if (owner_->null_data) {
        *data = nullptr;
        return 0;
      }
      *key = owner_->keys_[id];
      if (owner_->aligned_data) {
        // Natural float alignment is enough; deliberately avoid SIMD alignment.
        aligned_buffer_.resize(owner_->dimension() + 1);
        float *values = aligned_buffer_.data();
        if (reinterpret_cast<uintptr_t>(values) % 16 == 0) {
          ++values;
        }
        std::memcpy(values, owner_->vectors_[id].data(),
                    owner_->element_size());
        *data = values;
      } else {
        buffer_.assign(1, '\0');
        buffer_.append(owner_->vectors_[id]);
        *data = buffer_.data() + 1;
      }
      return 0;
    }
    void reset() override {
      ++owner_->resets;
      buffer_.clear();
      aligned_buffer_.clear();
    }

   private:
    OrdinalTestHolder *owner_;
    std::string buffer_;
    std::vector<float> aligned_buffer_;
  };
  int create_ordinal_reader(
      OrdinalAccessHolder::Reader::Pointer *reader) override {
    ++reader_creations;
    if (create_error) return create_error;
    if (null_reader) return 0;
    reader->reset(new OrdinalReader(this));
    return 0;
  }
  size_t reader_creations{0}, iterations{0}, reads{0}, resets{0},
      extra_count{0};
  std::function<int(size_t)> before_read;
  int create_error{0}, read_error{0};
  bool null_reader{false}, null_data{false}, aligned_data{false};

 private:
  IndexHolder::Pointer delegate_;
  std::vector<uint64_t> keys_;
  std::vector<std::string> vectors_;
};

TEST_F(IVFBuilderTest, HalfFloatOrdinalReaderConvertsLazilyAndRetainsSource) {
  // Exercise vectorized conversion plus a tail, negative/fractional values,
  // and reused source storage with natural and byte-unaligned addresses.
  dimension_ = 129;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  auto input =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
          dimension_);
  for (size_t i = 0; i < 7; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = (static_cast<float>(i * 13 + j) - 60.0f) / 1000.0f;
    }
    input->emplace(100 + i * 3, vec);
  }
  auto source = std::make_shared<OrdinalTestHolder>(input);
  std::weak_ptr<OrdinalTestHolder> weak = source;
  auto converter = IndexFactory::CreateConverter("HalfFloatConverter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(index_meta_, Params()));
  ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, source));
  auto converted = converter->result();
  auto *ordinal = dynamic_cast<OrdinalAccessHolder *>(converted.get());
  ASSERT_NE(nullptr, ordinal);
  std::vector<std::string> expected;
  for (auto iter = converted->create_iterator(); iter->is_valid();
       iter->next()) {
    expected.emplace_back(static_cast<const char *>(iter->data()),
                          converted->element_size());
  }
  source->iterations = 0;
  OrdinalAccessHolder::Reader::Pointer reader, other;
  ASSERT_EQ(0, ordinal->create_ordinal_reader(&reader));
  ASSERT_EQ(0, ordinal->create_ordinal_reader(&other));
  EXPECT_EQ(0u, source->iterations);
  EXPECT_EQ(0u, source->reads);
  EXPECT_EQ(2u, source->reader_creations);
  source.reset();
  converted.reset();
  converter.reset();
  EXPECT_FALSE(weak.expired());
  for (bool aligned_data : {true, false, true}) {
    SCOPED_TRACE(aligned_data);
    weak.lock()->aligned_data = aligned_data;
    for (size_t id : {6u, 0u, 3u, 0u}) {
      uint64_t key = 0;
      const void *data = nullptr;
      ASSERT_EQ(0, reader->read(id, &key, &data));
      ASSERT_NE(nullptr, data);
      EXPECT_EQ(100 + id * 3, key);
      EXPECT_EQ(expected[id], std::string(static_cast<const char *>(data),
                                          expected[id].size()));
    }
  }
  uint64_t key = 0;
  const void *data = nullptr, *other_data = nullptr;
  ASSERT_EQ(0, reader->read(1, &key, &data));
  ASSERT_EQ(0, other->read(2, &key, &other_data));
  // Another reader must not overwrite the first reader's converted output.
  EXPECT_EQ(expected[1],
            std::string(static_cast<const char *>(data), expected[1].size()));
  reader->reset();
  EXPECT_EQ(1u, weak.lock()->resets);
  ASSERT_EQ(0, reader->read(6, &key, &data));
  EXPECT_EQ(expected[6],
            std::string(static_cast<const char *>(data), expected[6].size()));
  other.reset();
  reader.reset();
  EXPECT_TRUE(weak.expired());
}

TEST_F(IVFBuilderTest, BudgetedCosineOrdinalRowsMatchSequentialConversion) {
  class BudgetedSource : public OrdinalTestHolder, public BudgetedInputPolicy {
   public:
    using OrdinalTestHolder::OrdinalTestHolder;
    bool budget_workspace() const override {
      return true;
    }
  };
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    SCOPED_TRACE(type);
    prepare_index_holder(100, 7);
    if (type == IndexMeta::DT_FP16) {
      auto half = IndexFactory::CreateConverter("HalfFloatConverter");
      ASSERT_NE(nullptr, half);
      ASSERT_EQ(0, half->init(index_meta_, Params()));
      ASSERT_EQ(0, IndexConverter::TrainAndTransform(half, holder_));
      holder_ = half->result();
    }
    auto source = std::make_shared<BudgetedSource>(holder_);
    IndexMeta meta(type, dimension_);
    meta.set_metric("Cosine", 0, Params());
    auto converter = IndexFactory::CreateConverter(
        type == IndexMeta::DT_FP32 ? "CosineFp32Converter"
                                   : "CosineHalfFloatConverter");
    ASSERT_NE(nullptr, converter);
    ASSERT_EQ(0, converter->init(meta, Params()));
    ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, source));
    auto converted = converter->result();
    auto *ordinal = dynamic_cast<OrdinalAccessHolder *>(converted.get());
    ASSERT_NE(nullptr, ordinal);
    OrdinalAccessHolder::Reader::Pointer reader;
    ASSERT_EQ(0, ordinal->create_ordinal_reader(&reader));
    EXPECT_EQ(0u, source->iterations);
    EXPECT_EQ(0u, source->reads);
    uint64_t key = 999;
    const void *data = nullptr;
    const size_t used = pool.used();
    {
      MemoryReservation filler;
      filler.add(pool.available());
      EXPECT_EQ(IndexError_NoMemory, reader->read(3, &key, &data));
      EXPECT_EQ(0u, source->reads);
    }
    source->read_error = IndexError_Canceled;
    EXPECT_EQ(IndexError_Canceled, reader->read(3, &key, &data));
    EXPECT_EQ(nullptr, data);
    EXPECT_EQ(999u, key);
    source->read_error = 0;
    auto iter = converted->create_iterator();
    ASSERT_NE(nullptr, iter);
    for (size_t i = 0; i < source->count(); ++i, iter->next()) {
      ASSERT_TRUE(iter->is_valid());
      ASSERT_EQ(0, reader->read(i, &key, &data));
      EXPECT_EQ(iter->key(), key);
      EXPECT_EQ(0, std::memcmp(iter->data(), data, converted->element_size()));
    }
    EXPECT_GT(pool.used(), used);
    reader->reset();
    EXPECT_EQ(used, pool.used());

    auto plain = std::make_shared<OrdinalTestHolder>(holder_);
    ASSERT_EQ(0, converter->transform(plain));
    auto *fallback =
        dynamic_cast<OrdinalAccessHolder *>(converter->result().get());
    ASSERT_NE(nullptr, fallback);
    EXPECT_EQ(IndexError_NotImplemented,
              fallback->create_ordinal_reader(&reader));
    EXPECT_EQ(0u, plain->reads);
    converted.reset();
    source.reset();
    ASSERT_EQ(0, reader->read(1, &key, &data));
    EXPECT_EQ(101u, key);
  }
}

TEST_F(IVFBuilderTest, HalfFloatOrdinalReaderPreservesErrorsAndFallback) {
  prepare_index_holder(100, 7);
  auto converter = IndexFactory::CreateConverter("HalfFloatConverter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(index_meta_, Params()));
  auto source = std::make_shared<OrdinalTestHolder>(holder_);
  ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, source));
  auto converted = converter->result();
  auto *ordinal = dynamic_cast<OrdinalAccessHolder *>(converted.get());
  ASSERT_NE(nullptr, ordinal);
  OrdinalAccessHolder::Reader::Pointer reader;
  ASSERT_EQ(0, ordinal->create_ordinal_reader(&reader));
  auto *original = reader.get();
  EXPECT_EQ(IndexError_InvalidArgument,
            ordinal->create_ordinal_reader(nullptr));
  for (int error :
       {IndexError_NotImplemented, IndexError_Runtime, IndexError_Canceled}) {
    source->create_error = error;
    EXPECT_EQ(error, ordinal->create_ordinal_reader(&reader));
    EXPECT_EQ(original, reader.get());
  }
  source->create_error = 0;
  source->null_reader = true;
  EXPECT_EQ(IndexError_Runtime, ordinal->create_ordinal_reader(&reader));
  EXPECT_EQ(original, reader.get());
  source->null_reader = false;
  EXPECT_EQ(0u, source->iterations);
  EXPECT_EQ(0u, source->reads);

  uint64_t key = 999;
  const void *data = nullptr;
  EXPECT_EQ(IndexError_InvalidArgument, reader->read(0, nullptr, &data));
  EXPECT_EQ(IndexError_InvalidArgument, reader->read(0, &key, nullptr));
  EXPECT_EQ(IndexError_OutOfRange, reader->read(7, &key, &data));
  EXPECT_EQ(0u, source->reads);
  for (int error : {IndexError_Runtime, IndexError_Canceled}) {
    source->read_error = error;
    EXPECT_EQ(error, reader->read(0, &key, &data));
    EXPECT_EQ(nullptr, data);
    EXPECT_EQ(999u, key);
  }
  source->read_error = 0;
  source->null_data = true;
  EXPECT_EQ(IndexError_Runtime, reader->read(0, &key, &data));
  EXPECT_EQ(nullptr, data);
  source->null_data = false;
  ASSERT_EQ(0, reader->read(0, &key, &data));
  ASSERT_NE(nullptr, data);

  // An ordinary multipass source has no ordinal capability. Declining it
  // must leave the existing reader intact and sequential conversion usable.
  ASSERT_EQ(0, converter->transform(holder_));
  auto fallback = converter->result();
  auto *unsupported = dynamic_cast<OrdinalAccessHolder *>(fallback.get());
  ASSERT_NE(nullptr, unsupported);
  EXPECT_EQ(IndexError_NotImplemented,
            unsupported->create_ordinal_reader(&reader));
  EXPECT_EQ(original, reader.get());
  auto iter = fallback->create_iterator();
  size_t count = 0;
  for (; iter->is_valid(); iter->next()) {
    ASSERT_NE(nullptr, iter->data());
    ++count;
  }
  EXPECT_EQ(7u, count);
}

TEST_F(IVFBuilderTest, HalfFloatOrdinalSourceIsBorrowedAndDumpCanRetry) {
  for (bool store_original : {false, true}) {
    // Exactly representable, bounded coordinates avoid FP16 distance overflow.
    prepare_index_holder(100, 7);
    params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    params_.set(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT, 4u);
    params_.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, store_original);
    auto source = std::make_shared<OrdinalTestHolder>(holder_);
    std::weak_ptr<OrdinalTestHolder> weak = source;
    auto converter = IndexFactory::CreateConverter("HalfFloatConverter");
    ASSERT_NE(nullptr, converter);
    ASSERT_EQ(0, converter->init(index_meta_, Params()));
    ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, source));
    auto converted = converter->result();
    auto meta = converter->meta();
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params_));
    ASSERT_EQ(0, builder.train(threads_, converted));
    source->iterations = 0;
    source->create_error = IndexError_Runtime;
    EXPECT_EQ(IndexError_Runtime, builder.build(threads_, converted));
    EXPECT_EQ(0u, source->iterations);
    source->create_error = 0;
    source->reader_creations = 0;
    ASSERT_EQ(0, builder.build(threads_, converted));
    EXPECT_EQ(1u, source->reader_creations);
    EXPECT_EQ(1u, source->iterations);  // Labels only, no materialization pass.
    EXPECT_EQ(0u, source->reads);

    source->read_error = IndexError_Runtime;
    auto failed_dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_EQ(0, failed_dumper->create("fp16_ordinal_failure"));
    EXPECT_EQ(IndexError_Runtime, builder.dump(failed_dumper));
    EXPECT_EQ(1u, source->resets);
    EXPECT_EQ(0u, builder.stats().dumped_count());
    ASSERT_EQ(0, failed_dumper->close());
    source->read_error = 0;
    source->reads = 0;
    source->resets = 0;
    source.reset();
    converter.reset();
    converted.reset();
    EXPECT_FALSE(weak.expired());
    for (size_t pass = 1; pass <= 2; ++pass) {
      const std::string path = "ivf_fp16_ordinal_source.index";
      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, dumper->create(path));
      ASSERT_EQ(0, builder.dump(dumper));
      ASSERT_EQ(0, dumper->close());
      EXPECT_EQ(7u * pass * (store_original ? 2 : 1), weak.lock()->reads);
      EXPECT_EQ(pass, weak.lock()->resets);
      auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(path, false));
      auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
      ASSERT_EQ(0, streamer->init(meta, Params()));
      ASSERT_EQ(0, streamer->open(storage));
      auto provider = streamer->create_provider();
      ASSERT_NE(nullptr, provider);
      auto expected_converter =
          IndexFactory::CreateConverter("HalfFloatConverter");
      ASSERT_EQ(0, expected_converter->init(index_meta_, Params()));
      ASSERT_EQ(0,
                IndexConverter::TrainAndTransform(expected_converter, holder_));
      auto expected = expected_converter->result();
      for (auto iter = expected->create_iterator(); iter->is_valid();
           iter->next()) {
        const void *actual = provider->get_vector(iter->key());
        ASSERT_NE(nullptr, actual);
        EXPECT_EQ(0,
                  std::memcmp(actual, iter->data(), expected->element_size()));
      }
      provider.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
      File::RemovePath(path);
    }
    ASSERT_EQ(0, builder.cleanup());
    EXPECT_TRUE(weak.expired());
  }
}

TEST_F(IVFBuilderTest, PqBuildRetriesAfterSecondPassFails) {
  class Input : public OrdinalTestHolder {
   public:
    using OrdinalTestHolder::OrdinalTestHolder;
    int create_sequential_iterator(
        IndexHolder::Iterator::Pointer *out) override {
      if (++passes == fail_pass) {
        model_bytes = pq->serialized_size();
        return IndexError_NoMemory;
      }
      *out = create_iterator();
      return 0;
    }
    zvec::turbo::Quantizer::Pointer pq;
    size_t model_bytes{0};
    size_t fail_pass{2};
    size_t passes{0};
  };
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  prepare_index_holder(100, 64);
  Params pq_params;
  pq_params.set("num_chunk", 2U);
  pq_params.set("thread_count", 1U);
  pq_params.set("rotate_type", std::string("opq"));
  pq_params.set("opq_iter", 1U);
  pq_params.set("opq_pq_iter", 1U);
  index_meta_.set_quantizer("PqInt4Quantizer", 0, pq_params);
  params_.set(CLUSTER_BUDGET_WORKSPACE, true);
  params_.set(CLUSTER_DEFAULT_STORAGE_PATH, "ivf-pq-retry");
  for (bool paged : {true, false}) {
    SCOPED_TRACE(paged);
    auto source = std::make_shared<Input>(holder_);
    source->aligned_data = true;
    auto pq = IndexFactory::CreateQuantizer(index_meta_.quantizer_name());
    ASSERT_TRUE(pq);
    ASSERT_EQ(0, pq->configure(index_meta_, pq_params));
    source->pq = pq;
    params_.set(PARAM_IVF_BUILDER_PAGED_BUILD, paged);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_, pq));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    // Only a paged build has published the PQ model when labels fail.
    // For an overwrite, the second pass is still PQ training.
    EXPECT_EQ(IndexError_NoMemory, builder.build(threads_, source));
    EXPECT_EQ(paged, source->model_bytes != 0);
    EXPECT_EQ(0u, pq->serialized_size());
    EXPECT_EQ(paged ? AllocationBudget::kWorkspace : AllocationBudget::kHeap,
              pq->memory_policy());
    ASSERT_EQ(0, builder.build(threads_, source));
    EXPECT_EQ(4u, source->passes);
    // The retrained model must still include the OPQ rotation.
    if (paged) EXPECT_EQ(source->model_bytes, pq->serialized_size());
    std::string trained;
    ASSERT_EQ(0, pq->serialize(&trained));
    for (int error : {static_cast<int>(IndexError_NoMemory), 0}) {
      source->read_error = error;
      auto dumper = IndexFactory::CreateDumper("MemoryDumper");
      ASSERT_TRUE(dumper);
      ASSERT_EQ(0, dumper->create("ivf-pq-retry"));
      EXPECT_EQ(error, builder.dump(dumper));
      ASSERT_EQ(0, dumper->close());
      builder.release_deferred_dump_cache();
      std::string after;
      ASSERT_EQ(0, pq->serialize(&after));
      EXPECT_EQ(trained, after);
    }
    EXPECT_EQ(source->count(), builder.stats().dumped_count());

    if (paged) {
      // A new codebook for these shifted rows would have the same size, but
      // would change the meaning of codes produced by the supplied model.
      auto shifted = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(
          dimension_);
      for (size_t i = 0; i < holder_->count(); ++i) {
        NumericalVector<float> row(dimension_);
        std::fill_n(row.data(), dimension_, 100.0f + i);
        shifted->emplace(i, row);
      }
      auto replacement = std::make_shared<Input>(shifted);
      replacement->pq = pq;
      std::vector<float> query(dimension_, 0.0f);
      std::vector<char> code(pq->quantized_datapoint_vector_length());
      pq->quantize_data(query.data(), code.data());
      const IndexQueryMeta meta(pq->meta().data_type(), pq->meta().dimension());
      std::string decoded;
      ASSERT_EQ(0, pq->dequantize(code.data(), meta, &decoded));
      IVFBuilder rebuild;
      ASSERT_EQ(0, rebuild.init(index_meta_, params_, pq));
      ASSERT_EQ(0, rebuild.train(threads_, shifted));
      for (size_t pass : {1, 2}) {
        SCOPED_TRACE(pass);
        replacement->passes = 0;
        replacement->fail_pass = pass;
        ASSERT_EQ(IndexError_NoMemory, rebuild.build(threads_, replacement));
        std::string after, result;
        ASSERT_EQ(0, pq->serialize(&after));
        EXPECT_TRUE(trained == after);
        ASSERT_EQ(0, pq->dequantize(code.data(), meta, &result));
        EXPECT_EQ(decoded, result);
      }
      ASSERT_EQ(0, rebuild.build(threads_, replacement));
      std::string updated;
      ASSERT_EQ(0, pq->serialize(&updated));
      EXPECT_TRUE(trained != updated);
    }
  }
}

TEST_F(IVFBuilderTest, PerCentroidQuantizersReadSpilledLabelsInParallel) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t count = 2 * IVFBuildRecords::kRunSize + 3;
  index_meta_.set_metric("InnerProduct", 0, Params());
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-quantized-labels");
  params_.set(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, true);
  auto threads = std::make_shared<SingleQueueIndexThreads>(4, false);
  auto rows =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(dimension_);
  for (uint32_t i = 0; i < count; ++i) {
    NumericalVector<float> row(dimension_);
    for (uint32_t j = 0; j < dimension_; ++j)
      row[j] = (j == i % dimension_ ? 1.f : 0.f) + (i % 31) * 0.001f;
    rows->emplace(i, row);
  }
  for (const char *name :
       {"Int8QuantizerConverter", "Int4QuantizerConverter"}) {
    SCOPED_TRACE(name);
    params_.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, name);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0, builder.train(threads, rows));
    ASSERT_EQ(0, builder.build(threads, rows));
    auto dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_TRUE(dumper);
    ASSERT_EQ(0, dumper->create("ivf-quantized-labels"));
    ASSERT_EQ(0, builder.dump(dumper));
    EXPECT_EQ(count, builder.stats().dumped_count());
    ASSERT_EQ(0, dumper->close());
  }
}

TEST_F(IVFBuilderTest, DumpRetryReusesSpilledLabelsWithRecreatedReader) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  prepare_index_holder(100, IVFBuildRecords::kRunSize + 3);
  auto source = std::make_shared<OrdinalTestHolder>(holder_);
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, "ivf-reader-retry");
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_EQ(0, builder.build(threads_, source));
  EXPECT_EQ(0u, source->reads);
  for (int error : {static_cast<int>(IndexError_NoMemory), 0}) {
    source->read_error = error;
    auto dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_EQ(0, dumper->create("ivf-reader-retry"));
    const auto reads = source->reads;
    EXPECT_EQ(error, builder.dump(dumper));
    EXPECT_EQ(reads + (error ? 1 : source->count()), source->reads);
    ASSERT_EQ(0, dumper->close());
    builder.release_deferred_dump_cache();
  }
  EXPECT_EQ(2u, source->reader_creations);
  EXPECT_EQ(source->count(), builder.stats().dumped_count());
}

TEST_F(IVFBuilderTest, PagedColumnBlocksKeepTransposeSpaceAcrossKeyWrites) {
  auto &pool = MemoryLimitPool::get_instance();
  if (pool.page_buffer_size() > (16UL << 10)) GTEST_SKIP();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto path = IVFUtility::GenerateRandomPath("ivf-column-blocks");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  dimension_ = 512;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  prepare_index_holder(100, IVFBuildRecords::kRunSize + 1);
  auto source = std::make_shared<OrdinalTestHolder>(holder_);
  source->aligned_data = true;
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, path);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_EQ(0, builder.build(threads_, source));

  // Two 64 KiB blocks fit, but a third for optional key writes does not.
  auto sink = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, sink->create(path));
  {
    constexpr size_t room = 168UL << 10;
    ASSERT_GT(pool.available(), room);
    MemoryReservation filler;
    filler.add(pool.available() - room);
    ASSERT_EQ(0, builder.dump(sink));
  }
  ASSERT_EQ(0, sink->close());
  EXPECT_EQ(holder_->count(), builder.stats().dumped_count());
}

TEST_F(IVFBuilderTest, DumpReturnsOptionalWindowsAndRetriesOnlyTheFailedRow) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto path = IVFUtility::GenerateRandomPath("ivf-yield");
  auto cleanup = ScopeGuard::Make([&] { File::RemovePath(path); });
  prepare_index_holder(100, IVFBuildRecords::kRunSize + 3);
  auto source = std::make_shared<OrdinalTestHolder>(holder_);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(CLUSTER_TRAINING_STORAGE_PATH, path);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  ASSERT_EQ(0, builder.build(threads_, source));

  // At row 288 the pending keys contain a full 4 KiB block and a 32-row
  // tail. Only the smaller input request fits after returning the windows.
  constexpr size_t fault = 288;
  for (bool fits : {false, true}) {
    MemoryReservation pressure;
    size_t attempts = 0;
    source->before_read = [&](size_t id) -> int {
      if (id != fault) return 0;
      if (++attempts == 1) pressure.add(pool.available());
      BudgetedMappedBuffer row;
      if (!row.try_resize((fits ? 32UL : 128UL) << 10))
        return IndexError_NoMemory;
      pressure.retain_at_most(0);
      return 0;
    };
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path));
    const size_t reads = source->reads;
    const int result = builder.dump(dumper);
    pressure.retain_at_most(0);
    source->before_read = {};
    EXPECT_EQ(2u, attempts);
    EXPECT_EQ(reads + (fits ? source->count() + 1 : fault + 2), source->reads);
    ASSERT_EQ(fits ? 0 : IndexError_NoMemory, result);
    if (fits) {
      ASSERT_EQ(0, dumper->close());
    } else {
      dynamic_cast<AbortableFileDumper &>(*dumper).abort();
    }
  }
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
  ASSERT_EQ(0, streamer->init(index_meta_, Params()));
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  ASSERT_TRUE(provider);
  ASSERT_EQ(source->count(), provider->count());
  for (auto it = holder_->create_iterator(); it->is_valid(); it->next()) {
    const void *row = provider->get_vector(it->key());
    ASSERT_NE(nullptr, row);
    ASSERT_EQ(0, std::memcmp(row, it->data(), holder_->element_size()));
  }
  provider.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(IVFBuilderTest, OrdinalSourceIsReadAtDumpAndRetainedForRepeatedDumps) {
  for (bool turbo : {false, true}) {
    SCOPED_TRACE(turbo);
    for (bool store_original : {false, true}) {
      prepare_index_holder(100, 103);
      params_.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, store_original);
      IVFBuilder builder;
      auto meta = index_meta_;
      zvec::turbo::Quantizer::Pointer quantizer;
      if (turbo) {
        meta.set_quantizer("Fp32Quantizer", 0, Params());
        quantizer = IndexFactory::CreateQuantizer("Fp32Quantizer");
        ASSERT_NE(nullptr, quantizer);
        ASSERT_EQ(0, quantizer->init(meta, Params()));
      }
      ASSERT_EQ(0, builder.init(meta, params_, quantizer));
      ASSERT_EQ(0, builder.train(threads_, holder_));
      auto source = std::make_shared<OrdinalTestHolder>(holder_);
      std::weak_ptr<OrdinalTestHolder> weak = source;
      ASSERT_EQ(0, builder.build(threads_, source));
      EXPECT_EQ(1u, source->reader_creations);
      EXPECT_EQ(1u, source->iterations);
      EXPECT_EQ(0u, source->reads);
      source.reset();
      EXPECT_FALSE(weak.expired());
      for (size_t pass = 1; pass <= 2; ++pass) {
        const std::string path = "ivf_ordinal_source.index";
        auto dumper = IndexFactory::CreateDumper("FileDumper");
        ASSERT_EQ(0, dumper->create(path));
        ASSERT_EQ(0, builder.dump(dumper));
        ASSERT_EQ(0, dumper->close());
        EXPECT_EQ(103u * pass * (store_original ? 2 : 1), weak.lock()->reads);
        EXPECT_EQ(pass, weak.lock()->resets);
        auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
        ASSERT_EQ(0, storage->init(Params()));
        ASSERT_EQ(0, storage->open(path, false));
        auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
        ASSERT_EQ(0, streamer->init(index_meta_, Params()));
        ASSERT_EQ(0, streamer->open(storage));
        auto provider = streamer->create_provider();
        ASSERT_NE(nullptr, provider);
        for (auto iter = holder_->create_iterator(); iter->is_valid();
             iter->next()) {
          const void *actual = provider->get_vector(iter->key());
          ASSERT_NE(nullptr, actual);
          EXPECT_EQ(0,
                    std::memcmp(actual, iter->data(), holder_->element_size()));
        }
        provider.reset();
        ASSERT_EQ(0, streamer->close());
        ASSERT_EQ(0, storage->close());
        File::RemovePath(path);
      }
      ASSERT_EQ(0, builder.cleanup());
      EXPECT_TRUE(weak.expired());
    }
  }
}

TEST_F(IVFBuilderTest, OrdinalSourceErrorsAreNotMaterializedOrSilentlyDumped) {
  prepare_index_holder(100, 103);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(threads_, holder_));
  auto source = std::make_shared<OrdinalTestHolder>(holder_);
  source->create_error = IndexError_Runtime;
  EXPECT_EQ(IndexError_Runtime, builder.build(threads_, source));
  EXPECT_EQ(0u, source->iterations);
  source->create_error = 0;
  source->extra_count = 1;
  EXPECT_EQ(IndexError_Mismatch, builder.build(threads_, source));
  source->extra_count = 0;
  ASSERT_EQ(0, builder.build(threads_, source));
  source->read_error = IndexError_Runtime;
  auto dumper = IndexFactory::CreateDumper("MemoryDumper");
  ASSERT_EQ(0, dumper->create("ordinal_error"));
  EXPECT_EQ(IndexError_Runtime, builder.dump(dumper));
  EXPECT_EQ(1u, source->resets);
  EXPECT_EQ(0u, builder.stats().dumped_count());
  ASSERT_EQ(0, dumper->close());
}

TEST_F(IVFBuilderTest, OrdinalSourceFallsBackForUnsupportedTransforms) {
  for (int mode : {0, 1, 2}) {
    Params params = params_;
    if (mode == 1)
      params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");
    if (mode == 2)
      params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
    prepare_index_holder(100, 103);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    auto source = std::make_shared<OrdinalTestHolder>(holder_);
    source->create_error = IndexError_NotImplemented;
    std::weak_ptr<OrdinalTestHolder> weak = source;
    ASSERT_EQ(0, builder.build(threads_, source));
    EXPECT_EQ(mode == 0 ? 1u : 0u, source->reader_creations);
    source.reset();
    EXPECT_TRUE(weak.expired());
    auto dumper = IndexFactory::CreateDumper("MemoryDumper");
    ASSERT_EQ(0, dumper->create("ordinal_fallback"));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
    EXPECT_EQ(103u, builder.stats().dumped_count());
  }
}

class StableTestHolder : public IndexHolder, public StableVectorHolder {
 public:
  explicit StableTestHolder(IndexHolder::Pointer delegate)
      : delegate_(std::move(delegate)) {}
  size_t count() const override {
    return reported_count ? reported_count : delegate_->count();
  }
  size_t dimension() const override {
    return delegate_->dimension();
  }
  IndexMeta::DataType data_type() const override {
    return delegate_->data_type();
  }
  size_t element_size() const override {
    return delegate_->element_size();
  }
  bool multipass() const override {
    return true;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterations;
    return delegate_->create_iterator();
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    ++retains;
    if (retain_error != 0) return retain_error;
    if (!null_lifetime) *lifetime = delegate_;
    return 0;
  }
  bool budget_workspace() const override {
    return true;
  }
  bool budget_borrowed_tables() const override {
    return true;
  }

  size_t iterations{0};
  size_t retains{0};
  size_t reported_count{0};
  int retain_error{0};
  bool null_lifetime{false};

 private:
  IndexHolder::Pointer delegate_;
};

TEST_F(IVFBuilderTest, StableSourceKeepsOriginalAddressesAndBackingData) {
  prepare_index_holder(100, 103);
  auto source = std::make_shared<StableTestHolder>(holder_);
  std::shared_ptr<const void> lifetime;
  ASSERT_EQ(0, source->retain_stable_data(&lifetime));
  IVFBuilder::RandomAccessIndexHolder borrowed(index_meta_,
                                               std::move(lifetime));
  ASSERT_EQ(0, borrowed.reserve(source->count()));
  EXPECT_FALSE(borrowed.has_buffered_storage());
  const void *first = nullptr;
  for (auto iter = source->create_iterator(); iter->is_valid(); iter->next()) {
    if (!first) first = iter->data();
    ASSERT_EQ(0, borrowed.emplace(iter->key(), iter->data()));
  }
  std::weak_ptr<IndexHolder> backing = holder_;
  source.reset();
  holder_.reset();
  ASSERT_FALSE(backing.expired());
  EXPECT_EQ(103u, borrowed.count());
  EXPECT_EQ(first, borrowed.element(0));
  auto iter = borrowed.create_iterator();
  for (size_t i = 0; i < borrowed.count(); ++i, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    EXPECT_EQ(100u + i, iter->key());
    EXPECT_EQ(borrowed.element(i), iter->data());
    EXPECT_EQ(float(i), static_cast<const float *>(iter->data())[0]);
  }
  EXPECT_FALSE(iter->is_valid());
}

TEST_F(IVFBuilderTest,
       OrdinalNoMemoryDoesNotFallBackToStableAndBorrowedTablesAreBudgeted) {
  struct RestorePool {
    ~RestorePool() {
      EXPECT_EQ(0,
                zvec::ailego::MemoryLimitPool::get_instance().init(prev_cap));
    }
    const size_t prev_cap{
        zvec::ailego::MemoryLimitPool::get_instance().capacity()};
  } restore_pool;

  class OrdinalAndStableTestHolder : public OrdinalTestHolder,
                                     public StableVectorHolder {
   public:
    explicit OrdinalAndStableTestHolder(IndexHolder::Pointer delegate)
        : OrdinalTestHolder(delegate), backing_(std::move(delegate)) {}
    int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
      ++retains;
      *lifetime = backing_;
      return 0;
    }
    bool budget_workspace() const override {
      return true;
    }
    bool budget_borrowed_tables() const override {
      return true;
    }
    size_t retains{0};

   private:
    IndexHolder::Pointer backing_;
  };

  prepare_index_holder(100, 128);
  {
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    auto source = std::make_shared<OrdinalAndStableTestHolder>(holder_);
    source->create_error = IndexError_NoMemory;
    EXPECT_EQ(IndexError_NoMemory, builder.build(threads_, source));
    EXPECT_EQ(1u, source->reader_creations);
    EXPECT_EQ(0u, source->retains);
    EXPECT_EQ(0u, source->iterations);
  }

  // Legal retain_stable_data() path (e.g., holder without OrdinalAccessHolder)
  // must charge borrowed pointer and key tables (16 B/row) to MemoryLimitPool.
  auto &pool = zvec::ailego::MemoryLimitPool::get_instance();
  ASSERT_EQ(0, pool.init(32UL << 20));
  constexpr size_t kRows = 128;
  const size_t expected_table_bytes =
      kRows * (sizeof(const void *) + sizeof(uint64_t));
  // Leave enough room for the pointer table alone (1024 B) but not both tables
  // (2048 B), verifying partial reservation failure rolls back cleanly.
  {
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    zvec::ailego::MemoryReservation filler;
    const size_t remaining = kRows * sizeof(const void *) + 128;
    ASSERT_GT(pool.capacity(), pool.used() + remaining);
    ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - remaining));
    const size_t used_before = pool.used();
    auto source = std::make_shared<StableTestHolder>(holder_);
    EXPECT_EQ(IndexError_NoMemory, builder.build(threads_, source));
    EXPECT_EQ(1u, source->retains);
    EXPECT_EQ(0u, source->iterations);
    EXPECT_EQ(used_before, pool.used());
  }

  // With sufficient budget for both tables, build succeeds and charges the
  // pool until builder cleanup.
  {
    const size_t used_before = pool.used();
    {
      IVFBuilder builder;
      ASSERT_EQ(0, builder.init(index_meta_, params_));
      ASSERT_EQ(0, builder.train(threads_, holder_));
      zvec::ailego::MemoryReservation filler;
      const size_t remaining = expected_table_bytes + 4096;
      ASSERT_GT(pool.capacity(), pool.used() + remaining);
      ASSERT_NO_THROW(filler.add(pool.capacity() - pool.used() - remaining));
      const size_t used_before_build = pool.used();
      auto source = std::make_shared<StableTestHolder>(holder_);
      ASSERT_EQ(0, builder.build(threads_, source));
      EXPECT_EQ(1u, source->retains);
      EXPECT_GE(pool.used(), used_before_build + expected_table_bytes);
    }
    EXPECT_EQ(used_before, pool.used());
  }
}

TEST_F(IVFBuilderTest, StableSourceSupportsTransformsAndRepeatedDumps) {
  // Raw postings, centroid conversion, legacy posting conversion, and the
  // automatic Cosine/IP centroid converters all retain the original data.
  for (int mode : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(mode);
    auto input =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(dimension_);
    // Primary keys deliberately differ from ordinal IDs and arrive unsorted.
    for (size_t i = 0; i < 103; ++i) {
      input->emplace(1000 + (103 - i) * 3,
                     NumericalVector<float>(dimension_, float(i)));
    }
    holder_ = std::move(input);
    auto expected = holder_;
    auto meta = index_meta_;
    Params params = params_;
    params.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, true);
    if (mode == 1)
      params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");
    if (mode == 2)
      params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
    if (mode == 3) meta.set_metric("Cosine", 0, Params());
    if (mode == 4) meta.set_metric("InnerProduct", 0, Params());
    zvec::turbo::Quantizer::Pointer quantizer;
    if (mode == 3) {
      meta.set_quantizer("Fp32Quantizer", 0, Params());
      quantizer = IndexFactory::CreateQuantizer("Fp32Quantizer");
      ASSERT_NE(nullptr, quantizer);
      ASSERT_EQ(0, quantizer->init(meta, Params()));
    }
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params, quantizer));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    auto source = std::make_shared<StableTestHolder>(holder_);
    ASSERT_EQ(0, builder.build(threads_, source));
    EXPECT_EQ(1u, source->retains);
    EXPECT_EQ(1u, source->iterations);
    std::weak_ptr<IndexHolder> backing = holder_;
    source.reset();
    holder_.reset();
    for (size_t pass = 0; pass < 2; ++pass) {
      const std::string path = "ivf_stable_source.index";
      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, dumper->create(path));
      ASSERT_EQ(0, builder.dump(dumper));
      ASSERT_EQ(0, dumper->close());
      auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(path, false));
      auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
      ASSERT_EQ(0, streamer->init(meta, Params()));
      ASSERT_EQ(0, streamer->open(storage));
      auto provider = streamer->create_provider();
      ASSERT_NE(nullptr, provider);
      for (auto iter = expected->create_iterator(); iter->is_valid();
           iter->next()) {
        const void *actual = provider->get_vector(iter->key());
        ASSERT_NE(nullptr, actual);
        EXPECT_EQ(0,
                  std::memcmp(actual, iter->data(), expected->element_size()));
      }
      provider.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
      File::RemovePath(path);
    }
    expected.reset();
    EXPECT_FALSE(backing.expired());
    ASSERT_EQ(0, builder.cleanup());
    EXPECT_TRUE(backing.expired());
  }
}

TEST_F(IVFBuilderTest, StableSourceValidatesLifetimeAndCounts) {
  for (int mode : {0, 1, 2, 3, 4}) {
    SCOPED_TRACE(mode);
    prepare_index_holder(100, 103);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    auto source = std::make_shared<StableTestHolder>(holder_);
    int expected = IndexError_Mismatch;
    if (mode == 0) {
      source->retain_error = expected = IndexError_ReadData;
    } else if (mode == 1) {
      source->null_lifetime = true;
      expected = IndexError_Runtime;
    } else if (mode == 2 || mode == 3) {
      source->reported_count = mode == 2 ? 104 : 102;
    } else {
      source->retain_error = IndexError_NotImplemented;
      expected = 0;
    }
    EXPECT_EQ(expected, builder.build(threads_, source));
    EXPECT_EQ(mode < 2 ? 0u : 1u, source->iterations);
  }
}

TEST_F(IVFBuilderTest, StableSourcePreservesIteratorReadErrors) {
  prepare_index_holder(100, 103);
  for (auto operation :
       {IteratorErrorOperation::kValidity, IteratorErrorOperation::kKey,
        IteratorErrorOperation::kData}) {
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    auto failing = std::make_shared<IteratorErrorHolder>(holder_, 3, operation);
    auto source = std::make_shared<StableTestHolder>(failing);
    EXPECT_EQ(IndexError_ReadData, builder.build(threads_, source));
    EXPECT_EQ(1u, source->retains);
    EXPECT_EQ(1u, source->iterations);
  }
}

TEST_F(IVFBuilderTest, TestInitSuccess) {
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
}

TEST_F(IVFBuilderTest, TestInitFailedWithInvalidMetric) {
  IVFBuilder builder;
  index_meta_.set_metric("invalid", 0, Params());
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(IndexError_NoExist, ret);
}

TEST_F(IVFBuilderTest, TestInitFailedWithInvalidCentroidsNum) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(IndexError_InvalidArgument, ret);
}

TEST_F(IVFBuilderTest, TestTrainWithHolder1Level) {
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_GT(centroid_index->centroids_count(), 0u);
}

TEST_F(IVFBuilderTest, StagedKmeansAdmitsOptionalWorkersWithoutWaiting) {
  auto &pool = MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();

  constexpr uint32_t kRows = 80;
  dimension_ = 512;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  prepare_index_holder(0, kRows);
  Params level;
  level.set(CLUSTER_BUDGET_WORKSPACE, true);
  level.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1", level);

  // Row i contains i in every dimension. Its mean must match the sole center.
  const std::vector<float> mean(dimension_, (kRows - 1) / 2.0f);
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dimension_);
  for (uint32_t n : {1U, 4U}) {
    SCOPED_TRACE(n);
    auto threads = std::make_shared<SingleQueueIndexThreads>(n, false);
    // The staged rows occupy 160 KiB. Sweep across the first extra worker
    // in small steps to catch waits caused by even a few hundred bytes.
    for (size_t room = 198000; room < 201000; room += 80) {
      SCOPED_TRACE(room);
      {
        IVFBuilder builder;
        ASSERT_EQ(0, builder.init(index_meta_, params_));
        MemoryReservation filler;
        ASSERT_GT(pool.available(), room);
        filler.add(pool.available() - room);
        const auto timeouts = pool.stats().capacity_wait_timeouts;
        ASSERT_EQ(0, builder.train(threads, holder_));
        EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
        auto index = builder.centroid_index();
        ASSERT_NE(nullptr, index);
        ASSERT_EQ(1u, index->centroids_count());
        auto ctx = index->create_context();
        ASSERT_NE(nullptr, ctx);
        ctx->set_topk(1);
        ASSERT_EQ(0, index->search(mean.data(), query_meta, 1, ctx));
        ASSERT_EQ(1u, ctx->result().size());
        EXPECT_FLOAT_EQ(0.0f, ctx->result()[0].score());
      }
      EXPECT_EQ(baseline, pool.external_used());
    }
  }
}

TEST_F(IVFBuilderTest, TestTrainWithHolder2Level) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");
  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_EQ(centroid_index->centroids_count(), 8);
}

TEST_F(IVFBuilderTest, TestTrainWithTrainer2Level) {
  IndexTrainer::Pointer trainer =
      IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_TRUE(!!trainer);

  prepare_index_holder(0, 1000);

  Params params;
  params.set("zvec.stratified.trainer.cluster_count", "4*2");
  ASSERT_EQ(0, trainer->init(index_meta_, params));
  ASSERT_EQ(0, trainer->train(threads_, holder_));

  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);


  ret = builder.train(trainer);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_EQ(centroid_index->centroids_count(), 8);
}

TEST_F(IVFBuilderTest, TestTrainWithTrainer1Level) {
  IVFBuilder builder;

  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  IndexTrainer::Pointer trainer =
      IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_TRUE(!!trainer);

  prepare_index_holder(0, 1000);

  Params params1;
  params1.set("zvec.stratified.trainer.cluster_count", "4");
  ASSERT_EQ(0, trainer->init(index_meta_, params1));
  ASSERT_EQ(0, trainer->train(threads_, holder_));

  ret = builder.train(trainer);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_EQ(centroid_index->centroids_count(), 4);
}

TEST_F(IVFBuilderTest, TestBuildWith2Level) {
  IVFBuilder builder;

  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");
  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  EXPECT_EQ((size_t)1000, builder.stats().built_count());
}

TEST_F(IVFBuilderTest, TestBuildWith1Level) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  EXPECT_EQ((size_t)1000, builder.stats().built_count());
}

TEST_F(IVFBuilderTest, TestDump) {
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  ret = dumper->create("path");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
}

#if 0
TEST_F(IVFBuilderTest, TestBuildWithNoEnoughMemory)
{
    IVFBuilder builder;
    Params params;
    params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
    params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

    dimension_ = 256;
    index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);

    int ret = builder.init(index_meta_, params);
    EXPECT_EQ(0, ret);

    prepare_index_holder(0, 1000);

    ret = builder.train(threads_, holder_);
    EXPECT_EQ(0, ret);

    ret = builder.build(threads_, holder_);
    EXPECT_EQ(IndexError_IndexFull, ret);
}
#endif

TEST_F(IVFBuilderTest, TestBuildWithEnoughMemory) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  ret = dumper->create("path");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
}

#if 0
TEST_F(IVFBuilderTest, TestBuildWithRowMajorAndNoEnoughMemory)
{
    IVFBuilder builder;
    Params params;
    params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
    params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

    dimension_ = 256;
    index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
    index_meta_.set_major_order(IndexMeta::MajorOrder::MO_ROW);

    int ret = builder.init(index_meta_, params);
    EXPECT_EQ(0, ret);

    prepare_index_holder(0, 1000);

    ret = builder.train(threads_, holder_);
    EXPECT_EQ(0, ret);

    ret = builder.build(threads_, holder_);
    EXPECT_EQ(IndexError_IndexFull, ret);
}
#endif

TEST_F(IVFBuilderTest, TestBuildWithRowMajorAndMemory) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MajorOrder::MO_ROW);

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  ret = dumper->create("path");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
}

TEST_F(IVFBuilderTest, TestBuildWithEmptyCentroid) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MajorOrder::MO_ROW);

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);
  size_t doc_cnt = 10;

  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  for (size_t i = 0; i < doc_cnt; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = 1.0f;
    }
    holder->emplace(i, vec);
  }
  holder_.reset(holder);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  ret = dumper->create("path");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)10, builder.stats().built_count());
  EXPECT_EQ((size_t)10, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
}

TEST_F(IVFBuilderTest, TestTrainClusterParams) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  prepare_index_holder(0, 1000);
  EXPECT_EQ(0, builder.init(index_meta_, params));
  EXPECT_EQ(0, builder.train(threads_, holder_));
  EXPECT_EQ(0, builder.build(threads_, holder_));

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  EXPECT_EQ(0, dumper->create("test.index"));
  EXPECT_EQ(0, builder.dump(dumper));
}

TEST_F(IVFBuilderTest, TestBuildWithConverterClass) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_GT(centroid_index->centroids_count(), 0u);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("MemoryDumper");
  ret = dumper->create("path");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
}

TEST_F(IVFBuilderTest, TestBuildWithConverterClassMultiLevel) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");
  params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  auto centroid_index = builder.centroid_index();
  EXPECT_EQ(centroid_index->centroids_count(), 8);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create("./ivf_converter_test.index");
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());
  File::RemovePath("./ivf_converter_test.index");
}

TEST_F(IVFBuilderTest, TestIndexThreads) {
  IndexBuilder::Pointer builder1 = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder1, nullptr);
  IndexBuilder::Pointer builder2 = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder2, nullptr);

  size_t dim = 128UL;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  std::srand(Realtime::MilliSeconds());
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 1000;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2*2");
  ASSERT_EQ(0, builder1->init(meta, params));
  ASSERT_EQ(0, builder2->init(meta, params));

  auto threads =
      std::make_shared<SingleQueueIndexThreads>(std::rand() % 4, false);
  auto build_index1 = [&]() {
    ASSERT_EQ(0, builder1->train(threads, holder));
    ASSERT_EQ(0, builder1->build(threads, holder));
  };
  auto build_index2 = [&]() {
    ASSERT_EQ(0, builder2->train(threads, holder));
    ASSERT_EQ(0, builder2->build(threads, holder));
  };

  auto t1 = std::async(std::launch::async, build_index1);
  auto t2 = std::async(std::launch::async, build_index2);
  t1.wait();
  t2.wait();


  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  std::string path = "./hc_index";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder1->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder2->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats1 = builder1->stats();
  ASSERT_EQ(doc_cnt, stats1.built_count());
  auto &stats2 = builder2->stats();
  ASSERT_EQ(doc_cnt, stats2.built_count());
}

namespace zvec {
namespace core {
namespace {

TEST(IVFTurboConfiguration, RejectsColumnOrderAndLegacyPostingQuantization) {
  constexpr uint32_t kDimension = 18;
  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  meta.set_quantizer("Int8Quantizer", 0, ailego::Params());
  auto quantizer = IndexFactory::CreateQuantizer("Int8Quantizer");
  ASSERT_NE(nullptr, quantizer);
  ASSERT_EQ(0, quantizer->init(meta, ailego::Params()));
  ailego::Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");

  {
    IVFBuilder builder;
    auto column_meta = meta;
    column_meta.set_major_order(IndexMeta::MO_COLUMN);
    EXPECT_NE(0, builder.init(column_meta, params, quantizer));
  }
  {
    IVFBuilder builder;
    auto conflicting_params = params;
    conflicting_params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS,
                           "Int8QuantizerConverter");
    EXPECT_NE(0, builder.init(meta, conflicting_params, quantizer));
  }
  {
    IVFBuilder builder;
    auto conflicting_params = params;
    conflicting_params.set(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, true);
    EXPECT_NE(0, builder.init(meta, conflicting_params, quantizer));
  }
}

TEST(IVFCentroidIndexBudget, AdmitsBackingCapacityAndRejectsOverBudgetGrowth) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();

  constexpr uint32_t kDim = 2048U;
  constexpr size_t kCentroids = 32U;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  IndexCluster::CentroidList cents;
  std::vector<float> row(kDim, 0.0f);
  for (size_t i = 0; i < kCentroids; ++i) {
    row[0] = static_cast<float>(i);
    cents.emplace_back(row.data(), meta.element_size());
  }

  // 1. Default Flat centroid build pre-sizes to a single backing allocation
  //    close to the serialized size and retains its full capacity.
  size_t flat_serialized = 0;
  size_t flat_retained = 0;
  {
    IVFCentroidIndex index;
    ASSERT_EQ(0, index.init(meta, ailego::Params()));
    ASSERT_EQ(0, index.build(cents, /*budgeted=*/true));
    flat_serialized = index.size();
    flat_retained = pool.external_used() - baseline;
    EXPECT_GE(flat_retained, flat_serialized);
    EXPECT_LT(flat_retained, flat_serialized * 3 / 2);
  }
  EXPECT_EQ(baseline, pool.external_used());

  // 2. When serialized output exceeds the initial pre-size estimate (e.g.
  //    extra optimizer builder params serialized into IndexMeta), the dumper
  //    grows geometrically. Even when the serialized length fits, growth must
  //    be rejected if the backing allocation exceeds the remaining budget, and
  //    a successful build must retain the full backing capacity until destroy.
  ailego::Params opt_params, init_params;
  opt_params.set("test.padding", std::string(4096U, 'x'));
  init_params.set(PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, opt_params);

  size_t grown_serialized = 0;
  size_t grown_retained = 0;
  {
    IVFCentroidIndex index;
    ASSERT_EQ(0, index.init(meta, init_params));
    ASSERT_EQ(0, index.build(cents, /*budgeted=*/true));
    grown_serialized = index.size();
    grown_retained = pool.external_used() - baseline;
    ASSERT_GT(grown_retained, grown_serialized);
  }
  EXPECT_EQ(baseline, pool.external_used());

  // Leave enough room for the serialized length, but less than the grown
  // backing capacity (and growth overlap peak).
  const size_t margin =
      std::min<size_t>(64UL << 10, (grown_retained - grown_serialized) / 2);
  const size_t room = grown_serialized + margin;
  ASSERT_GT(room, grown_serialized);
  ASSERT_LT(room, grown_retained);
  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), room);
    filler.add(pool.available() - room);
    const size_t filled = pool.external_used();
    IVFCentroidIndex index;
    ASSERT_EQ(0, index.init(meta, init_params));
    EXPECT_EQ(IndexError_NoMemory, index.build(cents, /*budgeted=*/true));
    EXPECT_EQ(filled, pool.external_used());
  }
  EXPECT_EQ(baseline, pool.external_used());

  // Retry succeeds once budget is restored and retains the full capacity.
  {
    IVFCentroidIndex index;
    ASSERT_EQ(0, index.init(meta, init_params));
    ASSERT_EQ(0, index.build(cents, /*budgeted=*/true));
    EXPECT_EQ(grown_retained, pool.external_used() - baseline);
  }
  EXPECT_EQ(baseline, pool.external_used());
}

}  // namespace
}  // namespace core
}  // namespace zvec
