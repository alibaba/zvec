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

#include "diskann_builder.h"
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <chrono>
#include <cstring>
#include <future>
#include <gtest/gtest.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_framework.h>
#include "tests/test_util.h"
#include "diskann_holder.h"
#include "diskann_params.h"

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

constexpr size_t static dim = 64;

class DiskAnnBuilderTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  //! Create an initialized turbo quantizer matching the index meta, used by
  //! the *Turbo test variants to inject an externally constructed quantizer
  //! through the base-class init overloads.
  static zvec::turbo::Quantizer::Pointer make_turbo_quantizer(
      const IndexMeta &meta) {
    const char *name = meta.data_type() == IndexMeta::DataType::DT_FP16
                           ? "Fp16Quantizer"
                           : "Fp32Quantizer";
    auto quantizer = IndexFactory::CreateQuantizer(name);
    EXPECT_NE(quantizer, nullptr);
    if (quantizer) {
      EXPECT_EQ(0, quantizer->init(meta, meta.metric_params()));
    }
    return quantizer;
  }

  static std::string _dir;
  static shared_ptr<IndexMeta> _index_meta_ptr;
};

std::string DiskAnnBuilderTest::_dir("DiskAnnBuilderTest");
shared_ptr<IndexMeta> DiskAnnBuilderTest::_index_meta_ptr;

void DiskAnnBuilderTest::SetUp() {
  LoggerBroker::SetLevel(Logger::LEVEL_INFO);

  _index_meta_ptr.reset(new (nothrow)
                            IndexMeta(IndexMeta::DataType::DT_FP32, dim));
  _index_meta_ptr->set_metric("SquaredEuclidean", 0, Params());
}

void DiskAnnBuilderTest::TearDown() {
  zvec::test_util::RemoveTestPath(_dir);
}

TEST_F(DiskAnnBuilderTest, RejectsZeroBufferedBuildListSize) {
  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(nullptr, builder);
  Params params;
  params.set(PARAM_DISKANN_BUILDER_LIST_SIZE, 0);
  params.set(PARAM_DISKANN_BUILDER_BUFFERED_BUILD, true);
  params.set(PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH, _dir + "/scratch");
  EXPECT_EQ(IndexError_InvalidArgument,
            builder->init(*_index_meta_ptr, params));
}

TEST_F(DiskAnnBuilderTest, TestGeneral) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 10000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;

  params.set("zvec.diskann.builder.max_degree", 32);
  params.set("zvec.diskann.builder.list_size", 50);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 32);
  params.set("zvec.diskann.builder.threads", 4);

  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));

  ASSERT_EQ(0, builder->train(holder));

  ASSERT_EQ(0, builder->build(holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "/TestGeneral";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(doc_cnt, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_GT(stats.trained_costtime(), 0UL);
  ASSERT_GT(stats.built_costtime(), 0UL);
}

// Regression test: building a small DiskAnn index must complete quickly.
// A lost-wakeup bug in the condition-variable progress loops previously caused
// 15–30 second stalls during train/build on small datasets because
// notify_one() was either missing or racing against a wrong predicate.
TEST_F(DiskAnnBuilderTest, SmallDatasetBuildTime) {
  constexpr size_t kSmallDim = 4;
  constexpr size_t kSmallDocCnt = 12;

  auto meta = make_shared<IndexMeta>(IndexMeta::DataType::DT_FP32, kSmallDim);
  meta->set_metric("SquaredEuclidean", 0, Params());

  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
      kSmallDim);
  for (size_t i = 0; i < kSmallDocCnt; ++i) {
    NumericalVector<float> vec(kSmallDim, static_cast<float>(i));
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;
  params.set("zvec.diskann.builder.max_degree", 32);
  params.set("zvec.diskann.builder.list_size", 50);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 2);
  params.set("zvec.diskann.builder.threads", 4);

  ASSERT_EQ(0, builder->init(*meta, params));

  auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto t1 = std::chrono::steady_clock::now();

  auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
  // Before the fix, this took 15–30 seconds. After the fix, it should
  // complete in well under 5 seconds even on slow CI machines.
  EXPECT_LT(elapsed_ms, 5000)
      << "DiskAnn build with " << kSmallDocCnt << " vectors took " << elapsed_ms
      << " ms — likely a lost-wakeup regression in progress loops.";
}

TEST_F(DiskAnnBuilderTest, Fp16EntryPointSurvivesDistanceOverflow) {
  constexpr size_t dimension = 16;
  IndexMeta meta(IndexMeta::DataType::DT_FP16, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>(dimension);
  // The centroid is zero; both finite vectors overflow FP16 squared distance.
  ASSERT_TRUE(holder->emplace(0, NumericalVector<Float16>(dimension, 1000.0f)));
  ASSERT_TRUE(holder->emplace(1, NumericalVector<Float16>(dimension, -1000.0f)));
  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);
  Params params;
  params.set("zvec.diskann.builder.max_degree", 64);
  params.set("zvec.diskann.builder.list_size", 200);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 4);
  params.set("zvec.diskann.builder.threads", 2);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  EXPECT_EQ(2, builder->stats().built_count());
}

TEST_F(DiskAnnBuilderTest, TwoVectorsRemainReachableWithParallelBuild) {
  LoggerBroker::SetLevel(Logger::LEVEL_ERROR);
  constexpr size_t dimension = 16;
  IndexMeta meta(IndexMeta::DataType::DT_FP16, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>(dimension);
  NumericalVector<Float16> first(dimension, 0.0f);
  NumericalVector<Float16> second(dimension, 0.0f);
  first[0] = 1.0f;
  second[1] = 1.0f;
  ASSERT_TRUE(holder->emplace(10, first));
  ASSERT_TRUE(holder->emplace(20, second));
  Params params;
  params.set(PARAM_DISKANN_BUILDER_MAX_DEGREE, 8);
  params.set(PARAM_DISKANN_BUILDER_LIST_SIZE, 20);
  params.set(PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, 4);
  params.set(PARAM_DISKANN_BUILDER_THREAD_COUNT, 4);
  // Repeated builds exercise the seed/back-edge race under different worker
  // schedules. Both nodes must remain reachable even when their scores tie.
  for (size_t attempt = 0; attempt < 128; ++attempt) {
    SCOPED_TRACE(attempt);
    auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
    ASSERT_NE(builder, nullptr);
    ASSERT_EQ(0, builder->init(meta, params));
    ASSERT_EQ(0, builder->train(holder));
    ASSERT_EQ(0, builder->build(holder));
    const string path = _dir + "/two_vectors_" + to_string(attempt);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(dumper, nullptr);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    auto storage = IndexFactory::CreateStorage("FileReadStorage");
    ASSERT_NE(storage, nullptr);
    ASSERT_EQ(0, storage->open(path, false));
    auto searcher = IndexFactory::CreateSearcher("DiskAnnSearcher");
    ASSERT_NE(searcher, nullptr);
    ASSERT_EQ(0, searcher->init(Params()));
    ASSERT_EQ(0, searcher->load(storage, IndexMetric::Pointer()));
    auto context = searcher->create_context();
    ASSERT_NE(context, nullptr);
    context->set_topk(2);
    ASSERT_EQ(0, searcher->search_impl(
                     first.data(), IndexQueryMeta(meta.data_type(), dimension),
                     context));
    ASSERT_EQ(2U, context->result().size());
    EXPECT_EQ(10U, context->result()[0].key());
    EXPECT_EQ(20U, context->result()[1].key());
  }
}

TEST_F(DiskAnnBuilderTest, MemoryLimitCapsPqChunkCount) {
  constexpr size_t kTestDim = 17;
  constexpr size_t kDocCnt = 16;

  IndexMeta meta(IndexMeta::DataType::DT_FP32, kTestDim);
  meta.set_metric("SquaredEuclidean", 0, Params());

  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(kTestDim);
  for (size_t i = 0; i < kDocCnt; ++i) {
    NumericalVector<float> vec(kTestDim, static_cast<float>(i));
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;
  params.set(PARAM_DISKANN_BUILDER_MAX_DEGREE, 16);
  params.set(PARAM_DISKANN_BUILDER_LIST_SIZE, 20);
  params.set(PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, 4);
  params.set(PARAM_DISKANN_BUILDER_THREAD_COUNT, 2);
  // 40 total bytes gives a two-byte PQ code budget per vector. Before the
  // fix this value was calculated and then discarded.
  params.set(PARAM_DISKANN_BUILDER_MEMORY_LIMIT,
             40.0 / (1024.0 * 1024.0 * 1024.0));

  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));

  const string path = _dir + "/MemoryLimitCapsPqChunkCount";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(path, false));
  auto pq_meta_segment = storage->get(DiskAnnEntity::kDiskAnnPqMetaSegmentId);
  ASSERT_NE(pq_meta_segment, nullptr);
  IndexStorage::MemoryBlock data;
  ASSERT_EQ(sizeof(DiskAnnPqMeta),
            pq_meta_segment->read(0, data, sizeof(DiskAnnPqMeta)));
  DiskAnnPqMeta pq_meta{};
  std::memcpy(&pq_meta, data.data(), sizeof(pq_meta));
  EXPECT_EQ(2U, pq_meta.chunk_num);
}

TEST_F(DiskAnnBuilderTest, PrimeDimensionPreservesDefaultPqChunkCount) {
  constexpr uint32_t kDim = 17;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(kDim);
  for (size_t i = 0; i < 16; ++i) {
    ASSERT_TRUE(holder->emplace(i, NumericalVector<float>(kDim, float(i))));
  }
  Params params;
  params.set(PARAM_DISKANN_BUILDER_MAX_DEGREE, 16);
  params.set(PARAM_DISKANN_BUILDER_LIST_SIZE, 20);
  params.set(PARAM_DISKANN_BUILDER_THREAD_COUNT, 2);
  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));

  const string path = _dir + "/PrimeDimensionDefaultPq";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto storage = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(path, false));
  auto segment = storage->get(DiskAnnEntity::kDiskAnnPqMetaSegmentId);
  ASSERT_NE(segment, nullptr);
  IndexStorage::MemoryBlock data;
  ASSERT_EQ(sizeof(DiskAnnPqMeta),
            segment->read(0, data, sizeof(DiskAnnPqMeta)));
  DiskAnnPqMeta pq_meta{};
  std::memcpy(&pq_meta, data.data(), sizeof(pq_meta));
  EXPECT_EQ(8U, pq_meta.chunk_num);
}

TEST_F(DiskAnnBuilderTest, TestImplicitFactoryRegistration) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr)
      << "DiskAnnBuilder factory entry missing: DiskAnn must be available "
         "without any manual plugin load step.";

  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("DiskAnnStreamer");
  ASSERT_NE(streamer, nullptr)
      << "DiskAnnStreamer factory entry missing: DiskAnn must be available "
         "without any manual plugin load step.";
}

TEST_F(DiskAnnBuilderTest, TestGeneralTurbo) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 10000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;

  params.set("zvec.diskann.builder.max_degree", 32);
  params.set("zvec.diskann.builder.list_size", 50);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 32);
  params.set("zvec.diskann.builder.threads", 4);

  // Build the graph with an externally injected turbo quantizer driving the
  // full-precision distance.
  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params,
                             make_turbo_quantizer(*_index_meta_ptr)));

  ASSERT_EQ(0, builder->train(holder));

  ASSERT_EQ(0, builder->build(holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "/TestGeneralTurbo";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(doc_cnt, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_GT(stats.trained_costtime(), 0UL);
  ASSERT_GT(stats.built_costtime(), 0UL);
}

TEST_F(DiskAnnBuilderTest, SmallDatasetBuildTimeTurbo) {
  constexpr size_t kSmallDim = 4;
  constexpr size_t kSmallDocCnt = 12;

  auto meta = make_shared<IndexMeta>(IndexMeta::DataType::DT_FP32, kSmallDim);
  meta->set_metric("SquaredEuclidean", 0, Params());

  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
      kSmallDim);
  for (size_t i = 0; i < kSmallDocCnt; ++i) {
    NumericalVector<float> vec(kSmallDim, static_cast<float>(i));
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;
  params.set("zvec.diskann.builder.max_degree", 32);
  params.set("zvec.diskann.builder.list_size", 50);
  params.set("zvec.diskann.builder.max_pq_chunk_num", 2);
  params.set("zvec.diskann.builder.threads", 4);

  ASSERT_EQ(0, builder->init(*meta, params, make_turbo_quantizer(*meta)));

  auto t0 = std::chrono::steady_clock::now();
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto t1 = std::chrono::steady_clock::now();

  auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
  EXPECT_LT(elapsed_ms, 5000)
      << "DiskAnn build with " << kSmallDocCnt << " vectors took " << elapsed_ms
      << " ms — likely a lost-wakeup regression in progress loops.";
}

TEST_F(DiskAnnBuilderTest, MemoryLimitCapsPqChunkCountTurbo) {
  constexpr size_t kTestDim = 8;
  constexpr size_t kDocCnt = 16;

  IndexMeta meta(IndexMeta::DataType::DT_FP32, kTestDim);
  meta.set_metric("SquaredEuclidean", 0, Params());

  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(kTestDim);
  for (size_t i = 0; i < kDocCnt; ++i) {
    NumericalVector<float> vec(kTestDim, static_cast<float>(i));
    ASSERT_TRUE(holder->emplace(i, vec));
  }

  Params params;
  params.set(PARAM_DISKANN_BUILDER_MAX_DEGREE, 16);
  params.set(PARAM_DISKANN_BUILDER_LIST_SIZE, 20);
  params.set(PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, 4);
  params.set(PARAM_DISKANN_BUILDER_THREAD_COUNT, 2);
  // 40 total bytes gives a two-byte PQ code budget per vector.
  params.set(PARAM_DISKANN_BUILDER_MEMORY_LIMIT,
             40.0 / (1024.0 * 1024.0 * 1024.0));

  auto builder = IndexFactory::CreateBuilder("DiskAnnBuilder");
  ASSERT_NE(builder, nullptr);
  ASSERT_EQ(0, builder->init(meta, params, make_turbo_quantizer(meta)));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));

  const string path = _dir + "/MemoryLimitCapsPqChunkCountTurbo";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_NE(storage, nullptr);
  ASSERT_EQ(0, storage->open(path, false));
  auto pq_meta_segment = storage->get(DiskAnnEntity::kDiskAnnPqMetaSegmentId);
  ASSERT_NE(pq_meta_segment, nullptr);
  IndexStorage::MemoryBlock data;
  ASSERT_EQ(sizeof(DiskAnnPqMeta),
            pq_meta_segment->read(0, data, sizeof(DiskAnnPqMeta)));
  DiskAnnPqMeta pq_meta{};
  std::memcpy(&pq_meta, data.data(), sizeof(pq_meta));
  EXPECT_EQ(2U, pq_meta.chunk_num);
}
