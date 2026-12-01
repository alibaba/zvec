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
#include "hnsw_sparse_builder.h"
#include <sys/stat.h>
#include <sys/types.h>
#include <fcntl.h>
#include <future>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/vector.h>
#include "tests/test_util.h"
#include "zvec/core/framework/index_framework.h"
#include "hnsw_sparse_params.h"

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

using namespace std;
using namespace testing;
using namespace zvec::ailego;

namespace zvec {
namespace core {

class HnswSparseBuilderTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  static std::string _dir;
  static shared_ptr<IndexMeta> _index_meta_ptr;
};

std::string HnswSparseBuilderTest::_dir("HnswSparseBuilderTest/");
shared_ptr<IndexMeta> HnswSparseBuilderTest::_index_meta_ptr;

void HnswSparseBuilderTest::SetUp() {
  _index_meta_ptr.reset(new (nothrow) IndexMeta(IndexMeta::MetaType::MT_SPARSE,
                                                IndexMeta::DataType::DT_FP32));
  _index_meta_ptr->set_metric("InnerProductSparse", 0, ailego::Params());
}

void HnswSparseBuilderTest::TearDown() {
  zvec::test_util::RemoveTestPath(_dir);
}

TEST_F(HnswSparseBuilderTest, SparseReadAndEncodingRefusalsCanRetry) {
  auto &pool = MemoryLimitPool::get_instance();
  auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(128U << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  auto source = IndexFactory::CreateStreamer("FlatSparseStreamer");
  auto target = IndexFactory::CreateStreamer("HnswSparseStreamer");
  auto open = [&](const IndexStreamer::Pointer &streamer,
                  const std::string &path) {
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(_dir + path, true));
    ASSERT_EQ(0, streamer->init(*_index_meta_ptr, {}));
    ASSERT_EQ(0, streamer->open(storage));
  };
  ASSERT_NE(nullptr, source);
  ASSERT_NE(nullptr, target);
  ASSERT_NO_FATAL_FAILURE(open(source, "source"));
  ASSERT_NO_FATAL_FAILURE(open(target, "target"));
  auto context = source->create_context();
  auto target_context = target->create_context();
  ASSERT_NE(nullptr, context);
  ASSERT_NE(nullptr, target_context);
  constexpr uint32_t count = 1024;
  std::vector<uint32_t> dims(count);
  std::iota(dims.begin(), dims.end(), 0u);
  std::vector<float> values(count, 1.0f);
  const IndexQueryMeta query(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  ASSERT_EQ(
      0, source->add_impl(12, 1, dims.data(), values.data(), query, context));
  ASSERT_EQ(0, source->add_impl(34, count, dims.data(), values.data(), query,
                                context));
  auto holder = source->create_sparse_provider();
  auto builder = IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_EQ(0, builder->init(*_index_meta_ptr, {}));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  {
    MemoryReservation pressure;
    pressure.add(pool.available());
    EXPECT_EQ(IndexError_NoMemory, builder->build(threads, holder));
    EXPECT_EQ(IndexError_NoMemory,
              target->add_with_id_impl(0, 1, dims.data(), values.data(), query,
                                       target_context));
    EXPECT_EQ(IndexError_NoMemory,
              target->add_impl(42, 1, dims.data(), values.data(), query,
                               target_context));
    EXPECT_EQ(0u, target->stats().added_count());
  }
  {
    MemoryReservation pressure;
    pressure.add(pool.available() - 256);
    // The first row fits in the provider's inline strings, the second does not.
    EXPECT_EQ(IndexError_NoMemory, builder->build(threads, holder));
  }
  ASSERT_EQ(0, builder->build(threads, holder));
  EXPECT_EQ(2u, builder->stats().built_count());

  const std::string sealed_path = _dir + "retry-sealed";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(sealed_path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto reader = IndexFactory::CreateStorage("MMapFileReadStorage");
  auto searcher = IndexFactory::CreateSearcher("HnswSparseSearcher");
  ASSERT_NE(nullptr, reader);
  ASSERT_NE(nullptr, searcher);
  ASSERT_EQ(0, reader->init({}));
  ASSERT_EQ(0, reader->open(sealed_path, false));
  ASSERT_EQ(0, searcher->init({}));
  ASSERT_EQ(0, searcher->load(reader, nullptr));
  auto search = searcher->create_context();
  ASSERT_NE(nullptr, search);
  search->set_topk(1);
  ASSERT_EQ(0, searcher->search_impl(count, dims.data(), values.data(), query,
                                     search));
  ASSERT_EQ(1u, search->result().size());
  EXPECT_EQ(34u, search->result().front().key());
  EXPECT_FLOAT_EQ(-static_cast<float>(count), search->result().front().score());
  EXPECT_EQ(0, target->add_with_id_impl(0, 1, dims.data(), values.data(), query,
                                        target_context));
  EXPECT_EQ(0, target->add_impl(42, 1, dims.data(), values.data(), query,
                                target_context));
  EXPECT_EQ(2u, target->stats().added_count());
}

TEST_F(HnswSparseBuilderTest, TestGeneral) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder =
      make_shared<OnePassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();
  uint32_t sparse_count = 4;
  size_t doc_cnt = 1000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder->emplace(i, vec));
  }

  ailego::Params params;
  params.set(PARAM_HNSW_SPARSE_BUILDER_THREAD_COUNT, 1);
  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));

  ASSERT_EQ(0, builder->train(holder));

  ASSERT_EQ(0, builder->build(holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "TestGeneral";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);

  // cleanup and rebuild
  ASSERT_EQ(0, builder->cleanup());

  auto holder2 =
      make_shared<MultiPassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();
  size_t doc_cnt2 = 2000UL;
  for (size_t i = 0; i < doc_cnt2; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder2->emplace(i, vec));
  }

  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));
  ASSERT_EQ(0, builder->train(holder2));
  ASSERT_EQ(0, builder->build(holder2));
  auto dumper2 = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper2, nullptr);
  ASSERT_EQ(0, dumper2->create(path));
  ASSERT_EQ(0, builder->dump(dumper2));
  ASSERT_EQ(0, dumper2->close());

  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt2, stats.built_count());
  ASSERT_EQ(doc_cnt2, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
}

TEST_F(HnswSparseBuilderTest, TestMemquota) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder =
      make_shared<OnePassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();
  size_t doc_cnt = 1000UL;
  uint32_t sparse_count = 32;

  for (size_t i = 0; i < doc_cnt; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder->emplace(i, vec));
  }

  ailego::Params params;
  params.set("proxima.hnsw.sparse_builder.memory_quota", 100000UL);
  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(IndexError_NoMemory, builder->build(holder));
}

TEST_F(HnswSparseBuilderTest, TestIndexThreads) {
  IndexBuilder::Pointer builder1 =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder1, nullptr);
  IndexBuilder::Pointer builder2 =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder2, nullptr);

  auto holder =
      make_shared<MultiPassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();

  size_t doc_cnt = 1000UL;
  uint32_t sparse_count = 32;

  for (size_t i = 0; i < doc_cnt; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder->emplace(i, vec));
  }

  ailego::Params params;
  std::srand(ailego::Realtime::MilliSeconds());
  auto threads =
      std::make_shared<SingleQueueIndexThreads>(std::rand() % 4, false);
  ASSERT_EQ(0, builder1->init(*_index_meta_ptr, params));
  ASSERT_EQ(0, builder2->init(*_index_meta_ptr, params));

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

  string path = _dir + "TestIndexThreads";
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

TEST_F(HnswSparseBuilderTest, TestHalfFloatConverter) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder =
      make_shared<OnePassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();
  uint32_t sparse_count = 4;
  size_t doc_cnt = 1000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder->emplace(i, vec));
  }

  ailego::Params converter_params;
  auto converter = IndexFactory::CreateConverter("HalfFloatSparseConverter");
  converter->init(*_index_meta_ptr, converter_params);

  IndexMeta index_meta = converter->meta();

  converter->transform(holder);

  auto converted_holder = converter->sparse_result();

  ailego::Params params;
  params.set(PARAM_HNSW_SPARSE_BUILDER_THREAD_COUNT, 1);
  ASSERT_EQ(0, builder->init(index_meta, converter_params));

  ASSERT_EQ(0, builder->train(converted_holder));

  ASSERT_EQ(0, builder->build(converted_holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "TestHalFloatConverter";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);

  // cleanup and rebuild
  ASSERT_EQ(0, builder->cleanup());

  auto holder2 =
      make_shared<MultiPassIndexSparseHolder<IndexMeta::DataType::DT_FP32>>();
  size_t doc_cnt2 = 2000UL;
  for (size_t i = 0; i < doc_cnt2; i++) {
    SparseVector<float> vec;

    NumericalVector<uint32_t> sparse_indices(sparse_count);
    NumericalVector<float> sparse_values(sparse_count);
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices[j] = 20 * j;
      sparse_values[j] = i;
    }

    vec.add_sparses(sparse_indices, sparse_values);

    ASSERT_TRUE(holder2->emplace(i, vec));
  }

  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));
  ASSERT_EQ(0, builder->train(holder2));
  ASSERT_EQ(0, builder->build(holder2));
  auto dumper2 = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper2, nullptr);
  ASSERT_EQ(0, dumper2->create(path));
  ASSERT_EQ(0, builder->dump(dumper2));
  ASSERT_EQ(0, dumper2->close());

  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt2, stats.built_count());
  ASSERT_EQ(doc_cnt2, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
}

TEST_F(HnswSparseBuilderTest, TestIndptr) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder, nullptr);

  uint32_t sparse_count = 4;
  size_t doc_cnt = 1000UL;

  std::vector<uint64_t> keys;
  keys.reserve(doc_cnt);

  std::vector<uint64_t> sparse_indptr;
  sparse_indptr.reserve(doc_cnt + 1);

  std::vector<uint32_t> sparse_indices;
  sparse_indices.reserve(doc_cnt * sparse_count);

  std::vector<float> sparse_values;
  sparse_values.reserve(doc_cnt * sparse_count);

  size_t sparse_count_total = 0;
  sparse_indptr.push_back(0);
  for (size_t i = 0; i < doc_cnt; i++) {
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices.push_back(20 * j);
      sparse_values.push_back(i);
    }

    keys.push_back(i);

    sparse_count_total += sparse_count;
    sparse_indptr.push_back(sparse_count_total);
  }

  ailego::Params params;
  params.set(PARAM_HNSW_SPARSE_BUILDER_THREAD_COUNT, 1);
  ASSERT_EQ(0, builder->init(*_index_meta_ptr, params));

  ASSERT_EQ(0, builder->build(doc_cnt, keys.data(), sparse_indptr.data(),
                              sparse_indices.data(), sparse_values.data()));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "TestIndptr";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);
}

TEST_F(HnswSparseBuilderTest, TestIndptrFp16) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("HnswSparseBuilder");
  ASSERT_NE(builder, nullptr);

  uint32_t sparse_count = 4;
  size_t doc_cnt = 1000UL;

  std::vector<uint64_t> keys;
  keys.reserve(doc_cnt);

  std::vector<uint64_t> sparse_indptr;
  sparse_indptr.reserve(doc_cnt + 1);

  std::vector<uint32_t> sparse_indices;
  sparse_indices.reserve(doc_cnt * sparse_count);

  std::vector<float> sparse_values;
  sparse_values.reserve(doc_cnt * sparse_count);

  size_t sparse_count_total = 0;
  sparse_indptr.push_back(0);
  for (size_t i = 0; i < doc_cnt; i++) {
    for (size_t j = 0; j < sparse_count; ++j) {
      sparse_indices.push_back(20 * j);
      sparse_values.push_back(i);
    }

    keys.push_back(i);

    sparse_count_total += sparse_count;
    sparse_indptr.push_back(sparse_count_total);
  }

  IndexMeta meta(IndexMeta::MetaType::MT_SPARSE, IndexMeta::DataType::DT_FP16);
  ailego::Params params;
  params.set(PARAM_HNSW_SPARSE_BUILDER_THREAD_COUNT, 1);
  ASSERT_EQ(0, builder->init(meta, params));

  IndexQueryMeta qmeta(IndexMeta::MetaType::MT_SPARSE,
                       IndexMeta::DataType::DT_FP32);
  ASSERT_EQ(0, builder->build(qmeta, doc_cnt, keys.data(), sparse_indptr.data(),
                              sparse_indices.data(), sparse_values.data()));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);

  string path = _dir + "TestIndptrFp16";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto &stats = builder->stats();
  ASSERT_EQ(0UL, stats.trained_count());
  ASSERT_EQ(doc_cnt, stats.built_count());
  ASSERT_EQ(doc_cnt, stats.dumped_count());
  ASSERT_EQ(0UL, stats.discarded_count());
  ASSERT_EQ(0UL, stats.trained_costtime());
  ASSERT_GT(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);
}

}  // namespace core
}  // namespace zvec

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif