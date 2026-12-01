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

#include "flat_sparse/flat_sparse_builder.h"
#include <future>
#include <iostream>
#include <numeric>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "tests/test_util.h"

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

class FlatSparseBuilderTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;

  static std::string _dir;
  static shared_ptr<IndexMeta> _index_meta_ptr;
};

std::string FlatSparseBuilderTest::_dir("FlatSparseBuilderTest/");
shared_ptr<IndexMeta> FlatSparseBuilderTest::_index_meta_ptr;

void FlatSparseBuilderTest::SetUp() {
  _index_meta_ptr.reset(new (nothrow) IndexMeta(IndexMeta::MetaType::MT_SPARSE,
                                                IndexMeta::DataType::DT_FP32));
  _index_meta_ptr->set_metric("InnerProductSparse", 0, Params());
}

void FlatSparseBuilderTest::TearDown() {
  zvec::test_util::RemoveTestPath(_dir);
}

TEST_F(FlatSparseBuilderTest, DumpConvertedProviderWithGapsAndReadFailure) {
  auto &pool = MemoryLimitPool::get_instance();
  auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(128U << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  auto streamer = IndexFactory::CreateStreamer("FlatSparseStreamer");
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  auto meta = *_index_meta_ptr;
  meta.set_searcher("FlatSparseSearcher", 0, Params{});
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(_dir + "source", true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  const IndexQueryMeta query(IndexMeta::MT_SPARSE, IndexMeta::DT_FP32);
  constexpr uint64_t key = UINT64_C(1) << 40;
  constexpr uint32_t count = 9000;
  std::vector<uint32_t> dims(count);
  std::iota(dims.begin(), dims.end(), 0u);
  std::vector<float> values(count, 1.0f);
  ASSERT_EQ(0, streamer->add_impl(key, count, dims.data(), values.data(), query,
                                  context));
  std::unique_ptr<IndexStreamer::PreparedAdd> unpublished;
  ASSERT_EQ(0, streamer->prepare_add_with_id(12, 1, dims.data(), values.data(),
                                             query, context, &unpublished));
  unpublished.reset();
  auto provider = streamer->create_sparse_provider();
  ASSERT_EQ(12u, provider->count());
  auto converter = IndexFactory::CreateConverter("HalfFloatSparseConverter");
  ASSERT_EQ(0, converter->init(meta, {}));
  ASSERT_EQ(0, converter->transform(provider));
  auto converted = converter->sparse_result();
  auto builder = IndexFactory::CreateBuilder("FlatSparseBuilder");
  ASSERT_EQ(0, builder->init(converter->meta(), {}));
  ASSERT_EQ(0, builder->build(converted));

  auto dump = [&](const std::string &path) {
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    EXPECT_EQ(0, dumper->create(path));
    int ret = builder->dump(dumper);
    EXPECT_EQ(0, dumper->close());
    return ret;
  };
  {
    MemoryReservation pressure;
    pressure.add(pool.available() - 256);
    auto iter = converted->create_iterator();
    ASSERT_FALSE(iter->is_valid());
    EXPECT_EQ(IndexError_NoMemory, iter->status());
    EXPECT_EQ(IndexError_NoMemory, dump(_dir + "partial"));
  }
  const auto path = _dir + "sealed";
  ASSERT_EQ(0, dump(path));
  EXPECT_EQ(1u, builder->stats().dumped_count());
  auto reader = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, reader->init({}));
  ASSERT_EQ(0, reader->open(path, false));
  auto searcher = IndexFactory::CreateSearcher("FlatSparseSearcher");
  ASSERT_EQ(0, searcher->init({}));
  ASSERT_EQ(0, searcher->load(reader, nullptr));
  auto sealed = searcher->create_sparse_provider();
  ASSERT_EQ(1u, sealed->count());
  IndexSparseDocument doc;
  ASSERT_EQ(0, sealed->get_sparse_vector(key, doc));
  EXPECT_EQ(count, doc.sparse_count());
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(dims.data()),
                        count * sizeof(uint32_t)),
            doc.sparse_indices());
  ASSERT_EQ(count * sizeof(uint16_t), doc.sparse_values().size());
  uint16_t last = 0;
  std::memcpy(&last, doc.sparse_values().data() + (count - 1) * sizeof(last),
              sizeof(last));
  EXPECT_EQ(0x3c00u, last);

  auto search = searcher->create_context();
  ASSERT_NE(nullptr, search);
  search->set_topk(2);
  const IndexQueryMeta half_query(IndexMeta::MT_SPARSE, IndexMeta::DT_FP16);
  std::vector<uint16_t> half_values(count, 0x3c00u);
  ASSERT_EQ(0, searcher->search_impl(count, dims.data(), half_values.data(),
                                     half_query, search));
  ASSERT_EQ(1u, search->result().size());
  EXPECT_EQ(key, search->result().front().key());
  const float score = search->result().front().score();
  EXPECT_FLOAT_EQ(-static_cast<float>(count), score);

  search->set_group_params(1, 2);
  search->set_group_by([](uint64_t) { return "all"; });
  ASSERT_EQ(0, searcher->search_impl(count, dims.data(), half_values.data(),
                                     half_query, search));
  ASSERT_EQ(1u, search->group_result().size());
  const auto &docs = search->group_result().front().docs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_EQ(key, docs.front().key());
  EXPECT_FLOAT_EQ(score, docs.front().score());
}

TEST_F(FlatSparseBuilderTest, TestGeneral) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("FlatSparseBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder = make_shared<OnePassIndexSparseHolder<IndexMeta::DT_FP32>>();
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

  Params params;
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
  ASSERT_EQ(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);

  // cleanup and rebuild
  ASSERT_EQ(0, builder->cleanup());

  auto holder2 = make_shared<MultiPassIndexSparseHolder<IndexMeta::DT_FP32>>();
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
  ASSERT_EQ(stats.built_costtime(), 0UL);
}

TEST_F(FlatSparseBuilderTest, TestIndexThreads) {
  IndexBuilder::Pointer builder1 =
      IndexFactory::CreateBuilder("FlatSparseBuilder");
  ASSERT_NE(builder1, nullptr);
  IndexBuilder::Pointer builder2 =
      IndexFactory::CreateBuilder("FlatSparseBuilder");
  ASSERT_NE(builder2, nullptr);

  auto holder = make_shared<MultiPassIndexSparseHolder<IndexMeta::DT_FP32>>();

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

  Params params;
  std::srand(Realtime::MilliSeconds());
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

TEST_F(FlatSparseBuilderTest, TestHalfFloatConverter) {
  IndexBuilder::Pointer builder =
      IndexFactory::CreateBuilder("FlatSparseBuilder");
  ASSERT_NE(builder, nullptr);

  auto holder = make_shared<OnePassIndexSparseHolder<IndexMeta::DT_FP32>>();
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

  Params converter_params;
  auto converter = IndexFactory::CreateConverter("HalfFloatSparseConverter");
  converter->init(*_index_meta_ptr, converter_params);

  IndexMeta index_meta = converter->meta();

  converter->transform(holder);

  auto converted_holder = converter->sparse_result();

  Params params;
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
  ASSERT_EQ(stats.built_costtime(), 0UL);
  // ASSERT_GT(stats.dumped_costtime(), 0UL);

  // cleanup and rebuild
  ASSERT_EQ(0, builder->cleanup());

  auto holder2 = make_shared<MultiPassIndexSparseHolder<IndexMeta::DT_FP32>>();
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
  ASSERT_EQ(stats.built_costtime(), 0UL);
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
