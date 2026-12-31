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
#include "ivf_searcher.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <future>
#include <iostream>
#include <new>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/core/framework/index_segment_storage.h>
#include "algorithm/flat/flat_utility.h"
#include "utility/chunk_read_storage.h"
#include "utility/reusable_read_scratch.h"
#include "zvec/core/framework/index_framework.h"
#include "ivf_batch_test_helper.h"
#include "ivf_builder.h"
#include "ivf_dumper.h"
#include "ivf_streamer.h"
#include "ivf_test_segment_storage.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

namespace {
thread_local bool fail_query_update_allocations = false;
}  // namespace

void *operator new(std::size_t size) {
  if (!fail_query_update_allocations) {
    if (void *ptr = std::malloc(size ? size : 1)) return ptr;
  }
  throw std::bad_alloc();
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

class FixedCentroidTrainer : public IndexTrainer {
 public:
  FixedCentroidTrainer(const IndexMeta &meta, IndexBundle::Pointer bundle)
      : meta_(meta), bundle_(std::move(bundle)) {}

  int init(const IndexMeta &, const Params &) override {
    return 0;
  }

  int cleanup() override {
    return 0;
  }

  int train(IndexThreads::Pointer, IndexHolder::Pointer) override {
    return 0;
  }

  int load(IndexStorage::Pointer) override {
    return 0;
  }

  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }

  const IndexMeta &meta() const override {
    return meta_;
  }

  const IndexTrainer::Stats &stats() const override {
    return stats_;
  }

  IndexBundle::Pointer indexes() const override {
    return bundle_;
  }

 private:
  IndexMeta meta_{};
  IndexTrainer::Stats stats_{};
  IndexBundle::Pointer bundle_{};
};

static IndexTrainer::Pointer CreateFixedCentroidTrainer(
    const IndexMeta &meta, const std::vector<float> &centroid_values) {
  IndexCluster::CentroidList centroids;
  centroids.reserve(centroid_values.size());
  for (float value : centroid_values) {
    NumericalVector<float> centroid(meta.dimension());
    for (size_t i = 0; i < meta.dimension(); ++i) {
      centroid[i] = value;
    }
    IndexCluster::Centroid item;
    item.set_feature(centroid);
    centroids.emplace_back(std::move(item));
  }

  IndexBundle::Pointer bundle;
  int ret = IndexCluster::Serialize(meta, centroids, &bundle);
  EXPECT_EQ(0, ret);
  if (ret != 0) {
    return IndexTrainer::Pointer();
  }

  return std::make_shared<FixedCentroidTrainer>(meta, std::move(bundle));
}

class IVFSearcherTest : public testing::Test {
 public:
 protected:
  void SetUp() override;
  void TearDown() override;
  void prepare_index_holder(uint32_t base_key, uint32_t num);

  void prepare_rand_index_holder(uint32_t base_key, uint32_t num);

  void prepare_fp16_index_holder(uint32_t base_key, uint32_t num);

  void prepare_fp32_index_holder(uint32_t base_key, uint32_t num);

  void prepare_binary_index_holder(uint32_t base_key, uint32_t num);

  void prepare_int8_index_holder(uint32_t base_key, uint32_t num);

  void prepare_same_index_holder(uint32_t base_key, uint32_t num);

  void build_nested_ivf();
  void check_centroid_budget(bool nested);
  void build_single_list(IndexMeta::MajorOrder order, uint32_t count);
  void check_uncached_search(IndexMeta::MajorOrder order, size_t workspaces);

  IndexMeta index_meta_;
  Params params_;
  uint32_t dimension_;
  IndexHolder::Pointer holder_;
  std::string index_path_;
  IndexThreads::Pointer threads_{};
};

// Compare candidate-key BF against full BF with the equivalent predicate.
// Empty candidate batches, missing keys and a second predicate must not cause
// scanning unrelated vectors or retaining results from an earlier query.
template <typename Searcher>
static void CheckKeyedBruteForce(
    Searcher *searcher, const void *queries, const IndexQueryMeta &qmeta,
    const std::vector<std::vector<uint64_t>> &keys) {
  auto context = searcher->create_context();
  auto baseline = searcher->create_context();
  ASSERT_NE(nullptr, context);
  ASSERT_NE(nullptr, baseline);
  context->set_topk(16);
  baseline->set_topk(16);
  const auto count = static_cast<uint32_t>(keys.size());
  for (bool filtered : {false, true}) {
    for (float threshold : {std::numeric_limits<float>::max(), 0.25f}) {
      context->set_threshold(threshold);
      baseline->set_threshold(threshold);
      context->set_filter(
          [filtered](uint64_t key) { return filtered && key % 2 == 0; });
      ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(queries, keys, qmeta,
                                                      count, context));
      for (uint32_t q = 0; q < count; ++q) {
        SCOPED_TRACE(q);
        baseline->set_filter([&keys, q, filtered](uint64_t key) {
          return (filtered && key % 2 == 0) ||
                 std::find(keys[q].begin(), keys[q].end(), key) ==
                     keys[q].end();
        });
        const void *query = static_cast<const char *>(queries) +
                            q * static_cast<size_t>(qmeta.element_size());
        ASSERT_EQ(0, searcher->search_bf_impl(query, qmeta, baseline));
        const auto &expected = baseline->result();
        const auto &actual = context->result(q);
        ASSERT_EQ(expected.size(), actual.size());
        for (const auto &doc : actual) {
          const auto found = std::find_if(
              expected.begin(), expected.end(),
              [&doc](const auto &item) { return item.key() == doc.key(); });
          ASSERT_NE(expected.end(), found);
          EXPECT_NEAR(found->score(), doc.score(),
                      1e-4f * std::max(1.0f, std::abs(found->score())));
        }
        // Unlike full BF, work must be bounded by the requested candidates.
        const auto *ivf_context =
            dynamic_cast<const IVFSearcherContext *>(context.get());
        ASSERT_NE(nullptr, ivf_context);
        EXPECT_LE(ivf_context->stats(q).dist_calced_count(), keys[q].size());
      }
    }
  }
  const std::vector<std::vector<uint64_t>> empty_keys(1);
  ASSERT_EQ(0, searcher->search_bf_by_p_keys_impl(queries, empty_keys, qmeta,
                                                  context));
  EXPECT_TRUE(context->result().empty());
  EXPECT_EQ(IndexError_InvalidArgument, searcher->search_bf_by_p_keys_impl(
                                            queries, keys, qmeta, 0, context));
  EXPECT_EQ(IndexError_InvalidArgument,
            searcher->search_bf_by_p_keys_impl(queries, keys, qmeta, count + 1,
                                               context));
  EXPECT_EQ(
      IndexError_InvalidArgument,
      searcher->search_bf_by_p_keys_impl(nullptr, keys, qmeta, count, context));
  IndexRunner::Context::Pointer missing_context;
  EXPECT_EQ(IndexError_InvalidArgument,
            searcher->search_bf_by_p_keys_impl(queries, keys, qmeta, count,
                                               missing_context));
  IndexQueryMeta wrong_meta(qmeta.data_type(), qmeta.dimension() + 1);
  EXPECT_EQ(IndexError_InvalidArgument,
            searcher->search_bf_by_p_keys_impl(queries, keys, wrong_meta, count,
                                               context));
}

void IVFSearcherTest::SetUp() {
  dimension_ = 8U;

  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_metric("SquaredEuclidean", 0, Params());

  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4*2");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");
  index_path_ = "./ivf_searcher.index";
  std::mt19937 gen((std::random_device())());
  bool v = std::uniform_int_distribution<size_t>(0, 1)(gen);
  if (v) {
    threads_ = std::make_shared<SingleQueueIndexThreads>();
  }
}

void IVFSearcherTest::TearDown() {
  File::RemovePath(index_path_);
}

void IVFSearcherTest::prepare_index_holder(uint32_t base_key, uint32_t num) {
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

void IVFSearcherTest::prepare_rand_index_holder(uint32_t base_key,
                                                uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = std::rand() % 1000 * 1.0;
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

void IVFSearcherTest::prepare_fp32_index_holder(uint32_t base_key,
                                                uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = 0.01f * i;
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

void IVFSearcherTest::prepare_fp16_index_holder(uint32_t base_key,
                                                uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = 0.01f * i;
    }
    holder->emplace(key + i, vec);
  }

  IndexConverter::Pointer conveter =
      IndexFactory::CreateConverter("HalfFloatConverter");
  conveter->init(index_meta_, Params());
  IndexHolder::Pointer new_holder(holder);
  conveter->transform(new_holder);
  holder_ = conveter->result();
}

void IVFSearcherTest::prepare_int8_index_holder(uint32_t base_key,
                                                uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_INT8> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_INT8>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<int8_t> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = (int8_t)(i % 128);
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

void IVFSearcherTest::prepare_binary_index_holder(uint32_t base_key,
                                                  uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_BINARY32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_BINARY32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    BinaryVector<uint32_t> vec(dimension_);
    for (size_t j = 0; j < dimension_ && j < i; ++j) {
      vec.set(j);
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

void IVFSearcherTest::prepare_same_index_holder(uint32_t base_key,
                                                uint32_t num) {
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  uint32_t key = base_key;
  for (size_t i = 0; i < num; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = 8;
    }
    holder->emplace(key + i, vec);
  }

  holder_.reset(holder);
}

TEST_F(IVFSearcherTest, RowPostingStreamsUnderPinnedBudgetIncludingTail) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  dimension_ = 768;
  // Force cross-page key reads even with 16 KiB pages.
  static constexpr uint32_t count = 4099;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_ROW);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  prepare_index_holder(0, count);
  {
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    ASSERT_EQ(0,
              builder.train(CreateFixedCentroidTrainer(index_meta_, {0.0f})));
    ASSERT_EQ(0, builder.build(threads_, holder_));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(index_path_));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
  }
  auto storage = std::make_shared<ChunkReadStorage>();
  Params options;
  options.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  options.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{1});
  options.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
  options.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, size_t{1UL << 20});
  ASSERT_EQ(0, storage->init(options));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1U);
  ASSERT_EQ(0, searcher.init(search_params));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(2 * dimension_, float(count - 1));
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    auto context = searcher.create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(3);
    if (mode == 1)
      context->set_filter([](uint64_t id) { return id == count - 1; });
    const size_t n = mode == 2 ? 2 : 1;
    MemoryReservation pressure;
    ASSERT_GT(pool.available(), 2UL << 20);
    pressure.add(pool.available() - (2UL << 20));
    auto before = storage->stats();
    ASSERT_EQ(0, searcher.search_impl(queries.data(), meta, n, context));
    for (size_t q = 0; q < n; ++q) {
      const auto &result = context->result(q);
      ASSERT_EQ(3u, result.size());
      for (size_t i = 0; i < 3; ++i) {
        const auto delta = i + (mode == 1);
        EXPECT_EQ(count - 1 - delta, result[i].key());
        EXPECT_FLOAT_EQ(float(delta * delta * dimension_), result[i].score());
      }
    }
    const auto after = storage->stats();
    EXPECT_EQ(before.workspace_waits, after.workspace_waits);
    EXPECT_GE(after.io_bytes - before.io_bytes,
              size_t(count) * dimension_ * sizeof(float));
    EXPECT_LT(after.cache_bytes, 2UL << 20);
    EXPECT_LT(after.workspace_bytes, 1UL << 20);
    EXPECT_LE(pool.used(), pool.capacity());
  }
}

static Params UncachedChunkOptions(size_t workspaces = 1) {
  Params options;
  options.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  options.set(CHUNK_READ_STORAGE_CACHE_BYTES, size_t{0});
  options.set(CHUNK_READ_STORAGE_WORKSPACE_COUNT, workspaces);
  options.set(CHUNK_READ_STORAGE_WAIT_MS, size_t{0});
  return options;
}

void IVFSearcherTest::build_single_list(IndexMeta::MajorOrder order,
                                        uint32_t count) {
  index_meta_.set_major_order(order);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  prepare_index_holder(0, count);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(index_meta_, {0.0f})));
  ASSERT_EQ(0, builder.build(threads_, holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(index_path_));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());
}

TEST_F(IVFSearcherTest, CachedPostingLeavesRoomForKeys) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Four blocks, one page each. A whole-list cache fill fits below the
  // watermark but would pin all except a fraction of the next page.
  const size_t page = pool.page_buffer_size();
  dimension_ = page / (32 * sizeof(float));
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 128));
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> query(dimension_, 127.f);
  auto check = [&](bool direct, bool pinned) {
    SCOPED_TRACE(direct);
    SCOPED_TRACE(pinned);
    auto storage = std::make_shared<ChunkReadStorage>();
    Params options;
    options.set(CHUNK_READ_STORAGE_DIRECT_IO, direct);
    options.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
    if (pinned) options.set(CHUNK_READ_STORAGE_MAX_READ_BYTES, page);
    ASSERT_EQ(0, storage->init(options));
    ASSERT_EQ(0, storage->open(index_path_, false));
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(Params()));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    auto context = searcher.create_context();
    ASSERT_TRUE(context);
    context->set_topk(1);

    auto &entity = static_cast<IVFSearcherContext &>(*context).entity();
    // If the list and keys are already pinned, a cache hit still works
    // without enough space for even a single streaming block.
    if (!pinned && !direct) {
      IndexStorage::MemoryBlock keys, list, meta_block;
      ASSERT_TRUE(entity->inverted_list_meta(0, meta_block));
      ASSERT_TRUE(entity->get_keys(0, 128, keys));
      ASSERT_EQ(0, entity->get_vector(0, list));
      const auto before = storage->stats().io_calls;
      MemoryReservation pressure;
      pressure.add(pool.available() - 7 * page / 8);
      ASSERT_EQ(0, searcher.search_bf_impl(query.data(), meta, context));
      EXPECT_EQ(before, storage->stats().io_calls);
    }
    // A point lookup can keep a page pinned through the entire scan.
    IndexStorage::MemoryBlock pin;
    if (pinned) ASSERT_EQ(0, entity->get_vector(0, pin));
    auto &queue = BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
    const size_t room = (direct ? 5 : 4) * page + 7 * page / 8;
    ASSERT_GT(pool.available(), room);
    MemoryReservation pressure;
    pressure.add(pool.available() - room);
    ASSERT_EQ(0, searcher.search_bf_impl(query.data(), meta, context));
    ASSERT_EQ(1u, context->result().size());
    EXPECT_EQ(127u, context->result().front().key());
  };
  for (bool direct : {false, true}) {
    ASSERT_NO_FATAL_FAILURE(check(direct, false));
    ASSERT_NO_FATAL_FAILURE(check(direct, true));
  }
}

TEST_F(IVFSearcherTest, PostingStreamLeavesRoomForKeys) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  const size_t page = pool.page_buffer_size();
  const size_t block = std::max<size_t>(16UL << 10, page);
  dimension_ = block / (32 * sizeof(float));
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  const uint32_t count = page / sizeof(uint64_t) + 321;
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, count));
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> query(2 * dimension_, static_cast<float>(count - 1));

  // A full stream can leave room for one page but too little for the
  // copy of a batch spanning two key pages. Start each scan cold.
  for (uint32_t batch : {1u, 2u}) {
    SCOPED_TRACE(batch);
    for (bool direct : {false, true}) {
      SCOPED_TRACE(direct);
      const size_t prefix = direct ? page : 0;
      const size_t stream = 10 * block + prefix;
      // A one-block stream must not pay for a ten-block key copy.
      const size_t small = block + prefix + page + (batch == 1 ? 3072 : 5120);
      for (size_t room :
           {small, stream - 2 * block, stream + page, stream + page + 3072,
            stream + page + 4608, stream + page + 6656, stream + 3 * page}) {
        SCOPED_TRACE(room);
        auto storage = std::make_shared<ChunkReadStorage>();
        auto options = UncachedChunkOptions();
        options.set(CHUNK_READ_STORAGE_DIRECT_IO, direct);
        ASSERT_EQ(0, storage->init(options));
        ASSERT_EQ(0, storage->open(index_path_, false));
        IVFSearcher searcher;
        ASSERT_EQ(0, searcher.init(Params()));
        ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
        auto context = searcher.create_context();
        ASSERT_TRUE(context);
        context->set_topk(1);
        ASSERT_GT(pool.available(), room);
        MemoryReservation pressure;
        pressure.add(pool.available() - room);
        ASSERT_EQ(0,
                  searcher.search_bf_impl(query.data(), meta, batch, context));
        for (uint32_t i = 0; i < batch; ++i) {
          ASSERT_EQ(1u, context->result(i).size());
          EXPECT_EQ(count - 1, context->result(i).front().key());
          EXPECT_FLOAT_EQ(0.0f, context->result(i).front().score());
        }
      }
    }
  }
}

TEST_F(IVFSearcherTest, WarmPostingFitsTheSameBudgetAsColdScan) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  const auto page = pool.page_buffer_size();
  auto check = [&](size_t block, uint32_t count, size_t room) {
    SCOPED_TRACE(block);
    dimension_ = block / (32 * sizeof(float));
    index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
    ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, count));
    const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
    std::vector<float> query(2 * dimension_, float(count - 1));
    for (bool warm : {false, true}) {
      SCOPED_TRACE(warm);
      auto storage = std::make_shared<ChunkReadStorage>();
      auto options = UncachedChunkOptions();
      options.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
      ASSERT_EQ(0, storage->init(options));
      ASSERT_EQ(0, storage->open(index_path_, false));
      IVFSearcher searcher;
      ASSERT_EQ(0, searcher.init(Params()));
      ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
      auto context = searcher.create_context();
      ASSERT_TRUE(context);
      context->set_topk(1);
      if (warm) {
        ASSERT_EQ(0, searcher.search_bf_impl(query.data(), meta, 2, context));
        context->reset();
        context->set_topk(1);
      }
      // Give both scans the same payload budget, counting retained buffers.
      const size_t available =
          pool.available() + storage->stats().workspace_bytes;
      ASSERT_GT(available, room);
      MemoryReservation pressure;
      pressure.add(available - room);
      ASSERT_EQ(0, searcher.search_bf_impl(query.data(), meta, context));
      ASSERT_EQ(1u, context->result().size());
      EXPECT_EQ(count - 1, context->result().front().key());
      EXPECT_FLOAT_EQ(0.f, context->result().front().score());
    }
  };
  // The idle three-page stream must yield to a one-page metadata read.
  ASSERT_NO_FATAL_FAILURE(check(page, 96, 3 * page + 3 * page / 4));
  // A ten-block batch needs a cross-page key copy. Test both a stream
  // that can shrink and one already backed by a single page.
  const uint32_t count = page / sizeof(uint64_t) + 321;
  ASSERT_NO_FATAL_FAILURE(check(page / 4, count, 4 * page + 2048));
  ASSERT_NO_FATAL_FAILURE(check(page / 16, count, 2 * page + 2048));
}

TEST_F(IVFSearcherTest, FailedBatchReleasesResultSlotsForSingleQueryRetry) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 16;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 2));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(Params()));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_TRUE(context);
  context->set_topk(1);

  // The result slots fit, but allocating the per-query stats must fail.
  constexpr uint32_t count = 4096;
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(count * dimension_, 0.0f);
  const size_t room = BudgetedAllocator<IndexDocumentList>::charge_bytes(count);
  ASSERT_GT(pool.available(), room);
  MemoryReservation pressure;
  pressure.add(pool.available() - room);
  EXPECT_EQ(IndexError_NoMemory,
            searcher.search_impl(queries.data(), meta, count, context));
  EXPECT_GE(pool.available(), room);
  EXPECT_TRUE(context->result().empty());
  EXPECT_TRUE(context->result(count - 1).empty());
  EXPECT_EQ(nullptr, context->mutable_result(0));

  // Retry without releasing the pressure or replacing the context.
  ASSERT_EQ(0, searcher.search_impl(queries.data(), meta, context));
  ASSERT_EQ(1u, context->result().size());
  EXPECT_EQ(0u, context->result()[0].key());
}

TEST_F(IVFSearcherTest, BatchReleasesReformerForSingleQuery) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  dimension_ = 4096;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  params_.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 32));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(Params()));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_TRUE(context);
  context->set_topk(1);

  // A 256 KiB posting block fits alongside one query but not the 160 KiB
  // transform buffer for all ten queries.
  constexpr uint32_t count = 10;
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(count * dimension_, 0.f);
  constexpr size_t room = 384UL << 10;
  const size_t available = pool.available();
  ASSERT_GT(available, room);

  // Tighten the budget after a successful batch, including its workspace
  // in the limit. The first single query should fit without a retry.
  ASSERT_EQ(0, searcher.search_bf_impl(queries.data(), meta, count, context));
  {
    MemoryReservation pressure;
    pressure.add(available - room);
    ASSERT_EQ(0, searcher.search_bf_impl(queries.data(), meta, context));
    ASSERT_EQ(1u, context->result().size());
    EXPECT_EQ(0u, context->result()[0].key());
  }

  ASSERT_EQ(0, searcher.search_bf_impl(queries.data(), meta, count, context));
  const size_t before_reset = pool.available();
  context->reset();
  EXPECT_GE(pool.available(), before_reset + count * meta.element_size());
  context->set_topk(1);

  // A failed batch must also release its workspace for a smaller retry.
  MemoryReservation pressure;
  pressure.add(pool.available() - room);
  EXPECT_EQ(IndexError_NoMemory,
            searcher.search_bf_impl(queries.data(), meta, count, context));
  EXPECT_TRUE(context->result().empty());
  ASSERT_EQ(0, searcher.search_bf_impl(queries.data(), meta, context));
  ASSERT_EQ(1u, context->result().size());
  EXPECT_EQ(0u, context->result()[0].key());
}

TEST_F(IVFSearcherTest, ChunkCentroidKeysNeedOnlyTheSelectedRange) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // A small shard can use a shared trainer with many empty lists.
  const size_t key_bytes =
      std::max<size_t>(128UL << 10, 4 * pool.page_buffer_size());
  const size_t lists = key_bytes / sizeof(uint64_t);
  std::vector<float> values(lists);
  std::iota(values.begin(), values.end(), 0.f);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, std::to_string(lists));
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  prepare_index_holder(0, 32);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(index_meta_, values)));
  ASSERT_EQ(0, builder.build(threads_, holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(index_path_));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = std::make_shared<ChunkReadStorage>();
  Params options;
  options.set(CHUNK_READ_STORAGE_DIRECT_IO, false);
  ASSERT_EQ(0, storage->init(options));
  ASSERT_EQ(0, storage->open(index_path_, false));
  Params params, flat;
  flat.set(PARAM_FLAT_READ_BLOCK_SIZE, 16384U);
  params.set(PARAM_IVF_SEARCHER_OPTIMIZER_PARAMS, flat);
  params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(params));
  // Each feature window fits, but the full centroid key column does not.
  const size_t room = key_bytes * 3 / 4;
  ASSERT_GT(pool.available(), room);
  MemoryReservation pressure;
  pressure.add(pool.available() - room);
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_TRUE(context);
  context->set_topk(1);
  std::vector<float> query(dimension_, 17.f);
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_EQ(0, searcher.search_impl(query.data(), meta, context));
  ASSERT_EQ(1u, context->result().size());
  EXPECT_EQ(17u, context->result().front().key());
}

TEST_F(IVFSearcherTest, CentroidCandidatesRespectProbeBudgetAndRetry) {
  check_centroid_budget(false);
}

TEST_F(IVFSearcherTest, NestedCentroidsRespectProbeBudgetAndRetry) {
  check_centroid_budget(true);
}

void IVFSearcherTest::check_centroid_budget(bool nested) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr uint32_t lists = 1024;
  dimension_ = 8;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_ROW);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, std::to_string(lists));
  if (nested) {
    params_.set(PARAM_IVF_BUILDER_OPTIMIZER_CLASS, std::string("IVFBuilder"));
    Params centroid_params;
    centroid_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
    params_.set(PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, centroid_params);
  }
  prepare_index_holder(0, lists);
  std::vector<float> values(lists);
  std::iota(values.begin(), values.end(), 0.f);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(index_meta_, params_));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(index_meta_, values)));
  ASSERT_EQ(0, builder.build(threads_, holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(index_path_));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  ASSERT_EQ(0, searcher.init(params));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_TRUE(context);
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(2 * dimension_, 0.f);
  auto search = [&](uint32_t probes, uint32_t count) {
    params.set(PARAM_IVF_SEARCHER_NPROBE, probes);
    context->set_topk(1);
    EXPECT_EQ(0, context->update(params));
    return searcher.search_impl(queries.data(), meta, count, context);
  };
  // Warm up the read workspaces. Only the centroid heap scales with nprobe.
  ASSERT_EQ(0, search(1, 2));
  context->reset();
  // Repeating a batch must not accumulate charges for Flat's selectors.
  const size_t idle = pool.external_used();
  ASSERT_EQ(0, search(1, 2));
  context->reset();
  EXPECT_EQ(idle, pool.external_used());
  const size_t room = lists * sizeof(IndexDocument) / 2;
  ASSERT_GT(pool.available(), room);
  {
    MemoryReservation pressure;
    pressure.add(pool.available() - room);
    EXPECT_EQ(IndexError_NoMemory, search(lists, 1));
    EXPECT_TRUE(context->result().empty());
    EXPECT_EQ(
        nullptr,
        static_cast<IVFSearcherContext &>(*context).centroid_searcher_ctx());
    EXPECT_EQ(IndexError_NoMemory, search(lists / 2, 2));
    EXPECT_TRUE(context->result().empty());
    ASSERT_EQ(0, search(1, 1));
  }
  // Admit the heaps but leave too little for Flat's selectors or the
  // nested IVF's result lists. A smaller batch must still be able to retry.
  context->reset();
  {
    const size_t heap_room = lists * sizeof(IndexDocument) + 12 * 1024;
    ASSERT_GT(pool.available(), heap_room);
    MemoryReservation pressure;
    pressure.add(pool.available() - heap_room);
    EXPECT_EQ(IndexError_NoMemory, search(lists / 2, 2));
    EXPECT_TRUE(context->result().empty());
    ASSERT_EQ(0, search(1, 2));
  }
  ASSERT_EQ(0, search(lists / 2, 2));
  ASSERT_EQ(1u, context->result(1).size());
  ASSERT_EQ(0, search(lists, 1));
  ASSERT_EQ(1u, context->result().size());
  EXPECT_EQ(0u, context->result().front().key());
  const auto before_reset = pool.available();
  context->reset();
  EXPECT_GE(pool.available(), before_reset + lists * sizeof(IndexDocument));
}

TEST_F(IVFSearcherTest, FlatCentroidContextFollowsQueryBudget) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 16;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 32));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  Params params;
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(params));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  auto *ivf = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(nullptr, ivf);
  EXPECT_EQ(nullptr, ivf->centroid_searcher_ctx());
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> query(dimension_, 0.f);
  context->set_topk(1);
  ASSERT_EQ(0, searcher.search_impl(query.data(), meta, context));
  ASSERT_NE(nullptr, ivf->centroid_searcher_ctx());
  // Even without the selector, the 32x32 scores and 512 keys need 8 KiB.
  constexpr size_t bytes = 32 * 32 * sizeof(float) + 512 * sizeof(uint64_t);
  const auto active = pool.external_used();
  context->reset();
  EXPECT_EQ(nullptr, ivf->centroid_searcher_ctx());
  EXPECT_GE(active, pool.external_used() + bytes);

  context->set_topk(1);
  {
    // Reclaim the warm read workspace first. The fixed Flat arrays must
    // fail admission before issuing any centroid or posting reads.
    auto &queue = BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
    const auto before = storage->stats().io_calls;
    MemoryReservation pressure;
    ASSERT_GT(pool.available(), bytes);
    pressure.add(pool.available() - (bytes - 1));
    const auto held = pool.external_used();
    EXPECT_EQ(IndexError_NoMemory,
              searcher.search_impl(query.data(), meta, context));
    EXPECT_EQ(before, storage->stats().io_calls);
    EXPECT_EQ(held, pool.external_used());
    EXPECT_TRUE(context->result().empty());
    EXPECT_EQ(nullptr, ivf->centroid_searcher_ctx());
  }
  ASSERT_EQ(0, searcher.search_bf_impl(query.data(), meta, context));
  EXPECT_EQ(nullptr, ivf->centroid_searcher_ctx());
  ASSERT_EQ(0, searcher.search_impl(query.data(), meta, context));
  ASSERT_EQ(1u, context->result().size());
  EXPECT_EQ(0u, context->result()[0].key());
}

TEST_F(IVFSearcherTest, QueryReclaimsIdlePostingsAndRetriesAfterExhaustion) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr uint32_t rows = 8192;
  constexpr size_t heap_bytes = size_t{rows} * sizeof(IndexDocument);
  dimension_ = 96;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, rows));
  auto storage = std::make_shared<ChunkReadStorage>();
  Params options;
  options.set(CHUNK_READ_STORAGE_ADAPTIVE, true);
  ASSERT_EQ(0, storage->init(options));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFStreamer streamer;
  Params params;
  params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1U);
  ASSERT_EQ(0, streamer.init(index_meta_, params));
  ASSERT_EQ(0, streamer.open(storage));
  auto context = streamer.create_context();
  ASSERT_TRUE(context);
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> query(dimension_, 0.0f);
  auto search = [&](uint32_t k) {
    context->set_topk(k);
    return streamer.search_impl(query.data(), meta, context);
  };
  auto check_results = [&] {
    const auto &docs = context->result();
    ASSERT_EQ(rows, docs.size());
    for (size_t i = 0; i < rows; ++i) ASSERT_EQ(i, docs[i].key());
  };

  // Leave too little for the heap, then enough for the heap but not the
  // result list. In both cases a completed scan has left the posting idle.
  for (size_t room : {heap_bytes * 3 / 4, heap_bytes * 7 / 4}) {
    SCOPED_TRACE(room);
    ASSERT_EQ(0, search(1));
    context->reset();
    const auto warm = storage->stats();
    ASSERT_GT(warm.cache_bytes + room, 2 * heap_bytes);
    ASSERT_GT(pool.available(), room);
    MemoryReservation pressure;
    pressure.add(pool.available() - room);
    const int status = search(rows);
    EXPECT_EQ(0, status);
    EXPECT_GT(storage->stats().trims, warm.trims);
    if (status == 0) {
      ASSERT_NO_FATAL_FAILURE(check_results());
    }
    context->reset();
  }

  // Even evicting the entire cache cannot fit one heap. Release the
  // non-evictable charge and retry the same query on the same context.
  {
    MemoryReservation pressure;
    ASSERT_GT(pool.available(), heap_bytes / 2);
    pressure.add(pool.available() + storage->stats().cache_bytes -
                 heap_bytes / 2);
    EXPECT_EQ(IndexError_NoMemory, search(rows));
    EXPECT_TRUE(context->result().empty());
  }
  ASSERT_EQ(0, search(rows));
  ASSERT_NO_FATAL_FAILURE(check_results());
}

TEST_F(IVFSearcherTest, QueryBindingAndBatchCopiesReclaimIdleScratch) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  dimension_ = 1024;
  index_meta_.set_meta(IndexMeta::DT_FP32, dimension_);
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 2));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(Params()));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_TRUE(context);
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(2 * dimension_, 0.0f);
  std::fill(queries.begin() + dimension_, queries.end(), 1.0f);
  context->set_topk(1);
  for (uint32_t count : {1u, 2u}) {
    SCOPED_TRACE(count);
    auto search = [&] {
      return searcher.search_bf_impl(queries.data(), meta, count, context);
    };
    ASSERT_EQ(0, search());
    context->reset();
    context->set_topk(1);

    // Leave a real, unpinned scratch allocation on the eviction queue.
    ReusableReadScratch scratch;
    constexpr size_t bytes = ReusableReadScratch::kMaxBytes;
    std::weak_ptr<BudgetedAlignedBuffer> idle;
    scratch.acquire(bytes, 64, /*deep_copy=*/false, [&] {
      auto buffer = std::make_shared<BudgetedAlignedBuffer>(bytes, 64);
      idle = buffer;
      return IndexStorage::MemoryBlock::MakeSharedView(buffer->data(), buffer);
    });
    ASSERT_FALSE(idle.expired());
    // The single query must reclaim to bind its distance handle. In the
    // batch the first binding fits, but copying that handle does not.
    const size_t room = meta.element_size() * (count == 1 ? 3 : 7) / 4;
    ASSERT_GT(pool.available(), room);
    MemoryReservation pressure;
    pressure.add(pool.available() - room);
    const int status = search();
    EXPECT_EQ(0, status);
    EXPECT_TRUE(idle.expired());
    if (status == 0) {
      for (uint32_t q = 0; q < count; ++q) {
        ASSERT_EQ(1u, context->result(q).size());
        EXPECT_EQ(q, context->result(q).front().key());
      }
    }
  }
}

void IVFSearcherTest::check_uncached_search(IndexMeta::MajorOrder order,
                                            size_t workspaces) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  // Cross the ten-block batch boundary and include a partial tail.
  static constexpr uint32_t last = 320;
  ASSERT_NO_FATAL_FAILURE(build_single_list(order, last + 1));
  const auto before = pool.used();
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions(workspaces)));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1U);
  ASSERT_EQ(0, searcher.init(search_params));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));

  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> queries(2 * dimension_, float(last));
  std::fill(queries.begin() + dimension_, queries.end(), 0.0f);
  auto context = searcher.create_context();
  ASSERT_NE(nullptr, context);
  context->set_topk(1);
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    context->reset_filter();
    if (mode == 1) context->set_filter([](uint64_t id) { return id == last; });
    const size_t n = mode == 2 ? 2 : 1;
    ASSERT_EQ(0, searcher.search_impl(queries.data(), meta, n, context));
    for (size_t q = 0; q < n; ++q) {
      const auto &result = context->result(q);
      ASSERT_EQ(1u, result.size());
      const uint64_t expected = q == 1 ? 0 : (mode == 1 ? last - 1 : last);
      EXPECT_EQ(expected, result.front().key());
      EXPECT_FLOAT_EQ(mode == 1 ? float(dimension_) : 0.0f,
                      result.front().score());
    }
  }
  EXPECT_EQ(0u, storage->stats().workspace_waits);
  EXPECT_EQ(0u, storage->stats().cache_bytes);
  context.reset();
  ASSERT_EQ(0, searcher.unload());
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(before, pool.used());
}

TEST_F(IVFSearcherTest, ConcurrentSearchStreamsWhenPostingWorkspaceIsBusy) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  // A partial last block must still be scored by the competing scan.
  static constexpr uint32_t last = 320;
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, last + 1));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFStreamer streamer;
  Params params;
  params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1U);
  ASSERT_EQ(0, streamer.init(index_meta_, params));
  ASSERT_EQ(0, streamer.open(storage));
  auto holder = streamer.create_context();
  auto contender = streamer.create_context();
  ASSERT_TRUE(holder);
  ASSERT_TRUE(contender);
  holder->set_topk(1);
  contender->set_topk(1);
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> first(dimension_, 0.0f), tail(dimension_, float(last));
  bool started = false;
  holder->set_filter([&](uint64_t) {
    if (!started) {
      started = true;
      // The filter runs with the only posting slot held. Wait for the
      // other query to finish before allowing that slot to be released.
      const auto before = storage->stats();
      auto search = std::async(std::launch::async, [&] {
        return streamer.search_impl(tail.data(), meta, 1, contender);
      });
      EXPECT_EQ(0, search.get());
      EXPECT_GT(storage->stats().workspace_waits, before.workspace_waits);
      EXPECT_EQ(before.workspace_bytes, storage->stats().workspace_bytes);
    }
    return false;
  });
  ASSERT_EQ(0, streamer.search_impl(first.data(), meta, 1, holder));
  ASSERT_TRUE(started);
  ASSERT_EQ(1u, holder->result(0).size());
  EXPECT_EQ(0u, holder->result(0).front().key());
  ASSERT_EQ(1u, contender->result(0).size());
  EXPECT_EQ(last, contender->result(0).front().key());
  EXPECT_FLOAT_EQ(0.0f, contender->result(0).front().score());
}

TEST_F(IVFSearcherTest, UncachedCentroidKeysReleaseOnlyWorkspace) {
  check_uncached_search(IndexMeta::MO_ROW, 1);
}

TEST_F(IVFSearcherTest, UncachedListMetadataReleasesWorkspaceBeforeScan) {
  check_uncached_search(IndexMeta::MO_ROW, 2);
}

TEST_F(IVFSearcherTest, UncachedColumnScanReleasesKeysAndPreviousBatch) {
  check_uncached_search(IndexMeta::MO_COLUMN, 1);
}

TEST_F(IVFSearcherTest, ColumnPointReadReturnsNoMemoryAndRetries) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_COLUMN, 32));
  auto storage = IndexFactory::CreateStorage("BufferReadStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  auto streamer = IndexFactory::CreateStreamer("IVFStreamer");
  ASSERT_TRUE(streamer);
  ASSERT_EQ(0, streamer->init(index_meta_, Params()));
  ASSERT_EQ(0, streamer->open(storage));

  // Keep lookup pages resident but reclaim all idle pages before filling the
  // pool. The first column read must allocate space to gather its row.
  std::vector<IndexStorage::MemoryBlock> pins;
  for (const auto &id :
       {IVF_MAPPING_SEG_ID, IVF_KEYS_SEG_ID, IVF_OFFSETS_SEG_ID}) {
    auto segment = storage->get(id);
    ASSERT_TRUE(segment);
    ASSERT_EQ(1u, segment->read(0, pins.emplace_back(), 1));
  }
  IndexStorage::MemoryBlock block;
  {
    auto &queue = BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i) queue.reclaim_for_allocation(pool.capacity());
    MemoryReservation pressure;
    pressure.add(pool.available());
    EXPECT_EQ(IndexError_NoMemory, streamer->get_vector_by_id(7, block));
  }
  ASSERT_EQ(0, streamer->get_vector_by_id(7, block));
  ASSERT_NE(nullptr, block.data());
  EXPECT_FLOAT_EQ(7.0f, *static_cast<const float *>(block.data()));
}

TEST_F(IVFSearcherTest, UncachedPointReadsReuseOutputBlock) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_NO_FATAL_FAILURE(build_single_list(IndexMeta::MO_ROW, 65));
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(index_path_, false));
  IVFEntity entity;
  ASSERT_EQ(0, entity.load(storage));
  const auto id = entity.key_to_id(31);
  ASSERT_LT(id, entity.vector_count());
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, entity.get_vector_by_key(7, block));
  EXPECT_EQ(0, entity.get_vector_by_key(31, block));
  ASSERT_NE(nullptr, block.data());
  EXPECT_FLOAT_EQ(31.0f, *static_cast<const float *>(block.data()));
  EXPECT_EQ(0, entity.get_vector(id, block));
  size_t count = 0;
  EXPECT_NE(nullptr, entity.read_block(0, 0, &count, block));
  EXPECT_EQ(entity.block_vector_count(), count);
  block.reset();
  EXPECT_NE(nullptr, entity.read_block(0, 64 / entity.block_vector_count(),
                                       &count, block));
  EXPECT_EQ(1u, count);
  EXPECT_EQ(0u, storage->stats().workspace_waits);

  // A retained result must not prevent a second point read. Exhausting
  // the actual budget must still fail without invalidating either result.
  block.reset();
  ASSERT_EQ(0, entity.get_vector_by_key(31, block));
  IndexStorage::MemoryBlock other;
  ASSERT_EQ(0, entity.get_vector_by_key(7, other));
  EXPECT_FLOAT_EQ(7.0f, *static_cast<const float *>(other.data()));
  IndexStorage::MemoryBlock third;
  {
    const auto remaining = pool.available();
    ASSERT_TRUE(pool.try_charge_external(remaining));
    auto refund = ScopeGuard::Make([&] { pool.release_external(remaining); });
    EXPECT_EQ(IndexError_NoMemory, entity.get_vector_by_key(13, third));
  }
  ASSERT_EQ(0, entity.get_vector_by_key(13, third));
  EXPECT_FLOAT_EQ(13.0f, *static_cast<const float *>(third.data()));
  EXPECT_FLOAT_EQ(31.0f, *static_cast<const float *>(block.data()));
  EXPECT_FLOAT_EQ(7.0f, *static_cast<const float *>(other.data()));
  EXPECT_EQ(0u, storage->stats().workspace_waits);
}

TEST_F(IVFSearcherTest, TestInit) {
  IVFSearcher searcher;
  int ret = searcher.init(params_);
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, LegacyQuantizerDescriptorDoesNotSelectTurboFormat) {
  for (auto order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(order);
    index_meta_.set_major_order(order);
    index_meta_.set_quantizer("Fp32Quantizer", 0, Params());
    params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
    prepare_index_holder(0, 33);
    IVFBuilder builder;
    // The legacy overload preserves quantizer metadata but does not encode
    // postings with Turbo or write a Turbo quantizer segment.
    ASSERT_EQ(0, builder.init(index_meta_, params_));
    auto centroid_meta = index_meta_;
    centroid_meta.set_quantizer("", 0, Params());
    ASSERT_EQ(
        0, builder.train(CreateFixedCentroidTrainer(centroid_meta, {16.0f})));
    ASSERT_EQ(0, builder.build(threads_, holder_));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(index_path_));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());

    for (const char *storage_name :
         {"FileReadStorage", "MMapFileReadStorage", "BufferReadStorage"}) {
      SCOPED_TRACE(storage_name);
      auto storage = IndexFactory::CreateStorage(storage_name);
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(index_path_, false));
      EXPECT_FALSE(storage->has(IVF_TURBO_QUANTIZER_SEG_ID));
      IVFEntity entity;
      ASSERT_EQ(0, entity.load(storage));
      EXPECT_EQ("Fp32Quantizer", entity.meta().quantizer_name());
      EXPECT_FALSE(
          entity.meta().attributes().has(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE));
      EXPECT_EQ(nullptr, entity.quantizer());
      Params search_params;
      search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
      search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
      const std::vector<float> query(dimension_, 32.0f);
      const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension_);
      auto check_search = [&](auto *searcher) {
        EXPECT_EQ(nullptr, searcher->quantizer());
        auto context = searcher->create_context();
        ASSERT_NE(nullptr, context);
        context->set_topk(3);
        for (bool brute_force : {false, true}) {
          ASSERT_EQ(0,
                    brute_force
                        ? searcher->search_bf_impl(query.data(), qmeta, context)
                        : searcher->search_impl(query.data(), qmeta, context));
          const auto &result = context->result(0);
          ASSERT_EQ(3U, result.size());
          for (size_t i = 0; i < result.size(); ++i) {
            EXPECT_EQ(32U - i, result[i].key());
            EXPECT_FLOAT_EQ(static_cast<float>(i * i * dimension_),
                            result[i].score());
          }
        }
        CheckKeyedBruteForce(searcher, query.data(), qmeta,
                             {{30, 2, 31, 9999, kInvalidKey}});
      };
      IVFSearcher searcher;
      ASSERT_EQ(0, searcher.init(search_params));
      ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
      check_search(&searcher);
      ASSERT_EQ(0, searcher.unload());
      IVFStreamer streamer;
      ASSERT_EQ(0, streamer.init(index_meta_, search_params));
      ASSERT_EQ(0, streamer.open(storage));
      check_search(&streamer);
      ASSERT_EQ(0, streamer.close());
    }
  }
}

TEST_F(IVFSearcherTest, TestSimple) {
  IVFBuilder builder;
  //    index_meta_.set_major_order(IndexMeta::MO_ROW);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 33);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)33, builder.stats().built_count());
  EXPECT_EQ((size_t)33, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(32.0f);
  }

  size_t qnum = 33;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf search
  {
    size_t topk = 33;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      ASSERT_EQ((uint64_t)32 - i, result[i].key());
      ASSERT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf search
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 33;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)32 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn search
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestSimpleCosine) {
  IVFBuilder builder;
  //    index_meta_.set_major_order(IndexMeta::MO_ROW);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  Params converter_params;
  auto converter = IndexFactory::CreateConverter("CosineNormalizeConverter");
  ASSERT_TRUE(converter != nullptr);
  auto original_index_meta = index_meta_;
  original_index_meta.set_metric("Cosine", 0, Params());
  EXPECT_EQ(0, converter->init(original_index_meta, converter_params));
  IndexMeta index_meta = converter->meta();
  auto reformer = IndexFactory::CreateReformer(index_meta.reformer_name());
  ASSERT_TRUE(reformer != nullptr);
  ASSERT_EQ(0, reformer->init(index_meta.reformer_params()));

  int ret = builder.init(index_meta, params_);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 33);
  converter->transform(holder_);
  auto holder = converter->result();

  EXPECT_EQ(0, builder.train(threads_, holder));
  EXPECT_EQ(0, builder.build(threads_, holder));
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  EXPECT_EQ(0, dumper->create(index_path_));

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)33, builder.stats().built_count());
  EXPECT_EQ((size_t)33, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(32.0f + i);
  }

  size_t qnum = 33;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }
  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf search
  {
    size_t topk = 33;
    context->set_topk(topk);

    std::string new_vec;
    IndexQueryMeta new_meta;
    ASSERT_EQ(0, reformer->convert(query.data(), qmeta, &new_vec, &new_meta));

    ret = searcher.search_bf_impl(new_vec.data(), new_meta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < 1; ++i) {
      // ASSERT_EQ(29, result[i].key());
      EXPECT_NEAR(0, result[i].score(), 1e-2);
    }
  }
  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithBuildMemory) {
  IVFBuilder builder;
  //    index_meta_.set_major_order(IndexMeta::MO_ROW);
  //    params_.set("proxima.hc.builder.thread_count", 1);
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back((total - 1) * 1.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf search
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      ASSERT_EQ((uint64_t)(total - 1) - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf search
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithFilter) {
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);
  context->set_filter([](uint64_t key) {
    if (key > 0) {
      return true;
    }
    return false;
  });
  // single bf serch
  {
    size_t topk = 1000;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)1, result.size());
    for (size_t i = 0; i < 1; ++i) {
      EXPECT_EQ((uint64_t)0, result[i].key());
      EXPECT_FLOAT_EQ((float)999 * 999 * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)1, result.size());
      EXPECT_EQ((uint64_t)0, result[0].key());
      EXPECT_FLOAT_EQ((float)q * q * dimension_, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)1, result.size());
    for (size_t i = 0; i < 1; ++i) {
      EXPECT_EQ((uint64_t)0, result[i].key());
      EXPECT_FLOAT_EQ((float)999 * 999 * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)1, result.size());
      EXPECT_EQ((uint64_t)0, result[0].key());
      EXPECT_FLOAT_EQ((float)q * q * dimension_, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

///////////////////////////  row major ////////////////////////////////
TEST_F(IVFSearcherTest, TestRowMajorFloatWithBuildMemory) {
  index_meta_.set_major_order(IndexMeta::MO_ROW);
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = 1000;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestRowMajorFloatWithFilter) {
  index_meta_.set_major_order(IndexMeta::MO_ROW);
  IVFBuilder builder;
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);
  context->set_filter([](uint64_t key) {
    if (key > 0) {
      return true;
    }
    return false;
  });
  // single bf serch
  {
    size_t topk = 1000;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)1, result.size());
    for (size_t i = 0; i < 1; ++i) {
      EXPECT_EQ((uint64_t)0, result[i].key());
      EXPECT_FLOAT_EQ((float)999 * 999 * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)1, result.size());
      EXPECT_EQ((uint64_t)0, result[0].key());
      EXPECT_FLOAT_EQ((float)q * q * dimension_, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)1, result.size());
    for (size_t i = 0; i < 1; ++i) {
      EXPECT_EQ((uint64_t)0, result[i].key());
      EXPECT_FLOAT_EQ((float)999 * 999 * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)1, result.size());
      EXPECT_EQ((uint64_t)0, result[0].key());
      EXPECT_FLOAT_EQ((float)q * q * dimension_, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestRowMajorFloatWith1LevelAndBuildMemory) {
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "10");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_ROW);

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 3;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWith1LevelAndBuildMemory) {
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "10");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_COLUMN);

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);
  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 3;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorInt8WithBuildMemory) {
  IVFBuilder builder;
  dimension_ = 12;
  index_meta_.set_meta(IndexMeta::DataType::DT_INT8, dimension_);
  index_meta_.set_metric("SquaredEuclidean", 0, Params());
  index_meta_.set_major_order(IndexMeta::MO_COLUMN);

  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  size_t fnum = 128;
  prepare_int8_index_holder(0, fnum);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)fnum, builder.stats().built_count());
  EXPECT_EQ((size_t)fnum, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<int8_t> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(127);
  }

  size_t qnum = 63;
  std::vector<int8_t> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_INT8, dimension_);

  // single bf serch
  {
    size_t topk = 128;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)127 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)127 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestRowMajorInt8WithBuildMemory) {
  IVFBuilder builder;
  dimension_ = 12;
  index_meta_.set_meta(IndexMeta::DataType::DT_INT8, dimension_);
  index_meta_.set_metric("SquaredEuclidean", 0, Params());
  index_meta_.set_major_order(IndexMeta::MO_ROW);

  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  size_t fnum = 128;
  prepare_int8_index_holder(0, fnum);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());
  EXPECT_EQ((size_t)fnum, builder.stats().built_count());
  EXPECT_EQ((size_t)fnum, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<int8_t> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(127);
  }

  size_t qnum = 63;
  std::vector<int8_t> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_INT8, dimension_);

  // single bf serch
  {
    size_t topk = 128;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)127 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)127 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestSearchWithEmptyCentroid) {
  IVFBuilder builder;
  Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "3*3");
  params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster*KmeansCluster");

  dimension_ = 256;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_ROW);

  int ret = builder.init(index_meta_, params);
  EXPECT_EQ(0, ret);
  size_t doc_cnt = 10;

  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  for (size_t i = 0; i < doc_cnt; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = i % 5;
    }
    holder->emplace(i, vec);
  }
  holder_.reset(holder);

  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");

  std::string path = "searcher_empty_centroid.index";
  ret = dumper->create(path);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ(0, ret);
  EXPECT_EQ((size_t)10, builder.stats().built_count());
  EXPECT_EQ((size_t)10, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  dumper->close();

  IVFSearcher searcher;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(path, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(999.0f);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    auto key1 = result[0].key();
    EXPECT_TRUE(key1 == 4ul || key1 == 9ul);
  }

  // single knn search
  {
    size_t topk = 3;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    auto key1 = result[0].key();
    auto key2 = result[1].key();
    auto key3 = result[2].key();
    EXPECT_TRUE(key1 == 4ul || key1 == 9ul);
    EXPECT_TRUE(key2 == 4ul || key2 == 9ul);
    EXPECT_TRUE(key3 == 3ul || key3 == 8ul);
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFp16WithBuildMemory) {
  const float epsilon = 1e-2;
  dimension_ = 8;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_COLUMN);

  prepare_fp16_index_holder(0, 1000);
  IVFBuilder builder;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP16, dimension_);
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(-0.1f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_ * 0.01);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta1(IndexMeta::DataType::DT_FP32, dimension_);

  std::string query_buf;
  query_buf.resize(dimension_ * sizeof(uint16_t));
  std::string query1_buf;
  query1_buf.resize(dimension_ * sizeof(uint16_t) * qnum);

  IndexReformer::Pointer reformer =
      IndexFactory::CreateReformer("HalfFloatReformer");
  IndexQueryMeta qmeta;
  reformer->transform(query.data(), qmeta1, &query_buf, &qmeta);
  reformer->transform(query1.data(), qmeta1, qnum, &query1_buf, &qmeta);
  // single bf serch
  {
    size_t topk = 1000;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query_buf.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1_buf.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query_buf.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1_buf.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestRowMajorFp16WithBuildMemory) {
  const float epsilon = 1e-2;
  dimension_ = 8;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);
  index_meta_.set_major_order(IndexMeta::MO_ROW);

  prepare_fp16_index_holder(0, 1000);
  IVFBuilder builder;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP16, dimension_);
  int ret = builder.init(index_meta_, params_);
  ASSERT_EQ(0, ret);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  ASSERT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  ASSERT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)1000, builder.stats().built_count());
  EXPECT_EQ((size_t)1000, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  ASSERT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  ASSERT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  ASSERT_EQ(0, ret);

  // A distance-only helper must leave legacy providers in the FP16 domain.
  auto check_provider = [&](const IndexProvider::Pointer &provider) {
    ASSERT_NE(nullptr, provider);
    ASSERT_EQ(IndexMeta::DT_FP16, provider->data_type());
    ASSERT_EQ(dimension_, provider->dimension());
    ASSERT_EQ(dimension_ * sizeof(Float16), provider->element_size());
    ASSERT_EQ(1000u, provider->count());
    for (size_t key = 0; key < provider->count(); ++key) {
      std::vector<Float16> expected(dimension_, Float16(0.01f * key));
      const void *data = provider->get_vector(key);
      ASSERT_NE(nullptr, data);
      EXPECT_EQ(0, std::memcmp(expected.data(), data, provider->element_size()))
          << "key=" << key;
    }
    auto iter = provider->create_iterator();
    ASSERT_NE(nullptr, iter);
    size_t count = 0;
    for (; iter->is_valid(); iter->next(), ++count) {
      std::vector<Float16> expected(dimension_, Float16(0.01f * iter->key()));
      ASSERT_NE(nullptr, iter->data());
      EXPECT_EQ(0, std::memcmp(expected.data(), iter->data(),
                               provider->element_size()))
          << "key=" << iter->key();
    }
    EXPECT_EQ(provider->count(), count);
  };
  check_provider(searcher.create_provider());

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(-0.1f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_ * 0.01);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta1(IndexMeta::DataType::DT_FP32, dimension_);

  std::string query_buf;
  query_buf.resize(dimension_ * sizeof(uint16_t));
  std::string query1_buf;
  query1_buf.resize(dimension_ * sizeof(uint16_t) * qnum);

  IndexReformer::Pointer reformer =
      IndexFactory::CreateReformer("HalfFloatReformer");
  IndexQueryMeta qmeta;
  reformer->transform(query.data(), qmeta1, &query_buf, &qmeta);
  reformer->transform(query1.data(), qmeta1, qnum, &query1_buf, &qmeta);
  // single bf serch
  {
    size_t topk = 1000;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query_buf.data(), qmeta, context);
    ASSERT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    ASSERT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1_buf.data(), qmeta, qnum, context);
    ASSERT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      ASSERT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query_buf.data(), qmeta, context);
    ASSERT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    ASSERT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1_buf.data(), qmeta, qnum, context);
    ASSERT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      ASSERT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  IVFStreamer streamer;
  ASSERT_EQ(0, streamer.init(index_meta_, params));
  ASSERT_EQ(0, streamer.open(container));
  check_provider(streamer.create_provider());
  auto streamer_context = streamer.create_context();
  ASSERT_NE(nullptr, streamer_context);
  streamer_context->set_topk(1);
  for (bool brute_force : {false, true}) {
    SCOPED_TRACE(brute_force);
    ret = brute_force ? streamer.search_bf_impl(query1_buf.data(), qmeta, qnum,
                                                streamer_context)
                      : streamer.search_impl(query1_buf.data(), qmeta, qnum,
                                             streamer_context);
    ASSERT_EQ(0, ret);
    for (size_t q = 0; q < qnum; ++q) {
      const auto &result = streamer_context->result(q);
      ASSERT_EQ(1u, result.size());
      EXPECT_EQ(q, result[0].key());
      EXPECT_FLOAT_EQ(0.0f, result[0].score());
    }
  }
  ASSERT_EQ(0, streamer.close());

  ret = searcher.unload();
  ASSERT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithHnswGraphType) {
  IVFBuilder builder;
  params_.set("proxima.ivf.builder.graph_type", "hnsw");
  params_.set("proxima.ivf.builder.graph_ef", 200);
  params_.set("proxima.ivf.builder.graph_scan_ratio", 1.0);
  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back((total - 1) * 1.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)(total - 1) - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithSsgGraphType) {
  IVFBuilder builder;
  params_.set("proxima.ivf.builder.graph_type", "ssg");
  params_.set("proxima.ivf.builder.graph_ef", 200);
  params_.set("proxima.ivf.builder.graph_scan_ratio", 1.0);

  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back((total - 1) * 1.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)(total - 1) - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithInt8Converter) {
  IVFBuilder builder;
  auto build_params = params_;
  build_params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "Int8QuantizerConverter");
  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back((total - 1) * 1.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)(total - 1) - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)999 - i, result[i].key());
      EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithFloat16Quantizer) {
  const float epsilon = 1e-2;

  IVFBuilder builder;
  auto build_params = params_;
  build_params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_fp32_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(-0.1f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_ * 0.01);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    context->set_filter([](uint64_t) { return false; });
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestColumnMajorFloatWithConverterAndQuantizer) {
  const float epsilon = 1e-2;
  IVFBuilder builder;
  auto build_params = params_;
  build_params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "Int8QuantizerConverter");
  build_params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_fp32_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(-0.1f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_ * 0.01);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    context->set_filter([](uint64_t) { return false; });
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      ASSERT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      EXPECT_EQ((uint64_t)q, result[0].key());
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, KeyedBruteForceWithEmptyQuantizedCentroids) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const std::vector<std::vector<float>> centroid_layouts{
      {1.0f, -1.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, -1.0f, 0.0f}};
  for (const char *quantizer :
       {"Int8QuantizerConverter", "Int4QuantizerConverter"}) {
    SCOPED_TRACE(quantizer);
    for (auto order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
      SCOPED_TRACE(order);
      for (const auto &centroids : centroid_layouts) {
        SCOPED_TRACE(testing::PrintToString(centroids));
        auto meta = index_meta_;
        meta.set_metric("InnerProduct", 0, Params());
        meta.set_major_order(order);
        IndexCluster::CentroidList centroid_list;
        std::vector<IndexConverter::Pointer> quantizers;
        for (float value : centroids) {
          NumericalVector<float> centroid(dimension_);
          for (size_t d = 0; d < dimension_; ++d) {
            centroid[d] = value;
          }
          IndexCluster::Centroid item;
          item.set_feature(centroid);
          centroid_list.emplace_back(std::move(item));

          auto holder =
              std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(
                  dimension_);
          for (uint64_t i = 0; i < 10; ++i) {
            NumericalVector<float> vector(dimension_);
            for (size_t d = 0; d < dimension_; ++d) {
              vector[d] = value < 0 ? -2.0f * float(i + 1) : float(i + 1);
            }
            holder->emplace((value < 0 ? 110 : 100) + i, vector);
          }
          auto converter = IndexFactory::CreateConverter(quantizer);
          ASSERT_NE(nullptr, converter);
          ASSERT_EQ(0, converter->init(meta, Params()));
          ASSERT_EQ(0, IndexConverter::TrainAndTransform(converter, holder));
          quantizers.emplace_back(std::move(converter));
        }
        IVFCentroidIndex centroid_index;
        ASSERT_EQ(0, centroid_index.init(meta, Params()));
        ASSERT_EQ(0, centroid_index.build(centroid_list));
        auto dumper = IndexFactory::CreateDumper("FileDumper");
        ASSERT_NE(nullptr, dumper);
        ASSERT_EQ(0, dumper->create(index_path_));
        auto posting_meta = quantizers.front()->meta();
        posting_meta.set_major_order(order);
        IVFDumper postings(posting_meta, dumper, centroids.size());
        for (size_t i = 0; i < centroids.size(); ++i) {
          // Write only two lists, leaving leading, interior and trailing gaps.
          if (centroids[i] == 0.0f) {
            continue;
          }
          auto iter = quantizers[i]->result()->create_iterator();
          for (; iter->is_valid(); iter->next()) {
            ASSERT_EQ(
                0, postings.dump_inverted_vector(i, iter->key(), iter->data()));
          }
        }
        ASSERT_EQ(0, postings.dump_inverted_vector_finished());
        ASSERT_EQ(0, postings.dump_quantizer_params(quantizers));
        ASSERT_EQ(0, postings.dump_centroid_index(centroid_index.data(),
                                                  centroid_index.size()));
        ASSERT_EQ(0, IndexHelper::SerializeToDumper(meta, dumper.get()));
        ASSERT_EQ(0, dumper->close());

        for (const char *storage_name :
             {"FileReadStorage", "MMapFileReadStorage", "BufferReadStorage",
              "ChunkReadStorage"}) {
          SCOPED_TRACE(storage_name);
          auto storage = IndexFactory::CreateStorage(storage_name);
          ASSERT_NE(nullptr, storage);
          auto chunk = std::dynamic_pointer_cast<ChunkReadStorage>(storage);
          ASSERT_EQ(0,
                    storage->init(chunk ? UncachedChunkOptions() : Params()));
          ASSERT_EQ(0, storage->open(index_path_, false));
          ASSERT_TRUE(storage->has(IVF_INT8_QUANTIZED_PARAMS_SEG_ID) ||
                      storage->has(IVF_INT4_QUANTIZED_PARAMS_SEG_ID));
          IVFEntity entity;
          ASSERT_EQ(0, entity.load(storage));
          ASSERT_EQ(nullptr, entity.quantizer());
          ASSERT_EQ(centroids.size(), entity.inverted_list_count());
          for (size_t i = 0; i < centroids.size(); ++i) {
            IndexStorage::MemoryBlock meta_block;
            const auto *list = entity.inverted_list_meta(i, meta_block);
            ASSERT_NE(nullptr, list);
            EXPECT_EQ(centroids[i] == 0.0f ? 0u : 10u, list->vector_count);
          }
          // The real Dumper leaves the trailing empty list's offset at zero.
          IndexStorage::MemoryBlock meta_block;
          const auto *last_list =
              entity.inverted_list_meta(centroids.size() - 1, meta_block);
          ASSERT_NE(nullptr, last_list);
          EXPECT_EQ(0u, last_list->id_offset);
          meta_block.reset();

          Params search_params;
          search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
          const std::vector<float> queries(dimension_ * 2, 5.0f);
          const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension_);
          const std::vector<std::vector<uint64_t>> keys{
              {100, 109, 110, 119, 9999, kInvalidKey}, {101, 111}};
          IVFSearcher searcher;
          ASSERT_EQ(0, searcher.init(search_params));
          ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
          CheckKeyedBruteForce(&searcher, queries.data(), qmeta, keys);
          ASSERT_EQ(0, searcher.unload());
          IVFStreamer streamer;
          ASSERT_EQ(0, streamer.init(meta, search_params));
          ASSERT_EQ(0, streamer.open(storage));
          CheckKeyedBruteForce(&streamer, queries.data(), qmeta, keys);
          ASSERT_EQ(0, streamer.close());
          if (chunk) {
            EXPECT_EQ(0u, chunk->stats().workspace_waits);
          }
        }
      }
    }
  }
}

TEST_F(IVFSearcherTest, TestQuantizedPerCentroid) {
  IVFBuilder builder;
  auto build_params = params_;
  auto meta = index_meta_;
  meta.set_metric("InnerProduct", 0, Params());
  build_params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "Int8QuantizerConverter");
  build_params.set(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, true);
  int ret = builder.init(meta, build_params);
  EXPECT_EQ(0, ret);
  int total = 1000;
  prepare_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(500.0f);
  }

  size_t qnum = 63;
  std::vector<float> query1;
  for (size_t i = 1; i <= dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  CheckKeyedBruteForce(&searcher, query.data(), qmeta,
                       {{11, 251, 502, 991, 10000}});

  // single bf serch
  {
    size_t topk = (size_t)total;
    context->set_topk(topk);
    context->set_filter([](uint64_t) { return false; });
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    uint64_t max_rank_error = 0;
    uint64_t total_rank_error = 0;
    for (size_t i = 0; i < topk; ++i) {
      const uint64_t expected_key = (uint64_t)(total - 1) - i;
      const uint64_t actual_key = result[i].key();
      const uint64_t rank_error = expected_key > actual_key
                                      ? expected_key - actual_key
                                      : actual_key - expected_key;
      max_rank_error = std::max(max_rank_error, rank_error);
      total_rank_error += rank_error;
      float expect = (float)result[i].key() * 500.0f * dimension_;
      ASSERT_NEAR(expect, std::abs(result[i].score()), expect * 0.2 + 500000);
    }
    // K-means initialization and int8 score ties can vary by platform. Check
    // the overall approximate ranking quality without rejecting one outlier.
    EXPECT_LE(max_rank_error, 200U);
    EXPECT_LE(total_rank_error, topk * 30U);
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      ASSERT_NEAR((uint64_t)(total - 1) - q, result[0].key(), 100);
      // EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 10;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_NEAR((uint64_t)total - i - 1, result[i].key(), 100);
      // EXPECT_FLOAT_EQ((float)i * i * dimension_, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_EQ((size_t)topk, result.size());
      ASSERT_NEAR((uint64_t)(total - 1) - q, result[0].key(), 100);
      // EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

TEST_F(IVFSearcherTest, TestSharedContext) {
  size_t dim = dimension_;
  auto gen_holder = [&](int start, size_t doc_cnt) {
    auto holder =
        make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
    uint64_t key = start;
    for (size_t i = 0; i < doc_cnt; i++) {
      NumericalVector<float> vec(dim);
      for (size_t j = 0; j < dim; ++j) {
        vec[j] = i;
      }
      key += 3;
      holder->emplace(key, vec);
    }
    return holder;
  };
  auto gen_index = [&](int start, size_t docs, std::string path) {
    auto holder = gen_holder(start, docs);
    IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
    Params params;
    params.set("proxima.ivf.builder.centroid_count", "16");
    builder->init(index_meta_, params);
    builder->train(holder);
    builder->build(holder);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    dumper->create(path);
    builder->dump(dumper);
    dumper->close();

    IndexSearcher::Pointer searcher =
        IndexFactory::CreateSearcher("IVFSearcher");
    auto name = rand() % 2 ? "FileReadStorage" : "MMapFileReadStorage";
    auto container = IndexFactory::CreateStorage(name);
    bool alone_file_handle = std::rand() % 2;
    bool lock_hot = std::rand() % 2;
    params.set("proxima.file.read_storage.alone_file_handle",
               alone_file_handle);
    params.set("proxima.file.read_storage.lock_hot_in_memory", lock_hot);
    container->init(params);
    container->open(path, false);
    searcher->init(Params());
    searcher->load(container, IndexMetric::Pointer());
    return searcher;
  };

  srand(Realtime::MilliSeconds());
  size_t docs1 = rand() % 500 + 100;
  size_t docs2 = rand() % 5000 + 100;
  size_t docs3 = rand() % 50000 + 100;
  auto path1 = "unittest-index/TestSharedContext.index1";
  auto path2 = "unittest-index/TestSharedContext.index2";
  auto path3 = "unittest-index/TestSharedContext.index3";
  auto searcher1 = gen_index(0, docs1, path1);
  auto searcher2 = gen_index(1, docs2, path2);
  auto searcher3 = gen_index(2, docs3, path3);

  srand(Realtime::MilliSeconds());
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  auto do_test = [&]() {
    IndexSearcher::Context::Pointer ctx;
    switch (rand() % 3) {
      case 0:
        ctx = searcher1->create_context();
        if (rand() % 2 == 0) {
          ctx->set_filter([](uint64_t) { return false; });
        }
        break;
      case 1:
        ctx = searcher2->create_context();
        if (rand() % 2 == 0) {
          ctx->set_filter([](uint64_t) { return false; });
        }
        break;
      case 2:
        ctx = searcher3->create_context();
        if (rand() % 2 == 0) {
          ctx->set_filter([](uint64_t) { return false; });
        }
        break;
    }
    ctx->set_topk(10);

    int ret = 0;
    for (int i = 0; i < 100; ++i) {
      NumericalVector<float> query(dim);
      for (size_t j = 0; j < dim; ++j) {
        query[j] = i + 0.1f;
      }

      auto code = rand() % 6;
      switch (code) {
        case 0:
          ret = searcher1->search_impl(query.data(), qmeta, ctx);
          break;
        case 1:
          ret = searcher2->search_impl(query.data(), qmeta, ctx);
          break;
        case 2:
          ret = searcher3->search_impl(query.data(), qmeta, ctx);
          break;
        case 3:
          ret = searcher1->search_bf_impl(query.data(), qmeta, ctx);
          break;
        case 4:
          ret = searcher2->search_bf_impl(query.data(), qmeta, ctx);
          break;
        case 5:
          ret = searcher3->search_bf_impl(query.data(), qmeta, ctx);
          break;
      }

      ASSERT_EQ(0, ret);
      auto &results = ctx->result();
      EXPECT_EQ(10, results.size());
      for (int k = 0; k < 10; ++k) {
        EXPECT_EQ(code % 3, results[k].key() % 3);
      }
    }
  };
  auto t1 = std::async(std::launch::async, do_test);
  auto t2 = std::async(std::launch::async, do_test);
  t1.wait();
  t2.wait();
}

TEST_F(IVFSearcherTest, TestRnnSearch) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder, nullptr);
  size_t dim = 16;
  auto holder =
      make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  size_t doc_cnt = 1000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  Params params;
  params.set("proxima.ivf.builder.centroid_count", "20");
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  string path = "IVFSearcherTest.TestRnnSearch";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());
  ASSERT_EQ(0, builder->cleanup());

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  ASSERT_EQ(0, searcher->init(Params()));

  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));
  auto ctx = searcher->create_context();
  ASSERT_TRUE(!!ctx);

  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 0.0;
  }
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  size_t topk = 50;
  float radius = 1000.0f;
  ctx->set_topk(topk);
  ASSERT_EQ(0, searcher->search_impl(vec.data(), qmeta, ctx));
  auto &results = ctx->result();
  ASSERT_EQ(topk, results.size());

  ctx->set_threshold(radius);
  ASSERT_EQ(0, searcher->search_impl(vec.data(), qmeta, ctx));
  EXPECT_GT(topk, results.size());
  for (size_t k = 0; k < results.size(); ++k) {
    ASSERT_GE(radius, results[k].score());
  }
  File::RemovePath(path);
}

TEST_F(IVFSearcherTest, TestProvider) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder, nullptr);
  auto holder = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
      dimension_);
  size_t doc_cnt = 5000UL;
  std::vector<uint64_t> keys(doc_cnt);
  srand(Realtime::MilliSeconds());
  bool rand_key = rand() % 2;
  bool rand_order = rand() % 2;
  size_t step = rand() % 2 + 1;
  LOG_DEBUG("randKey=%u randOrder=%u step=%zu", rand_key, rand_order, step);
  if (rand_key) {
    std::mt19937 mt;
    std::uniform_int_distribution<size_t> dt(
        0, std::numeric_limits<size_t>::max());
    for (size_t i = 0; i < doc_cnt; ++i) {
      keys[i] = dt(mt);
    }
  } else {
    std::iota(keys.begin(), keys.end(), 0U);
    std::transform(keys.begin(), keys.end(), keys.begin(),
                   [&](uint64_t k) { return step * k; });
    if (rand_order) {
      uint32_t seed = Realtime::Seconds();
      std::shuffle(keys.begin(), keys.end(), std::default_random_engine(seed));
    }
  }
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = keys[i];
    }
    ASSERT_TRUE(holder->emplace(keys[i], vec));
  }
  Params params;
  params.set("proxima.ivf.builder.centroid_count", "20");
  ASSERT_EQ(0, builder->init(index_meta_, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  string path = index_path_ + "/TestProvider";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  Params searcher_params;
  ASSERT_EQ(0, searcher->init(searcher_params));
  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));

  auto provider = searcher->create_provider();
  ASSERT_EQ(IndexMeta::DataType::DT_FP32, provider->data_type());
  for (size_t i = 0; i < keys.size(); ++i) {
    const float *d1 =
        reinterpret_cast<const float *>(provider->get_vector(keys[i]));
    ASSERT_TRUE(d1);
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_FLOAT_EQ(d1[j], keys[i]);
    }
  }

  auto iter = provider->create_iterator();
  size_t cnt = 0;
  while (iter->is_valid()) {
    auto key = iter->key();
    const float *d = reinterpret_cast<const float *>(iter->data());
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_FLOAT_EQ(d[j], key);
    }
    cnt++;
    iter->next();
  }
  ASSERT_EQ(cnt, doc_cnt);

  ASSERT_EQ(dimension_, provider->dimension());
  ASSERT_EQ(index_meta_.element_size(), provider->element_size());
  ASSERT_EQ(index_meta_.data_type(), provider->data_type());
}

TEST_F(IVFSearcherTest, ProviderReleasesStorageBeforeThreadExit) {
  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = memory_pool.capacity();
  ASSERT_EQ(0u, memory_pool.used());
  ASSERT_EQ(0, memory_pool.init(8 * 1024 * 1024));
  auto cleanup = ScopeGuard::Make([&]() {
    EXPECT_EQ(0u, memory_pool.used());
    EXPECT_EQ(0, memory_pool.init(previous_capacity));
  });

  prepare_index_holder(0, 32);
  for (bool quantized : {false, true}) {
    SCOPED_TRACE(quantized);
    Params build_params;
    build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
    if (quantized) {
      build_params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
    }
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(index_meta_, build_params));
    ASSERT_EQ(0, builder.train(threads_, holder_));
    ASSERT_EQ(0, builder.build(threads_, holder_));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(index_path_));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ASSERT_EQ(0, builder.cleanup());

    for (bool iterate : {true, false}) {
      SCOPED_TRACE(iterate);
      auto storage = IndexFactory::CreateStorage("BufferReadStorage");
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(index_path_, false));
      IVFSearcher searcher;
      ASSERT_EQ(0, searcher.init(Params()));
      ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
      auto provider = searcher.create_provider();
      ASSERT_NE(nullptr, provider);
      {
        auto iterator = provider->create_iterator();
        ASSERT_NE(nullptr, iterator);
        ASSERT_TRUE(iterator->is_valid());
        const uint64_t key = iterator->key();
        const void *data =
            iterate ? iterator->data() : provider->get_vector(key);
        ASSERT_NE(nullptr, data);
        EXPECT_FLOAT_EQ(static_cast<float>(key),
                        static_cast<const float *>(data)[0]);
      }
      ASSERT_GT(memory_pool.used(), 0u);
      provider.reset();
      ASSERT_EQ(0, searcher.unload());
      ASSERT_EQ(0, storage->close());
      storage.reset();
      // The calling thread remains alive. A TLS read block must not retain
      // the pool or its file handle after every index owner has been released.
      EXPECT_EQ(0u, memory_pool.used());
      EXPECT_EQ(0u, memory_pool.metadata_used());
    }
    // Windows refuses this removal if a provider left a file handle open.
    EXPECT_TRUE(File::RemovePath(index_path_));
  }
}

TEST_F(IVFSearcherTest, TestProviderInt8) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder, nullptr);
  auto holder = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
      dimension_);
  size_t doc_cnt = 5000UL;
  std::vector<uint64_t> keys(doc_cnt);
  srand(Realtime::MilliSeconds());
  bool rand_key = rand() % 2;
  bool rand_order = rand() % 2;
  size_t step = rand() % 2 + 1;
  LOG_DEBUG("randKey=%u randOrder=%u step=%zu", rand_key, rand_order, step);
  if (rand_key) {
    std::mt19937 mt;
    std::uniform_int_distribution<size_t> dt(
        0, std::numeric_limits<size_t>::max());
    for (size_t i = 0; i < doc_cnt; ++i) {
      keys[i] = dt(mt);
    }
  } else {
    std::iota(keys.begin(), keys.end(), 0U);
    std::transform(keys.begin(), keys.end(), keys.begin(),
                   [&](uint64_t k) { return step * k; });
    if (rand_order) {
      uint32_t seed = Realtime::Seconds();
      std::shuffle(keys.begin(), keys.end(), std::default_random_engine(seed));
    }
  }
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = keys[i];
    }
    ASSERT_TRUE(holder->emplace(keys[i], vec));
  }
  Params params;
  params.set("proxima.ivf.builder.centroid_count", "20");
  params.set("proxima.ivf.builder.retain_original_features", false);
  auto meta = index_meta_;
  meta.set_metric("InnerProduct", 0, Params());
  params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "Int8QuantizerConverter");
  params.set(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, true);
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  string path = index_path_ + "/TestProvider";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  Params searcher_params;
  ASSERT_EQ(0, searcher->init(searcher_params));
  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));

  auto provider = searcher->create_provider();
  ASSERT_TRUE(!!provider);
  ASSERT_EQ(IndexMeta::DataType::DT_INT8, provider->data_type());
  for (size_t i = 0; i < keys.size(); ++i) {
    auto d1 = reinterpret_cast<const int8_t *>(provider->get_vector(keys[i]));
    ASSERT_TRUE(d1);
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_LT(d1[j], 255);
    }
  }

  auto iter = provider->create_iterator();
  size_t cnt = 0;
  while (iter->is_valid()) {
    const int8_t *d = reinterpret_cast<const int8_t *>(iter->data());
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_LT(d[j], 255);
    }
    cnt++;
    iter->next();
  }
  ASSERT_EQ(cnt, doc_cnt);

  ASSERT_EQ(dimension_, provider->dimension());
  ASSERT_EQ(index_meta_.element_size(), provider->element_size() * 4);
}

TEST_F(IVFSearcherTest, TestSearcherReuse) {
  auto build_index = [](IndexMeta &meta, size_t base, size_t doc_cnt,
                        std::string &path) {
    IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
    ASSERT_NE(builder, nullptr);
    IndexHolder::Pointer holder;
    if (meta.data_type() == IndexMeta::DataType::DT_INT8) {
      auto h = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_INT8>>(
          meta.dimension());
      for (size_t i = base; i < doc_cnt; i++) {
        NumericalVector<int8_t> vec(meta.dimension());
        for (size_t j = 0; j < meta.dimension(); ++j) {
          vec[j] = i;
        }
        ASSERT_TRUE(h->emplace(i, vec));
      }
      holder = h;
    } else if (meta.data_type() == IndexMeta::DataType::DT_FP32) {
      auto h = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
          meta.dimension());
      for (size_t i = base; i < doc_cnt; i++) {
        NumericalVector<float> vec(meta.dimension());
        for (size_t j = 0; j < meta.dimension(); ++j) {
          vec[j] = i;
        }
        ASSERT_TRUE(h->emplace(i, vec));
      }
      holder = h;
    }
    Params params;
    LOG_DEBUG("Build index %s count=%zu", path.c_str(), holder->count());
    params.set("proxima.ivf.builder.centroid_count", "10");
    ASSERT_EQ(0, builder->init(meta, params));
    ASSERT_EQ(0, builder->train(holder));
    ASSERT_EQ(0, builder->build(holder));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(dumper, nullptr);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder->dump(dumper));
    ASSERT_EQ(0, dumper->close());
    ASSERT_EQ(0, builder->cleanup());
  };

  auto path1 = index_path_ + "/index1";
  auto path2 = index_path_ + "/index2";
  IndexMeta meta1(IndexMeta::DataType::DT_INT8, 16);
  IndexMeta meta2(IndexMeta::DataType::DT_FP32, 31);
  build_index(meta1, 10, 200, path1);
  build_index(meta2, 2000, 3000, path2);

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  Params searcher_params;
  ASSERT_EQ(0, searcher->init(searcher_params));
  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path1, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));

  auto provider = searcher->create_provider();
  ASSERT_EQ(IndexMeta::DataType::DT_INT8, searcher->meta().data_type());
  ASSERT_EQ(190UL, searcher->stats().loaded_count());
  ASSERT_EQ(190UL, provider->count());
  ASSERT_EQ("IVFSearcher", provider->owner_class());
  for (size_t i = 10; i < 200ul; ++i) {
    const int8_t *d1 =
        reinterpret_cast<const int8_t *>(provider->get_vector(i));
    ASSERT_TRUE(d1);
    for (size_t j = 0; j < meta1.dimension(); ++j) {
      ASSERT_EQ(d1[j], (int8_t)i);
    }
  }
  ASSERT_EQ(meta1.dimension(), provider->dimension());
  ASSERT_EQ(meta1.element_size(), provider->element_size());
  ASSERT_EQ(meta1.data_type(), provider->data_type());
  ASSERT_EQ(0, searcher->unload());
  ASSERT_EQ(0, searcher->cleanup());

  auto container2 = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container2->open(path2, false));
  ASSERT_EQ(0, searcher->init(searcher_params));
  ASSERT_EQ(0, searcher->load(container2, IndexMetric::Pointer()));

  auto provider2 = searcher->create_provider();
  ASSERT_EQ(IndexMeta::DataType::DT_FP32, searcher->meta().data_type());
  for (size_t i = 2000; i < 3000ul; ++i) {
    const float *d1 = reinterpret_cast<const float *>(provider2->get_vector(i));
    ASSERT_TRUE(d1);
    for (size_t j = 0; j < meta2.dimension(); ++j) {
      ASSERT_FLOAT_EQ(d1[j], i);
    }
  }
  ASSERT_EQ(meta2.dimension(), provider2->dimension());
  ASSERT_EQ(meta2.element_size(), provider2->element_size());
  ASSERT_EQ(meta2.data_type(), provider2->data_type());
  ASSERT_EQ(1000UL, provider2->count());
  ASSERT_EQ(1000UL, searcher->stats().loaded_count());
}

TEST_F(IVFSearcherTest, TestInt8QuantizerWithL2) {
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder, nullptr);
  auto holder = make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
      dimension_);
  size_t doc_cnt = 5000UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = i;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }
  Params params;
  params.set("proxima.ivf.builder.centroid_count", "20");
  params.set("proxima.ivf.builder.store_original_features", true);
  auto meta = index_meta_;
  params.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "Int8QuantizerConverter");
  ASSERT_EQ(0, builder->init(meta, params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  string path = index_path_ + "/TestQuantizer";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  Params searcher_params;
  ASSERT_EQ(0, searcher->init(searcher_params));
  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));

  auto provider = searcher->create_provider();
  ASSERT_EQ(IndexMeta::DataType::DT_FP32, provider->data_type());
  for (size_t i = 0; i < doc_cnt; ++i) {
    const float *d1 = reinterpret_cast<const float *>(provider->get_vector(i));
    ASSERT_TRUE(d1);
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_FLOAT_EQ(d1[j], i);
    }
  }

  auto iter = provider->create_iterator();
  size_t cnt = 0;
  while (iter->is_valid()) {
    auto key = iter->key();
    const float *d = reinterpret_cast<const float *>(iter->data());
    for (size_t j = 0; j < dimension_; ++j) {
      ASSERT_FLOAT_EQ(d[j], key);
    }
    cnt++;
    iter->next();
  }
  ASSERT_EQ(cnt, doc_cnt);

  ASSERT_EQ(dimension_, provider->dimension());
  ASSERT_EQ(index_meta_.element_size(), provider->element_size());
  ASSERT_EQ(index_meta_.data_type(), provider->data_type());

  auto context = searcher->create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);
  const std::vector<float> candidate_query(dimension_, 321.0f);
  CheckKeyedBruteForce(searcher.get(), candidate_query.data(), qmeta,
                       {{7, 301, 998, 4321, 10000}});
  size_t topk = 1;
  context->set_topk(topk);
  context->set_filter([](uint64_t) { return false; });
  for (size_t i = 0; i < doc_cnt; i += 20) {
    NumericalVector<float> query(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      query[j] = i;
    }
    int ret = searcher->search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);
    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    ASSERT_NEAR(i, result[0].key(), 100);
  }
}

TEST_F(IVFSearcherTest, TestMipsEuclideanMetric) {
  constexpr size_t static dim = 32;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_major_order(IndexMeta::MO_COLUMN);
  meta.set_metric("MipsSquaredEuclidean", 0, Params());
  IndexBuilder::Pointer builder = IndexFactory::CreateBuilder("IVFBuilder");
  ASSERT_NE(builder, nullptr);
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  const size_t COUNT = 10000UL;
  for (size_t i = 0; i < COUNT; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i / 100.0f;
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }
  Params builder_params;
  builder_params.set("proxima.ivf.builder.centroid_count", 1024);
  ASSERT_EQ(0, builder->init(meta, builder_params));
  ASSERT_EQ(0, builder->train(holder));
  ASSERT_EQ(0, builder->build(holder));

  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(dumper, nullptr);
  std::string path = "IVFTestMipsEuclideanMetric";
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  // test searcher
  IndexSearcher::Pointer searcher = IndexFactory::CreateSearcher("IVFSearcher");
  ASSERT_NE(searcher, nullptr);
  Params params;
  params.set("proxima.ivf.searcher.scan_ratio", 0.1f);
  ASSERT_EQ(0, searcher->init(params));

  auto container = IndexFactory::CreateStorage("FileReadStorage");
  ASSERT_EQ(0, container->open(path, false));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));
  auto ctx = searcher->create_context();
  ASSERT_TRUE(!!ctx);

  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 1.0;
  }
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  size_t topk = 10;
  ctx->set_topk(topk);
  ASSERT_EQ(0, searcher->search_impl(vec.data(), qmeta, ctx));
  auto &results = ctx->result();
  EXPECT_EQ(results.size(), topk);
  EXPECT_NEAR((uint64_t)(COUNT - 1), results[0].key(), 10);
  auto batch_ctx = searcher->create_context();
  ASSERT_NE(nullptr, batch_ctx);
  batch_ctx->set_topk(topk);
  std::vector<float> queries(35 * dim);
  for (size_t q = 0; q < 35; ++q) {
    std::fill_n(queries.data() + q * dim, dim, 1.0f + 0.013f * q);
  }
  ASSERT_EQ(0, searcher->search_impl(queries.data(), qmeta, 35, batch_ctx));
  for (size_t q = 0; q < 35; ++q) {
    ASSERT_EQ(0, searcher->search_impl(queries.data() + q * dim, qmeta, ctx));
    ASSERT_EQ(ctx->result().size(), batch_ctx->result(q).size());
    for (size_t i = 0; i < ctx->result().size(); ++i) {
      EXPECT_EQ(ctx->result()[i].key(), batch_ctx->result(q)[i].key());
      EXPECT_FLOAT_EQ(ctx->result()[i].score(),
                      batch_ctx->result(q)[i].score());
    }
  }
  File::RemovePath(path);
}

TEST_F(IVFSearcherTest, TestSameValue) {
  IVFBuilder builder;
  //    index_meta_.set_major_order(IndexMeta::MO_ROW);
  params_.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params_.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  params_.set(PARAM_IVF_BUILDER_QUANTIZER_CLASS, "Int8QuantizerConverter");

  int ret = builder.init(index_meta_, params_);
  EXPECT_EQ(0, ret);
  prepare_same_index_holder(0, 33);
  ret = builder.train(threads_, holder_);
  EXPECT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);
  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)33, builder.stats().built_count());
  EXPECT_EQ((size_t)33, builder.stats().dumped_count());
  EXPECT_EQ((size_t)0, builder.stats().discarded_count());
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(32.0f);
  }

  size_t qnum = 33;
  std::vector<float> query1;
  for (size_t i = 0; i < dimension_ * qnum; ++i) {
    query1.push_back(i / dimension_);
  }


  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // single bf serch
  {
    size_t topk = 33;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      // std::cout << "i: " << i << ", key: " << result[i].key() << ", score: "
      // << result[i].score() << std::endl;
      ASSERT_EQ(0, result[i].score());
    }
  }

  // batch bf serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  // single knn search
  {
    size_t topk = 33;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ((size_t)topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_FLOAT_EQ((float)0, result[i].score());
    }
  }

  // batch knn serch
  {
    size_t topk = 1;
    context->set_topk(topk);
    ret = searcher.search_impl(query1.data(), qmeta, qnum, context);
    EXPECT_EQ(0, ret);

    for (size_t q = 0; q < qnum; ++q) {
      const IndexDocumentList &result = context->result(q);
      EXPECT_FLOAT_EQ((float)0, result[0].score());
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

// Test: Builder with CONVERTER_CLASS produces index that auto-converts FP32
// queries
TEST_F(IVFSearcherTest, TestConverterClassEndToEnd) {
  const float epsilon = 1e-2;

  IVFBuilder builder;
  auto build_params = params_;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  build_params.set(PARAM_IVF_BUILDER_CONVERTER_CLASS, "HalfFloatConverter");
  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  int total = 1000;
  prepare_fp32_index_holder(0, total);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);

  ret = builder.dump(dumper);
  EXPECT_EQ((size_t)total, builder.stats().built_count());
  EXPECT_EQ((size_t)total, builder.stats().dumped_count());
  EXPECT_EQ(0, dumper->close());

  // Load and search with FP32 query - reformer should auto-convert
  IVFSearcher searcher;
  Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);

  ret = searcher.init(params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);

  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);

  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query;
  for (size_t i = 0; i < dimension_; ++i) {
    query.push_back(-0.1f);
  }

  auto context = searcher.create_context();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  // The searcher should automatically apply reformer to convert FP32 query
  // to FP16 before searching
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_bf_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ(topk, result.size());
    // First result should be key 0 (closest to query -0.1)
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  // knn search
  {
    size_t topk = 100;
    context->set_topk(topk);
    ret = searcher.search_impl(query.data(), qmeta, context);
    EXPECT_EQ(0, ret);

    const IndexDocumentList &result = context->result(0);
    EXPECT_EQ(topk, result.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ((uint64_t)i, result[i].key());
      EXPECT_NEAR((float)(0.01f * i + 0.1) * (0.01f * i + 0.1) * dimension_ /
                      result[i].score(),
                  1, epsilon);
    }
  }

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

// Test: nprobe parameter overrides scan_ratio for centroid selection
TEST_F(IVFSearcherTest, TestNprobeParameter) {
  // Build index with 16 centroids, 1000 vectors
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "16");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
  dimension_ = 32;
  index_meta_.set_meta(IndexMeta::DataType::DT_FP32, dimension_);

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  // Prepare random data so centroids get varying amount of vectors
  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  std::srand(42);
  for (size_t i = 0; i < 1000; ++i) {
    NumericalVector<float> vec(dimension_);
    for (size_t j = 0; j < dimension_; ++j) {
      vec[j] = std::rand() % 1000 * 1.0f;
    }
    holder->emplace(i, vec);
  }
  holder_.reset(holder);

  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);
  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());

  // Load searcher
  IVFSearcher searcher;
  Params search_params;
  // scan_ratio=0.1 → selects ~2 centroids out of 16
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = searcher.init(search_params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);
  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);
  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query(dimension_, 500.0f);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  auto context = searcher.create_context();
  size_t topk = 10;
  context->set_topk(topk);

  // Search with scan_ratio only (few centroids)
  ret = searcher.search_impl(query.data(), qmeta, context);
  EXPECT_EQ(0, ret);
  const IndexDocumentList &result_low = context->result(0);
  size_t found_low = result_low.size();
  EXPECT_GT(found_low, 0u);

  // Now update context with nprobe=16 (all centroids)
  Params nprobe_params;
  nprobe_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  nprobe_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)16);
  nprobe_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe_params);
  EXPECT_EQ(0, ret);

  context->set_topk(topk);
  ret = searcher.search_impl(query.data(), qmeta, context);
  EXPECT_EQ(0, ret);
  const IndexDocumentList &result_high = context->result(0);
  size_t found_high = result_high.size();
  EXPECT_EQ(found_high, topk);

  // With more centroids searched, the best score should be <= the score
  // from fewer centroids (at least as good)
  EXPECT_LE(result_high[0].score(), result_low[0].score());

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

// Test: nprobe=1 should only search 1 centroid
TEST_F(IVFSearcherTest, TestNprobeOne) {
  // Build index with many centroids
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "8");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 1000);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);
  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = searcher.init(search_params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);
  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);
  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query(dimension_, 999.0f);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  auto context = searcher.create_context();

  // Update with nprobe=1, so only 1 centroid is selected
  Params nprobe_params;
  nprobe_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  nprobe_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)1);
  nprobe_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe_params);
  EXPECT_EQ(0, ret);

  size_t topk = 1000;
  context->set_topk(topk);
  ret = searcher.search_impl(query.data(), qmeta, context);
  EXPECT_EQ(0, ret);

  const IndexDocumentList &result = context->result(0);
  // With nprobe=1, we should get fewer results than total since only
  // 1 out of 8 centroids is searched
  EXPECT_GT(result.size(), 0u);
  EXPECT_LT(result.size(), 1000u);

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

// Test: explicit nprobe scans every selected inverted list.
TEST_F(IVFSearcherTest, TestNprobeScansAllSelectedLists) {
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  auto trainer =
      CreateFixedCentroidTrainer(index_meta_, {0.0f, 100.0f, 200.0f, 300.0f});
  ASSERT_TRUE(!!trainer);
  ret = builder.train(trainer);
  EXPECT_EQ(0, ret);

  MultiPassIndexHolder<IndexMeta::DataType::DT_FP32> *holder =
      new MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>(dimension_);
  auto append_vectors = [&](uint32_t base_key, size_t count, float value) {
    for (size_t i = 0; i < count; ++i) {
      NumericalVector<float> vec(dimension_);
      for (size_t j = 0; j < dimension_; ++j) {
        vec[j] = value;
      }
      holder->emplace(base_key + i, vec);
    }
  };
  append_vectors(0, 80, 0.0f);
  append_vectors(80, 10, 100.0f);
  append_vectors(90, 5, 200.0f);
  append_vectors(95, 5, 300.0f);
  holder_.reset(holder);

  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);
  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = searcher.init(search_params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);
  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);
  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  std::vector<float> query(dimension_, 0.0f);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);

  auto context = searcher.create_context();
  auto *ivf_ctx = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(ivf_ctx, nullptr);

  Params nprobe_params;
  nprobe_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  nprobe_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)2);
  nprobe_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 100u);

  size_t topk = 100;
  context->set_topk(topk);
  ret = searcher.search_impl(query.data(), qmeta, context);
  EXPECT_EQ(0, ret);
  const IndexDocumentList &result = context->result(0);
  EXPECT_EQ(result.size(), 90u);

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

// Test: verify max_scan_count value directly via IVFSearcherContext
TEST_F(IVFSearcherTest, TestNprobeMaxScanCountValue) {
  // Build a small index: 4 centroids, 400 vectors
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 400);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);
  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = searcher.init(search_params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);
  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);
  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  auto context = searcher.create_context();
  auto *ivf_ctx = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(ivf_ctx, nullptr);

  // Default: scan_ratio=0.1, 400 vectors -> max_scan_count = ceil(400*0.1) = 40
  EXPECT_EQ(ivf_ctx->max_scan_count(), 40u);

  // Explicit nprobe uses vector_count as the scan cap.
  Params nprobe2_params;
  nprobe2_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  nprobe2_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)2);
  nprobe2_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe2_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 400u);

  // Set nprobe=4 (all clusters).
  Params nprobe4_params;
  nprobe4_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  nprobe4_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)4);
  nprobe4_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe4_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 400u);

  // Set nprobe=1.
  Params nprobe1_params;
  nprobe1_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  nprobe1_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)1);
  nprobe1_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(nprobe1_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 400u);

  // Without nprobe (nprobe=0), falls back to scan_ratio
  Params no_nprobe_params;
  no_nprobe_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.5);
  no_nprobe_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(no_nprobe_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 200u);  // ceil(400*0.5) = 200

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

void IVFSearcherTest::build_nested_ivf() {
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  build_params.set(PARAM_IVF_BUILDER_OPTIMIZER_CLASS,
                   std::string("IVFBuilder"));
  Params centroid_params;
  centroid_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  build_params.set(PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, centroid_params);
  ASSERT_EQ(0, builder.init(index_meta_, build_params));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(
                   index_meta_, {50.0f, 150.0f, 250.0f, 350.0f})));
  prepare_index_holder(0, 400);
  ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(index_path_));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());
}

TEST_F(IVFSearcherTest, UncachedNestedIVFWithOneWorkspace) {
  auto &pool = MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  for (auto order : {IndexMeta::MO_ROW, IndexMeta::MO_COLUMN}) {
    SCOPED_TRACE(order);
    index_meta_.set_major_order(order);
    ASSERT_NO_FATAL_FAILURE(build_nested_ivf());
    auto storage = std::make_shared<ChunkReadStorage>();
    ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
    ASSERT_EQ(0, storage->open(index_path_, false));

    // The centroid IVF reads keys and vectors through IndexSegmentStorage.
    // Both reads must remain valid even with the same underlying reader.
    Params options;
    options.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
    options.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
    const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
    std::vector<float> queries(2 * dimension_, 0.0f);
    std::fill(queries.begin() + dimension_, queries.end(), 399.0f);
    auto check = [&](auto &reader, size_t n) {
      SCOPED_TRACE(n);
      auto context = reader.create_context();
      ASSERT_NE(nullptr, context);
      context->set_topk(1);
      ASSERT_EQ(0, reader.search_impl(queries.data(), meta, n, context));
      for (size_t q = 0; q < n; ++q) {
        const auto &result = context->result(q);
        ASSERT_EQ(1u, result.size());
        EXPECT_EQ(q ? 399u : 0u, result.front().key());
        EXPECT_FLOAT_EQ(0.0f, result.front().score());
      }
    };
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(options));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    check(searcher, 1);
    check(searcher, 2);
    ASSERT_EQ(0, searcher.unload());
    IVFStreamer streamer;
    ASSERT_EQ(0, streamer.init(index_meta_, options));
    ASSERT_EQ(0, streamer.open(storage));
    check(streamer, 1);
    check(streamer, 2);
    ASSERT_EQ(0, streamer.close());
    EXPECT_EQ(0u, storage->stats().workspace_waits);
    EXPECT_EQ(0u, storage->stats().cache_bytes);
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(IVFSearcherTest, CentroidLifetimeFollowsDestinationReader) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_NO_FATAL_FAILURE(build_nested_ivf());
  auto mapped = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, mapped->init(Params()));
  ASSERT_EQ(0, mapped->open(index_path_, false));
  auto buffered = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, buffered->init(UncachedChunkOptions()));
  ASSERT_EQ(0, buffered->open(index_path_, false));

  Params defaults;
  defaults.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  defaults.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.5f);
  IVFSearcher searcher;
  IVFStreamer streamer;
  ASSERT_EQ(0, searcher.init(defaults));
  ASSERT_EQ(0, searcher.load(mapped, IndexMetric::Pointer()));
  ASSERT_EQ(0, streamer.init(index_meta_, defaults));
  ASSERT_EQ(0, streamer.open(buffered));
  auto context = searcher.create_context();
  auto *ivf = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(nullptr, ivf);
  ASSERT_NE(nullptr, ivf->centroid_searcher_ctx());
  const IndexQueryMeta meta(IndexMeta::DT_FP32, dimension_);
  std::vector<float> query(dimension_, 0.f);
  for (uint32_t probes : {1U, 3U, 0U}) {
    Params params;
    params.set(PARAM_IVF_SEARCHER_NPROBE, probes);
    const auto limit = probes ? probes : 2U;
    for (bool use_buffer : {true, false}) {
      context->set_topk(1);
      ASSERT_EQ(0, context->update(params));
      ASSERT_EQ(0, use_buffer
                       ? streamer.search_impl(query.data(), meta, context)
                       : searcher.search_impl(query.data(), meta, context));
      auto *child = ivf->centroid_searcher_ctx().get();
      ASSERT_NE(nullptr, child);
      EXPECT_EQ(limit, child->result().size());
      ASSERT_EQ(1u, context->result().size());
      EXPECT_EQ(0u, context->result()[0].key());
      context->reset();
      EXPECT_EQ(use_buffer ? nullptr : child,
                ivf->centroid_searcher_ctx().get());
    }
  }
}

TEST_F(IVFSearcherTest, QueryNprobeSurvivesContextRebind) {
  ASSERT_NO_FATAL_FAILURE(build_nested_ivf());
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(index_path_, false));

  Params defaults;
  defaults.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  defaults.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.25f);
  IVFSearcher searcher;
  IVFStreamer streamer;
  ASSERT_EQ(0, searcher.init(defaults));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  defaults.set(PARAM_IVF_SEARCHER_NPROBE, 3U);
  ASSERT_EQ(0, streamer.init(index_meta_, defaults));
  ASSERT_EQ(0, streamer.open(storage));
  auto context = searcher.create_context();
  ASSERT_NE(nullptr, context);
  auto *ivf = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(nullptr, ivf);
  std::vector<float> query(dimension_, 0.0f);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension_);
  // A context may still belong to a previous mmap reader. Setting query
  // options must not allocate a heap before the destination is known.
  Params first_query;
  first_query.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  int first_update = IndexError_Runtime;
  ASSERT_NO_THROW({
    auto reset =
        ScopeGuard::Make([]() { fail_query_update_allocations = false; });
    fail_query_update_allocations = true;
    context->set_topk(400);
    first_update = context->update(first_query);
  });
  ASSERT_EQ(0, first_update);

  auto *source =
      dynamic_cast<IVFSearcherContext *>(ivf->centroid_searcher_ctx().get());
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, searcher.search_impl(query.data(), qmeta, context));
  ASSERT_EQ(1U, source->result().size());
  const size_t one_probe_capacity =
      source->result_heap()->container().capacity();
  ASSERT_EQ(0, streamer.search_impl(query.data(), qmeta, context));
  auto *destination =
      dynamic_cast<IVFSearcherContext *>(ivf->centroid_searcher_ctx().get());
  ASSERT_NE(nullptr, destination);
  ASSERT_EQ(1U, destination->result().size());
  // Rebinding must reserve the nested IVF heap for the query's single probe.
  EXPECT_EQ(one_probe_capacity,
            destination->result_heap()->container().capacity());

  for (uint32_t nprobe : {2U, 4U, 1U, 0U, 64U, 2U}) {
    Params query_params;
    query_params.set(PARAM_IVF_SEARCHER_NPROBE, nprobe);
    for (bool use_streamer : {true, false}) {
      ASSERT_EQ(0, context->update(query_params));
      ASSERT_EQ(0, use_streamer
                       ? streamer.search_impl(query.data(), qmeta, context)
                       : searcher.search_impl(query.data(), qmeta, context));
      EXPECT_EQ(nprobe ? std::min(nprobe, 4U) : 1U,
                ivf->centroid_searcher_ctx()->result().size());
      EXPECT_EQ(nprobe ? 400U : 100U, ivf->max_scan_count());
    }
    // Retain the thread's context across an index reopen as well as switches.
    ASSERT_EQ(0, searcher.unload());
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  }
  ASSERT_EQ(0, streamer.unload());
  ASSERT_EQ(0, searcher.unload());
}

TEST_F(IVFSearcherTest, PartialQueryUpdatesSurviveContextRebind) {
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  ASSERT_EQ(0, builder.init(index_meta_, build_params));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(
                   index_meta_, {500.0f, 1500.0f, 2500.0f, 3500.0f})));
  prepare_index_holder(0, 4000);
  ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder_));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(index_path_));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(index_path_, false));

  Params defaults;
  defaults.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.25f);
  defaults.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 10U);
  defaults.set(PARAM_IVF_SEARCHER_NPROBE, 3U);
  IVFSearcher searcher;
  IVFStreamer streamer;
  ASSERT_EQ(0, searcher.init(defaults));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  // The destination does not specify any of the query parameters.
  ASSERT_EQ(0, streamer.init(index_meta_, Params()));
  ASSERT_EQ(0, streamer.open(storage));
  auto context = searcher.create_context();
  ASSERT_NE(nullptr, context);
  context->set_topk(4000);
  auto *ivf = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(nullptr, ivf);
  std::vector<float> query(dimension_, 0.0f);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension_);
  auto check_rebind = [&](float ratio, uint32_t threshold, uint32_t centroids,
                          uint32_t scan_count) {
    EXPECT_FLOAT_EQ(ratio, ivf->scan_ratio());
    EXPECT_EQ(threshold, ivf->bruteforce_threshold());
    EXPECT_EQ(scan_count, ivf->max_scan_count());
    ASSERT_EQ(0, searcher.search_impl(query.data(), qmeta, context));
    const auto expected = context->result();
    for (bool use_streamer : {true, false}) {
      SCOPED_TRACE(use_streamer);
      // Rebind after switching implementation and after reopening the searcher.
      if (!use_streamer) {
        ASSERT_EQ(0, searcher.unload());
        ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
      }
      ASSERT_EQ(0, use_streamer
                       ? streamer.search_impl(query.data(), qmeta, context)
                       : searcher.search_impl(query.data(), qmeta, context));
      EXPECT_FLOAT_EQ(ratio, ivf->scan_ratio());
      EXPECT_EQ(threshold, ivf->bruteforce_threshold());
      EXPECT_EQ(scan_count, ivf->max_scan_count());
      EXPECT_EQ(centroids, ivf->centroid_searcher_ctx()->result().size());
      const auto &actual = context->result();
      ASSERT_EQ(expected.size(), actual.size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].key(), actual[i].key());
        EXPECT_FLOAT_EQ(expected[i].score(), actual[i].score());
      }
    }
  };

  Params overrides;
  overrides.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.5f);
  overrides.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  ASSERT_EQ(0, context->update(overrides));
  Params nprobe;
  nprobe.set(PARAM_IVF_SEARCHER_NPROBE, 0U);
  ASSERT_EQ(0, context->update(nprobe));
  check_rebind(0.5f, 0U, 2U, 2000U);

  // A later ratio-only update retains the threshold and resets nprobe.
  nprobe.set(PARAM_IVF_SEARCHER_NPROBE, 3U);
  ASSERT_EQ(0, context->update(nprobe));
  Params ratio;
  ratio.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.25f);
  ASSERT_EQ(0, context->update(ratio));
  check_rebind(0.25f, 0U, 1U, 1000U);

  // A threshold-only update retains the ratio across another nprobe update.
  Params threshold;
  threshold.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 2001U);
  ASSERT_EQ(0, context->update(threshold));
  nprobe.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  ASSERT_EQ(0, context->update(nprobe));
  check_rebind(0.25f, 2001U, 1U, 4000U);
  ASSERT_EQ(0, context->update(Params()));
  check_rebind(0.25f, 2001U, 1U, 2001U);

  // A completed query must not override the next one on the same reader.
  // The reader was configured with three probes and threshold 10.
  const auto heap_capacity = ivf->result_heap()->container().capacity();
  context->reset();
  EXPECT_TRUE(context->result().empty());
  EXPECT_EQ(0u, context->topk());
  EXPECT_EQ(10U, ivf->bruteforce_threshold());
  EXPECT_EQ(heap_capacity, ivf->result_heap()->container().capacity());
  context->set_topk(4000);
  ASSERT_EQ(0, searcher.search_impl(query.data(), qmeta, context));
  EXPECT_EQ(3U, ivf->centroid_searcher_ctx()->result().size());
  EXPECT_EQ(4000U, ivf->max_scan_count());

  // Unspecified query fields still follow each index's defaults. An empty
  // update must also keep nprobe reset when the index has a nonzero default.
  auto default_context = searcher.create_context();
  ASSERT_NE(nullptr, default_context);
  default_context->set_topk(4000);
  auto *default_ivf = dynamic_cast<IVFSearcherContext *>(default_context.get());
  ASSERT_NE(nullptr, default_ivf);
  ASSERT_EQ(0, streamer.search_impl(query.data(), qmeta, default_context));
  EXPECT_EQ(1000U, default_ivf->max_scan_count());
  ASSERT_EQ(0, searcher.search_impl(query.data(), qmeta, default_context));
  EXPECT_EQ(3U, default_ivf->centroid_searcher_ctx()->result().size());
  EXPECT_EQ(4000U, default_ivf->max_scan_count());

  ASSERT_EQ(0, default_context->update(Params()));
  ASSERT_EQ(0, streamer.search_impl(query.data(), qmeta, default_context));
  EXPECT_FLOAT_EQ(0.1f, default_ivf->scan_ratio());
  EXPECT_EQ(1000U, default_ivf->bruteforce_threshold());
  ASSERT_EQ(0, searcher.search_impl(query.data(), qmeta, default_context));
  EXPECT_FLOAT_EQ(0.25f, default_ivf->scan_ratio());
  EXPECT_EQ(10U, default_ivf->bruteforce_threshold());
  EXPECT_EQ(1U, default_ivf->centroid_searcher_ctx()->result().size());
  EXPECT_EQ(1000U, default_ivf->max_scan_count());

  ASSERT_EQ(0, streamer.unload());
  ASSERT_EQ(0, searcher.unload());
}

// Test: nprobe exceeding inverted_list_count is clamped
TEST_F(IVFSearcherTest, TestNprobeClampToListCount) {
  // Build index with 4 centroids and 400 vectors
  IVFBuilder builder;
  Params build_params;
  build_params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  build_params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");

  int ret = builder.init(index_meta_, build_params);
  EXPECT_EQ(0, ret);

  prepare_index_holder(0, 400);
  ret = builder.train(threads_, holder_);
  ASSERT_EQ(0, ret);
  ret = builder.build(threads_, holder_);
  EXPECT_EQ(0, ret);

  IndexDumper::Pointer dumper = IndexFactory::CreateDumper("FileDumper");
  ret = dumper->create(index_path_);
  EXPECT_EQ(0, ret);
  ret = builder.dump(dumper);
  EXPECT_EQ(0, dumper->close());

  IVFSearcher searcher;
  Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = searcher.init(search_params);
  EXPECT_EQ(0, ret);

  IndexStorage::Pointer container =
      IndexFactory::CreateStorage("MMapFileReadStorage");
  EXPECT_TRUE(!!container);
  Params container_params;
  container_params.set("proxima.mmap_file.container.memory_warmup", true);
  container->init(container_params);
  ret = container->open(index_path_, false);
  EXPECT_EQ(0, ret);
  ret = searcher.load(container, IndexMetric::Pointer());
  EXPECT_EQ(0, ret);

  auto context = searcher.create_context();
  auto *ivf_ctx = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(ivf_ctx, nullptr);

  // Set nprobe=100, far exceeding 4 centroids.
  // It should be clamped to 4 selected centroids and scan those lists fully.
  Params over_params;
  over_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.1);
  over_params.set(PARAM_IVF_SEARCHER_NPROBE, (uint32_t)100);
  over_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1);
  ret = context->update(over_params);
  EXPECT_EQ(0, ret);
  EXPECT_EQ(ivf_ctx->max_scan_count(), 400u);

  // Verify search still works correctly with clamped nprobe
  std::vector<float> query(dimension_, 1.0f);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dimension_);
  context->set_topk(400);
  ret = searcher.search_impl(query.data(), qmeta, context);
  EXPECT_EQ(0, ret);
  const IndexDocumentList &result = context->result(0);
  EXPECT_EQ(result.size(), 400u);

  ret = searcher.unload();
  EXPECT_EQ(0, ret);
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif

namespace zvec {
namespace core {
namespace {

// The dimension produces INT4 records with a byte count not divisible by four;
// queries and encoded postings have different strides and block padding.
constexpr uint32_t kDimension = 18;
constexpr size_t kVectorCount = 67;
constexpr uint32_t kTopK = 11;
constexpr uint32_t kQueryCount = 3;

uint64_t Key(size_t i) {
  return 100 + 13 * i;
}

using TurboCase = std::tuple<const char *, const char *>;

// Preserve the file's structure while withholding the serialized codebook.
class MissingQuantizerStateDumper : public IndexDumper {
 public:
  MissingQuantizerStateDumper()
      : dumper_(IndexFactory::CreateDumper("FileDumper")) {}

  int init(const ailego::Params &params) override {
    return dumper_->init(params);
  }
  int cleanup() override {
    return dumper_->cleanup();
  }
  int create(const std::string &path) override {
    return dumper_->create(path);
  }
  int close() override {
    return dumper_->close();
  }
  int append(const std::string &id, size_t size, size_t padding,
             uint32_t crc) override {
    return dumper_->append(
        id == IVF_TURBO_QUANTIZER_SEG_ID ? "missing_state" : id, size, padding,
        crc);
  }
  size_t write(const void *data, size_t size) override {
    return dumper_->write(data, size);
  }
  uint32_t magic() const override {
    return dumper_->magic();
  }

 private:
  IndexDumper::Pointer dumper_;
};

class IVFTurboTest : public testing::TestWithParam<TurboCase> {
 protected:
  void SetUp() override {
    const auto *info = testing::UnitTest::GetInstance()->current_test_info();
    path_ = std::string("ivf_turbo_") + info->name() + ".index";
    std::replace(path_.begin(), path_.end(), '/', '_');
    ailego::File::RemovePath(path_);

    meta_.set_meta(IndexMeta::DataType::DT_FP32, kDimension);
    meta_.set_metric(std::get<1>(GetParam()), 0, ailego::Params());
    ailego::Params quantizer_params;
    if (std::string(std::get<0>(GetParam())) == "PqInt4Quantizer") {
      quantizer_params.set("num_chunk", 3U);
      quantizer_params.set("use_zero_mean", true);
      quantizer_params.set("thread_count", 1U);
    }
    meta_.set_quantizer(std::get<0>(GetParam()), 0, quantizer_params);
    quantizer_ = IndexFactory::CreateQuantizer(std::get<0>(GetParam()));
    ASSERT_NE(nullptr, quantizer_);
    ASSERT_EQ(0, quantizer_->init(meta_, quantizer_params));

    std::mt19937 random(20260910);
    std::uniform_real_distribution<float> value(-2.0f, 3.0f);
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
            kDimension);
    for (size_t i = 0; i < kVectorCount; ++i) {
      ailego::NumericalVector<float> row(kDimension);
      for (uint32_t j = 0; j < kDimension; ++j) {
        // Vary the norms so cosine exercises normalization and its extra
        // metadata instead of accidentally receiving unit vectors.
        row[j] = value(random) * (0.4f + 0.07f * (i % 9));
      }
      vectors_.emplace_back(row.data(), row.data() + kDimension);
      holder->emplace(Key(i), row);
    }
    for (size_t i : {7U, 31U, 52U}) {
      queries_.insert(queries_.end(), vectors_[i].begin(), vectors_[i].end());
    }
    queries_[kDimension + 2] += 0.17f;

    ailego::Params params;
    params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
    params.set(PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
    params.set(PARAM_IVF_BUILDER_THREAD_COUNT, 1U);
    params.set(PARAM_IVF_BUILDER_BLOCK_VECTOR_COUNT, 8U);
    IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta_, params, quantizer_));
    ASSERT_EQ(0, builder.train(IndexThreads::Pointer(), holder));
    ASSERT_NE(nullptr, builder.centroid_index());
    EXPECT_EQ(4U, builder.centroid_index()->centroids_count());
    EXPECT_EQ(IndexMeta::DataType::DT_FP32,
              builder.centroid_index()->meta().data_type());
    ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder));
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path_));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
    EXPECT_EQ(kVectorCount, builder.stats().dumped_count());
    auto missing_state = std::make_shared<MissingQuantizerStateDumper>();
    ASSERT_EQ(0, missing_state->create(path_ + ".missing"));
    ASSERT_EQ(0, builder.dump(missing_state));
    ASSERT_EQ(0, missing_state->close());

    for (const auto &row : vectors_) {
      codes_.emplace_back(quantizer_->quantized_datapoint_vector_length(),
                          '\0');
      quantizer_->quantize_data(row.data(), codes_.back().data());
    }
  }

  void TearDown() override {
    ailego::File::RemovePath(path_);
    ailego::File::RemovePath(path_ + ".missing");
    ailego::File::RemovePath(path_ + ".format");
  }

  ailego::Params search_params() const {
    ailego::Params params;
    params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
    params.set(PARAM_IVF_SEARCHER_NPROBE, 4U);
    // Force the ANN entry point to select and scan the centroid lists.
    params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 1U);
    return params;
  }

  IndexStorage::Pointer open_storage(const char *name) {
    auto storage = IndexFactory::CreateStorage(name);
    EXPECT_NE(nullptr, storage);
    if (!storage) {
      return nullptr;
    }
    EXPECT_EQ(0, storage->init(ailego::Params()));
    EXPECT_EQ(0, storage->open(path_, false));
    return storage;
  }

  void check_result(const IndexDocumentList &result, const float *query,
                    bool filtered) const {
    std::vector<std::pair<uint64_t, float>> expected;
    for (size_t i = 0; i < codes_.size(); ++i) {
      if (filtered && Key(i) % 2 == 0) {
        continue;
      }
      expected.emplace_back(Key(i),
                            quantizer_->calc_distance_dp_query_unquantized(
                                codes_[i].data(), query));
    }
    std::sort(expected.begin(), expected.end(),
              [](const auto &left, const auto &right) {
                return left.second < right.second;
              });
    ASSERT_EQ(kTopK, result.size());
    std::vector<uint64_t> seen;
    for (size_t rank = 0; rank < result.size(); ++rank) {
      SCOPED_TRACE(testing::Message() << "rank=" << rank);
      const auto found = std::find_if(
          expected.begin(), expected.end(),
          [&](const auto &row) { return row.first == result[rank].key(); });
      ASSERT_NE(expected.end(), found);
      EXPECT_EQ(seen.end(),
                std::find(seen.begin(), seen.end(), result[rank].key()));
      seen.push_back(result[rank].key());
      const float tolerance = 1e-4f * std::max(1.0f, std::abs(found->second));
      EXPECT_NEAR(found->second, result[rank].score(), tolerance);
      // Compare ranks by score so legitimate quantization ties need not use
      // the same key ordering as std::sort.
      EXPECT_NEAR(expected[rank].second, result[rank].score(), tolerance);
    }
  }

  template <class Searcher>
  void check_searches(Searcher *searcher) const {
    const auto original_queries = queries_;
    const IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, kDimension);
    auto context = searcher->create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(kTopK);
    for (bool filtered : {false, true}) {
      context->set_filter(
          [filtered](uint64_t key) { return filtered && key % 2 == 0; });
      ASSERT_EQ(0, searcher->search_bf_impl(queries_.data(), qmeta, context));
      check_result(context->result(0), queries_.data(), filtered);
      ASSERT_EQ(0, searcher->search_impl(queries_.data(), qmeta, context));
      check_result(context->result(0), queries_.data(), filtered);
      ASSERT_EQ(0, searcher->search_bf_impl(queries_.data(), qmeta, kQueryCount,
                                            context));
      for (uint32_t q = 0; q < kQueryCount; ++q) {
        check_result(context->result(q), queries_.data() + q * kDimension,
                     filtered);
      }
      ASSERT_EQ(0, searcher->search_impl(queries_.data(), qmeta, kQueryCount,
                                         context));
      for (uint32_t q = 0; q < kQueryCount; ++q) {
        check_result(context->result(q), queries_.data() + q * kDimension,
                     filtered);
      }
    }
    CheckKeyedBruteForce(
        searcher, queries_.data(), qmeta,
        {{Key(52), Key(7), Key(31), Key(kVectorCount + 1), kInvalidKey},
         {},
         {Key(19), Key(44)}});
    EXPECT_EQ(original_queries, queries_);
  }

  void check_decoded_provider(IndexProvider::Pointer provider) const {
    ASSERT_NE(nullptr, provider);
    EXPECT_EQ(kVectorCount, provider->count());
    EXPECT_EQ(IndexMeta::DataType::DT_FP32, provider->data_type());
    ASSERT_EQ(kDimension * sizeof(float), provider->element_size());
    IndexQueryMeta encoded_meta;
    std::string encoded;
    ASSERT_EQ(0, quantizer_->quantize(
                     vectors_[0].data(),
                     IndexQueryMeta(IndexMeta::DataType::DT_FP32, kDimension),
                     &encoded, &encoded_meta));
    auto iterator = provider->create_iterator();
    ASSERT_NE(nullptr, iterator);
    for (size_t i = 0; i < kVectorCount; ++i) {
      ASSERT_TRUE(iterator->is_valid());
      EXPECT_EQ(Key(i), iterator->key());
      std::string decoded;
      ASSERT_EQ(
          0, quantizer_->dequantize(codes_[i].data(), encoded_meta, &decoded));
      ASSERT_EQ(provider->element_size(), decoded.size());
      EXPECT_EQ(0,
                std::memcmp(decoded.data(), iterator->data(), decoded.size()));
      iterator->next();
    }
    EXPECT_FALSE(iterator->is_valid());
  }

  IndexMeta meta_;
  turbo::Quantizer::Pointer quantizer_;
  std::vector<std::vector<float>> vectors_;
  std::vector<float> queries_;
  std::vector<std::string> codes_;
  std::string path_;
};

TEST_P(IVFTurboTest, UncachedQuantizerLoadReleasesHeader) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto before = pool.used();
  auto storage = std::make_shared<ChunkReadStorage>();
  ASSERT_EQ(0, storage->init(UncachedChunkOptions()));
  ASSERT_EQ(0, storage->open(path_, false));
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(search_params()));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  check_decoded_provider(searcher.create_provider());
  check_searches(&searcher);
  EXPECT_EQ(0u, storage->stats().workspace_waits);
  ASSERT_EQ(0, searcher.unload());
  ASSERT_EQ(0, storage->close());
  EXPECT_EQ(before, pool.used());
}

TEST_P(IVFTurboTest, BatchedQueriesMatchIndependentQueries) {
  std::vector<float> queries;
  // Cross the internal query chunk boundary, with different centroid orders.
  for (size_t q = 0; q < 35; ++q) {
    const auto &row = vectors_[(q * 19 + 7) % vectors_.size()];
    queries.insert(queries.end(), row.begin(), row.end());
    queries[queries.size() - 2] += 0.013f * q;
  }
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  for (const char *storage_name : {"FileReadStorage", "MMapFileReadStorage",
                                   "BufferReadStorage", "ChunkReadStorage"}) {
    SCOPED_TRACE(storage_name);
    auto &pool = MemoryLimitPool::get_instance();
    const auto previous = pool.capacity();
    const bool chunk = std::strcmp(storage_name, "ChunkReadStorage") == 0;
    if (chunk) {
      ASSERT_EQ(0, pool.init(32UL << 20));
    }
    auto restore = ScopeGuard::Make([&] {
      if (chunk) {
        EXPECT_EQ(0, pool.init(previous));
      }
    });
    auto storage = open_storage(storage_name);
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(search_params()));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    auto batch = searcher.create_context();
    auto single = searcher.create_context();
    ASSERT_NE(nullptr, batch);
    ASSERT_NE(nullptr, single);
    batch->set_topk(kTopK);
    single->set_topk(kTopK);
    for (uint32_t nprobe : {0U, 1U, 4U}) {
      SCOPED_TRACE(nprobe);
      auto params = search_params();
      params.set(PARAM_IVF_SEARCHER_NPROBE, nprobe);
      params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 0.35);
      ASSERT_EQ(0, batch->update(params));
      ASSERT_EQ(0, single->update(params));
      // Exercise vector fetching and a threshold that may produce empty top-k.
      batch->set_fetch_vector(nprobe == 1);
      single->set_fetch_vector(nprobe == 1);
      batch->set_threshold(nprobe == 1 ? 0.0f
                                       : std::numeric_limits<float>::max());
      single->set_threshold(batch->threshold());
      ASSERT_NO_FATAL_FAILURE(test::CheckBatchedQueries(
          searcher, queries.data(), qmeta, batch, single,
          [](uint32_t, uint64_t, float expected, float actual) {
            EXPECT_NEAR(expected, actual,
                        1e-4f * std::max(1.0f, std::abs(expected)));
          }));
    }
    // The FP16/FP32 paths must actually expose a compatible many kernel;
    // record and packed encodings must retain their existing dispatch.
    auto *ctx = dynamic_cast<IVFSearcherContext *>(batch.get());
    ASSERT_NE(nullptr, ctx);
    ASSERT_EQ(0, ctx->entity()->bind_query(queries.data(), qmeta));
    const auto type = quantizer_->type();
    EXPECT_EQ(type == turbo::QuantizeType::kFp16 ||
                  type == turbo::QuantizeType::kFp32,
              static_cast<bool>(ctx->entity()->many_distance()));
  }
}

// Exercise segment errors once per posting layout, independent of metric.
class IVFReadErrorTest : public IVFTurboTest {};

TEST_P(IVFReadErrorTest, QueryPreservesSegmentReadErrors) {
  // Fail one segment after loading a real index. The search context clones
  // the segment, so keep the fault switch shared for the retry.
  class QuerySegment : public IndexSegmentStorage::Segment {
   public:
    explicit QuerySegment(const IndexStorage::Segment::Pointer &src)
        : Segment(src, 0, src->data_size(), src->padding_size(),
                  src->data_crc()) {}
    IndexStorage::Segment::Pointer clone() override {
      return shared_from_this();
    }
    size_t read(size_t off, IndexStorage::MemoryBlock &block,
                size_t len) override {
      if (error && !allow_one_read) return 0;
      allow_one_read = false;
      return Segment::read(off, block, len);
    }
    size_t read_scatter(size_t off, ScatterBlock &block, size_t len) override {
      return error ? 0 : Segment::read_scatter(off, block, len);
    }
    size_t fetch(size_t off, void *out, size_t len) const override {
      return error ? 0 : Segment::fetch(off, out, len);
    }
    int read_error() const override {
      return error ? error : Segment::read_error();
    }
    int error{0};
    bool allow_one_read{false};
  };

  auto file = open_storage("MMapFileReadStorage");
  ASSERT_NE(nullptr, file);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  for (const auto &id :
       {IVF_INVERTED_META_SEG_ID, IVF_KEYS_SEG_ID, IVF_INVERTED_BODY_SEG_ID,
        IVF_MAPPING_SEG_ID, IVF_OFFSETS_SEG_ID}) {
    SCOPED_TRACE(id);
    auto storage = std::make_shared<test::TestSegmentStorage>();
    storage->segments = file->get_all();
    auto &segment = storage->segments.at(id);
    auto fault = std::make_shared<QuerySegment>(segment);
    segment = fault;
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(search_params()));
    ASSERT_EQ(0, searcher.load(storage, nullptr));
    auto ctx = searcher.create_context();
    auto filtered = searcher.create_context();
    ASSERT_NE(nullptr, ctx);
    ASSERT_NE(nullptr, filtered);
    ctx->set_topk(kTopK);
    filtered->set_topk(kTopK);
    filtered->set_filter([](uint64_t key) { return key == Key(1); });
    for (int error :
         {IndexError_NoMemory, IndexError_ReadData, IndexError_Success}) {
      SCOPED_TRACE(error);
      fault->error = error;
      if (id != IVF_MAPPING_SEG_ID && id != IVF_OFFSETS_SEG_ID) {
        EXPECT_EQ(error, searcher.search_impl(queries_.data(), qmeta, ctx));
        EXPECT_EQ(error,
                  searcher.search_bf_impl(queries_.data(), qmeta, filtered));
        EXPECT_EQ(error, searcher.search_bf_impl(queries_.data(), qmeta,
                                                 kQueryCount, ctx));
      } else {
        // Fail the second vector fetch to exercise partial-result cleanup.
        fault->allow_one_read = id == IVF_OFFSETS_SEG_ID;
        ctx->set_fetch_vector(true);
        EXPECT_EQ(error, searcher.search_impl(queries_.data(), qmeta, ctx));
        if (error) EXPECT_TRUE(ctx->result().empty());
        ctx->set_fetch_vector(false);
      }
      if (id != IVF_INVERTED_META_SEG_ID) {
        EXPECT_EQ(error, searcher.search_bf_by_p_keys_impl(
                             queries_.data(), {{Key(7)}}, qmeta, 1, ctx));
      }
    }
    EXPECT_FALSE(ctx->result().empty());
  }
}

INSTANTIATE_TEST_SUITE_P(
    PostingLayouts, IVFReadErrorTest,
    testing::Values(TurboCase{"Fp32Quantizer", "SquaredEuclidean"},
                    TurboCase{"PqInt4Quantizer", "SquaredEuclidean"}));

TEST_P(IVFTurboTest, ManyDistanceAcrossStoragePages) {
  const auto type = quantizer_->type();
  if (type != turbo::QuantizeType::kFp16 &&
      type != turbo::QuantizeType::kFp32) {
    GTEST_SKIP() << "This path supports row-major FP16/FP32 postings only";
  }
  auto &pool = PoolPayloadBudget::get_instance();
  const auto capacity = pool.capacity();
  ASSERT_EQ(0u, pool.used());
  ASSERT_EQ(0, pool.init(8 * 1024 * 1024));
  auto cleanup = ScopeGuard::Make([&]() {
    EXPECT_EQ(0u, pool.used());
    EXPECT_EQ(0, pool.init(capacity));
  });
  auto posting_meta = quantizer_->meta();
  posting_meta.set_major_order(IndexMeta::MO_ROW);
  const size_t count = 3 * kVectorPageSize / posting_meta.element_size() + 7;
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, dumper->create(path_ + ".format"));
    IVFDumper postings(posting_meta, dumper, 1, 32);
    for (size_t i = 0; i < count; ++i) {
      ASSERT_EQ(0, postings.dump_inverted_vector(
                       0, Key(i), codes_[i % codes_.size()].data()));
    }
    ASSERT_EQ(0, postings.dump_inverted_vector_finished());
    if (!legacy) ASSERT_EQ(0, postings.dump_turbo_quantizer(quantizer_));
    ASSERT_EQ(0, IndexHelper::SerializeToDumper(meta_, dumper.get()));
    ASSERT_EQ(0, dumper->close());
    auto storage = IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, storage->init(ailego::Params()));
    ASSERT_EQ(0, storage->open(path_ + ".format", false));
    IVFEntity entity;
    ASSERT_EQ(0, entity.load(storage));
    std::vector<turbo::DistanceImpl> queries;
    std::vector<IndexDocumentHeap> expected, actual;
    std::vector<IndexContext::Stats> stats(3);
    for (size_t q = 0; q < 3; ++q) {
      const void *query = queries_.data() + q * kDimension;
      IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
      std::string encoded;
      if (legacy) {
        IndexQueryMeta encoded_meta;
        ASSERT_EQ(0,
                  quantizer_->quantize(query, qmeta, &encoded, &encoded_meta));
        query = encoded.data();
        qmeta = encoded_meta;
      }
      ASSERT_EQ(0, entity.bind_query(query, qmeta));
      queries.push_back(entity.query_distance());
      expected.emplace_back(kTopK);
      actual.emplace_back(kTopK);
      uint32_t scanned = 0;
      ASSERT_EQ(0,
                entity.search(0, query, &scanned, &expected.back(), &stats[q]));
      ASSERT_EQ(count, scanned);
      expected.back().sort();
    }
    auto kernel = entity.many_distance();
    ASSERT_TRUE(kernel);
    std::vector<const turbo::DistanceImpl *> handles;
    std::vector<IndexDocumentHeap *> heaps;
    std::vector<IndexContext::Stats *> counters;
    for (size_t q = 0; q < 3; ++q) {
      handles.push_back(&queries[q]);
      heaps.push_back(&actual[q]);
      stats[q].set_dist_calced_count(0);
      counters.push_back(&stats[q]);
    }
    size_t calls = 0, fragments = 0;
    const turbo::ManyToManyDistanceFunc traced =
        [&](const void *const *rows, const void *const *query_ptrs, size_t m,
            size_t n, size_t dim, float *out, const void *const *extra) {
          ++calls;
          if (m < 32) ++fragments;
          EXPECT_EQ(3u, n);
          kernel(rows, query_ptrs, m, n, dim, out, extra);
        };
    uint32_t scanned = 0;
    ASSERT_EQ(
        0, entity.search_many(0, handles, traced, heaps, counters, &scanned));
    EXPECT_EQ(count, scanned);
    EXPECT_GT(calls, 0u);
    // A partially filled final block accounts for at most one fragment.
    EXPECT_GT(fragments, 1u);
    for (size_t q = 0; q < 3; ++q) {
      actual[q].sort();
      ASSERT_EQ(expected[q].size(), actual[q].size());
      EXPECT_EQ(count, stats[q].dist_calced_count());
      for (size_t i = 0; i < actual[q].size(); ++i) {
        EXPECT_EQ(expected[q][i].key(), actual[q][i].key());
        EXPECT_NEAR(expected[q][i].score(), actual[q][i].score(), 1e-4f);
      }
    }
  }
}

TEST_P(IVFTurboTest, PostingFormatDetection) {
  for (bool future_version : {false, true}) {
    SCOPED_TRACE(future_version);
    auto posting_meta = quantizer_->meta();
    posting_meta.set_quantizer(meta_.quantizer_name(),
                               meta_.quantizer_revision(),
                               meta_.quantizer_params());
    posting_meta.set_major_order(IndexMeta::MO_ROW);
    posting_meta.mutable_attributes()->erase(
        IVF_TURBO_FORMAT_VERSION_ATTRIBUTE);
    if (future_version) {
      posting_meta.mutable_attributes()->set(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE,
                                             kIVFTurboFormatVersion + 1);
    }
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path_ + ".format"));
    // Reproduce the earlier Turbo format without the new metadata attribute.
    IVFDumper postings(posting_meta, dumper, 1, 8);
    for (size_t i = 0; i < codes_.size(); ++i) {
      ASSERT_EQ(0, postings.dump_inverted_vector(0, Key(i), codes_[i].data()));
    }
    ASSERT_EQ(0, postings.dump_inverted_vector_finished());
    ASSERT_EQ(0, postings.dump_turbo_quantizer(quantizer_));
    ASSERT_EQ(0, IndexHelper::SerializeToDumper(meta_, dumper.get()));
    ASSERT_EQ(0, dumper->close());
    auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(ailego::Params()));
    ASSERT_EQ(0, storage->open(path_ + ".format", false));
    IVFEntity entity;
    if (future_version) {
      EXPECT_EQ(IndexError_InvalidFormat, entity.load(storage));
    } else {
      ASSERT_EQ(0, entity.load(storage));
      ASSERT_NE(nullptr, entity.quantizer());
      for (size_t i = 0; i < codes_.size(); ++i) {
        IndexStorage::MemoryBlock code;
        ASSERT_EQ(0, entity.get_vector_by_key(Key(i), code));
        ASSERT_NE(nullptr, code.data());
        EXPECT_EQ(0,
                  std::memcmp(codes_[i].data(), code.data(), codes_[i].size()));
      }
    }
  }
}

TEST_P(IVFTurboTest, ProviderConcurrentReadsKeepReturnedBytesStable) {
  for (const char *storage_name :
       {"FileReadStorage", "MMapFileReadStorage", "BufferReadStorage"}) {
    SCOPED_TRACE(storage_name);
    auto storage = open_storage(storage_name);
    ASSERT_NE(nullptr, storage);
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(search_params()));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    auto provider = searcher.create_provider();
    ASSERT_NE(nullptr, provider);
    auto iterator = provider->create_iterator();
    ASSERT_NE(nullptr, iterator);

    const auto *first = static_cast<const char *>(provider->get_vector(Key(0)));
    ASSERT_NE(nullptr, first);
    const std::string expected(first, provider->element_size());
    IndexStorage::MemoryBlock owned;
    ASSERT_EQ(0, provider->get_vector(Key(0), owned));
    // Start without priming iterator data or its lazy mapping cache.
    std::vector<std::future<void>> readers;
    for (size_t worker = 1; worker <= 4; ++worker) {
      readers.push_back(std::async(std::launch::async, [&, worker]() {
        auto other = provider->create_iterator();
        ASSERT_NE(nullptr, other);
        for (size_t i = 0; i < worker; ++i) {
          other->next();
        }
        for (size_t repeat = 0; repeat < 32; ++repeat) {
          ASSERT_TRUE(iterator->is_valid());
          EXPECT_EQ(Key(0), iterator->key());
          const void *data = iterator->data();
          ASSERT_NE(nullptr, data);
          ASSERT_NE(nullptr, other->data());
          ASSERT_NE(nullptr, provider->get_vector(Key(worker)));
          EXPECT_EQ(0, std::memcmp(expected.data(), data, expected.size()));
          EXPECT_EQ(0, iterator->status());
        }
      }));
    }
    for (auto &reader : readers) {
      reader.get();
    }
    EXPECT_EQ(0, std::memcmp(expected.data(), first, expected.size()));
    ASSERT_NE(nullptr, provider->get_vector(Key(5)));
    EXPECT_EQ(0, std::memcmp(expected.data(), owned.data(), expected.size()));
    EXPECT_EQ(0,
              std::memcmp(expected.data(), iterator->data(), expected.size()));
    iterator->next();
    EXPECT_EQ(Key(1), iterator->key());
    const void *second = provider->get_vector(Key(1));
    ASSERT_NE(nullptr, second);
    ASSERT_NE(nullptr, iterator->data());
    EXPECT_EQ(0, std::memcmp(second, iterator->data(), expected.size()));
  }
}

TEST_P(IVFTurboTest, RawQueriesAndPostingCodesSurviveReopen) {
  // No quantizer is injected: all storage implementations must reconstruct
  // it from the dedicated persisted metadata and serialized state.
  for (const char *storage_name :
       {"FileReadStorage", "MMapFileReadStorage", "BufferReadStorage"}) {
    SCOPED_TRACE(storage_name);
    auto storage = open_storage(storage_name);
    ASSERT_NE(nullptr, storage);
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(search_params()));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    ASSERT_NE(nullptr, searcher.quantizer());
    EXPECT_EQ(kDimension, searcher.meta().dimension());
    EXPECT_EQ(IndexMeta::DataType::DT_FP32, searcher.meta().data_type());
    check_decoded_provider(searcher.create_provider());
    check_searches(&searcher);
    auto retained_context = searcher.create_context();
    ASSERT_NE(nullptr, retained_context);
    retained_context->set_topk(kTopK);
    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
    ASSERT_EQ(0,
              searcher.search_impl(queries_.data(), qmeta, retained_context));
    ASSERT_EQ(0, searcher.unload());
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
    ASSERT_EQ(0,
              searcher.search_impl(queries_.data(), qmeta, retained_context));
    check_result(retained_context->result(0), queries_.data(), false);
    ASSERT_EQ(0, searcher.unload());
  }

  auto storage = open_storage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  IVFStreamer streamer;
  ASSERT_EQ(0, streamer.init(meta_, search_params()));
  ASSERT_EQ(0, streamer.open(storage));
  ASSERT_NE(nullptr, streamer.quantizer());
  check_decoded_provider(streamer.create_provider());
  for (size_t i = 0; i < codes_.size(); ++i) {
    IndexStorage::MemoryBlock block;
    ASSERT_EQ(0,
              streamer.get_vector_by_id(static_cast<uint32_t>(Key(i)), block));
    ASSERT_NE(nullptr, block.data());
    EXPECT_EQ(0, std::memcmp(codes_[i].data(), block.data(), codes_[i].size()));
  }
  check_searches(&streamer);
  ASSERT_EQ(0, streamer.close());

  {
    // Even stateless Turbo quantizers require the state segment when marked.
    auto missing_state = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, missing_state);
    ASSERT_EQ(0, missing_state->init(ailego::Params()));
    ASSERT_EQ(0, missing_state->open(path_ + ".missing", false));
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(search_params()));
    EXPECT_EQ(IndexError_InvalidFormat,
              searcher.load(missing_state, IndexMetric::Pointer()));
    IVFStreamer missing_streamer;
    ASSERT_EQ(0, missing_streamer.init(meta_, search_params()));
    EXPECT_EQ(IndexError_InvalidFormat, missing_streamer.open(missing_state));
  }
}

INSTANTIATE_TEST_SUITE_P(
    ScalarFormatsAndMetrics, IVFTurboTest,
    testing::Combine(testing::Values("Fp32Quantizer", "Fp16Quantizer",
                                     "Int8Quantizer", "Int4Quantizer"),
                     testing::Values("SquaredEuclidean", "InnerProduct",
                                     "Cosine")),
    [](const testing::TestParamInfo<TurboCase> &info) {
      return std::string(std::get<0>(info.param)) + "_" +
             std::get<1>(info.param);
    });

INSTANTIATE_TEST_SUITE_P(TrainedCodebook, IVFTurboTest,
                         testing::Values(TurboCase{"PqInt4Quantizer",
                                                   "SquaredEuclidean"}));

TEST(IVFTurboConfiguration, NullOptionalQuantizerUsesLegacyInitialization) {
  IndexMeta meta;
  meta.set_meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  IVFSearcher searcher;
  EXPECT_EQ(0, searcher.init(ailego::Params(), nullptr));
  IVFStreamer streamer;
  EXPECT_EQ(0, streamer.init(meta, ailego::Params(), nullptr));
  IVFBuilder builder;
  ailego::Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  EXPECT_EQ(0, builder.init(meta, params, nullptr));
}

class FixedAngularTrainer : public IndexTrainer {
 public:
  FixedAngularTrainer(IndexMeta meta, IndexBundle::Pointer bundle)
      : meta_(std::move(meta)), bundle_(std::move(bundle)) {}
  int init(const IndexMeta &, const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int train(IndexThreads::Pointer, IndexHolder::Pointer) override {
    return 0;
  }
  int load(IndexStorage::Pointer) override {
    return 0;
  }
  int dump(const IndexDumper::Pointer &) override {
    return 0;
  }
  const IndexMeta &meta() const override {
    return meta_;
  }
  const Stats &stats() const override {
    return stats_;
  }
  IndexBundle::Pointer indexes() const override {
    return bundle_;
  }

 private:
  IndexMeta meta_;
  IndexBundle::Pointer bundle_;
  Stats stats_;
};

TEST(IVFTurboCentroids, CosineNprobeUsesEveryCoordinateAndIgnoresVectorNorm) {
  constexpr uint32_t dim = 8;
  constexpr uint32_t group_size = 6;
  const std::string path = "ivf_turbo_cosine_nprobe.index";
  struct Cleanup {
    const std::string &path;
    ~Cleanup() {
      ailego::File::RemovePath(path);
    }
  } cleanup{path};
  ailego::File::RemovePath(path);
  IndexMeta meta;
  meta.set_meta(IndexMeta::DT_FP32, dim);
  meta.set_metric("Cosine", 0, ailego::Params());
  meta.set_quantizer("Int8Quantizer", 0, ailego::Params());
  auto quantizer = IndexFactory::CreateQuantizer("Int8Quantizer");
  ASSERT_NE(nullptr, quantizer);
  ASSERT_EQ(0, quantizer->init(meta, ailego::Params()));

  auto holder = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(dim);
  for (uint32_t group = 0; group < 2; ++group) {
    for (uint32_t i = 0; i < group_size; ++i) {
      ailego::NumericalVector<float> vector(dim);
      std::fill(vector.data(), vector.data() + dim, 0.0f);
      const float scale = static_cast<float>(1U << i) + group * 0.25f;
      vector[0] = scale;
      // The final logical coordinate distinguishes the two angular groups.
      // Dropping it as an implicit norm tail makes their directions identical.
      vector[dim - 1] = (group == 0 ? 3.0f : -3.0f) * scale;
      holder->emplace(group * group_size + i, vector);
    }
  }
  ailego::Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params.set(PARAM_IVF_BUILDER_THREAD_COUNT, 1U);
  IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params, quantizer));
  // Known centers isolate centroid assignment and query transformation from
  // K-means random initialization on a corpus with only two distinct angles.
  auto converter = IndexFactory::CreateConverter("CosineFp32Converter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(meta, ailego::Params()));
  auto trainer_meta = converter->meta();
  trainer_meta.set_quantizer("", 0, ailego::Params());
  IndexCluster::CentroidList centroids;
  const float norm = std::sqrt(10.0f);
  for (uint32_t group = 0; group < 2; ++group) {
    ailego::NumericalVector<float> center(dim + 1);
    std::fill(center.data(), center.data() + dim + 1, 0.0f);
    center[0] = 1.0f / norm;
    center[dim - 1] = (group == 0 ? 3.0f : -3.0f) / norm;
    center[dim] = norm;
    IndexCluster::Centroid centroid;
    centroid.set_feature(center);
    centroids.emplace_back(std::move(centroid));
  }
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(trainer_meta, centroids, &bundle));
  ASSERT_EQ(0, builder.train(std::make_shared<FixedAngularTrainer>(
                   trainer_meta, std::move(bundle))));
  ASSERT_NE(nullptr, builder.centroid_index());
  ASSERT_EQ(2U, builder.centroid_index()->centroids_count());
  EXPECT_EQ("CosineFp32Converter",
            builder.centroid_index()->meta().converter_name());
  EXPECT_EQ(dim + 1, builder.centroid_index()->meta().dimension());
  ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder));
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(ailego::Params()));
  ASSERT_EQ(0, storage->open(path, false));
  auto segment = storage->get(IVF_CENTROID_SEG_ID);
  ASSERT_NE(nullptr, segment);
  IndexSegmentStorage centroid_storage(segment);
  ASSERT_EQ(0, centroid_storage.open("", false));
  IndexMeta centroid_meta;
  ASSERT_EQ(0, IndexHelper::DeserializeFromStorage(&centroid_storage,
                                                   &centroid_meta));
  EXPECT_EQ("CosineFp32Converter", centroid_meta.converter_name());
  EXPECT_EQ(dim + 1, centroid_meta.dimension());

  ailego::Params search_params;
  search_params.set(PARAM_IVF_SEARCHER_NPROBE, 1U);
  search_params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
  search_params.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(search_params));
  ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));
  auto context = searcher.create_context();
  ASSERT_NE(nullptr, context);
  auto *ivf_context = dynamic_cast<IVFSearcherContext *>(context.get());
  ASSERT_NE(nullptr, ivf_context);
  EXPECT_EQ(0U, ivf_context->bruteforce_threshold());
  // BF would return all twelve records; nprobe=1 must return only six.
  context->set_topk(2 * group_size);
  std::vector<float> queries(2 * dim, 0.0f);
  queries[0] = 0.125f;
  queries[dim - 1] = 0.375f;
  queries[dim] = 40.0f;
  queries[2 * dim - 1] = -120.0f;
  ASSERT_EQ(0, searcher.search_impl(queries.data(),
                                    IndexQueryMeta(IndexMeta::DT_FP32, dim), 2,
                                    context));
  for (uint32_t group = 0; group < 2; ++group) {
    EXPECT_EQ(1U, ivf_context->centroid_searcher_ctx()->result(group).size());
    const auto &result = context->result(group);
    ASSERT_EQ(group_size, result.size());
    for (const auto &doc : result) {
      EXPECT_EQ(group, doc.key() / group_size);
      EXPECT_NEAR(0.0f, doc.score(), 0.001f);
    }
  }
  ASSERT_EQ(0, searcher.unload());
}

TEST_F(IVFSearcherTest, CentroidRankingSkipsIdMapUnderTightBudget) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t prev_cap = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(prev_cap)); });

  static constexpr uint32_t kDim = 8;
  static constexpr uint32_t kCentroids = 1024;
  static constexpr uint32_t kCentroidTopK = 8;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  std::vector<float> vals(kCentroids);
  for (uint32_t i = 0; i < kCentroids; ++i) {
    vals[i] = static_cast<float>((i * 257u + 13u) % kCentroids);
  }
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  for (uint32_t i = 0; i < kCentroids; ++i) {
    ASSERT_TRUE(holder->emplace(i, NumericalVector<float>(kDim, vals[i])));
  }

  IVFBuilder builder;
  Params bparams;
  bparams.set(PARAM_IVF_BUILDER_CENTROID_COUNT, std::to_string(kCentroids));
  ASSERT_EQ(0, builder.init(meta, bparams));
  ASSERT_EQ(0, builder.train(CreateFixedCentroidTrainer(meta, vals)));
  ASSERT_EQ(0, builder.build(IndexThreads::Pointer(), holder));

  const std::string path = "ivf_centroid_ranking_no_id_map.index";
  const auto cleanup = ScopeGuard::Make([&] { File::Delete(path); });
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());

  static constexpr float kQuery = 300.25f;
  std::vector<float> query(kDim, kQuery);
  std::vector<uint32_t> expected(kCentroids);
  std::iota(expected.begin(), expected.end(), 0u);
  std::sort(expected.begin(), expected.end(), [&](uint32_t a, uint32_t b) {
    const float da = std::fabs(vals[a] - kQuery);
    const float db = std::fabs(vals[b] - kQuery);
    return da != db ? da < db : a < b;
  });

  for (const char *backend : {"MMapFileReadStorage", "BufferReadStorage"}) {
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(path, false));
    const size_t headroom = std::string(backend) == "BufferReadStorage"
                                ? 192UL * 1024
                                : 32UL * 1024;
    const size_t held = budget.available() - headroom;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });

    Params sparams;
    sparams.set(PARAM_IVF_SEARCHER_NPROBE, kCentroidTopK);
    sparams.set(PARAM_IVF_SEARCHER_SCAN_RATIO, 1.0);
    sparams.set(PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
    IVFSearcher searcher;
    ASSERT_EQ(0, searcher.init(sparams));
    ASSERT_EQ(0, searcher.load(storage, IndexMetric::Pointer()));

    auto ctx = searcher.create_context();
    ctx->set_topk(kCentroidTopK);
    ASSERT_EQ(
        0, searcher.search_impl(query.data(),
                                IndexQueryMeta(IndexMeta::DT_FP32, kDim), ctx));
    ASSERT_EQ(kCentroidTopK, ctx->result().size());
    for (uint32_t i = 0; i < kCentroidTopK; ++i)
      EXPECT_EQ(expected[i], ctx->result()[i].key());
    ctx.reset();
    ASSERT_EQ(0, searcher.unload());
    ASSERT_EQ(0, storage->close());
  }
}

}  // namespace
}  // namespace core
}  // namespace zvec
