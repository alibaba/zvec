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
#include <tuple>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_framework.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/flat/flat_utility.h"
#include "tests/test_util.h"
#include "utility/budgeted_input_policy.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

using namespace zvec::core;
using namespace zvec::ailego;

namespace {

class FlatMemoryLifetimeTest
    : public testing::TestWithParam<std::tuple<const char *, bool>> {
 protected:
  static constexpr size_t kDimension = 8;
  static constexpr size_t kCount = 67;
  const std::string path_ = "flat_memory_lifetime_test/index";
  IndexStorage::Pointer storage_;
  IndexSearcher::Pointer searcher_;

  static uint64_t key(size_t id) {
    return 1000 + id * 7;
  }

  static float value(size_t id, size_t dim) {
    return static_cast<float>(id * 100 + dim);
  }

  void check_vector(const void *data, size_t id) {
    ASSERT_NE(nullptr, data);
    for (size_t d = 0; d < kDimension; ++d) {
      EXPECT_FLOAT_EQ(value(id, d), static_cast<const float *>(data)[d]);
    }
  }

  void SetUp() override {
    zvec::test_util::RemoveTestPath("flat_memory_lifetime_test");
    ::zvec::ailego::PoolPayloadBudget::get_instance().init(64UL * 1024 * 1024);
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDimension);
    for (size_t id = 0; id < kCount; ++id) {
      NumericalVector<float> vector(kDimension);
      for (size_t d = 0; d < kDimension; ++d) vector[d] = value(id, d);
      ASSERT_TRUE(holder->emplace(key(id), vector));
    }
    IndexMeta meta(IndexMeta::DT_FP32, kDimension);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(std::get<1>(GetParam()) ? IndexMeta::MO_COLUMN
                                                 : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, builder);
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(path_));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    storage_ = IndexFactory::CreateStorage(std::get<0>(GetParam()));
    searcher_ = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, storage_);
    ASSERT_NE(nullptr, searcher_);
    ASSERT_EQ(0, storage_->init(Params()));
    ASSERT_EQ(0, storage_->open(path_, false));
    ASSERT_EQ(0, searcher_->init(Params()));
    ASSERT_EQ(0, searcher_->load(storage_, nullptr));
  }

  void TearDown() override {
    if (searcher_) searcher_->unload();
    searcher_.reset();
    if (storage_) storage_->close();
    storage_.reset();
    zvec::test_util::RemoveTestPath("flat_memory_lifetime_test");
  }
};

TEST_P(FlatMemoryLifetimeTest, LegacyPointerSurvivesTemporaryProvider) {
  check_vector(searcher_->get_vector(key(3)), 3);
  check_vector(searcher_->get_vector(key(kCount - 1)), kCount - 1);
}

TEST_P(FlatMemoryLifetimeTest, CallerBlocksSurviveProviderAndLaterReads) {
  IndexStorage::MemoryBlock first, tail, copy;
  auto provider = searcher_->create_provider();
  ASSERT_NE(nullptr, provider);
  ASSERT_EQ(0, provider->get_vector(key(3), first));
  copy = first;
  ASSERT_EQ(0, provider->get_vector(key(kCount - 1), tail));
  provider.reset();
  first.reset();
  check_vector(copy.data(), 3);
  check_vector(tail.data(), kCount - 1);

  IndexStorage::MemoryBlock direct;
  ASSERT_EQ(0, searcher_->get_vector(key(35), direct));
  for (size_t id = 0; id < kCount; ++id) {
    check_vector(searcher_->get_vector(key(id)), id);
  }
  check_vector(direct.data(), 35);
  check_vector(copy.data(), 3);
  check_vector(tail.data(), kCount - 1);
  EXPECT_NE(0, searcher_->get_vector(1, direct));
  EXPECT_EQ(nullptr, direct.data());
}

TEST_P(FlatMemoryLifetimeTest, GroupResultsRetainVectorsAndUsePrimaryKeys) {
  auto context = searcher_->create_context();
  ASSERT_NE(nullptr, context);
  context->set_group_params(3, 3);
  context->set_group_by([](uint64_t primary_key) {
    return std::to_string(((primary_key - 1000) / 7) % 3);
  });
  context->set_fetch_vector(true);
  NumericalVector<float> query(kDimension);
  for (size_t d = 0; d < kDimension; ++d) query[d] = value(31, d);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  ASSERT_EQ(0, searcher_->search_impl(query.data(), qmeta, context));
  auto groups = context->group_result();
  ASSERT_EQ(3u, groups.size());

  // Returned vectors survive later reads and context destruction while the
  // storage stays open.
  for (size_t id = 0; id < kCount; ++id) {
    check_vector(searcher_->get_vector(key(id)), id);
  }
  context.reset();
  for (const auto &group : groups) {
    ASSERT_EQ(3u, group.docs().size());
    for (const auto &doc : group.docs()) {
      ASSERT_LT(doc.index(), kCount);
      EXPECT_EQ(key(doc.index()), doc.key());
      EXPECT_EQ(std::to_string(doc.index() % 3), group.group_id());
      check_vector(doc.vector(), doc.index());
    }
  }

  context = searcher_->create_context();
  context->set_group_params(3, 3);
  context->set_group_by([](uint64_t primary_key) {
    return std::to_string(((primary_key - 1000) / 7) % 3);
  });
  context->set_fetch_vector(true);
  std::vector<std::vector<uint64_t>> keys(1);
  for (size_t id = 0; id < kCount; ++id) keys[0].push_back(key(id));
  ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), keys, qmeta,
                                                   context));
  auto keyed_groups = context->group_result();
  context.reset();
  ASSERT_EQ(groups.size(), keyed_groups.size());
  for (const auto &group : keyed_groups) {
    ASSERT_EQ(3u, group.docs().size());
    for (const auto &doc : group.docs()) {
      ASSERT_LT(doc.index(), kCount);
      EXPECT_EQ(key(doc.index()), doc.key());
      check_vector(doc.vector(), doc.index());
    }
  }
}

INSTANTIATE_TEST_SUITE_P(
    Backends, FlatMemoryLifetimeTest,
    testing::Combine(testing::Values("FileReadStorage", "BufferReadStorage",
                                     "MMapFileReadStorage"),
                     testing::Bool()));

class FlatSearcherBudgetTest : public testing::Test {
 protected:
  const std::string path_ = "flat_searcher_budget_test/index";
  size_t original_capacity_{0};

  void SetUp() override {
    original_capacity_ = PoolPayloadBudget::get_instance().capacity();
    ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64UL << 20));
    zvec::test_util::RemoveTestPath("flat_searcher_budget_test");
  }
  void TearDown() override {
    EXPECT_EQ(0, PoolPayloadBudget::get_instance().init(original_capacity_));
    zvec::test_util::RemoveTestPath("flat_searcher_budget_test");
  }

  template <typename Fn>
  static void with_headroom(size_t headroom, Fn &&fn) {
    auto &budget = PoolPayloadBudget::get_instance();
    auto &queue = BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16; ++i)
      queue.reclaim_for_allocation(budget.capacity());
    MemoryReservation hold;
    if (budget.available() > headroom) hold.add(budget.available() - headroom);
    fn();
  }

  static void build_flat(const std::string &out_path, size_t dim, bool col,
                         const IndexHolder::Pointer &holder) {
    IndexMeta meta(IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(col ? IndexMeta::MO_COLUMN : IndexMeta::MO_ROW);
    auto b = IndexFactory::CreateBuilder("FlatBuilder");
    auto d = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, b->init(meta, Params()));
    ASSERT_EQ(0, d->create(out_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(b, holder, d));
    ASSERT_EQ(0, d->close());
  }
};

TEST_F(FlatSearcherBudgetTest, DumpChargesKeysAndMappingTogether) {
  struct Holder : MultiPassIndexHolder<IndexMeta::DT_FP32>,
                  BudgetedInputPolicy {
    explicit Holder(size_t dim) : MultiPassIndexHolder(dim) {}
    bool budget_workspace() const override {
      return budgeted;
    }
    bool budgeted{true};
  };
  constexpr size_t kRows = 4096, kDim = 4;
  auto holder = std::make_shared<Holder>(kDim);
  NumericalVector<float> row(kDim, 1.f);
  for (size_t i = 0; i < kRows; ++i) {
    ASSERT_TRUE(holder->emplace(kRows - i, row));
  }

  auto &pool = PoolPayloadBudget::get_instance();
  for (bool col : {false, true}) {
    SCOPED_TRACE(col);
    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(col ? IndexMeta::MO_COLUMN : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    ASSERT_NE(nullptr, builder);
    ASSERT_EQ(0, builder->init(meta, Params()));
    holder->budgeted = true;
    ASSERT_EQ(0, builder->build(holder));
    // Either array fits alone, but mapping needs the keys for sorting.
    with_headroom(kRows * 10, [&] {
      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_NE(nullptr, dumper);
      ASSERT_EQ(0, dumper->create(path_));
      const size_t baseline = pool.external_used();
      EXPECT_EQ(IndexError_NoMemory, builder->dump(dumper));
      EXPECT_EQ(baseline, pool.external_used());
    });
    with_headroom(kRows * 13, [&] { build_flat(path_, kDim, col, holder); });
    holder->budgeted = false;
    with_headroom(0, [&] { build_flat(path_, kDim, col, holder); });
  }
}

TEST_F(FlatSearcherBudgetTest, GroupByDuplicateKeysAndColumnMMapZeroBudget) {
  constexpr size_t kDim = 8;
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);

  // 1) Duplicate primary keys resolve to last row for scoring & vector fetch
  // while preserving original row indices, and filter/group_by alternate.
  {
    const std::string idx_path = path_ + "_dup";
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    ASSERT_TRUE(holder->emplace(101u, NumericalVector<float>(kDim, 0.0f)));
    ASSERT_TRUE(holder->emplace(101u, NumericalVector<float>(kDim, 10.0f)));
    ASSERT_TRUE(holder->emplace(202u, NumericalVector<float>(kDim, 1.0f)));
    ASSERT_NO_FATAL_FAILURE(build_flat(idx_path, kDim, false, holder));

    auto stg = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto srch = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, stg->init({}));
    ASSERT_EQ(0, stg->open(idx_path, false));
    Params no_id_map;
    no_id_map.set(PARAM_FLAT_USE_ID_MAP, false);
    ASSERT_EQ(0, srch->init(no_id_map));
    ASSERT_EQ(0, srch->load(stg, nullptr));

    uint64_t cached = 0;
    auto ctx = srch->create_context();
    ctx->set_group_params(2, 2);
    ctx->set_fetch_vector(true);
    ctx->set_filter([&](uint64_t k) {
      cached = k;
      return false;
    });
    ctx->set_group_by([&](uint64_t) { return std::to_string(cached); });

    const std::vector<float> q(kDim, 0.0f);
    ASSERT_EQ(0, srch->search_impl(q.data(), qmeta, ctx));
    ASSERT_EQ(2U, ctx->group_result().size());
    EXPECT_EQ("202", ctx->group_result()[0].group_id());
    EXPECT_FLOAT_EQ(8.0f, ctx->group_result()[0].docs()[0].score());
    EXPECT_EQ("101", ctx->group_result()[1].group_id());
    ASSERT_EQ(2U, ctx->group_result()[1].docs().size());
    EXPECT_FLOAT_EQ(800.0f, ctx->group_result()[1].docs()[0].score());
    EXPECT_FLOAT_EQ(10.0f, static_cast<const float *>(
                               ctx->group_result()[1].docs()[0].vector())[0]);
    ASSERT_EQ(0, srch->unload());
    ASSERT_EQ(0, stg->close());
  }

  // 2) Column-major MMap read/search succeeds under 0 Buffer Pool headroom,
  // while BufferReadStorage returns NoMemory.
  {
    constexpr size_t kRows = 40;
    const std::string idx_path = path_ + "_col";
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    for (size_t i = 0; i < kRows; ++i) {
      ASSERT_TRUE(
          holder->emplace(10u + i, NumericalVector<float>(kDim, float(i + 1))));
    }
    ASSERT_NO_FATAL_FAILURE(build_flat(idx_path, kDim, true, holder));
    const std::vector<float> q(kDim, 1.0f);
    const std::vector<std::vector<uint64_t>> cands{{10u, 11u}};

    for (bool bp : {false, true}) {
      auto stg = IndexFactory::CreateStorage(bp ? "BufferReadStorage"
                                                : "MMapFileReadStorage");
      auto srch = IndexFactory::CreateSearcher("FlatSearcher");
      ASSERT_EQ(0, stg->init({}));
      ASSERT_EQ(0, stg->open(idx_path, false));
      ASSERT_EQ(0, srch->init({}));
      ASSERT_EQ(0, srch->load(stg, nullptr));
      auto ctx = srch->create_context();
      ctx->set_topk(2);
      with_headroom(0, [&] {
        IndexStorage::MemoryBlock vec;
        if (bp) {
          EXPECT_EQ(IndexError_NoMemory, srch->get_vector(10u, vec));
        } else {
          ASSERT_EQ(0, srch->get_vector(27u, vec));
          IndexStorage::MemoryBlock copy(vec);
          EXPECT_EQ(vec.data(), copy.data());
          EXPECT_FLOAT_EQ(18.0f, static_cast<const float *>(copy.data())[0]);
          ASSERT_EQ(
              0, srch->search_bf_by_p_keys_impl(q.data(), cands, qmeta, ctx));
          ASSERT_EQ(2U, ctx->result().size());
        }
      });
      ctx.reset();
      ASSERT_EQ(0, srch->unload());
      ASSERT_EQ(0, stg->close());
    }
  }
}

TEST_F(FlatSearcherBudgetTest,
       UnfilteredTailBatchReleasesFeaturePinBeforeKeyLookup) {
  constexpr size_t kDim = 4;
  constexpr uint64_t kBaseKey = 1000;
  const size_t kRows = (kVectorPageSize / sizeof(uint64_t)) * 2 + 21;
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
  const std::array<float, 2 * kDim> queries{
      0.0f, 0.0f, 0.0f, 0.0f, static_cast<float>(kRows - 1), 0.0f, 0.0f, 0.0f};

  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  NumericalVector<float> vec(kDim, 0.0f);
  for (size_t i = 0; i < kRows; ++i) {
    vec[0] = static_cast<float>(i);
    ASSERT_TRUE(holder->emplace(kBaseKey + i * 7, vec));
  }

  for (bool col : {false, true}) {
    const std::string dump_path = path_ + (col ? "_tail_col" : "_tail_row");
    const std::string bp_path = dump_path + "_bp";
    ASSERT_NO_FATAL_FAILURE(build_flat(dump_path, kDim, col, holder));
    {
      auto src = IndexFactory::CreateStorage("MMapFileReadStorage");
      auto dst = IndexFactory::CreateStorage("BufferStorage");
      ASSERT_EQ(0, src->init({}));
      ASSERT_EQ(0, src->open(dump_path, false));
      ASSERT_EQ(0, dst->init({}));
      ASSERT_EQ(0, dst->open(bp_path, true));
      for (const auto &entry : src->get_all()) {
        if (dst->has(entry.first)) continue;
        const size_t sz = entry.second->data_size();
        ASSERT_EQ(0, dst->append(entry.first, sz));
        auto seg = dst->get(entry.first);
        std::vector<uint8_t> bytes(sz);
        ASSERT_EQ(sz, entry.second->fetch(0, bytes.data(), sz));
        ASSERT_EQ(sz, seg->write(0, bytes.data(), sz));
        seg->update_data_crc(entry.second->data_crc());
      }
      ASSERT_EQ(0, dst->flush());
      ASSERT_EQ(0, dst->close());
      ASSERT_EQ(0, src->close());
    }

    auto bp_storage = IndexFactory::CreateStorage("BufferStorage");
    ASSERT_EQ(0, bp_storage->init({}));
    ASSERT_EQ(0, bp_storage->open(bp_path, false));
    auto pool = bp_storage->vec_buffer_pool();
    auto feat_seg = bp_storage->get(FLAT_SEGMENT_FEATURES_SEG_ID);
    ASSERT_NE(0U, feat_seg->data_size() % 512U);

    Params params;
    params.set(PARAM_FLAT_READ_BLOCK_SIZE, 512U);
    auto srch = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, srch->init(params));
    ASSERT_EQ(0, srch->load(bp_storage, nullptr));

    std::vector<block_id_t> pinned;
    const size_t first = feat_seg->data_offset() / kVectorPageSize;
    const size_t last =
        (feat_seg->data_offset() + feat_seg->data_size() - 1) / kVectorPageSize;
    for (size_t p = first; p <= last; ++p) {
      pinned.push_back(static_cast<block_id_t>(p));
    }
    std::vector<char *> ptrs(pinned.size(), nullptr);
    ASSERT_TRUE(pool->acquire_pages(pinned.data(), pinned.size(), ptrs.data()));
    const auto unpin = ScopeGuard::Make(
        [&] { pool->release_pages(pinned.data(), pinned.size()); });

    auto ctx = srch->create_context();
    ctx->set_topk(static_cast<uint32_t>(kRows));
    with_headroom(kVectorPageSize, [&] {
      ASSERT_EQ(0, srch->search_impl(queries.data(), qmeta, ctx));
      ASSERT_EQ(0, srch->search_impl(queries.data(), qmeta, 2, ctx));
    });
    ASSERT_EQ(kRows, ctx->result(0).size());
    EXPECT_EQ(kBaseKey, ctx->result(0).front().key());
    EXPECT_EQ(kBaseKey + (kRows - 1) * 7, ctx->result(1).front().key());

    ctx.reset();
    ASSERT_EQ(0, srch->unload());
    feat_seg.reset();
    ASSERT_EQ(0, bp_storage->close());
  }
}

}  // namespace
