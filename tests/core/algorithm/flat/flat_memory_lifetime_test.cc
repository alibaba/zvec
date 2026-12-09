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
#include <tuple>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_framework.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/flat/flat_utility.h"
#include "tests/test_util.h"
#include "../../../ailego/buffer/pool_payload_budget.h"
#include "../../test_storage_helpers.h"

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
  static constexpr size_t kDimension = 512;
  static constexpr size_t kRowBytes = kDimension * sizeof(float);
  static constexpr uint64_t kFirstKey = 10;
  static constexpr uint64_t kSecondKey = 11;
  const std::string path_ = "flat_searcher_budget_test/index";
  IndexStorage::Pointer storage_;
  IndexSearcher::Pointer searcher_;
  auto &budget() {
    return PoolPayloadBudget::get_instance();
  }

  void SetUp() override {
    original_capacity_ = budget().capacity();
    ASSERT_EQ(0, budget().init(64UL << 20));
    zvec::test_util::RemoveTestPath("flat_searcher_budget_test");
  }

  void TearDown() override {
    unpin_storage_pages();
    if (searcher_) searcher_->unload();
    searcher_.reset();
    if (storage_) storage_->close();
    storage_.reset();
    EXPECT_EQ(0, budget().init(original_capacity_));
    zvec::test_util::RemoveTestPath("flat_searcher_budget_test");
  }

  void unpin_storage_pages() {
    if (!pinned_pages_.empty() && storage_ && storage_->vec_buffer_pool()) {
      storage_->vec_buffer_pool()->release_pages(pinned_pages_.data(),
                                                 pinned_pages_.size());
    }
    pinned_pages_.clear();
  }

  void open_index(bool column, size_t count,
                  const char *backend = "BufferReadStorage") {
    unpin_storage_pages();
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDimension);
    NumericalVector<float> row(kDimension);
    for (size_t i = 0; i < count; ++i) {
      std::fill_n(row.data(), kDimension, static_cast<float>(i + 1));
      ASSERT_TRUE(holder->emplace(kFirstKey + i, row));
    }
    ASSERT_NO_FATAL_FAILURE(
        build_and_dump_flat(path_, kDimension, column, holder));

    storage_ = IndexFactory::CreateStorage(backend);
    searcher_ = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, storage_->init(Params()));
    ASSERT_EQ(0, storage_->open(path_, false));
    ASSERT_EQ(0, searcher_->init(Params()));
    ASSERT_EQ(0, searcher_->load(storage_, nullptr));

    column_read_scratch_bytes_ = 0;
    if (auto pool = storage_->vec_buffer_pool()) {
      auto pin_seg = [&](const std::string &seg_id) {
        auto seg = storage_->get(seg_id);
        if (!seg || seg->data_size() == 0) return;
        const size_t first = seg->data_offset() / kVectorPageSize;
        const size_t last =
            (seg->data_offset() + seg->data_size() - 1) / kVectorPageSize;
        for (size_t p = first; p <= last; ++p) {
          pinned_pages_.push_back(static_cast<block_id_t>(p));
        }
      };
      pin_seg(FLAT_SEGMENT_FEATURES_SEG_ID);
      pin_seg(FLAT_SEGMENT_KEYS_SEG_ID);
      std::sort(pinned_pages_.begin(), pinned_pages_.end());
      pinned_pages_.erase(
          std::unique(pinned_pages_.begin(), pinned_pages_.end()),
          pinned_pages_.end());
      if (!pinned_pages_.empty()) {
        std::vector<char *> ptrs(pinned_pages_.size(), nullptr);
        ASSERT_TRUE(pool->acquire_pages(pinned_pages_.data(),
                                        pinned_pages_.size(), ptrs.data()));
      }
      test::DrainEvictablePages();
      if (count > 0) {
        const size_t before_avail = budget().available();
        auto prov = searcher_->create_provider();
        IndexStorage::MemoryBlock warm_block;
        ASSERT_EQ(0, prov->get_vector(kFirstKey, warm_block));
        warm_block.reset();
        column_read_scratch_bytes_ = before_avail - budget().available();
      }
    }
  }

  template <typename Run>
  void with_budget(size_t headroom, Run run) {
    const size_t available = budget().available();
    ASSERT_GT(available, headroom);
    const size_t held = available - headroom;
    ASSERT_TRUE(budget().try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget().release_external(held); });
    run();
  }

  void check_group(const IndexGroupDocumentList &groups, size_t count) {
    ASSERT_EQ(1U, groups.size());
    const auto &docs = groups[0].docs();
    ASSERT_EQ(count, docs.size());
    std::vector<uint64_t> keys;
    for (const auto &doc : docs) {
      ASSERT_NE(nullptr, doc.vector());
      keys.push_back(doc.key());
      EXPECT_FLOAT_EQ(static_cast<float>(doc.key() - kFirstKey + 1),
                      static_cast<const float *>(doc.vector())[0]);
    }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < count; ++i) EXPECT_EQ(kFirstKey + i, keys[i]);
  }

  static void build_and_dump_flat(const std::string &out_path, size_t dim,
                                  bool column_major,
                                  const IndexHolder::Pointer &holder) {
    IndexMeta meta(IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(column_major ? IndexMeta::MO_COLUMN
                                      : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(out_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());
  }

  static void expect_groups_equal(const IndexGroupDocumentList &lhs,
                                  const IndexGroupDocumentList &rhs) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
      EXPECT_EQ(lhs[i].group_id(), rhs[i].group_id());
      ASSERT_EQ(lhs[i].docs().size(), rhs[i].docs().size());
      for (size_t j = 0; j < lhs[i].docs().size(); ++j) {
        EXPECT_EQ(lhs[i].docs()[j].key(), rhs[i].docs()[j].key());
        EXPECT_EQ(lhs[i].docs()[j].index(), rhs[i].docs()[j].index());
        EXPECT_FLOAT_EQ(lhs[i].docs()[j].score(), rhs[i].docs()[j].score());
      }
    }
  }

  size_t column_read_scratch_bytes_{0};

 private:
  size_t original_capacity_{0};
  std::vector<block_id_t> pinned_pages_;
};

class CountingKeyFetchSegment : public test::ForwardingSegment {
 public:
  CountingKeyFetchSegment(
      Pointer inner, std::shared_ptr<std::atomic<size_t>> fetch_count,
      std::shared_ptr<std::vector<size_t>> read_offsets = nullptr)
      : ForwardingSegment(std::move(inner)),
        fetch_count_(std::move(fetch_count)),
        read_offsets_(std::move(read_offsets)) {}

  size_t fetch(size_t offset, void *buf, size_t len) const override {
    if (fetch_count_) fetch_count_->fetch_add(1, std::memory_order_relaxed);
    return inner_->fetch(offset, buf, len);
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &data,
              size_t len) override {
    if (read_offsets_) read_offsets_->push_back(offset);
    return inner_->read(offset, data, len);
  }
  Pointer clone() override {
    return std::make_shared<CountingKeyFetchSegment>(
        inner_->clone(), fetch_count_, read_offsets_);
  }

 private:
  std::shared_ptr<std::atomic<size_t>> fetch_count_;
  std::shared_ptr<std::vector<size_t>> read_offsets_;
};

class CountingKeyFetchStorage : public test::ForwardingStorage {
 public:
  CountingKeyFetchStorage(
      IndexStorage::Pointer inner,
      std::shared_ptr<std::atomic<size_t>> key_fetches,
      std::shared_ptr<std::atomic<size_t>> mapping_fetches = nullptr,
      std::shared_ptr<std::vector<size_t>> feature_offsets = nullptr)
      : ForwardingStorage(std::move(inner)),
        key_fetches_(std::move(key_fetches)),
        mapping_fetches_(std::move(mapping_fetches)),
        feature_offsets_(std::move(feature_offsets)) {}

 protected:
  Segment::Pointer wrap_segment(const std::string &id,
                                Segment::Pointer seg) override {
    if (id == FLAT_SEGMENT_KEYS_SEG_ID && key_fetches_) {
      return std::make_shared<CountingKeyFetchSegment>(std::move(seg),
                                                       key_fetches_);
    }
    if (id == FLAT_SEGMENT_MAPPING_SEG_ID && mapping_fetches_) {
      return std::make_shared<CountingKeyFetchSegment>(std::move(seg),
                                                       mapping_fetches_);
    }
    if (id == FLAT_SEGMENT_FEATURES_SEG_ID && feature_offsets_) {
      return std::make_shared<CountingKeyFetchSegment>(std::move(seg), nullptr,
                                                       feature_offsets_);
    }
    return seg;
  }

 private:
  std::shared_ptr<std::atomic<size_t>> key_fetches_;
  std::shared_ptr<std::atomic<size_t>> mapping_fetches_;
  std::shared_ptr<std::vector<size_t>> feature_offsets_;
};

TEST_F(FlatSearcherBudgetTest, OrdinarySearchAndResetReleaseGroupedSnapshots) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> queries(2 * kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey}};

  auto context = searcher_->create_context();
  context->set_topk(1);
  ASSERT_EQ(0, searcher_->search_impl(queries.data(), qmeta, context));
  context->reset();
  test::DrainEvictablePages();

  context->set_group_params(1, 1);
  context->set_group_by([](uint64_t) { return std::string("group"); });
  context->set_fetch_vector(true);

  ASSERT_NO_FATAL_FAILURE(
      with_budget(column_read_scratch_bytes_ + kRowBytes, [&] {
        const size_t external_before = budget().external_used();
        ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(
                         queries.data(), candidates, qmeta, context));
        ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 1));
        ASSERT_EQ(external_before + kRowBytes, budget().external_used());

        context->reset();
        EXPECT_EQ(external_before, budget().external_used());
        EXPECT_TRUE(context->group_result().empty());

        ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(
                         queries.data(), candidates, qmeta, context));
        context->set_group_params(0, 0);
        ASSERT_EQ(0, searcher_->search_impl(queries.data(), qmeta, 2, context));
        test::DrainEvictablePages();
        EXPECT_EQ(external_before, budget().external_used());
        EXPECT_TRUE(context->group_result().empty());
        ASSERT_EQ(1U, context->result(0).size());
        EXPECT_EQ(kFirstKey, context->result(0)[0].key());
      }));
}

TEST_F(FlatSearcherBudgetTest, GroupByResolvesDuplicatePrimaryKeysToLastRow) {
  constexpr size_t kDim = 8;
  constexpr uint64_t kDupKey = 101;
  constexpr uint64_t kOtherKey = 202;

  for (bool column_major : {false, true}) {
    SCOPED_TRACE(column_major ? "column_major" : "row_major");
    const std::string index_path =
        path_ + (column_major ? "_dup_group_col" : "_dup_group_row");
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    ASSERT_TRUE(holder->emplace(kDupKey, NumericalVector<float>(kDim, 0.0f)));
    ASSERT_TRUE(holder->emplace(kDupKey, NumericalVector<float>(kDim, 10.0f)));
    ASSERT_TRUE(holder->emplace(kOtherKey, NumericalVector<float>(kDim, 1.0f)));
    ASSERT_NO_FATAL_FAILURE(
        build_and_dump_flat(index_path, kDim, column_major, holder));

    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
    const std::vector<float> batch_queries(2 * kDim, 0.0f);
    for (const char *storage_name :
         {"MMapFileReadStorage", "BufferReadStorage"}) {
      auto storage = IndexFactory::CreateStorage(storage_name);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(index_path, false));
      for (bool use_id_map : {true, false}) {
        auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
        Params params;
        params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);
        ASSERT_EQ(0, searcher->init(params));
        ASSERT_EQ(0, searcher->load(storage, nullptr));
        auto ctx = searcher->create_context();
        ctx->set_group_by([](uint64_t key) { return std::to_string(key); });
        ctx->set_fetch_vector(true);
        ctx->set_group_params(2, 2);

        auto verify = [&](const IndexGroupDocumentList &groups) {
          ASSERT_EQ(2U, groups.size());
          EXPECT_EQ("202", groups[0].group_id());
          EXPECT_EQ(2U, groups[0].docs()[0].index());
          EXPECT_FLOAT_EQ(8.0f, groups[0].docs()[0].score());
          EXPECT_FLOAT_EQ(1.0f, static_cast<const float *>(
                                    groups[0].docs()[0].vector())[0]);
          EXPECT_EQ("101", groups[1].group_id());
          ASSERT_EQ(2U, groups[1].docs().size());
          std::vector<uint32_t> dup_indices;
          for (const auto &doc : groups[1].docs()) {
            dup_indices.push_back(doc.index());
            EXPECT_EQ(kDupKey, doc.key());
            EXPECT_FLOAT_EQ(800.0f, doc.score());
            EXPECT_FLOAT_EQ(10.0f, static_cast<const float *>(doc.vector())[0]);
          }
          std::sort(dup_indices.begin(), dup_indices.end());
          EXPECT_EQ((std::vector<uint32_t>{0U, 1U}), dup_indices);
        };
        ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, ctx));
        verify(ctx->group_result());
        ASSERT_EQ(0,
                  searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
        for (size_t q = 0; q < 2; ++q) verify(ctx->group_result(q));
        searcher->unload();
      }
      storage->close();
    }
  }
}

TEST_F(FlatSearcherBudgetTest,
       GroupByPreservesAlternatingFilterCallbackAndShuffledLocality) {
  constexpr size_t kDim = 8;
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);

  // 1) Alternating filter -> group_by callback shared state.
  {
    const std::string index_path = path_ + "_alternating_callback";
    const std::vector<uint64_t> physical_keys = {202, 101, 303};
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    for (size_t i = 0; i < physical_keys.size(); ++i) {
      ASSERT_TRUE(holder->emplace(
          physical_keys[i],
          NumericalVector<float>(kDim, static_cast<float>(i + 1))));
    }
    ASSERT_NO_FATAL_FAILURE(
        build_and_dump_flat(index_path, kDim, false, holder));
    auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(index_path, false));
    const std::vector<float> batch_queries(2 * kDim, 0.0f);

    for (bool use_id_map : {true, false}) {
      auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
      Params params;
      params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);
      ASSERT_EQ(0, searcher->init(params));
      ASSERT_EQ(0, searcher->load(storage, nullptr));
      uint64_t cached_key = 0;
      auto ctx = searcher->create_context();
      ctx->set_group_params(3, 1);
      ctx->set_filter([&](uint64_t key) {
        cached_key = key;
        return false;
      });
      ctx->set_group_by([&](uint64_t) { return std::to_string(cached_key); });
      ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
      for (size_t q = 0; q < 2; ++q) {
        ASSERT_EQ(3U, ctx->group_result(q).size());
        for (size_t i = 0; i < physical_keys.size(); ++i) {
          EXPECT_EQ(std::to_string(physical_keys[i]),
                    ctx->group_result(q)[i].group_id());
          EXPECT_EQ(physical_keys[i], ctx->group_result(q)[i].docs()[0].key());
        }
      }
      searcher->unload();
    }
    storage->close();
  }

  // 2) Shuffled keys in bypass-only mode read features in ascending physical
  // row order with batched key fetches and 0 mapping fetches.
  {
    constexpr size_t kRows = 1200;
    constexpr size_t kExpectedBatches = (kRows + 511) / 512;
    const std::string index_path = path_ + "_shuffled_locality";
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    NumericalVector<float> vec(kDim);
    for (size_t i = 0; i < kRows; ++i) {
      const uint64_t shuffled_key = 1000 + ((i * 397 + 17) % kRows) * 5;
      for (size_t d = 0; d < kDim; ++d) {
        vec[d] = static_cast<float>((i * 13 + d * 7) % 89) * 0.1f;
      }
      ASSERT_TRUE(holder->emplace(shuffled_key, vec));
    }
    ASSERT_NO_FATAL_FAILURE(
        build_and_dump_flat(index_path, kDim, false, holder));

    auto mmap_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto mmap_searcher = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, mmap_storage->init(Params()));
    ASSERT_EQ(0, mmap_storage->open(index_path, false));
    ASSERT_EQ(0, mmap_searcher->init(Params()));
    ASSERT_EQ(0, mmap_searcher->load(mmap_storage, nullptr));

    auto bp_storage = IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_storage->init(Params()));
    ASSERT_NO_FATAL_FAILURE(with_budget(kVectorPageSize, [&] {
      ASSERT_EQ(0, bp_storage->open(index_path, false));
    }));
    ASSERT_FALSE(bp_storage->vec_buffer_pool()->cache_enabled());

    auto key_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto mapping_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto feature_offsets = std::make_shared<std::vector<size_t>>();
    auto rec_storage = std::make_shared<CountingKeyFetchStorage>(
        bp_storage, key_fetches, mapping_fetches, feature_offsets);

    auto bp_searcher = IndexFactory::CreateSearcher("FlatSearcher");
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, false);
    ASSERT_EQ(0, bp_searcher->init(params));
    ASSERT_EQ(0, bp_searcher->load(rec_storage, nullptr));

    std::vector<float> queries(3 * kDim, 0.5f);
    std::fill_n(queries.data() + kDim, kDim, 1.0f);
    std::fill_n(queries.data() + 2 * kDim, kDim, 2.0f);
    auto filter_fn = [](uint64_t key) { return ((key - 1000) / 5) % 11 != 0; };
    auto group_fn = [](uint64_t key) {
      return "g" + std::to_string(((key - 1000) / 5) % 7);
    };
    auto mmap_ctx = mmap_searcher->create_context();
    auto bp_ctx = bp_searcher->create_context();
    for (auto *ctx : {mmap_ctx.get(), bp_ctx.get()}) {
      ctx->set_group_params(4, 3);
      ctx->set_group_by(group_fn);
      ctx->set_filter(filter_fn);
    }

    ASSERT_EQ(0,
              mmap_searcher->search_impl(queries.data(), qmeta, 3, mmap_ctx));
    key_fetches->store(0);
    mapping_fetches->store(0);
    feature_offsets->clear();
    ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, 3, bp_ctx));

    ASSERT_EQ(3U * ((kRows + 10) / 11), feature_offsets->size());
    const size_t per_query = feature_offsets->size() / 3;
    for (size_t q = 0; q < 3; ++q) {
      for (size_t i = 1; i < per_query; ++i) {
        EXPECT_LT((*feature_offsets)[q * per_query + i - 1],
                  (*feature_offsets)[q * per_query + i]);
      }
      expect_groups_equal(mmap_ctx->group_result(q), bp_ctx->group_result(q));
    }
    EXPECT_EQ(3U * kExpectedBatches, key_fetches->load());
    EXPECT_EQ(0U, mapping_fetches->load());

    bp_searcher->unload();
    mmap_searcher->unload();
    bp_storage->close();
    mmap_storage->close();
  }
}

TEST_F(FlatSearcherBudgetTest, ColumnMajorMMapZeroBudgetReadAndSearch) {
  constexpr size_t kRows = 40;  // 32-row full batch + 8-row tail.
  ASSERT_NO_FATAL_FAILURE(open_index(true, kRows, "MMapFileReadStorage"));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey, kSecondKey}};
  test::DrainEvictablePages();

  // 1) Column-major MMap read, shared-view copy, candidate and grouped search
  // all succeed with 0 Buffer Pool headroom.
  ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
    for (size_t idx : {size_t{0}, size_t{17}, size_t{35}}) {
      IndexStorage::MemoryBlock vec;
      ASSERT_EQ(0, searcher_->get_vector(kFirstKey + idx, vec));
      IndexStorage::MemoryBlock copy(vec);
      if (idx < 32) EXPECT_EQ(vec.data(), copy.data());
      EXPECT_FLOAT_EQ(static_cast<float>(idx + 1),
                      static_cast<const float *>(copy.data())[0]);
    }
    auto ctx = searcher_->create_context();
    ctx->set_topk(2);
    ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                     qmeta, ctx));
    ASSERT_EQ(2U, ctx->result().size());
    ctx->set_group_params(1, 2);
    ctx->set_group_by([](uint64_t) { return std::string("group"); });
    ctx->set_fetch_vector(true);
    ASSERT_EQ(0, searcher_->search_impl(query.data(), qmeta, ctx));
    ASSERT_NO_FATAL_FAILURE(check_group(ctx->group_result(), 2));
  }));

  // 2) BufferReadStorage column-major paths remain constrained by budget.
  auto bp_storage = IndexFactory::CreateStorage("BufferReadStorage");
  auto bp_searcher = IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_EQ(0, bp_storage->init(Params()));
  ASSERT_EQ(0, bp_storage->open(path_, false));
  ASSERT_EQ(0, bp_searcher->init(Params()));
  ASSERT_EQ(0, bp_searcher->load(bp_storage, nullptr));
  auto bp_ctx = bp_searcher->create_context();
  bp_ctx->set_topk(2);
  test::DrainEvictablePages();
  ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
    IndexStorage::MemoryBlock vec;
    EXPECT_EQ(IndexError_NoMemory, bp_searcher->get_vector(kFirstKey, vec));
    EXPECT_EQ(IndexError_NoMemory,
              bp_searcher->search_bf_by_p_keys_impl(query.data(), candidates,
                                                    qmeta, bp_ctx));
  }));
  bp_ctx.reset();
  ASSERT_EQ(0, bp_searcher->unload());
  ASSERT_EQ(0, bp_storage->close());
}

TEST_F(FlatSearcherBudgetTest,
       UnfilteredTailBatchReleasesFeaturePinBeforeKeyLookup) {
  constexpr size_t kDim = 4;
  constexpr uint64_t kBaseKey = 1000;
  const size_t kRows = (kVectorPageSize / sizeof(uint64_t)) * 2 + 21;
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
  const std::array<float, kDim> query0{0.0f, 0.0f, 0.0f, 0.0f};
  const std::array<float, 2 * kDim> batch_queries{
      0.0f, 0.0f, 0.0f, 0.0f, static_cast<float>(kRows - 1), 0.0f, 0.0f, 0.0f};

  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  NumericalVector<float> vec(kDim);
  for (size_t i = 0; i < kRows; ++i) {
    vec[0] = static_cast<float>(i);
    for (size_t d = 1; d < kDim; ++d) vec[d] = 0.0f;
    ASSERT_TRUE(holder->emplace(kBaseKey + i * 7, vec));
  }

  for (bool column_major : {false, true}) {
    SCOPED_TRACE(column_major ? "column_major" : "row_major");
    const std::string dump_path =
        path_ + (column_major ? "_tail_col" : "_tail_row");
    ASSERT_NO_FATAL_FAILURE(
        build_and_dump_flat(dump_path, kDim, column_major, holder));

    const std::string bp_path = dump_path + "_bp";
    {
      auto src = IndexFactory::CreateStorage("MMapFileReadStorage");
      auto dst = IndexFactory::CreateStorage("BufferStorage");
      ASSERT_EQ(0, src->init(Params()));
      ASSERT_EQ(0, src->open(dump_path, false));
      ASSERT_EQ(0, dst->init(Params()));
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

    for (bool read_only : {false, true}) {
      SCOPED_TRACE(read_only ? "read_only_bp" : "writable_bp");
      auto bp_storage = IndexFactory::CreateStorage("BufferStorage");
      ASSERT_EQ(0, bp_storage->init(Params()));
      IndexStorage::OpenOptions opts;
      opts.create_if_missing = false;
      opts.read_only = read_only;
      ASSERT_EQ(0, bp_storage->open(bp_path, opts));
      auto pool = bp_storage->vec_buffer_pool();
      ASSERT_TRUE(pool && pool->cache_enabled());
      auto feat_seg = bp_storage->get(FLAT_SEGMENT_FEATURES_SEG_ID);
      ASSERT_NE(0U, feat_seg->data_size() % 512U);

      Params searcher_params;
      searcher_params.set(PARAM_FLAT_READ_BLOCK_SIZE, 512U);
      auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
      ASSERT_EQ(0, searcher->init(searcher_params));
      ASSERT_EQ(0, searcher->load(bp_storage, nullptr));

      std::vector<block_id_t> pinned_feat_pages;
      const auto release_feat_pages = ScopeGuard::Make([&] {
        if (!pinned_feat_pages.empty()) {
          pool->release_pages(pinned_feat_pages.data(),
                              pinned_feat_pages.size());
        }
      });
      if (!read_only) {
        const size_t first = feat_seg->data_offset() / kVectorPageSize;
        const size_t last =
            (feat_seg->data_offset() + feat_seg->data_size() - 1) /
            kVectorPageSize;
        for (size_t p = first; p <= last; ++p) {
          pinned_feat_pages.push_back(static_cast<block_id_t>(p));
        }
        std::vector<char *> ptrs(pinned_feat_pages.size(), nullptr);
        ASSERT_TRUE(pool->acquire_pages(pinned_feat_pages.data(),
                                        pinned_feat_pages.size(), ptrs.data()));
      }

      auto ctx = searcher->create_context();
      ctx->set_topk(static_cast<uint32_t>(kRows));
      test::WithBudgetHeadroom(kVectorPageSize, [&] {
        ASSERT_EQ(0, searcher->search_impl(query0.data(), qmeta, ctx));
      });
      ASSERT_EQ(kRows, ctx->result().size());
      EXPECT_EQ(kBaseKey, ctx->result().front().key());
      EXPECT_EQ(kBaseKey + (kRows - 1) * 7, ctx->result().back().key());

      test::WithBudgetHeadroom(kVectorPageSize, [&] {
        ASSERT_EQ(0,
                  searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
      });
      ASSERT_EQ(kRows, ctx->result(0).size());
      ASSERT_EQ(kRows, ctx->result(1).size());
      EXPECT_EQ(kBaseKey, ctx->result(0).front().key());
      EXPECT_EQ(kBaseKey + (kRows - 1) * 7, ctx->result(1).front().key());

      ctx.reset();
      ASSERT_EQ(0, searcher->unload());
      if (!pinned_feat_pages.empty()) {
        pool->release_pages(pinned_feat_pages.data(), pinned_feat_pages.size());
        pinned_feat_pages.clear();
      }
      feat_seg.reset();
      pool.reset();
      ASSERT_EQ(0, bp_storage->close());
    }
  }
}

}  // namespace
