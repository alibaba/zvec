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
#include <atomic>
#include <tuple>
#if defined(__APPLE__)
#include <malloc/malloc.h>
#endif
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_framework.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/flat/flat_utility.h"
#include "tests/test_util.h"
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

TEST_P(FlatMemoryLifetimeTest, ProviderRejectsReadsAfterUnload) {
  auto provider = searcher_->create_provider();
  ASSERT_NE(nullptr, provider);
  ASSERT_EQ(0, searcher_->unload());

  IndexStorage::MemoryBlock block;
  EXPECT_EQ(IndexError_NoReady, provider->get_vector(key(3), block));
  EXPECT_EQ(nullptr, provider->create_iterator());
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
    IndexMeta meta(IndexMeta::DT_FP32, kDimension);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(column ? IndexMeta::MO_COLUMN : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, builder);
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(path_));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    storage_ = IndexFactory::CreateStorage(backend);
    searcher_ = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, storage_);
    ASSERT_NE(nullptr, searcher_);
    ASSERT_EQ(0, storage_->init(Params()));
    ASSERT_EQ(0, storage_->open(path_, false));
    ASSERT_EQ(0, searcher_->init(Params()));
    ASSERT_EQ(0, searcher_->load(storage_, nullptr));

    column_read_scratch_bytes_ = 0;
    if (auto pool = storage_->vec_buffer_pool()) {
      auto pin_segment = [&](const std::string &seg_id) {
        auto seg = storage_->get(seg_id);
        if (!seg || seg->data_size() == 0) return;
        const size_t first = seg->data_offset() / kVectorPageSize;
        const size_t last =
            (seg->data_offset() + seg->data_size() - 1) / kVectorPageSize;
        for (size_t p = first; p <= last; ++p) {
          pinned_pages_.push_back(static_cast<block_id_t>(p));
        }
      };
      pin_segment(FLAT_SEGMENT_FEATURES_SEG_ID);
      pin_segment(FLAT_SEGMENT_KEYS_SEG_ID);
      std::sort(pinned_pages_.begin(), pinned_pages_.end());
      pinned_pages_.erase(
          std::unique(pinned_pages_.begin(), pinned_pages_.end()),
          pinned_pages_.end());
      if (!pinned_pages_.empty()) {
        std::vector<char *> ptrs(pinned_pages_.size(), nullptr);
        ASSERT_TRUE(pool->acquire_pages(pinned_pages_.data(),
                                        pinned_pages_.size(), ptrs.data()));
      }
      for (int i = 0; i < 16; ++i) {
        BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
      }
      if (count > 0) {
        const size_t before_avail = budget().available();
        auto prov = searcher_->create_provider();
        ASSERT_NE(nullptr, prov);
        IndexStorage::MemoryBlock warm_block;
        ASSERT_EQ(0, prov->get_vector(kFirstKey, warm_block));
        warm_block.reset();
        column_read_scratch_bytes_ = before_avail - budget().available();
        prov.reset();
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
    ASSERT_EQ(headroom, budget().available());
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
      const auto *row = static_cast<const float *>(doc.vector());
      for (size_t dim = 0; dim < kDimension; ++dim) {
        ASSERT_FLOAT_EQ(static_cast<float>(doc.key() - kFirstKey + 1),
                        row[dim]);
      }
    }
    std::sort(keys.begin(), keys.end());
    for (size_t i = 0; i < count; ++i) EXPECT_EQ(kFirstKey + i, keys[i]);
  }

  size_t column_read_scratch_bytes_{0};

 private:
  size_t original_capacity_{0};
  std::vector<block_id_t> pinned_pages_;
};

TEST_F(FlatSearcherBudgetTest, ColumnScoringPropagatesVectorReadFailure) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 0.5f);
  const std::vector<std::vector<uint64_t>> candidates{{1, kFirstKey}};
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    const bool grouped = mode != 2;
    auto context = searcher_->create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(2);
    context->set_fetch_vector(false);
    if (grouped) {
      context->set_group_params(1, 2);
      context->set_group_by([](uint64_t) { return std::string("group"); });
    }
    if (mode == 0) {
      context->set_filter([](uint64_t key) { return key != kFirstKey; });
    }

    const auto search = [&] {
      return mode == 0 ? searcher_->search_impl(query.data(), qmeta, context)
                       : searcher_->search_bf_by_p_keys_impl(
                             query.data(), candidates, qmeta, context);
    };
    ASSERT_NO_FATAL_FAILURE(with_budget(
        kRowBytes / 2, [&] { EXPECT_EQ(IndexError_NoMemory, search()); }));
    ASSERT_EQ(0, search());
    if (grouped) ASSERT_EQ(1U, context->group_result().size());
    const auto &docs =
        grouped ? context->group_result()[0].docs() : context->result();
    ASSERT_EQ(1U, docs.size());
    EXPECT_EQ(kFirstKey, docs[0].key());
    EXPECT_FLOAT_EQ(0.25f * kDimension, docs[0].score());
  }
}

TEST_F(FlatSearcherBudgetTest, OrdinaryCandidateBatchPublishesOnlyOnSuccess) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 33));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  constexpr uint64_t kTailKey = kFirstKey + 32;
  const std::vector<std::vector<uint64_t>> candidates{{kTailKey}, {kFirstKey}};
  std::vector<float> queries(2 * kDimension, 1.0f);
  std::fill_n(queries.begin(), kDimension, 33.0f);
  auto context = searcher_->create_context();
  ASSERT_NE(nullptr, context);
  context->set_topk(1);
  context->set_fetch_vector(false);

  const auto search = [&] {
    return searcher_->search_bf_by_p_keys_impl(queries.data(), candidates,
                                               qmeta, 2, context);
  };
  const auto check_results = [&] {
    for (size_t q = 0; q < candidates.size(); ++q) {
      const auto &docs = context->result(q);
      ASSERT_EQ(1U, docs.size());
      EXPECT_EQ(candidates[q][0], docs[0].key());
      EXPECT_FLOAT_EQ(0.0f, docs[0].score());
    }
  };
  ASSERT_EQ(0, search());
  ASSERT_NO_FATAL_FAILURE(check_results());

  std::vector<uint64_t> checked;
  context->set_filter([&](uint64_t key) {
    EXPECT_TRUE(context->result(0).empty());
    EXPECT_TRUE(context->result(1).empty());
    checked.push_back(key);
    return false;
  });
  ASSERT_NO_FATAL_FAILURE(with_budget(column_read_scratch_bytes_ + kRowBytes / 2,
                                      [&] {
    const auto used = budget().external_used();
    EXPECT_EQ(IndexError_NoMemory, search());
    EXPECT_TRUE(context->result(0).empty());
    EXPECT_TRUE(context->result(1).empty());
    EXPECT_EQ(used, budget().external_used());
  }));
  EXPECT_EQ((std::vector<uint64_t>{kTailKey, kFirstKey}), checked);

  ASSERT_NO_FATAL_FAILURE(with_budget(column_read_scratch_bytes_ + kRowBytes,
                                      [&] {
    ASSERT_EQ(0, search());
    ASSERT_NO_FATAL_FAILURE(check_results());
  }));
}

TEST_F(FlatSearcherBudgetTest, RowMajorMMapResultsBorrowVectors) {
  ASSERT_NO_FATAL_FAILURE(open_index(false, 2, "MMapFileReadStorage"));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey, kSecondKey}};
  auto context = searcher_->create_context();
  ASSERT_NE(nullptr, context);
  context->set_group_params(1, 2);
  context->set_group_by([](uint64_t) { return std::string("group"); });
  context->set_fetch_vector(true);

  ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
    ASSERT_EQ(0, searcher_->search_impl(query.data(), qmeta, context));
    ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 2));
    ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                     qmeta, context));
    ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 2));
  }));
}

TEST_F(FlatSearcherBudgetTest, GroupResultsUseOnlyFinalVectorBytes) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey, kSecondKey}};
  for (bool by_candidates : {false, true}) {
    SCOPED_TRACE(by_candidates);
    auto context = searcher_->create_context();
    ASSERT_NE(nullptr, context);
    context->set_group_params(1, 2);
    context->set_group_by([](uint64_t) { return std::string("group"); });
    context->set_fetch_vector(true);
    const auto search = [&] {
      return by_candidates
                 ? searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                       qmeta, context)
                 : searcher_->search_impl(query.data(), qmeta, context);
    };
    ASSERT_NO_FATAL_FAILURE(
        with_budget(column_read_scratch_bytes_ + 3 * kRowBytes / 2, [&] {
      const size_t used = budget().external_used();
      EXPECT_EQ(IndexError_NoMemory, search());
      EXPECT_TRUE(context->group_result().empty());
      EXPECT_EQ(used, budget().external_used());
    }));
    ASSERT_NO_FATAL_FAILURE(
        with_budget(column_read_scratch_bytes_ + 2 * kRowBytes, [&] {
      const size_t used = budget().external_used();
      ASSERT_EQ(0, search());
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 2));
      EXPECT_EQ(used + 2 * kRowBytes, budget().external_used());
    }));
  }
}

TEST_F(FlatSearcherBudgetTest, GroupBatchPublishesSnapshotsOnlyOnSuccess) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> queries(2 * kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates(2, {kFirstKey});

  for (bool by_candidates : {false, true}) {
    SCOPED_TRACE(by_candidates);
    auto context = searcher_->create_context();
    ASSERT_NE(nullptr, context);
    context->set_group_params(1, 1);
    context->set_group_by([&](uint64_t) {
      EXPECT_TRUE(context->group_result(0).empty());
      EXPECT_TRUE(context->group_result(1).empty());
      return std::string("group");
    });
    context->set_fetch_vector(true);
    const auto search = [&] {
      return by_candidates
                 ? searcher_->search_bf_by_p_keys_impl(
                       queries.data(), candidates, qmeta, 2, context)
                 : searcher_->search_impl(queries.data(), qmeta, 2, context);
    };
    ASSERT_NO_FATAL_FAILURE(
        with_budget(column_read_scratch_bytes_ + 3 * kRowBytes / 2, [&] {
      const size_t used = budget().external_used();
      EXPECT_EQ(IndexError_NoMemory, search());
      EXPECT_TRUE(context->group_result(0).empty());
      EXPECT_TRUE(context->group_result(1).empty());
      EXPECT_EQ(used, budget().external_used());
    }));
    ASSERT_NO_FATAL_FAILURE(
        with_budget(column_read_scratch_bytes_ + 2 * kRowBytes, [&] {
      ASSERT_EQ(0, search());
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(0), 1));
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(1), 1));
    }));
  }
}

TEST_F(FlatSearcherBudgetTest, GroupBatchReleasesPreviousSnapshots) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  for (bool by_candidates : {false, true}) {
    SCOPED_TRACE(by_candidates);
    auto context = searcher_->create_context();
    ASSERT_NE(nullptr, context);
    context->set_group_params(1, 2);
    context->set_group_by([](uint64_t) { return std::string("group"); });
    context->set_fetch_vector(true);
    context->set_threshold(0.5f * kDimension);
    std::vector<float> query(2 * kDimension, 1.5f);
    std::fill_n(query.begin(), kDimension, 1.0f);
    std::vector<std::vector<uint64_t>> candidates{{kFirstKey},
                                                  {kFirstKey, kSecondKey}};
    const auto search = [&] {
      return by_candidates
                 ? searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                       qmeta, 2, context)
                 : searcher_->search_impl(query.data(), qmeta, 2, context);
    };
    ASSERT_NO_FATAL_FAILURE(
        with_budget(column_read_scratch_bytes_ + 3 * kRowBytes, [&] {
      ASSERT_EQ(0, search());
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(0), 1));
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(1), 2));
      std::swap(candidates[0], candidates[1]);
      std::swap_ranges(query.begin(), query.begin() + kDimension,
                       query.begin() + kDimension);
      ASSERT_EQ(0, search());
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(0), 2));
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(1), 1));
    }));
  }
}

TEST_F(FlatSearcherBudgetTest, OrdinarySearchReleasesGroupedVectorSnapshots) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> queries(2 * kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey}};
  enum class SearchMode { kCandidates, kFull, kBatch };

  for (const auto mode :
       {SearchMode::kCandidates, SearchMode::kFull, SearchMode::kBatch}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto context = searcher_->create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(1);
    // Prime context's ReusableReadScratch metadata once before measuring
    // external_before, then reclaim its idle 64 KiB backing.
    ASSERT_EQ(0, searcher_->search_impl(queries.data(), qmeta, context));
    context->reset();
    for (int i = 0; i < 4; ++i) {
      BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
    }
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

      context->set_group_params(0, 0);
      switch (mode) {
        case SearchMode::kCandidates:
          ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(
                           queries.data(), candidates, qmeta, context));
          break;
        case SearchMode::kFull:
          ASSERT_EQ(0, searcher_->search_impl(queries.data(), qmeta, context));
          break;
        case SearchMode::kBatch:
          ASSERT_EQ(0,
                    searcher_->search_impl(queries.data(), qmeta, 2, context));
          break;
      }
      // Reclaim context's idle BufferReadStorage read scratch; any leaked
      // grouped vector snapshot is non-evictable and would remain charged.
      for (int i = 0; i < 4; ++i) {
        BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
      }
      EXPECT_EQ(external_before, budget().external_used());
      EXPECT_TRUE(context->group_result().empty());
      const size_t count = mode == SearchMode::kBatch ? 2 : 1;
      for (size_t q = 0; q < count; ++q) {
        ASSERT_EQ(1U, context->result(q).size());
        EXPECT_EQ(kFirstKey, context->result(q)[0].key());
        EXPECT_FLOAT_EQ(0.0f, context->result(q)[0].score());
      }
      context->reset();
      for (size_t q = 0; q < count; ++q) {
        EXPECT_TRUE(context->result(q).empty());
      }
    }));
  }
}

TEST_F(FlatSearcherBudgetTest, ResetReleasesGroupedVectorSnapshots) {
  ASSERT_NO_FATAL_FAILURE(open_index(true, 32));
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey}};
  auto context = searcher_->create_context();
  ASSERT_NE(nullptr, context);
  context->set_group_params(1, 1);
  context->set_group_by([](uint64_t) { return std::string("group"); });
  context->set_fetch_vector(true);

  ASSERT_NO_FATAL_FAILURE(
      with_budget(column_read_scratch_bytes_ + kRowBytes, [&] {
    const size_t external_before = budget().external_used();
    for (size_t attempt = 0; attempt < 2; ++attempt) {
      ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                       qmeta, context));
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 1));
      ASSERT_EQ(external_before + kRowBytes, budget().external_used());
      context->reset();
      EXPECT_EQ(external_before, budget().external_used());
      EXPECT_TRUE(context->group_result().empty());
    }
  }));
}

class CountingKeyFetchSegment : public IndexStorage::Segment {
 public:
  CountingKeyFetchSegment(IndexStorage::Segment::Pointer inner,
                          std::shared_ptr<std::atomic<size_t>> fetch_count)
      : inner_(std::move(inner)), fetch_count_(std::move(fetch_count)) {}

  size_t data_size() const override {
    return inner_->data_size();
  }
  size_t data_offset() const override {
    return inner_->data_offset();
  }
  uint32_t data_crc() const override {
    return inner_->data_crc();
  }
  size_t padding_size() const override {
    return inner_->padding_size();
  }
  size_t capacity() const override {
    return inner_->capacity();
  }
  size_t fetch(size_t offset, void *buf, size_t len) const override {
    fetch_count_->fetch_add(1, std::memory_order_relaxed);
    return inner_->fetch(offset, buf, len);
  }
  int read_error() const override {
    return inner_->read_error();
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &data,
              size_t len) override {
    return inner_->read(offset, data, len);
  }
  size_t read_immutable(size_t offset, IndexStorage::MemoryBlock &data,
                        size_t len) override {
    return inner_->read_immutable(offset, data, len);
  }
  size_t read_borrowed(size_t offset, IndexStorage::MemoryBlock &data,
                       size_t len) override {
    return inner_->read_borrowed(offset, data, len);
  }
  size_t read_borrowed_immutable(size_t offset, IndexStorage::MemoryBlock &data,
                                 size_t len) override {
    return inner_->read_borrowed_immutable(offset, data, len);
  }
  size_t write(size_t offset, const void *data, size_t len) override {
    return inner_->write(offset, data, len);
  }
  size_t resize(size_t size) override {
    return inner_->resize(size);
  }
  void update_data_crc(uint32_t crc) override {
    inner_->update_data_crc(crc);
  }
  Pointer clone() override {
    return std::make_shared<CountingKeyFetchSegment>(inner_->clone(),
                                                     fetch_count_);
  }
  const uint8_t *base_data() const override {
    return inner_->base_data();
  }
  size_t abs_data_offset() const override {
    return inner_->abs_data_offset();
  }

 protected:
  IndexStorage::Segment::Pointer inner_;
  std::shared_ptr<std::atomic<size_t>> fetch_count_;
};

class CountingKeyFetchStorage : public IndexStorage {
 public:
  CountingKeyFetchStorage(
      IndexStorage::Pointer inner,
      std::shared_ptr<std::atomic<size_t>> key_fetches,
      std::shared_ptr<std::atomic<size_t>> mapping_fetches = nullptr)
      : inner_(std::move(inner)),
        key_fetches_(std::move(key_fetches)),
        mapping_fetches_(std::move(mapping_fetches)) {}

  int init(const Params &params) override {
    return inner_->init(params);
  }
  int cleanup() override {
    return inner_->cleanup();
  }
  int open(const std::string &path, bool create_if_missing) override {
    return inner_->open(path, create_if_missing);
  }
  int flush() override {
    return inner_->flush();
  }
  int close() override {
    return inner_->close();
  }
  int append(const std::string &id, size_t size) override {
    return inner_->append(id, size);
  }
  void refresh(uint64_t check_point) override {
    inner_->refresh(check_point);
  }
  uint64_t check_point() const override {
    return inner_->check_point();
  }
  Segment::Pointer get(const std::string &id, int level = -1) override {
    auto seg = inner_->get(id, level);
    if (seg && id == FLAT_SEGMENT_KEYS_SEG_ID && key_fetches_) {
      return std::make_shared<CountingKeyFetchSegment>(std::move(seg),
                                                       key_fetches_);
    }
    if (seg && id == FLAT_SEGMENT_MAPPING_SEG_ID && mapping_fetches_) {
      return std::make_shared<CountingKeyFetchSegment>(std::move(seg),
                                                       mapping_fetches_);
    }
    return seg;
  }
  std::map<std::string, Segment::Pointer> get_all() const override {
    return inner_->get_all();
  }
  bool has(const std::string &id) const override {
    return inner_->has(id);
  }
  uint32_t magic() const override {
    return inner_->magic();
  }
  bool is_huge_page() const override {
    return inner_->is_huge_page();
  }
  MemoryBlock::MemoryBlockType memory_block_type() const override {
    return inner_->memory_block_type();
  }
  std::shared_ptr<VecBufferPool> vec_buffer_pool() const override {
    return inner_->vec_buffer_pool();
  }
  bool is_dirty() const override {
    return inner_->is_dirty();
  }
  std::shared_ptr<File> file() const override {
    return inner_->file();
  }
  std::string file_path() const override {
    return inner_->file_path();
  }

 private:
  IndexStorage::Pointer inner_;
  std::shared_ptr<std::atomic<size_t>> key_fetches_;
  std::shared_ptr<std::atomic<size_t>> mapping_fetches_;
};

TEST_F(FlatSearcherBudgetTest,
       BypassReadOnlyKeyReadsAreBatchedAcrossFilteredBatchAndGroupScans) {
  constexpr size_t kDim = 16;
  constexpr size_t kRows = 1200;
  constexpr size_t kExpectedBatches = (kRows + 511) / 512;  // 3 batches
  constexpr size_t kBatchQueries = 3;

  auto expect_results_equal = [](const IndexDocumentList &lhs,
                                 const IndexDocumentList &rhs) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
      EXPECT_EQ(lhs[i].key(), rhs[i].key());
      EXPECT_EQ(lhs[i].index(), rhs[i].index());
      EXPECT_FLOAT_EQ(lhs[i].score(), rhs[i].score());
    }
  };
  auto expect_groups_equal = [&](const IndexGroupDocumentList &lhs,
                                 const IndexGroupDocumentList &rhs) {
    ASSERT_EQ(lhs.size(), rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
      EXPECT_EQ(lhs[i].group_id(), rhs[i].group_id());
      expect_results_equal(lhs[i].docs(), rhs[i].docs());
    }
  };

  for (bool column_major : {false, true}) {
    SCOPED_TRACE(column_major ? "column_major" : "row_major");
    const std::string index_path =
        path_ + (column_major ? "_bypass_col" : "_bypass_row");

    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    NumericalVector<float> vec(kDim);
    for (size_t i = 0; i < kRows; ++i) {
      for (size_t d = 0; d < kDim; ++d) {
        vec[d] = static_cast<float>((i * 17 + d * 3) % 97) * 0.1f +
                 static_cast<float>(i) * 0.01f;
      }
      ASSERT_TRUE(holder->emplace(kFirstKey + i * 3, vec));
    }

    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(column_major ? IndexMeta::MO_COLUMN
                                      : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, builder);
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(index_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    auto mmap_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    auto mmap_searcher = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, mmap_storage);
    ASSERT_NE(nullptr, mmap_searcher);
    ASSERT_EQ(0, mmap_storage->init(Params()));
    ASSERT_EQ(0, mmap_storage->open(index_path, false));
    ASSERT_EQ(0, mmap_searcher->init(Params()));
    ASSERT_EQ(0, mmap_searcher->load(mmap_storage, nullptr));

    // Also materialize the exact same segments in BufferStorage format so we
    // test bypass-only mode on both BufferReadStorage and read-only
    // BufferStorage.
    const std::string bp_index_path = index_path + "_bp";
    {
      auto writer = IndexFactory::CreateStorage("BufferStorage");
      ASSERT_NE(nullptr, writer);
      ASSERT_EQ(0, writer->init(Params()));
      ASSERT_EQ(0, writer->open(bp_index_path, true));
      for (const auto &entry : mmap_storage->get_all()) {
        if (writer->has(entry.first)) continue;
        const size_t sz = entry.second->data_size();
        ASSERT_EQ(0, writer->append(entry.first, sz));
        auto dst = writer->get(entry.first);
        ASSERT_NE(nullptr, dst);
        std::vector<uint8_t> bytes(sz);
        ASSERT_EQ(sz, entry.second->fetch(0, bytes.data(), sz));
        ASSERT_EQ(sz, dst->write(0, bytes.data(), sz));
        dst->update_data_crc(entry.second->data_crc());
      }
      // Add a sparse trailing segment so read-only BufferStorage's page-table
      // metadata exceeds a tight budget while its directory slab still fits,
      // forcing genuine bypass-only mode (cache_enabled() == false).
      const size_t pad_bytes = 16384 * kVectorPageSize;
      ASSERT_EQ(0, writer->append("bypass_pad", pad_bytes));
      ASSERT_EQ(0, writer->flush());
      ASSERT_EQ(0, writer->close());
    }

    for (const char *bp_name : {"BufferReadStorage", "BufferStorage"}) {
      SCOPED_TRACE(bp_name);
      auto bp_storage = IndexFactory::CreateStorage(bp_name);
      ASSERT_NE(nullptr, bp_storage);
      ASSERT_EQ(0, bp_storage->init(Params()));
      const size_t open_budget =
          std::string(bp_name) == "BufferStorage"
              ? std::max<size_t>(2 * kVectorPageSize, 256UL << 10)
              : kVectorPageSize;
      ASSERT_NO_FATAL_FAILURE(with_budget(open_budget, [&] {
        if (std::string(bp_name) == "BufferStorage") {
          IndexStorage::OpenOptions read_only_opts;
          read_only_opts.create_if_missing = false;
          read_only_opts.read_only = true;
          ASSERT_EQ(0, bp_storage->open(bp_index_path, read_only_opts));
        } else {
          ASSERT_EQ(0, bp_storage->open(index_path, false));
        }
      }));
      ASSERT_NE(nullptr, bp_storage->vec_buffer_pool());
      ASSERT_FALSE(bp_storage->vec_buffer_pool()->cache_enabled());

      auto key_fetches = std::make_shared<std::atomic<size_t>>(0);
      auto mapping_fetches = std::make_shared<std::atomic<size_t>>(0);
      auto counting_storage = std::make_shared<CountingKeyFetchStorage>(
          bp_storage, key_fetches, mapping_fetches);
      auto bp_searcher = IndexFactory::CreateSearcher("FlatSearcher");
      ASSERT_NE(nullptr, bp_searcher);
      ASSERT_EQ(0, bp_searcher->init(Params()));
      ASSERT_EQ(0, bp_searcher->load(counting_storage, nullptr));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());

      const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
      std::vector<float> queries(kBatchQueries * kDim);
      for (size_t q = 0; q < kBatchQueries; ++q) {
        for (size_t d = 0; d < kDim; ++d) {
          queries[q * kDim + d] = static_cast<float>(q * 5 + d) * 0.25f;
        }
      }

      auto mmap_ctx = mmap_searcher->create_context();
      auto bp_ctx = bp_searcher->create_context();
      ASSERT_NE(nullptr, mmap_ctx);
      ASSERT_NE(nullptr, bp_ctx);

      // 1. Single & batch unfiltered full scan (exercises search_*_nofilter
      //    and batch_search_*_nofilter).
      mmap_ctx->set_topk(kRows);
      bp_ctx->set_topk(kRows);
      mmap_ctx->set_filter(nullptr);
      bp_ctx->set_filter(nullptr);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      ASSERT_EQ(kRows, bp_ctx->result().size());
      expect_results_equal(mmap_ctx->result(), bp_ctx->result());

      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        ASSERT_EQ(kRows, bp_ctx->result(q).size());
        expect_results_equal(mmap_ctx->result(q), bp_ctx->result(q));
      }

      // 2. Batch filtered full scan with exclude-all filter (exercises
      //    batch_search_row_filter / batch_search_column_filter).
      auto exclude_all = [](uint64_t) { return true; };
      mmap_ctx->set_topk(kRows);
      bp_ctx->set_topk(kRows);
      mmap_ctx->set_filter(exclude_all);
      bp_ctx->set_filter(exclude_all);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        EXPECT_TRUE(bp_ctx->result(q).empty());
      }

      // 3. Batch filtered full scan with selective filter (both row-major and
      //    column-major keep keys from the scan without post-scan re-reads).
      auto keep_mod11 = [](uint64_t key) {
        return ((key - kFirstKey) / 3) % 11 != 0;
      };
      mmap_ctx->set_topk(kRows);
      bp_ctx->set_topk(kRows);
      mmap_ctx->set_filter(keep_mod11);
      bp_ctx->set_filter(keep_mod11);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        expect_results_equal(mmap_ctx->result(q), bp_ctx->result(q));
      }

      // 4. Single & batch top-k unfiltered and filtered scans (exercises
      //    search_row_topk<Filter> and batch_search_row_topk<Filter>).
      mmap_ctx->set_topk(kRows - 1);
      bp_ctx->set_topk(kRows - 1);
      mmap_ctx->set_filter(nullptr);
      bp_ctx->set_filter(nullptr);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        expect_results_equal(mmap_ctx->result(q), bp_ctx->result(q));
      }

      mmap_ctx->set_filter(keep_mod11);
      bp_ctx->set_filter(keep_mod11);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_LE(key_fetches->load(), 2 * kExpectedBatches - 1);
      for (size_t q = 0; q < kBatchQueries; ++q) {
        expect_results_equal(mmap_ctx->result(q), bp_ctx->result(q));
      }

      constexpr size_t kTopK = 5;
      mmap_ctx->set_topk(kTopK);
      bp_ctx->set_topk(kTopK);
      mmap_ctx->set_filter(exclude_all);
      bp_ctx->set_filter(exclude_all);
      key_fetches->store(0);
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      EXPECT_TRUE(bp_ctx->result().empty());

      key_fetches->store(0);
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        EXPECT_TRUE(bp_ctx->result(q).empty());
      }

      mmap_ctx->set_filter(keep_mod11);
      bp_ctx->set_filter(keep_mod11);
      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, bp_ctx));
      EXPECT_LE(key_fetches->load(), 2 * kExpectedBatches - 1);
      expect_results_equal(mmap_ctx->result(), bp_ctx->result());

      key_fetches->store(0);
      ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, mmap_ctx));
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_LE(key_fetches->load(), 2 * kExpectedBatches - 1);
      for (size_t q = 0; q < kBatchQueries; ++q) {
        expect_results_equal(mmap_ctx->result(q), bp_ctx->result(q));
      }

      // 5. Group-by search (single and batch, exclude-all, filtered, and
      //    unfiltered; zero post-scan key reads).
      constexpr size_t kGroupNum = 4;
      constexpr size_t kGroupTopK = 3;
      auto group_fn = [](uint64_t key) {
        return "g" + std::to_string(((key - kFirstKey) / 3) % 7);
      };
      mmap_ctx->set_group_params(kGroupNum, kGroupTopK);
      bp_ctx->set_group_params(kGroupNum, kGroupTopK);
      mmap_ctx->set_group_by(group_fn);
      bp_ctx->set_group_by(group_fn);

      mmap_ctx->set_filter(exclude_all);
      bp_ctx->set_filter(exclude_all);
      key_fetches->store(0);
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, bp_ctx));
      EXPECT_EQ(kExpectedBatches, key_fetches->load());
      EXPECT_TRUE(bp_ctx->group_result().empty());

      key_fetches->store(0);
      ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                            kBatchQueries, bp_ctx));
      EXPECT_EQ(kBatchQueries * kExpectedBatches, key_fetches->load());
      for (size_t q = 0; q < kBatchQueries; ++q) {
        EXPECT_TRUE(bp_ctx->group_result(q).empty());
      }

      for (bool filtered : {false, true}) {
        if (filtered) {
          mmap_ctx->set_filter(keep_mod11);
          bp_ctx->set_filter(keep_mod11);
        } else {
          mmap_ctx->set_filter(nullptr);
          bp_ctx->set_filter(nullptr);
        }
        key_fetches->store(0);
        ASSERT_EQ(0,
                  mmap_searcher->search_impl(queries.data(), qmeta, mmap_ctx));
        ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta, bp_ctx));
        EXPECT_EQ(kExpectedBatches, key_fetches->load());
        expect_groups_equal(mmap_ctx->group_result(), bp_ctx->group_result());

        key_fetches->store(0);
        ASSERT_EQ(0, mmap_searcher->search_impl(queries.data(), qmeta,
                                                kBatchQueries, mmap_ctx));
        ASSERT_EQ(0, bp_searcher->search_impl(queries.data(), qmeta,
                                              kBatchQueries, bp_ctx));
        EXPECT_EQ(kBatchQueries * kExpectedBatches, key_fetches->load());
        for (size_t q = 0; q < kBatchQueries; ++q) {
          expect_groups_equal(mmap_ctx->group_result(q),
                              bp_ctx->group_result(q));
        }
      }

      // 6. Internal IVF centroid ranking mode skips the in-memory ID map for
      //    nearest-row scans and explicitly rejects primary-key lookup /
      //    group-by; public FlatSearcher ignores PARAM_FLAT_USE_ID_MAP=false
      //    and keeps full in-memory ID map support.
      {
        auto centroid_searcher = IndexFactory::CreateSearcher("FlatSearcher");
        ASSERT_NE(nullptr, centroid_searcher);
        Params centroid_params;
        centroid_params.set(PARAM_FLAT_INTERNAL_NO_ID_MAP, true);
        ASSERT_EQ(0, centroid_searcher->init(centroid_params));
        key_fetches->store(0);
        mapping_fetches->store(0);
        ASSERT_EQ(0, centroid_searcher->load(counting_storage, nullptr));
        EXPECT_EQ(0U, key_fetches->load());
        EXPECT_EQ(0U, mapping_fetches->load());

        auto centroid_ctx = centroid_searcher->create_context();
        ASSERT_NE(nullptr, centroid_ctx);
        centroid_ctx->set_topk(kRows);
        centroid_ctx->set_filter(keep_mod11);
        key_fetches->store(0);
        ASSERT_EQ(0, centroid_searcher->search_impl(
                         queries.data(), qmeta, kBatchQueries, centroid_ctx));
        EXPECT_EQ(kExpectedBatches, key_fetches->load());
        EXPECT_EQ(0U, mapping_fetches->load());

        centroid_ctx->set_group_params(kGroupNum, kGroupTopK);
        centroid_ctx->set_group_by(group_fn);
        EXPECT_EQ(IndexError_Unsupported,
                  centroid_searcher->search_impl(queries.data(), qmeta,
                                                 kBatchQueries, centroid_ctx));
        EXPECT_EQ(nullptr, centroid_searcher->get_vector(kFirstKey));
        centroid_searcher->unload();
      }
      {
        auto public_searcher = IndexFactory::CreateSearcher("FlatSearcher");
        ASSERT_NE(nullptr, public_searcher);
        Params public_params;
        public_params.set(PARAM_FLAT_USE_ID_MAP, false);
        ASSERT_EQ(0, public_searcher->init(public_params));
        key_fetches->store(0);
        mapping_fetches->store(0);
        ASSERT_EQ(0, public_searcher->load(counting_storage, nullptr));
        EXPECT_EQ(kExpectedBatches, key_fetches->load());
        EXPECT_EQ(0U, mapping_fetches->load());

        auto public_ctx = public_searcher->create_context();
        ASSERT_NE(nullptr, public_ctx);
        public_ctx->set_group_params(kGroupNum, kGroupTopK);
        public_ctx->set_group_by(group_fn);
        public_ctx->set_filter(keep_mod11);
        public_ctx->set_fetch_vector(true);
        key_fetches->store(0);
        mapping_fetches->store(0);
        ASSERT_EQ(0, public_searcher->search_impl(queries.data(), qmeta,
                                                  kBatchQueries, public_ctx));
        EXPECT_EQ(kBatchQueries * kExpectedBatches, key_fetches->load());
        EXPECT_EQ(0U, mapping_fetches->load());
        for (size_t q = 0; q < kBatchQueries; ++q) {
          expect_groups_equal(mmap_ctx->group_result(q),
                              public_ctx->group_result(q));
          for (const auto &g : public_ctx->group_result(q)) {
            for (const auto &doc : g.docs()) {
              EXPECT_NE(nullptr, doc.vector());
            }
          }
        }
        public_searcher->unload();
      }

      // 7. FlatSearcherProvider::Iterator sequential scan.
      auto provider = bp_searcher->create_provider();
      ASSERT_NE(nullptr, provider);
      auto iter = provider->create_iterator();
      ASSERT_NE(nullptr, iter);
      key_fetches->store(0);
      size_t seen = 0;
      for (; iter->is_valid(); iter->next()) {
        EXPECT_EQ(kFirstKey + seen * 3, iter->key());
        ++seen;
      }
      EXPECT_EQ(kRows, seen);
      EXPECT_EQ(kExpectedBatches, key_fetches->load());

      bp_searcher->unload();
      bp_storage->close();
    }

    mmap_searcher->unload();
    mmap_storage->close();
  }
}

TEST_F(FlatSearcherBudgetTest, BatchGroupByHighCardinalityMemoryStaysBounded) {
  constexpr size_t kDim = 8;
  constexpr size_t kRows = 700;
  constexpr size_t kBatchQueries = 16;
  constexpr uint32_t kGroupNum = 1;
  constexpr uint32_t kGroupTopK = 128;

  const std::string index_path = path_ + "_group_mem";
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  NumericalVector<float> vec(kDim);
  for (size_t i = 0; i < kRows; ++i) {
    std::fill_n(vec.data(), kDim, static_cast<float>(i));
    ASSERT_TRUE(holder->emplace(kFirstKey + i, vec));
  }

  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  meta.set_major_order(IndexMeta::MO_ROW);
  auto builder = IndexFactory::CreateBuilder("FlatBuilder");
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, builder);
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, builder->init(meta, Params()));
  ASSERT_EQ(0, dumper->create(index_path));
  ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
  ASSERT_EQ(0, dumper->close());

  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, searcher);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(index_path, false));
  ASSERT_EQ(0, searcher->init(Params()));
  ASSERT_EQ(0, searcher->load(storage, nullptr));

  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
  std::vector<float> queries(kBatchQueries * kDim);
  for (size_t q = 0; q < kBatchQueries; ++q) {
    std::fill_n(queries.data() + q * kDim, kDim,
                static_cast<float>(q * 37 % kRows));
  }

  auto ctx = searcher->create_context();
  ASSERT_NE(nullptr, ctx);
  ctx->set_group_params(kGroupNum, kGroupTopK);

#if defined(__APPLE__)
  auto malloc_in_use = []() -> size_t {
    malloc_statistics_t stats{};
    malloc_zone_statistics(nullptr, &stats);
    return stats.size_in_use;
  };
  const size_t baseline_in_use = malloc_in_use();
  size_t peak_delta = 0;
  size_t calls = 0;
  ctx->set_group_by([&](uint64_t key) {
    if (++calls % kRows == kRows - 1) {
      const size_t now = malloc_in_use();
      if (now > baseline_in_use) {
        peak_delta = std::max(peak_delta, now - baseline_in_use);
      }
    }
    return "g_" + std::to_string(key);
  });
#else
  ctx->set_group_by([](uint64_t key) { return "g_" + std::to_string(key); });
#endif

  ASSERT_EQ(0,
            searcher->search_impl(queries.data(), qmeta, kBatchQueries, ctx));

  for (size_t q = 0; q < kBatchQueries; ++q) {
    const size_t expected_row = q * 37 % kRows;
    const uint64_t expected_key = kFirstKey + expected_row;
    const auto &groups = ctx->group_result(q);
    ASSERT_EQ(1U, groups.size());
    EXPECT_EQ("g_" + std::to_string(expected_key), groups[0].group_id());
    ASSERT_EQ(1U, groups[0].docs().size());
    EXPECT_EQ(expected_key, groups[0].docs()[0].key());
    EXPECT_FLOAT_EQ(0.0f, groups[0].docs()[0].score());
  }

#if defined(__APPLE__)
  // Previously 16 queries x 700 groups x reserve(128) spiked ~11.95 MiB.
  // Per-query heap reuse + on-demand reserve keeps peak delta well under 1 MiB.
  EXPECT_LT(peak_delta, size_t{1024} * 1024)
      << "peak_delta=" << peak_delta << " bytes";
#endif

  searcher->unload();
  storage->close();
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
    NumericalVector<float> zeros(kDim);
    NumericalVector<float> tens(kDim);
    NumericalVector<float> ones(kDim);
    std::fill_n(zeros.data(), kDim, 0.0f);
    std::fill_n(tens.data(), kDim, 10.0f);
    std::fill_n(ones.data(), kDim, 1.0f);
    ASSERT_TRUE(holder->emplace(kDupKey, zeros));
    ASSERT_TRUE(holder->emplace(kDupKey, tens));
    ASSERT_TRUE(holder->emplace(kOtherKey, ones));

    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(column_major ? IndexMeta::MO_COLUMN
                                      : IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, builder);
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(index_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
    const std::vector<float> batch_queries(2 * kDim, 0.0f);

    for (const char *storage_name :
         {"MMapFileReadStorage", "BufferReadStorage"}) {
      SCOPED_TRACE(storage_name);
      auto storage = IndexFactory::CreateStorage(storage_name);
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(index_path, false));

      for (bool use_id_map : {true, false}) {
        SCOPED_TRACE(use_id_map ? "id_map_on" : "id_map_off");
        auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
        ASSERT_NE(nullptr, searcher);
        Params params;
        params.set(PARAM_FLAT_USE_ID_MAP, use_id_map);
        ASSERT_EQ(0, searcher->init(params));
        ASSERT_EQ(0, searcher->load(storage, nullptr));

        auto ctx = searcher->create_context();
        ASSERT_NE(nullptr, ctx);
        ctx->set_group_by([](uint64_t key) { return std::to_string(key); });

        auto check_vec = [](const void *ptr, float expected, bool fetched) {
          if (!fetched) {
            EXPECT_EQ(nullptr, ptr);
            return;
          }
          ASSERT_NE(nullptr, ptr);
          const auto *vals = static_cast<const float *>(ptr);
          for (size_t d = 0; d < kDim; ++d) {
            EXPECT_FLOAT_EQ(expected, vals[d]);
          }
        };

        for (bool fetch_vector : {false, true}) {
          SCOPED_TRACE(fetch_vector ? "fetch_vector_on" : "fetch_vector_off");
          ctx->set_fetch_vector(fetch_vector);

          // Top-1 group must be 202 (score=8) rather than stale row 0 of 101.
          ctx->set_group_params(1, 1);
          ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, ctx));
          ASSERT_EQ(1U, ctx->group_result().size());
          EXPECT_EQ("202", ctx->group_result()[0].group_id());
          ASSERT_EQ(1U, ctx->group_result()[0].docs().size());
          EXPECT_EQ(2U, ctx->group_result()[0].docs()[0].index());
          EXPECT_EQ(kOtherKey, ctx->group_result()[0].docs()[0].key());
          EXPECT_FLOAT_EQ(8.0f, ctx->group_result()[0].docs()[0].score());
          check_vec(ctx->group_result()[0].docs()[0].vector(), 1.0f,
                    fetch_vector);

          ASSERT_EQ(0,
                    searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
          for (size_t q = 0; q < 2; ++q) {
            ASSERT_EQ(1U, ctx->group_result(q).size());
            EXPECT_EQ("202", ctx->group_result(q)[0].group_id());
            ASSERT_EQ(1U, ctx->group_result(q)[0].docs().size());
            EXPECT_EQ(2U, ctx->group_result(q)[0].docs()[0].index());
            EXPECT_EQ(kOtherKey, ctx->group_result(q)[0].docs()[0].key());
            EXPECT_FLOAT_EQ(8.0f, ctx->group_result(q)[0].docs()[0].score());
            check_vec(ctx->group_result(q)[0].docs()[0].vector(), 1.0f,
                      fetch_vector);
          }

          // Top-2 groups with group_topk=2: group 202 (index={2}, score=8,
          // all 1s) ranks ahead of group 101, which preserves original row IDs
          // {0, 1} while scoring and fetching vectors from the resolved last
          // row (score=800, all 10s).
          ctx->set_group_params(2, 2);
          auto verify_top2 = [&](const IndexGroupDocumentList &groups) {
            ASSERT_EQ(2U, groups.size());
            EXPECT_EQ("202", groups[0].group_id());
            ASSERT_EQ(1U, groups[0].docs().size());
            EXPECT_EQ(2U, groups[0].docs()[0].index());
            EXPECT_EQ(kOtherKey, groups[0].docs()[0].key());
            EXPECT_FLOAT_EQ(8.0f, groups[0].docs()[0].score());
            check_vec(groups[0].docs()[0].vector(), 1.0f, fetch_vector);

            EXPECT_EQ("101", groups[1].group_id());
            ASSERT_EQ(2U, groups[1].docs().size());
            std::vector<uint32_t> dup_indices;
            for (const auto &doc : groups[1].docs()) {
              dup_indices.push_back(doc.index());
              EXPECT_EQ(kDupKey, doc.key());
              EXPECT_FLOAT_EQ(800.0f, doc.score());
              check_vec(doc.vector(), 10.0f, fetch_vector);
            }
            std::sort(dup_indices.begin(), dup_indices.end());
            EXPECT_EQ((std::vector<uint32_t>{0U, 1U}), dup_indices);
          };

          ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, ctx));
          verify_top2(ctx->group_result());

          ASSERT_EQ(0,
                    searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
          for (size_t q = 0; q < 2; ++q) {
            verify_top2(ctx->group_result(q));
          }
        }

        searcher->unload();
      }
      storage->close();
    }
  }
}

TEST_F(FlatSearcherBudgetTest,
       GroupByDuplicateScalingStaysBatchedWithZeroMappingFetches) {
  constexpr size_t kDim = 8;
  constexpr uint64_t kDupKey = 101;
  constexpr uint64_t kOtherKey = 202;

  for (size_t dup_count : {size_t{128}, size_t{256}, size_t{700}}) {
    SCOPED_TRACE(dup_count);
    const std::string index_path =
        path_ + "_dup_scale_" + std::to_string(dup_count);
    const size_t total_rows = dup_count + 1;
    const size_t expected_batches = (total_rows + 511) / 512;

    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    NumericalVector<float> zeros(kDim);
    NumericalVector<float> tens(kDim);
    NumericalVector<float> ones(kDim);
    std::fill_n(zeros.data(), kDim, 0.0f);
    std::fill_n(tens.data(), kDim, 10.0f);
    std::fill_n(ones.data(), kDim, 1.0f);
    for (size_t i = 0; i + 1 < dup_count; ++i) {
      ASSERT_TRUE(holder->emplace(kDupKey, zeros));
    }
    ASSERT_TRUE(holder->emplace(kDupKey, tens));
    ASSERT_TRUE(holder->emplace(kOtherKey, ones));

    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, builder);
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(index_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    auto bp_storage = IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_NE(nullptr, bp_storage);
    ASSERT_EQ(0, bp_storage->init(Params()));
    ASSERT_NO_FATAL_FAILURE(with_budget(kVectorPageSize, [&] {
      ASSERT_EQ(0, bp_storage->open(index_path, false));
    }));
    ASSERT_NE(nullptr, bp_storage->vec_buffer_pool());
    ASSERT_FALSE(bp_storage->vec_buffer_pool()->cache_enabled());

    auto key_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto mapping_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto counting_storage = std::make_shared<CountingKeyFetchStorage>(
        bp_storage, key_fetches, mapping_fetches);

    auto searcher = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, searcher);
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, false);
    ASSERT_EQ(0, searcher->init(params));
    ASSERT_EQ(0, searcher->load(counting_storage, nullptr));
    EXPECT_EQ(expected_batches, key_fetches->load());
    EXPECT_EQ(0U, mapping_fetches->load());

    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
    const std::vector<float> query(kDim, 0.0f);
    auto ctx = searcher->create_context();
    ASSERT_NE(nullptr, ctx);
    ctx->set_group_params(2, 2);
    ctx->set_group_by([](uint64_t key) { return std::to_string(key); });
    ctx->set_fetch_vector(true);

    key_fetches->store(0);
    mapping_fetches->store(0);
    ASSERT_EQ(0, searcher->search_impl(query.data(), qmeta, ctx));

    EXPECT_EQ(expected_batches, key_fetches->load());
    EXPECT_EQ(0U, mapping_fetches->load());

    ASSERT_EQ(2U, ctx->group_result().size());
    EXPECT_EQ("202", ctx->group_result()[0].group_id());
    ASSERT_EQ(1U, ctx->group_result()[0].docs().size());
    EXPECT_EQ(static_cast<uint32_t>(dup_count),
              ctx->group_result()[0].docs()[0].index());
    EXPECT_FLOAT_EQ(8.0f, ctx->group_result()[0].docs()[0].score());

    EXPECT_EQ("101", ctx->group_result()[1].group_id());
    ASSERT_EQ(2U, ctx->group_result()[1].docs().size());
    EXPECT_EQ(0U, ctx->group_result()[1].docs()[0].index());
    EXPECT_EQ(1U, ctx->group_result()[1].docs()[1].index());
    for (const auto &doc : ctx->group_result()[1].docs()) {
      EXPECT_EQ(kDupKey, doc.key());
      EXPECT_FLOAT_EQ(800.0f, doc.score());
      ASSERT_NE(nullptr, doc.vector());
      for (size_t d = 0; d < kDim; ++d) {
        EXPECT_FLOAT_EQ(10.0f, static_cast<const float *>(doc.vector())[d]);
      }
    }

    searcher->unload();
    bp_storage->close();
  }
}

TEST_F(FlatSearcherBudgetTest,
       GroupByPreservesAlternatingFilterCallbackAndShuffledLocality) {
  constexpr size_t kDim = 8;

  // Part 1: Alternating filter -> group_by callback shared state on physical
  // rows {202, 101, 303} for single/batch and either PARAM_FLAT_USE_ID_MAP.
  {
    const std::string index_path = path_ + "_alternating_callback";
    const std::vector<uint64_t> physical_keys = {202, 101, 303};
    auto holder =
        std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
    NumericalVector<float> vec(kDim);
    for (size_t i = 0; i < physical_keys.size(); ++i) {
      std::fill_n(vec.data(), kDim, static_cast<float>(i + 1));
      ASSERT_TRUE(holder->emplace(physical_keys[i], vec));
    }

    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(index_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

    auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(index_path, false));

    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
    const std::vector<float> batch_queries(2 * kDim, 0.0f);

    for (bool use_id_map : {true, false}) {
      SCOPED_TRACE(use_id_map ? "id_map_on" : "id_map_off");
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

      auto check_groups = [&](const IndexGroupDocumentList &groups) {
        ASSERT_EQ(3U, groups.size());
        EXPECT_EQ("202", groups[0].group_id());
        ASSERT_EQ(1U, groups[0].docs().size());
        EXPECT_EQ(202U, groups[0].docs()[0].key());
        EXPECT_EQ("101", groups[1].group_id());
        ASSERT_EQ(1U, groups[1].docs().size());
        EXPECT_EQ(101U, groups[1].docs()[0].key());
        EXPECT_EQ("303", groups[2].group_id());
        ASSERT_EQ(1U, groups[2].docs().size());
        EXPECT_EQ(303U, groups[2].docs()[0].key());
      };

      ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, ctx));
      check_groups(ctx->group_result());

      ASSERT_EQ(0, searcher->search_impl(batch_queries.data(), qmeta, 2, ctx));
      for (size_t q = 0; q < 2; ++q) {
        check_groups(ctx->group_result(q));
      }
      searcher->unload();
    }
    storage->close();
  }

  // Part 2: Shuffled unique keys (1,200 rows) in bypass-only mode read
  // features_segment_ in strictly ascending physical row order with strictly
  // batched key fetches and 0 mapping fetches.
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

    IndexMeta meta(IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    meta.set_major_order(IndexMeta::MO_ROW);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, builder->init(meta, Params()));
    ASSERT_EQ(0, dumper->create(index_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(builder, holder, dumper));
    ASSERT_EQ(0, dumper->close());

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

    class RecordingFeatureReadSegment : public CountingKeyFetchSegment {
     public:
      RecordingFeatureReadSegment(
          IndexStorage::Segment::Pointer inner,
          std::shared_ptr<std::atomic<size_t>> fetch_count,
          std::shared_ptr<std::vector<size_t>> read_offsets)
          : CountingKeyFetchSegment(std::move(inner), std::move(fetch_count)),
            read_offsets_(std::move(read_offsets)) {}

      Pointer clone() override {
        return std::make_shared<RecordingFeatureReadSegment>(
            inner_->clone(), fetch_count_, read_offsets_);
      }
      size_t read(size_t offset, IndexStorage::MemoryBlock &data,
                  size_t len) override {
        read_offsets_->push_back(offset);
        return CountingKeyFetchSegment::read(offset, data, len);
      }
      size_t read_immutable(size_t offset, IndexStorage::MemoryBlock &data,
                            size_t len) override {
        read_offsets_->push_back(offset);
        return CountingKeyFetchSegment::read_immutable(offset, data, len);
      }
      size_t read_borrowed(size_t offset, IndexStorage::MemoryBlock &data,
                           size_t len) override {
        read_offsets_->push_back(offset);
        return CountingKeyFetchSegment::read_borrowed(offset, data, len);
      }
      size_t read_borrowed_immutable(size_t offset,
                                     IndexStorage::MemoryBlock &data,
                                     size_t len) override {
        read_offsets_->push_back(offset);
        return CountingKeyFetchSegment::read_borrowed_immutable(offset, data,
                                                                len);
      }

     private:
      std::shared_ptr<std::vector<size_t>> read_offsets_;
    };

    class RecordingStorage : public CountingKeyFetchStorage {
     public:
      RecordingStorage(IndexStorage::Pointer inner,
                       std::shared_ptr<std::atomic<size_t>> key_fetches,
                       std::shared_ptr<std::atomic<size_t>> mapping_fetches,
                       std::shared_ptr<std::vector<size_t>> feature_offsets)
          : CountingKeyFetchStorage(std::move(inner), std::move(key_fetches),
                                    std::move(mapping_fetches)),
            feature_offsets_(std::move(feature_offsets)) {}

      Segment::Pointer get(const std::string &id, int level = -1) override {
        auto seg = CountingKeyFetchStorage::get(id, level);
        if (seg && id == FLAT_SEGMENT_FEATURES_SEG_ID) {
          return std::make_shared<RecordingFeatureReadSegment>(
              std::move(seg), std::make_shared<std::atomic<size_t>>(0),
              feature_offsets_);
        }
        return seg;
      }

     private:
      std::shared_ptr<std::vector<size_t>> feature_offsets_;
    };

    auto key_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto mapping_fetches = std::make_shared<std::atomic<size_t>>(0);
    auto feature_offsets = std::make_shared<std::vector<size_t>>();
    auto rec_storage = std::make_shared<RecordingStorage>(
        bp_storage, key_fetches, mapping_fetches, feature_offsets);

    auto bp_searcher = IndexFactory::CreateSearcher("FlatSearcher");
    Params params;
    params.set(PARAM_FLAT_USE_ID_MAP, false);
    ASSERT_EQ(0, bp_searcher->init(params));
    ASSERT_EQ(0, bp_searcher->load(rec_storage, nullptr));

    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDim);
    std::vector<float> queries(3 * kDim, 0.5f);
    for (size_t d = 0; d < kDim; ++d) {
      queries[kDim + d] = 1.0f;
      queries[2 * kDim + d] = 2.0f;
    }

    auto filter_fn = [](uint64_t key) { return ((key - 1000) / 5) % 11 != 0; };
    auto group_fn = [](uint64_t key) {
      return "g" + std::to_string(((key - 1000) / 5) % 7);
    };

    auto mmap_ctx = mmap_searcher->create_context();
    auto bp_ctx = bp_searcher->create_context();
    mmap_ctx->set_group_params(4, 3);
    bp_ctx->set_group_params(4, 3);
    mmap_ctx->set_group_by(group_fn);
    bp_ctx->set_group_by(group_fn);
    mmap_ctx->set_filter(filter_fn);
    bp_ctx->set_filter(filter_fn);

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
    }

    EXPECT_EQ(3U * kExpectedBatches, key_fetches->load());
    EXPECT_EQ(0U, mapping_fetches->load());

    for (size_t q = 0; q < 3; ++q) {
      const auto &lhs = mmap_ctx->group_result(q);
      const auto &rhs = bp_ctx->group_result(q);
      ASSERT_EQ(lhs.size(), rhs.size());
      for (size_t g = 0; g < lhs.size(); ++g) {
        EXPECT_EQ(lhs[g].group_id(), rhs[g].group_id());
        ASSERT_EQ(lhs[g].docs().size(), rhs[g].docs().size());
        for (size_t d = 0; d < lhs[g].docs().size(); ++d) {
          EXPECT_EQ(lhs[g].docs()[d].index(), rhs[g].docs()[d].index());
          EXPECT_EQ(lhs[g].docs()[d].key(), rhs[g].docs()[d].key());
          EXPECT_FLOAT_EQ(lhs[g].docs()[d].score(), rhs[g].docs()[d].score());
        }
      }
    }

    bp_searcher->unload();
    mmap_searcher->unload();
    bp_storage->close();
    mmap_storage->close();
  }
}

TEST_F(FlatSearcherBudgetTest, ColumnMajorMMapZeroBudgetReadSearchAndDump) {
  constexpr size_t kRows = 40;  // Full 32-row column-major batch + 8-row tail.
  ASSERT_NO_FATAL_FAILURE(open_index(true, kRows, "MMapFileReadStorage"));

  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> query(kDimension, 1.0f);
  const std::vector<std::vector<uint64_t>> candidates{{kFirstKey, kSecondKey}};
  const std::string exported_path = "flat_searcher_budget_test/reexported";
  const std::string streamer_path = "flat_searcher_budget_test/streamer_mmap";
  const std::string streamer_dump_path =
      "flat_searcher_budget_test/streamer_reexported";

  // Seed a streaming mmap Flat index so we also verify FlatStreamerProvider
  // (mmap) -> column-major FlatBuilder::dump under 0 Buffer Pool budget.
  {
    IndexMeta stream_meta(IndexMeta::DT_FP32, kDimension);
    stream_meta.set_metric("SquaredEuclidean", 0, Params());
    auto stg = IndexFactory::CreateStorage("MMapFileStorage");
    auto str = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, stg->init(Params()));
    ASSERT_EQ(0, stg->open(streamer_path, true));
    ASSERT_EQ(0, str->init(stream_meta, Params()));
    ASSERT_EQ(0, str->open(stg));
    auto sctx = str->create_context();
    std::vector<float> row(kDimension);
    for (size_t i = 0; i < kRows; ++i) {
      std::fill(row.begin(), row.end(), static_cast<float>(i + 1));
      ASSERT_EQ(0, str->add_impl(kFirstKey + i, row.data(), qmeta, sctx));
    }
    ASSERT_EQ(0, str->flush(0));
    sctx.reset();
    ASSERT_EQ(0, str->close());
    ASSERT_EQ(0, stg->close());
  }

  auto stream_ro = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, stream_ro->init(Params()));
  ASSERT_EQ(0, stream_ro->open(streamer_path, false));

  for (int i = 0; i < 16; ++i) {
    BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
  }

  // 1) Under 0 remaining Buffer Pool budget, column-major MMap get_vector,
  // candidate search, grouped search (single + batch with fetch_vector), and
  // column-major FlatBuilder::dump from mmap providers must all succeed.
  ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
    for (size_t idx : {size_t{0}, size_t{17}, size_t{31}, size_t{35}}) {
      IndexStorage::MemoryBlock vec;
      ASSERT_EQ(0, searcher_->get_vector(kFirstKey + idx, vec));
      ASSERT_NE(nullptr, vec.data());
      EXPECT_FLOAT_EQ(static_cast<float>(idx + 1),
                      static_cast<const float *>(vec.data())[0]);
      // Copying an unbudgeted de-interleaved shared view must succeed at 0
      // budget, share the immutable buffer, and survive provider destruction.
      IndexStorage::MemoryBlock copy(vec);
      ASSERT_NE(nullptr, copy.data());
      if (idx < 32) {
        EXPECT_EQ(vec.data(), copy.data());
      }
      EXPECT_FLOAT_EQ(static_cast<float>(idx + 1),
                      static_cast<const float *>(copy.data())[0]);
    }

    // Verify a shared view from a temporary column-major mmap provider survives
    // provider destruction and copies cleanly under 0 budget.
    {
      IndexStorage::MemoryBlock survived;
      {
        auto temp_provider = searcher_->create_provider();
        ASSERT_NE(nullptr, temp_provider);
        ASSERT_EQ(0, temp_provider->get_vector(kFirstKey + 17, survived));
        ASSERT_NE(nullptr, survived.data());
      }
      IndexStorage::MemoryBlock copy(survived);
      EXPECT_EQ(survived.data(), copy.data());
      EXPECT_FLOAT_EQ(18.0f, static_cast<const float *>(copy.data())[0]);
      EXPECT_FLOAT_EQ(18.0f,
                      static_cast<const float *>(copy.data())[kDimension - 1]);
    }

    auto ctx = searcher_->create_context();
    ASSERT_NE(nullptr, ctx);
    ctx->set_topk(2);
    ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                     qmeta, ctx));
    ASSERT_EQ(2U, ctx->result().size());
    EXPECT_EQ(kFirstKey, ctx->result()[0].key());
    EXPECT_FLOAT_EQ(0.0f, ctx->result()[0].score());

    ctx->set_group_params(1, 2);
    ctx->set_group_by([](uint64_t) { return std::string("group"); });
    ctx->set_fetch_vector(true);
    ASSERT_EQ(0, searcher_->search_bf_by_p_keys_impl(query.data(), candidates,
                                                     qmeta, ctx));
    ASSERT_NO_FATAL_FAILURE(check_group(ctx->group_result(), 2));

    ASSERT_EQ(0, searcher_->search_impl(query.data(), qmeta, ctx));
    ASSERT_NO_FATAL_FAILURE(check_group(ctx->group_result(), 2));

    std::vector<float> batch_queries(2 * kDimension, 1.0f);
    ASSERT_EQ(0, searcher_->search_impl(batch_queries.data(), qmeta, 2, ctx));
    ASSERT_NO_FATAL_FAILURE(check_group(ctx->group_result(0), 2));
    ASSERT_NO_FATAL_FAILURE(check_group(ctx->group_result(1), 2));

    // Export column-major Flat from mmap FlatSearcherProvider -> FileDumper.
    auto src_provider = searcher_->create_provider();
    ASSERT_NE(nullptr, src_provider);
    IndexMeta col_meta(IndexMeta::DT_FP32, kDimension);
    col_meta.set_metric("SquaredEuclidean", 0, Params());
    col_meta.set_major_order(IndexMeta::MO_COLUMN);
    auto builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, builder->init(col_meta, Params()));
    ASSERT_EQ(0, dumper->create(exported_path));
    ASSERT_EQ(0,
              IndexBuilder::TrainBuildAndDump(builder, src_provider, dumper));
    ASSERT_EQ(0, dumper->close());

    // Export column-major Flat from mmap FlatStreamerProvider -> FileDumper.
    auto stream_reader = IndexFactory::CreateStreamer("FlatStreamer");
    IndexMeta stream_meta(IndexMeta::DT_FP32, kDimension);
    stream_meta.set_metric("SquaredEuclidean", 0, Params());
    ASSERT_EQ(0, stream_reader->init(stream_meta, Params()));
    ASSERT_EQ(0, stream_reader->open(stream_ro));
    auto stream_provider = stream_reader->create_provider();
    ASSERT_NE(nullptr, stream_provider);
    auto stream_builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto stream_dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, stream_builder->init(col_meta, Params()));
    ASSERT_EQ(0, stream_dumper->create(streamer_dump_path));
    ASSERT_EQ(0, IndexBuilder::TrainBuildAndDump(stream_builder,
                                                 stream_provider,
                                                 stream_dumper));
    ASSERT_EQ(0, stream_dumper->close());
    stream_provider.reset();
    ASSERT_EQ(0, stream_reader->close());
  }));
  ASSERT_EQ(0, stream_ro->close());

  // Reopen both exported column-major files via MMapFileReadStorage, then
  // load and read them under 0 remaining Buffer Pool budget.
  for (const std::string &re_path : {exported_path, streamer_dump_path}) {
    SCOPED_TRACE(re_path);
    auto re_storage = IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, re_storage->init(Params()));
    ASSERT_EQ(0, re_storage->open(re_path, false));
    ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
      auto re_searcher = IndexFactory::CreateSearcher("FlatSearcher");
      ASSERT_EQ(0, re_searcher->init(Params()));
      ASSERT_EQ(0, re_searcher->load(re_storage, nullptr));
      for (size_t idx : {size_t{0}, size_t{17}, size_t{31}, size_t{35}}) {
        IndexStorage::MemoryBlock vec;
        ASSERT_EQ(0, re_searcher->get_vector(kFirstKey + idx, vec));
        ASSERT_NE(nullptr, vec.data());
        EXPECT_FLOAT_EQ(static_cast<float>(idx + 1),
                        static_cast<const float *>(vec.data())[0]);
      }
      ASSERT_EQ(0, re_searcher->unload());
    }));
    ASSERT_EQ(0, re_storage->close());
  }

  // 2) BufferReadStorage column-major paths must remain constrained by Buffer
  // Pool budget (get_vector, candidate search, group search, and dump).
  auto bp_storage = IndexFactory::CreateStorage("BufferReadStorage");
  auto bp_searcher = IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_EQ(0, bp_storage->init(Params()));
  ASSERT_EQ(0, bp_storage->open(path_, false));
  ASSERT_EQ(0, bp_searcher->init(Params()));
  ASSERT_EQ(0, bp_searcher->load(bp_storage, nullptr));
  auto bp_provider = bp_searcher->create_provider();
  ASSERT_NE(nullptr, bp_provider);
  auto bp_ctx = bp_searcher->create_context();
  ASSERT_NE(nullptr, bp_ctx);
  bp_ctx->set_topk(2);

  for (int i = 0; i < 16; ++i) {
    BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL << 20);
  }
  ASSERT_NO_FATAL_FAILURE(with_budget(0, [&] {
    IndexStorage::MemoryBlock vec;
    EXPECT_EQ(IndexError_NoMemory, bp_searcher->get_vector(kFirstKey, vec));
    EXPECT_EQ(IndexError_NoMemory,
              bp_searcher->search_bf_by_p_keys_impl(query.data(), candidates,
                                                    qmeta, bp_ctx));
    bp_ctx->set_group_params(1, 2);
    bp_ctx->set_group_by([](uint64_t) { return std::string("group"); });
    bp_ctx->set_fetch_vector(true);
    EXPECT_EQ(IndexError_NoMemory,
              bp_searcher->search_impl(query.data(), qmeta, bp_ctx));

    IndexMeta col_meta(IndexMeta::DT_FP32, kDimension);
    col_meta.set_metric("SquaredEuclidean", 0, Params());
    col_meta.set_major_order(IndexMeta::MO_COLUMN);
    auto bp_builder = IndexFactory::CreateBuilder("FlatBuilder");
    auto bp_dumper = IndexFactory::CreateDumper("FileDumper");
    ASSERT_EQ(0, bp_builder->init(col_meta, Params()));
    ASSERT_EQ(0, bp_dumper->create(exported_path + "_bp"));
    EXPECT_EQ(IndexError_NoMemory,
              IndexBuilder::TrainBuildAndDump(bp_builder, bp_provider,
                                              bp_dumper));
    bp_dumper->close();
  }));
  bp_ctx.reset();
  bp_provider.reset();
  ASSERT_EQ(0, bp_searcher->unload());
  ASSERT_EQ(0, bp_storage->close());
}

}  // namespace
