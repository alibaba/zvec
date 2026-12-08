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
#include <tuple>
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
    if (searcher_) searcher_->unload();
    searcher_.reset();
    if (storage_) storage_->close();
    storage_.reset();
    EXPECT_EQ(0, budget().init(original_capacity_));
    zvec::test_util::RemoveTestPath("flat_searcher_budget_test");
  }

  void open_index(bool column, size_t count) {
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

    storage_ = IndexFactory::CreateStorage("MMapFileReadStorage");
    searcher_ = IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, storage_);
    ASSERT_NE(nullptr, searcher_);
    ASSERT_EQ(0, storage_->init(Params()));
    ASSERT_EQ(0, storage_->open(path_, false));
    ASSERT_EQ(0, searcher_->init(Params()));
    ASSERT_EQ(0, searcher_->load(storage_, nullptr));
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

 private:
  size_t original_capacity_{0};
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
  ASSERT_NO_FATAL_FAILURE(with_budget(kRowBytes / 2, [&] {
    const auto used = budget().external_used();
    EXPECT_EQ(IndexError_NoMemory, search());
    EXPECT_TRUE(context->result(0).empty());
    EXPECT_TRUE(context->result(1).empty());
    EXPECT_EQ(used, budget().external_used());
  }));
  EXPECT_EQ((std::vector<uint64_t>{kTailKey, kFirstKey}), checked);

  ASSERT_NO_FATAL_FAILURE(with_budget(kRowBytes, [&] {
    ASSERT_EQ(0, search());
    ASSERT_NO_FATAL_FAILURE(check_results());
  }));
}

TEST_F(FlatSearcherBudgetTest, RowMajorMMapResultsBorrowVectors) {
  ASSERT_NO_FATAL_FAILURE(open_index(false, 2));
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
    ASSERT_NO_FATAL_FAILURE(with_budget(3 * kRowBytes / 2, [&] {
      const size_t used = budget().external_used();
      EXPECT_EQ(IndexError_NoMemory, search());
      EXPECT_TRUE(context->group_result().empty());
      EXPECT_EQ(used, budget().external_used());
    }));
    ASSERT_NO_FATAL_FAILURE(with_budget(2 * kRowBytes, [&] {
      ASSERT_EQ(0, search());
      ASSERT_NO_FATAL_FAILURE(check_group(context->group_result(), 2));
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
    ASSERT_NO_FATAL_FAILURE(with_budget(3 * kRowBytes / 2, [&] {
      const size_t used = budget().external_used();
      EXPECT_EQ(IndexError_NoMemory, search());
      EXPECT_TRUE(context->group_result(0).empty());
      EXPECT_TRUE(context->group_result(1).empty());
      EXPECT_EQ(used, budget().external_used());
    }));
    ASSERT_NO_FATAL_FAILURE(with_budget(2 * kRowBytes, [&] {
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
    ASSERT_NO_FATAL_FAILURE(with_budget(3 * kRowBytes, [&] {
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
    context->set_group_params(1, 1);
    context->set_group_by([](uint64_t) { return std::string("group"); });
    context->set_fetch_vector(true);

    ASSERT_NO_FATAL_FAILURE(with_budget(kRowBytes, [&] {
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

  ASSERT_NO_FATAL_FAILURE(with_budget(kRowBytes, [&] {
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

}  // namespace
