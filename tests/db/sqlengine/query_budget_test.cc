// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include <memory>
#include <optional>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/config.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/column/fts_column/iterator/fts_candidate_iterator.h"
#include "db/sqlengine/executor/native_executor.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

class CountingBitmapResult : public InvertedSearchResult {
 public:
  using InvertedSearchResult::InvertedSearchResult;
  size_t count() const override {
    ++count_calls;
    return InvertedSearchResult::count();
  }
  mutable size_t count_calls{0};
};

class BitmapIndexer : public MockInvertIndexer {
 public:
  BitmapIndexer() {
    auto bitmap = roaring_bitmap_create();
    roaring_bitmap_add(bitmap, 2);
    roaring_bitmap_add(bitmap, 7);
    result = std::make_shared<CountingBitmapResult>(bitmap);
  }
  InvertedSearchResult::Ptr search(const std::string &,
                                   CompareOp) const override {
    return result;
  }
  std::shared_ptr<CountingBitmapResult> result;
};

class QuerySegment : public MockSegment {
 public:
  explicit QuerySegment(bool buffered) : buffered_(buffered) {}
  bool uses_buffer_storage() const override {
    return buffered_;
  }
  uint64_t doc_count_snapshot() const override {
    return 100;
  }
  const IndexFilter::Ptr get_filter() override {
    return nullptr;
  }
  InvertedColumnIndexer::Ptr get_scalar_indexer(
      const std::string &) const override {
    return indexer;
  }
  std::shared_ptr<BitmapIndexer> indexer = std::make_shared<BitmapIndexer>();

  Result<std::vector<fts::FtsResult>> fts_search(
      const std::string &, const fts::FtsAstNode &,
      const fts::FtsQueryParams &params) override {
    checked_filter = params.filter && !params.filter->is_filtered(2) &&
                     params.filter->is_filtered(3);
    during_search = ailego::MemoryLimitPool::get_instance().external_used();
    candidate_count = params.candidate_ids
                          ? std::optional<size_t>(params.candidate_ids->size())
                          : std::nullopt;
    if (!params.candidate_ids && !params.filter) {
      return std::vector<fts::FtsResult>{{1, 3}, {2, 2}, {3, 1}};
    }
    return std::vector<fts::FtsResult>{};
  }
  bool checked_filter{false};
  size_t during_search{0};
  std::optional<size_t> candidate_count;

  RecordBatchReaderPtr scan(const std::vector<std::string> &) const override {
    // Keep input storage separate from the plan's compute allocations.
    auto table = QuerySegment(false).fetch({}, std::vector<int>{1, 2, 7});
    return std::make_shared<arrow::TableBatchReader>(table.ValueOrDie());
  }

  arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                const std::vector<int> &rows) const override {
    arrow::Int32Builder values(query_memory_pool());
    ARROW_RETURN_NOT_OK(values.AppendValues(rows));
    ARROW_ASSIGN_OR_RAISE(auto array, values.Finish());
    return arrow::Table::Make(
        arrow::schema({arrow::field("row", arrow::int32())}), {array});
  }

 private:
  bool buffered_;
};

QueryInfo::Ptr MakeQuery() {
  auto query = std::make_shared<QueryInfo>();
  auto cond = std::make_shared<QueryRelNode>();
  cond->set_op(QueryNodeOp::Q_EQ);
  cond->set_rel_type(QueryRelNode::RelType::INVERT);
  auto field = std::make_shared<QueryIDNode>("row");
  field->set_op(QueryNodeOp::Q_ID);
  cond->set_left(std::move(field));
  auto term = std::make_shared<QueryConstantNode>("7");
  term->set_op(QueryNodeOp::Q_INT_VALUE);
  cond->set_right(std::move(term));
  query->set_invert_cond(std::move(cond));
  query->set_query_topn(4);
  return query;
}

class QueryBudgetTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    GlobalConfig::ConfigData config;
    config.memory_limit_bytes = 512ULL << 20;
    config.query_thread_count = 2;
    ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());
  }

  void SetUp() override {
    baseline = pool.external_used();
  }

  void TearDown() override {
    EXPECT_EQ(pool.external_used(), baseline);
  }

  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  size_t baseline{0};
};

TEST_F(QueryBudgetTest, RequiredKeyRefusalAndRetry) {
  auto segment = std::make_shared<QuerySegment>(true);
  DocFilter filter(segment, MakeQuery(), nullptr, ForwardFilterMode::kNone);
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    const auto waits = pool.stats().capacity_waits;
    EXPECT_EQ(filter.compute_filter(1.0f).code(),
              StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_GT(pool.stats().capacity_waits, waits);
    DocFilter mmap(std::make_shared<QuerySegment>(false), MakeQuery(), nullptr,
                   ForwardFilterMode::kNone);
    ASSERT_TRUE(mmap.compute_filter(1.0f).ok());
    ASSERT_TRUE(mmap.take_bf_keys());
  }
  ASSERT_TRUE(filter.compute_filter(1.0f).ok());
  auto keys = filter.take_bf_keys();
  ASSERT_TRUE(keys);
  EXPECT_EQ(keys->ids, (std::vector<uint64_t>{2, 7}));
  EXPECT_EQ(pool.external_used(),
            baseline + keys->ids.capacity() * sizeof(uint64_t));
  keys.reset();
  EXPECT_EQ(pool.external_used(), baseline);
}

TEST_F(QueryBudgetTest, FtsKeyRefusalKeepsBitmapWithoutWaiting) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto query = MakeQuery();
  query->set_fts_cond_info(std::make_shared<FtsCondInfo>(
      "text", std::make_unique<fts::TermNode>("apple")));
  CollectionSchema schema("test");
  {
    const auto pressure = pool.available() - (2 * sizeof(uint64_t) - 1);
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    const auto waits = pool.stats().capacity_waits;
    ASSERT_TRUE(NativeExecutor::execute(schema, {segment}, query));
    EXPECT_EQ(waits, pool.stats().capacity_waits);
    EXPECT_FALSE(segment->candidate_count.has_value());
    EXPECT_TRUE(segment->checked_filter);
    EXPECT_EQ(baseline + pressure, pool.external_used());
  }
  ASSERT_TRUE(NativeExecutor::execute(schema, {segment}, query));
  EXPECT_EQ(2u, segment->candidate_count);
  EXPECT_EQ(baseline + 2 * sizeof(uint64_t), segment->during_search);
  EXPECT_EQ(pool.external_used(), baseline);
  EXPECT_EQ(segment->indexer->result->count_calls, 2u);
}

TEST_F(QueryBudgetTest, FtsZeroMatchesDoNotDependOnIteratorAllocation) {
  // A missing equality term has neither a bitmap nor a filter to fall back to.
  struct EmptyResult : CountingBitmapResult {
    IteratorUPtr create_iterator() override {
      throw std::bad_alloc();
    }
  };
  auto segment = std::make_shared<QuerySegment>(true);
  segment->indexer->result = std::make_shared<EmptyResult>();
  auto query = MakeQuery();
  query->set_fts_cond_info(std::make_shared<FtsCondInfo>(
      "text", std::make_unique<fts::TermNode>("apple")));
  auto result =
      NativeExecutor::execute(CollectionSchema("test"), {segment}, query);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_EQ(0u, segment->candidate_count);
  EXPECT_EQ(0u, result->size());
}

TEST_F(QueryBudgetTest, FtsIteratorBorrowsAdmittedCandidates) {
  DocFilter filter(std::make_shared<QuerySegment>(true), MakeQuery(), nullptr,
                   ForwardFilterMode::kNone);
  const auto pressure = pool.available() - 2 * sizeof(uint64_t);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  ASSERT_TRUE(
      filter.compute_filter(1.0f, QueryKeys::Admission::kOptional).ok());
  auto keys = filter.take_bf_keys();
  ASSERT_TRUE(keys);
  fts::FtsQueryParams params;
  auto &ids = params.candidate_ids.emplace(std::move(keys->ids));
  ASSERT_EQ(ids.size(), 2u);
  ASSERT_EQ(pool.available(), 0u);

  fts::CandidateDocIterator it(ids);
  // A copy on the ordinary heap would also pass the budget check. Change a
  // value in place, preserving sort order, to verify that the iterator borrows.
  ids[1] = 8;
  EXPECT_EQ(it.next_doc(), 2u);
  EXPECT_EQ(it.advance(7), 8u);
  EXPECT_EQ(it.next_doc(), fts::DocIterator::NO_MORE_DOCS);
}

}  // namespace
}  // namespace zvec::sqlengine
