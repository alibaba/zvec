// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/db/index_params.h>
#include "db/reranker/reranker_internal.h"
#include "db/sqlengine/parser/zvec_cached_sql_parser.h"

namespace zvec {
namespace {

class SqlRerankBudgetTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(16u << 20));
  }

  void TearDown() override {
    queue.batch_recycle(64);
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0, pool.init(0));
  }

  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  ailego::BlockEvictionQueue &queue =
      ailego::BlockEvictionQueue::get_instance();
};

TEST_F(SqlRerankBudgetTest, EvictionKeepsLiveFilterCharged) {
  sqlengine::ZVecCachedSQLParser parser(4);
  auto filter = parser.parse_filter("age > 20");
  ASSERT_NE(nullptr, filter);
  const auto bytes = pool.external_used();
  ASSERT_GT(bytes, 0u);
  EXPECT_EQ(filter, parser.parse_filter("age > 20"));
  EXPECT_EQ(bytes, pool.external_used());

  queue.batch_recycle(64);
  EXPECT_EQ(bytes, pool.external_used());
  auto next = parser.parse_filter("age > 20");
  ASSERT_NE(nullptr, next);
  EXPECT_NE(filter, next);
  EXPECT_EQ(filter->to_string(), next->to_string());
  EXPECT_EQ(2 * bytes, pool.external_used());
  filter.reset();
  EXPECT_EQ(bytes, pool.external_used());
  next.reset();
  EXPECT_EQ(bytes, pool.external_used());
  queue.batch_recycle(64);
  EXPECT_EQ(0u, pool.external_used());
}

TEST_F(SqlRerankBudgetTest, SqlAndFilterShareEviction) {
  sqlengine::ZVecCachedSQLParser parser(4);
  auto sql = parser.parse("SELECT * FROM items WHERE embedding = [1,2]");
  ASSERT_NE(nullptr, sql) << parser.err_msg();
  const auto bytes = pool.external_used();
  ASSERT_GT(bytes, 0u);
  sql.reset();
  EXPECT_EQ(bytes, pool.external_used());
  ASSERT_NE(nullptr,
            parser.parse("SELECT * FROM items WHERE embedding = [3,4]"));
  EXPECT_EQ(bytes, pool.external_used());
  ASSERT_NE(nullptr, parser.parse_filter("age = 30"));
  EXPECT_GT(pool.external_used(), bytes);
  queue.batch_recycle(64);
  EXPECT_EQ(0u, pool.external_used());
}

TEST_F(SqlRerankBudgetTest, MandatoryWorkspaceCanReclaimIdleCache) {
  sqlengine::ZVecCachedSQLParser parser(4);
  ASSERT_NE(nullptr, parser.parse_filter("age = 10"));
  ASSERT_GT(pool.external_used(), 0u);
  ailego::MemoryReservation workspace;
  const auto bytes = pool.available() + 1;
  ASSERT_NO_THROW(workspace.add(bytes));
  EXPECT_EQ(bytes, pool.external_used());
}

TEST_F(SqlRerankBudgetTest, CacheMissUnderPressureDoesNotFailParsing) {
  sqlengine::ZVecCachedSQLParser parser(4);
  {
    ailego::MemoryReservation pressure;
    ASSERT_GT(pool.available(), 1024u);
    pressure.add(pool.available() - 1024);
    const auto bytes = pool.external_used();
    auto first = parser.parse_filter("age = 42");
    auto second = parser.parse_filter("age = 42");
    ASSERT_NE(nullptr, first);
    ASSERT_NE(nullptr, second);
    EXPECT_NE(first, second);
    EXPECT_EQ(first->to_string(), second->to_string());
    EXPECT_EQ(bytes, pool.external_used());
  }
  auto retry = parser.parse_filter("age = 42");
  ASSERT_NE(nullptr, retry);
  EXPECT_EQ(retry, parser.parse_filter("age = 42"));
  EXPECT_GT(pool.external_used(), 0u);
}

TEST_F(SqlRerankBudgetTest, OversizedAndDisabledCachesSkipAdmission) {
  sqlengine::ZVecCachedSQLParser parser(1);
  sqlengine::ZVecCachedSQLParser disabled(0);
  ASSERT_NE(nullptr, parser.parse_filter("age = 4" + std::string(32768, ' ')));
  ASSERT_NE(nullptr, disabled.parse_filter("age = 5"));
  EXPECT_EQ(0u, pool.external_used());
  ASSERT_NE(nullptr, parser.parse_filter("age = 6"));
  const auto bytes = pool.external_used();
  ASSERT_GT(bytes, 0u);
  ASSERT_NE(nullptr, parser.parse_filter("age = 7"));
  EXPECT_EQ(bytes, pool.external_used());
}

TEST_F(SqlRerankBudgetTest, ConcurrentFilterHitsAndEviction) {
  std::atomic<bool> failed{false};
  auto parse = [&] {
    sqlengine::ZVecCachedSQLParser parser(4);
    for (int i = 0; i < 100; ++i) {
      auto filter = parser.parse_filter("age = 8");
      if (i % 5 == 0) queue.batch_recycle(4);
      if (!filter || filter->to_string().empty()) failed = true;
    }
  };
  std::thread first(parse);
  parse();
  first.join();
  EXPECT_FALSE(failed);
}

TEST_F(SqlRerankBudgetTest, RerankRefusalReleasesWorkspaceAndCanRetry) {
  auto field = std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<HnswIndexParams>(MetricType::L2));
  auto make_results = [] {
    std::vector<DocPtrList> results(2);
    for (auto &docs : results) {
      for (int i = 0; i < 128; ++i) {
        auto doc = std::make_shared<Doc>();
        doc->set_pk(std::to_string(i));
        doc->set_score(static_cast<float>(i));
        docs.push_back(std::move(doc));
      }
    }
    return results;
  };
  const std::vector<FieldSchema::Ptr> fields{field, field};
  for (const auto &params : std::vector<reranker::RerankParams>{
           reranker::RrfParams{}, reranker::WeightedParams{{0.5, 0.5}}}) {
    auto results = make_results();
    DocPtrList expected;
    {
      ailego::MemoryReservation pressure;
      ASSERT_GT(pool.available(), 1024u);
      pressure.add(pool.available() - 1024);
      const auto bytes = pool.external_used();
      const float score = results.front().front()->score();
      auto denied = reranker::rerank_impl(params, results, fields, 3, true);
      ASSERT_FALSE(denied.has_value());
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, denied.error().code());
      EXPECT_EQ(score, results.front().front()->score());
      EXPECT_EQ(bytes, pool.external_used());
      auto standalone = reranker::rerank(params, make_results(), fields, 3);
      ASSERT_TRUE(standalone.has_value());
      expected = *standalone;
      EXPECT_EQ(bytes, pool.external_used());
    }
    auto retry = reranker::rerank_impl(params, results, fields, 3, true);
    ASSERT_TRUE(retry.has_value());
    ASSERT_EQ(3u, retry->size());
    ASSERT_EQ(expected.size(), retry->size());
    for (size_t i = 0; i < retry->size(); ++i) {
      EXPECT_EQ(results.front()[i], retry->at(i));
      EXPECT_EQ(expected[i]->pk(), retry->at(i)->pk());
      EXPECT_FLOAT_EQ(expected[i]->score(), retry->at(i)->score());
    }
    EXPECT_EQ(0u, pool.external_used());
  }
}

}  // namespace
}  // namespace zvec
