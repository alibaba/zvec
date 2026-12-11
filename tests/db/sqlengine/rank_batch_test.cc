// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include "db/sqlengine/planner/rank_batch.h"
#include <gtest/gtest.h>
#include "db/common/constants.h"
#include "db/index/column/fts_column/fts_index_results.h"

namespace zvec::sqlengine {
namespace {

TEST(RankBatchTest, FtsSharedBackingSurvivesProducerAndOtherColumn) {
  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  auto schema = MakeRankBatchSchema();
  FtsIndexResults results({{7, 9.5f}, {3, 2.0f}, {11, 0.25f}});
  auto batch = MakeRankBatch(results, 1, 8, schema, &pool);
  ASSERT_TRUE(batch.ok()) << batch.status();
  ASSERT_EQ(2, (*batch)->num_rows());
  auto rows = std::static_pointer_cast<arrow::Int32Array>((*batch)->column(0));
  auto scores =
      std::static_pointer_cast<arrow::FloatArray>((*batch)->column(1));
  EXPECT_EQ(3, rows->Value(0));
  EXPECT_FLOAT_EQ(0.25f, scores->Value(1));
  EXPECT_EQ(1, pool.num_allocations());
  batch.ValueOrDie().reset();
  rows.reset();
  EXPECT_GT(pool.bytes_allocated(), 0);
  EXPECT_FLOAT_EQ(2.0f, scores->Value(0));
  scores.reset();
  EXPECT_EQ(0, pool.bytes_allocated());
  EXPECT_TRUE(MakeRankBatch(results, 3, 1, schema, &pool).status().IsInvalid());
  EXPECT_TRUE(MakeRankBatch(results, 0, 0, schema, &pool).status().IsInvalid());
}

TEST(RankBatchTest, IteratorSharedBackingPaginatesAndSurvives) {
  arrow::ProxyMemoryPool pool(arrow::default_memory_pool());
  auto schema = MakeRankBatchSchema();
  auto results = std::make_shared<FtsIndexResults>(
      std::vector<fts::FtsResult>{{10, 1.5f}, {4, 3.25f}, {9, 0.5f}});
  auto iter = results->create_iterator();

  auto first = MakeRankBatch(*iter, 2, schema, &pool);
  ASSERT_TRUE(first.ok()) << first.status();
  ASSERT_EQ(2, (*first)->num_rows());
  EXPECT_EQ(1, pool.num_allocations());
  auto rows0 = std::static_pointer_cast<arrow::Int32Array>((*first)->column(0));
  auto scores0 =
      std::static_pointer_cast<arrow::FloatArray>((*first)->column(1));
  EXPECT_EQ(10, rows0->Value(0));
  EXPECT_EQ(4, rows0->Value(1));
  EXPECT_FLOAT_EQ(1.5f, scores0->Value(0));
  EXPECT_FLOAT_EQ(3.25f, scores0->Value(1));

  auto second = MakeRankBatch(*iter, 4, schema, &pool);
  ASSERT_TRUE(second.ok()) << second.status();
  ASSERT_EQ(1, (*second)->num_rows());
  EXPECT_FALSE(iter->valid());
  EXPECT_TRUE(MakeRankBatch(*iter, 4, schema, &pool).status().IsInvalid());

  auto rows1 =
      std::static_pointer_cast<arrow::Int32Array>((*second)->column(0));
  auto scores1 =
      std::static_pointer_cast<arrow::FloatArray>((*second)->column(1));
  EXPECT_EQ(9, rows1->Value(0));
  EXPECT_FLOAT_EQ(0.5f, scores1->Value(0));

  first.ValueOrDie().reset();
  second.ValueOrDie().reset();
  rows0.reset();
  rows1.reset();
  EXPECT_GT(pool.bytes_allocated(), 0);
  EXPECT_FLOAT_EQ(3.25f, scores0->Value(1));
  EXPECT_FLOAT_EQ(0.5f, scores1->Value(0));
  scores0.reset();
  scores1.reset();
  EXPECT_EQ(0, pool.bytes_allocated());
}

}  // namespace
}  // namespace zvec::sqlengine
