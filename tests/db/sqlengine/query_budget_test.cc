// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <memory>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "db/sqlengine/planner/invert_recall_node.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"
#include "db/sqlengine/planner/query_planner.h"
#include "db/sqlengine/planner/topk_merge_node.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

class BitmapIndexer : public MockInvertIndexer {
 public:
  InvertedSearchResult::Ptr search(const std::string &,
                                   CompareOp) const override {
    auto bitmap = roaring_bitmap_create();
    roaring_bitmap_add(bitmap, 2);
    roaring_bitmap_add(bitmap, 7);
    return std::make_shared<InvertedSearchResult>(bitmap);
  }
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
    return std::make_shared<BitmapIndexer>();
  }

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
  void SetUp() override {
    ASSERT_EQ(pool.init(256UL << 20), 0);
    baseline = pool.external_used();
  }

  void TearDown() override {
    EXPECT_EQ(pool.external_used(), baseline);
  }

  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  size_t baseline{0};
};

TEST_F(QueryBudgetTest, CandidateGrowthIsChargedAndFailurePreservesHeap) {
  TopKCandidates heap(64, true, true);
  EXPECT_EQ(pool.external_used(), baseline);
  for (int i = 0; i < 16; ++i) heap.offer({0, 0, i, static_cast<float>(i)});
  const auto held = pool.external_used();
  EXPECT_EQ(held, baseline + heap.rows().capacity() * sizeof(RankedDoc));
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_THROW(heap.offer({0, 0, 16, 16.0f}), std::bad_alloc);
    EXPECT_EQ(heap.rows().size(), 16u);
    TopKCandidates small(4, true, true);
    EXPECT_THROW(small.offer({0, 0, 1, 1.0f}), std::bad_alloc);
    TopKCandidates mmap(64, true, false);
    EXPECT_NO_THROW(mmap.offer({0, 0, 1, 1.0f}));
    EXPECT_EQ(pool.external_used(), held + pressure);
  }
  heap.offer({0, 0, 16, 16.0f});
  heap.finish();
  EXPECT_EQ(heap.rows().front().row, 16);
  EXPECT_EQ(pool.external_used(),
            baseline + heap.rows().capacity() * sizeof(RankedDoc));
}

TEST_F(QueryBudgetTest, KeyRejectionPreservesFilterAndAllowsRetry) {
  auto segment = std::make_shared<QuerySegment>(true);
  DocFilter filter(segment, MakeQuery(), nullptr, nullptr);
  ASSERT_TRUE(filter.compute_filter().ok());
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_FALSE(filter.get_bf_by_keys_and_update(1.0f));
    EXPECT_FALSE(filter.empty());
    EXPECT_FALSE(filter.is_filtered(2));
    EXPECT_TRUE(filter.is_filtered(3));
    DocFilter mmap(std::make_shared<QuerySegment>(false), MakeQuery(), nullptr,
                   nullptr);
    ASSERT_TRUE(mmap.compute_filter().ok());
    ASSERT_TRUE(mmap.get_bf_by_keys_and_update(1.0f));
    EXPECT_TRUE(mmap.empty());
  }
  auto keys = filter.get_bf_by_keys_and_update(1.0f);
  ASSERT_TRUE(keys);
  EXPECT_TRUE(filter.empty());
  EXPECT_EQ(keys->ids, (std::vector<uint64_t>{2, 7}));
  EXPECT_EQ(pool.external_used(),
            baseline + keys->ids.capacity() * sizeof(uint64_t));
  keys.reset();
  EXPECT_EQ(pool.external_used(), baseline);
}

TEST_F(QueryBudgetTest, ForwardInListRefusalAndAceroOutputUseQueryPool) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  auto field =
      std::make_shared<FieldSchema>("row", DataType::INT32, false, nullptr);
  CollectionSchema schema("test", std::vector<FieldSchema::Ptr>{field});
  QueryPlanner planner(&schema);
  auto make_plan = [&](bool buffered) {
    auto query = std::make_shared<QueryInfo>();
    auto cond = std::make_shared<QueryRelNode>();
    cond->set_op(QueryNodeOp::Q_IN);
    cond->set_rel_type(QueryRelNode::RelType::FORWARD);
    auto id = std::make_shared<QueryIDNode>("row");
    id->set_op(QueryNodeOp::Q_ID);
    cond->set_left(std::move(id));
    auto list = std::make_shared<QueryListNode>();
    list->add_value_expr(std::make_shared<QueryConstantNode>("1"));
    list->add_value_expr(std::make_shared<QueryConstantNode>("7"));
    cond->set_right(std::move(list));
    query->set_filter_cond(std::move(cond));
    query->add_forward_filter_schema_ptr("row", field.get());
    query->add_select_item_schema_ptr("row", field.get());
    query->set_query_topn(3);
    return planner.make_plan({std::make_shared<QuerySegment>(buffered)}, "",
                             query);
  };
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    auto failed = make_plan(true);
    ASSERT_FALSE(failed);
    EXPECT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_TRUE(make_plan(false));
  }
  std::shared_ptr<arrow::RecordBatch> batch;
  {
    auto plan = make_plan(true);
    ASSERT_TRUE(plan) << plan.error().message();
    auto reader = (*plan)->execute_to_reader();
    ASSERT_TRUE(reader) << reader.error().message();
    ASSERT_TRUE((*reader)->ReadNext(&batch).ok());
    ASSERT_TRUE(batch);
    ASSERT_EQ(batch->num_rows(), 2);
    std::shared_ptr<arrow::RecordBatch> eof;
    ASSERT_TRUE((*reader)->ReadNext(&eof).ok());
    EXPECT_FALSE(eof);
    EXPECT_TRUE((*reader)->Close().ok());
  }
  EXPECT_GT(pool.external_used(), baseline);
  EXPECT_EQ(
      std::static_pointer_cast<arrow::Int32Array>(batch->column(0))->Value(1),
      7);
}

TEST_F(QueryBudgetTest, RecallAndVectorBuildersRejectWithoutLeaking) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto node = std::make_shared<InvertRecallNode>(segment, MakeQuery(), 8);
  auto gen = node->gen();
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_TRUE(gen().status().IsOutOfMemory());
    auto dense = FetchVectorOp::fetch_dense_vector(*segment, "v", {1});
    ASSERT_FALSE(dense);
    EXPECT_EQ(dense.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    auto sparse = FetchVectorOp::fetch_sparse_vector(*segment, "v", {1});
    ASSERT_FALSE(sparse);
    EXPECT_EQ(sparse.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
  auto sparse = FetchVectorOp::fetch_sparse_vector(*segment, "v", {1, 2});
  ASSERT_TRUE(sparse);
  EXPECT_EQ((*sparse)->length(), 2);
  EXPECT_GT(pool.external_used(), baseline);
}

Result<std::unique_ptr<TopKMergeNode>> MakeMerge(bool buffered) {
  auto recall = []() -> Result<IndexResults::Ptr> {
    return std::make_shared<FtsIndexResults>(
        std::vector<fts::FtsResult>{{2, 2.0f}, {7, 1.0f}});
  };
  auto segment = std::make_shared<QuerySegment>(buffered);
  return TopKMergeNode::Create({recall, recall}, {segment, segment},
                               MakeQuery(), true, nullptr);
}

TEST_F(QueryBudgetTest, MergeReleasesHeapOnCloseButRetainsLiveArrays) {
  for (bool close : {true, false}) {
    auto reader = MakeMerge(true);
    ASSERT_TRUE(reader);
    std::shared_ptr<arrow::RecordBatch> batch;
    ASSERT_TRUE((*reader)->ReadNext(&batch).ok());
    ASSERT_TRUE(batch);
    ASSERT_EQ(batch->num_rows(), 4);
    auto held = pool.external_used();
    EXPECT_GT(held, baseline);
    if (close) {
      EXPECT_TRUE((*reader)->Close().ok());
    } else {
      std::shared_ptr<arrow::RecordBatch> eof;
      EXPECT_TRUE((*reader)->ReadNext(&eof).ok());
      EXPECT_FALSE(eof);
    }
    EXPECT_LT(pool.external_used(), held);
    EXPECT_GT(pool.external_used(), baseline);
    const auto rows =
        std::static_pointer_cast<arrow::Int32Array>(batch->column(0));
    EXPECT_EQ(rows->Value(1), 2);
    EXPECT_EQ(rows->Value(2), 7);
    EXPECT_TRUE((*reader)->Close().ok());
  }
}

TEST_F(QueryBudgetTest, MergeFailureIsTerminalAndMmapIsIndependent) {
  auto reader = MakeMerge(true);
  auto mmap = MakeMerge(false);
  ASSERT_TRUE(reader && mmap);
  std::shared_ptr<arrow::RecordBatch> batch;
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_TRUE((*reader)->ReadNext(&batch).IsOutOfMemory());
    EXPECT_FALSE(batch);
    ASSERT_TRUE((*mmap)->ReadNext(&batch).ok());
    EXPECT_TRUE(batch);
    EXPECT_EQ(pool.external_used(), baseline + pressure);
  }
  EXPECT_TRUE((*reader)->ReadNext(&batch).ok());
  EXPECT_FALSE(batch);
}

}  // namespace
}  // namespace zvec::sqlengine
