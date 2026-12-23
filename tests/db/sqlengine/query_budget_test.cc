// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <limits>
#include <memory>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/column/fts_column/iterator/fts_candidate_iterator.h"
#include "db/sqlengine/planner/doc_filter.h"
#include "db/sqlengine/planner/invert_recall_node.h"
#include "db/sqlengine/planner/ops/fetch_vector_op.h"
#include "db/sqlengine/planner/ops/in_op.h"
#include "db/sqlengine/planner/query_planner.h"
#include "db/sqlengine/planner/topk_merge_node.h"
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

TEST_F(QueryBudgetTest, FtsIteratorBorrowsAdmittedCandidates) {
  DocFilter filter(std::make_shared<QuerySegment>(true), MakeQuery(), nullptr,
                   nullptr);
  ASSERT_TRUE(filter.compute_filter().ok());
  const auto pressure = pool.available() - 2 * sizeof(uint64_t);
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto keys = filter.get_bf_by_keys_and_update(1.0f);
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
  {
    auto plan = make_plan(true);
    ASSERT_TRUE(plan);
    auto mmap = make_plan(false);
    ASSERT_TRUE(mmap);
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    auto reader = (*plan)->execute_to_reader();
    ASSERT_TRUE(reader);
    // DeclarationToReader exposes a binding failure on the first read.
    std::shared_ptr<arrow::RecordBatch> batch;
    const auto status = (*reader)->ReadNext(&batch);
    EXPECT_TRUE(status.IsOutOfMemory()) << status;
    EXPECT_NE(status.message().find("IN lookup"), std::string::npos);
    EXPECT_FALSE(batch);
    auto unbudgeted = (*mmap)->execute_to_reader();
    ASSERT_TRUE(unbudgeted);
    ASSERT_TRUE((*unbudgeted)->ReadNext(&batch).ok());
    ASSERT_TRUE(batch);
    EXPECT_EQ(batch->num_rows(), 2);
    ASSERT_TRUE((*unbudgeted)->Close().ok());
  }
  EXPECT_EQ(pool.external_used(), baseline);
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

TEST_F(QueryBudgetTest, BufferedInMatchesArrowForNullsBitsAndCollisions) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  ASSERT_TRUE(PlanInfo::register_factories().ok());
  auto check = [&](const std::shared_ptr<arrow::Array> &input,
                   const std::shared_ptr<arrow::Array> &values) {
    cp::SetLookupOptions options(values, cp::SetLookupOptions::INCONCLUSIVE);
    auto expected = cp::CallFunction("is_in", {input}, &options);
    ASSERT_TRUE(expected.ok()) << expected.status();
    auto actual = cp::CallFunction(kBufferedIn, {input}, &options);
    ASSERT_TRUE(actual.ok()) << actual.status();
    EXPECT_TRUE(actual->Equals(*expected)) << actual->ToString();
  };
  arrow::DoubleBuilder numbers;
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  ASSERT_TRUE(numbers.AppendValues({0.0, -0.0, nan, 1.0, -nan}).ok());
  ASSERT_TRUE(numbers.AppendNull().ok());
  auto input = numbers.Finish().ValueOrDie();
  check(input, input->Slice(1, 2));
  check(input, input->Slice(2));
  check(input, input->Slice(0, 0));

  auto check_numeric = [&](auto &&builder) {
    ASSERT_TRUE(builder.AppendValues({0, 1, 2, 3, 4, 5}).ok());
    ASSERT_TRUE(builder.AppendNull().ok());
    auto array = builder.Finish().ValueOrDie();
    check(array, array->Slice(2, 3));
    check(array, array->Slice(4));
  };
  check_numeric(arrow::Int32Builder{});
  check_numeric(arrow::Int64Builder{});
  check_numeric(arrow::UInt32Builder{});
  check_numeric(arrow::FloatBuilder{});

  arrow::BooleanBuilder flags;
  for (int i = 0; i < 80; ++i) {
    const auto status = i % 3 ? flags.Append(i % 2 != 0) : flags.AppendNull();
    ASSERT_TRUE(status.ok());
  }
  auto bits = flags.Finish().ValueOrDie();
  check(bits->Slice(5, 73), bits->Slice(1, 1));
  check(bits->Slice(5, 73), bits->Slice(0, 2));

  arrow::StringBuilder strings;
  for (const auto &s : {"skip", "a", "", "a", "b"})
    ASSERT_TRUE(strings.Append(s).ok());
  ASSERT_TRUE(strings.AppendNull().ok());
  auto text = strings.Finish().ValueOrDie()->Slice(1);
  check(text, text->Slice(0, 3));
  check(text, text->Slice(3));
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    cp::SetLookupOptions options(text, cp::SetLookupOptions::INCONCLUSIVE);
    EXPECT_TRUE(cp::CallFunction(kBufferedIn, {text}, &options)
                    .status()
                    .IsOutOfMemory());
  }
  check(text, text);

  for (int n : {7, 8, 9, 15, 16, 17, 64}) {
    std::string value(n, 'x');
    value[n / 2] = '\0';
    ASSERT_TRUE(strings.AppendValues({value, std::string(n, 'x'), value}).ok());
    auto sliced = strings.Finish().ValueOrDie()->Slice(1);
    check(sliced, sliced->Slice(1));
  }

  // All 65 keys hash to the same bucket, exceeding the 64-probe limit.
  arrow::UInt64Builder keys;
  for (uint64_t i = 0; i < 66; ++i)
    ASSERT_TRUE(keys.Append(i * UINT64_C(0xf1de83e19937733d)).ok());
  auto colliding = keys.Finish().ValueOrDie();
  check(colliding, colliding->Slice(0, 65));
}

TEST_F(QueryBudgetTest, InvertRecallCountsBitmapOnceAcrossBatches) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto node = std::make_shared<InvertRecallNode>(segment, MakeQuery(), 1);
  auto gen = node->gen();
  for (int row : {2, 7}) {
    auto batch = gen().result();
    ASSERT_TRUE(batch.ok()) << batch.status();
    ASSERT_TRUE(batch->has_value());
    ASSERT_EQ(batch->value().length, 1);
    EXPECT_EQ(batch->value()[0].array_as<arrow::Int32Array>()->Value(0), row);
  }
  auto eof = gen().result();
  ASSERT_TRUE(eof.ok());
  EXPECT_FALSE(eof->has_value());
  EXPECT_EQ(segment->indexer->result->count_calls, 1u);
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
