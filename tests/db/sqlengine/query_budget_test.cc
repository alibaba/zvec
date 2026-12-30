// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/compute/initialize.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/config.h>
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/column/fts_column/iterator/fts_candidate_iterator.h"
#include "db/index/segment/filtering_reader.h"
#include "db/index/storage/memory_forward_store.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/forward_candidate_filter.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/executor/scalar_scan.h"
#include "db/sqlengine/executor/segment_planner.h"
#include "db/sqlengine/executor/topk_candidates.h"
#include "db/sqlengine/planner/op_register.h"
#include "db/sqlengine/planner/ops/in_op.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {
namespace cp = arrow::compute;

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
    if (std::this_thread::get_id() != owner) worker_seen = true;
    return result;
  }
  const std::thread::id owner{std::this_thread::get_id()};
  mutable std::atomic<bool> worker_seen{false};
  std::shared_ptr<CountingBitmapResult> result;
};

class QuerySegment : public MockSegment {
 public:
  explicit QuerySegment(bool buffered) : buffered_(buffered) {}
  bool uses_buffer_storage() const override {
    return buffered_;
  }
  uint64_t doc_count_snapshot() const override {
    return rows_;
  }
  uint64_t rows_{100};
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

  arrow::Result<ForwardReadState> prepare_forward_read(
      const std::vector<std::string> &, bool) override {
    return ForwardReadState{
        arrow::schema({arrow::field("row", arrow::int32())}), rows_, nullptr,
        nullptr};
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
  static void SetUpTestSuite() {
    ASSERT_TRUE(cp::Initialize().ok());
    ASSERT_TRUE(OpRegister::register_ops().ok());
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
    TopKCandidates small_heap(4, true, true);
    EXPECT_THROW(small_heap.offer({0, 0, 1, 1.0f}), std::bad_alloc);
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

class RankedSegment : public MockSegment {
 public:
  explicit RankedSegment(bool buffered) : buffered_(buffered) {}
  bool uses_buffer_storage() const override {
    return buffered_;
  }
  arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                const std::vector<int> &rows) const override {
    ++fetches;
    arrow::StringBuilder ids(query_memory_pool());
    for (int row : rows) {
      ARROW_RETURN_NOT_OK(ids.Append(std::to_string(row)));
    }
    ARROW_ASSIGN_OR_RAISE(auto array, ids.Finish());
    return arrow::Table::Make(
        arrow::schema({arrow::field(USER_ID, arrow::utf8())}), {array});
  }
  mutable size_t fetches{0};

 private:
  bool buffered_;
};

TEST_F(QueryBudgetTest, RankedWorkspaceRefusalsReleaseAndRetry) {
  auto buffered = std::make_shared<RankedSegment>(true);
  auto mmap = std::make_shared<RankedSegment>(false);
  QueryInfo query;
  constexpr size_t n = 4;
  query.set_query_topn(n);
  auto run = [&](const std::vector<Segment::Ptr> &segments) {
    std::vector<NativeExecutor::RecallTask> tasks(
        segments.size(), []() -> Result<IndexResults::Ptr> {
          return std::make_shared<MockIndexResult>(
              std::vector<idx_t>{0, 1, 2, 3}, std::vector<float>{4, 3, 2, 1});
        });
    return NativeExecutor::execute_ranked_tasks(std::move(tasks), segments,
                                                query, true, nullptr);
  };
  auto refuse = [&](const std::vector<Segment::Ptr> &segments,
                    size_t available) {
    SCOPED_TRACE(available);
    const auto pressure = pool.available() - available;
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    auto denied = run(segments);
    ASSERT_FALSE(denied);
    EXPECT_EQ(denied.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(pool.external_used(), baseline + pressure);
    EXPECT_TRUE(run({mmap}));
  };

  constexpr size_t rows_scores = n * (sizeof(int) + sizeof(float));
  constexpr size_t ptrs = n * sizeof(Doc *);
  refuse({buffered}, rows_scores);
  EXPECT_EQ(buffered->fetches, 0u);
  refuse({buffered}, rows_scores + ptrs);
  EXPECT_EQ(buffered->fetches, 1u);

  // A buffered segment in any position requires a charged global heap.
  refuse({mmap, buffered}, 0);
  constexpr size_t heap_and_ptrs = n * sizeof(RankedDoc) + ptrs;
  refuse({buffered, buffered}, heap_and_ptrs);
  // RowTargets fit. Segment bucketing needs more than the released heap.
  refuse({buffered, buffered}, heap_and_ptrs + n * sizeof(RowTarget));
  EXPECT_EQ(buffered->fetches, 1u);
  auto single = run({buffered});
  ASSERT_TRUE(single);
  EXPECT_EQ(single->size(), n);
  auto multi = run({mmap, buffered});
  ASSERT_TRUE(multi);
  ASSERT_EQ(multi->size(), n);
  EXPECT_EQ((*multi)[0]->pk(), "0");
  EXPECT_EQ((*multi)[1]->pk(), "0");
  EXPECT_EQ((*multi)[2]->pk(), "1");
  EXPECT_EQ((*multi)[3]->pk(), "1");
  EXPECT_EQ(pool.external_used(), baseline);
}

TEST_F(QueryBudgetTest, MaterializerRefusesSortBufferBeforeFetch) {
  RankedSegment segment(true);
  QueryInfo query;
  std::vector<int> rows(4097, 0);
  rows.front() = 1;
  Doc doc;
  std::vector<Doc *> pointers(rows.size(), &doc);
  {
    // The permutation fits but the reordered rows do not.
    const auto pressure = pool.available() - rows.size() * sizeof(size_t);
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    auto status = DocMaterializer::materialize_single_segment(
        segment, query, rows, nullptr, pointers.data());
    EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(segment.fetches, 0u);
    EXPECT_EQ(pool.external_used(), baseline + pressure);
  }
  EXPECT_TRUE(DocMaterializer::materialize_single_segment(
                  segment, query, rows, nullptr, pointers.data())
                  .ok());
  EXPECT_GT(segment.fetches, 1u);
}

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

TEST_F(QueryBudgetTest, LiteralAndLookupRefusalsPreserveStatusAcrossModes) {
  auto field = std::make_shared<FieldSchema>("row", DataType::INT32);
  CollectionSchema schema("test", std::vector<FieldSchema::Ptr>{field});
  auto query = std::make_shared<QueryInfo>();
  auto cond = std::make_shared<QueryRelNode>();
  cond->set_op(QueryNodeOp::Q_IN);
  cond->set_rel_type(QueryRelNode::RelType::FORWARD);
  auto id = std::make_shared<QueryIDNode>("row");
  id->set_op(QueryNodeOp::Q_ID);
  cond->set_left(std::move(id));
  auto list = std::make_shared<QueryListNode>();
  for (int i = 1; i <= 1024; ++i) {
    list->add_value_expr(
        std::make_shared<QueryConstantNode>(std::to_string(i)));
  }
  cond->set_right(std::move(list));
  query->set_filter_cond(cond);
  auto buffered = std::make_shared<QuerySegment>(true);
  auto mmap = std::make_shared<QuerySegment>(false);
  SegmentPlanner planner(schema, query, 2);
  ASSERT_TRUE(planner.prepare(mmap));
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    auto denied = planner.prepare(buffered);
    ASSERT_FALSE(denied);
    EXPECT_EQ(denied.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    ASSERT_TRUE(planner.prepare(mmap));
  }
  auto plan = planner.prepare(buffered);
  ASSERT_TRUE(plan);
  EXPECT_GT(pool.external_used(), baseline);
  auto schema_row = arrow::schema({arrow::field("row", arrow::int32())});
  cp::ExecContext ctx(buffered->query_memory_pool());
  {
    auto unbudgeted = planner.prepare(mmap);
    ASSERT_TRUE(unbudgeted);
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    const auto waits = pool.stats().capacity_waits;
    auto bound = plan->forward_expr->Bind(*schema_row, &ctx);
    EXPECT_TRUE(bound.status().IsOutOfMemory()) << bound.status();
    EXPECT_EQ(pool.stats().capacity_waits, waits);
    EXPECT_TRUE(unbudgeted->forward_expr->Bind(*schema_row).ok());
  }
  EXPECT_TRUE(plan->forward_expr->Bind(*schema_row, &ctx).ok());
}

TEST_F(QueryBudgetTest, ScalarSerialAndParallelRefusalReleasesRows) {
  auto first = std::make_shared<QuerySegment>(true);
  auto second = std::make_shared<QuerySegment>(true);
  first->rows_ = second->rows_ = 32768;
  auto query = MakeQuery();
  CollectionSchema schema("test");
  const auto pressure = pool.available();
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto release =
      ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
  auto serial = ScalarScanExecutor::execute(schema, {first}, query);
  ASSERT_FALSE(serial);
  EXPECT_EQ(serial.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_FALSE(first->indexer->worker_seen);
  auto ids =
      ScalarScanExecutor::execute_doc_ids(schema, {first, second}, query);
  ASSERT_FALSE(ids);
  EXPECT_EQ(ids.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_TRUE(first->indexer->worker_seen);
  EXPECT_TRUE(second->indexer->worker_seen);
  EXPECT_EQ(pool.external_used(), baseline + pressure);
}

TEST_F(QueryBudgetTest, HybridFtsCannotDropForwardFilterAfterKeyAdmission) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto query = MakeQuery();
  FieldSchema field("row", DataType::INT32);
  query->add_forward_filter_schema_ptr("row", &field);
  auto expr = std::make_unique<cp::Expression>(
      cp::greater(cp::field_ref("row"), cp::literal(2)));
  DocFilter filter(segment, query, std::move(expr),
                   ForwardFilterMode::kPrecomputed);
  {
    // Admit keys and the in-place batch but leave no room for fetched Arrow
    // data.
    const auto pressure =
        pool.available() - 2 * (sizeof(uint64_t) + sizeof(int));
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_EQ(
        filter.compute_filter(1.0f, QueryKeys::Admission::kOptional).code(),
        StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(pool.external_used(), baseline + pressure);
  }
  ASSERT_TRUE(
      filter.compute_filter(1.0f, QueryKeys::Admission::kOptional).ok());
  auto keys = filter.take_bf_keys();
  ASSERT_TRUE(keys);
  EXPECT_EQ(keys->ids, (std::vector<uint64_t>{7}));
}

TEST_F(QueryBudgetTest, InPlaceFilterKeepsCompletedPrefixAfterLateFailure) {
  class BatchSegment : public QuerySegment {
   public:
    BatchSegment() : QuerySegment(true) {}
    arrow::Result<TablePtr> fetch(const std::vector<std::string> &columns,
                                  const std::vector<int> &rows) const override {
      if (rows.size() > 2) return arrow::Status::CapacityError("split batch");
      if (rows.front() == 5) return arrow::Status::OutOfMemory("last row");
      return QuerySegment::fetch(columns, rows);
    }
  } segment;
  ArrowFilterBindState state(segment);
  auto expr = cp::greater(cp::field_ref("row"), cp::literal(2));
  std::vector<int> ids{1, 3, 2, 4, 5};
  size_t written = 0;
  auto status =
      filter_candidates_via_arrow_fetch(segment, {"row"}, expr, ids, ids.size(),
                                        ids.size(), nullptr, state, &written);
  EXPECT_EQ(status.code(), StatusCode::RESOURCE_EXHAUSTED);
  ASSERT_EQ(written, 2u);
  EXPECT_EQ(ids[0], 3);
  EXPECT_EQ(ids[1], 4);
  ids = {1, 3, 2, 4, 5};
  EXPECT_TRUE(filter_candidates_via_arrow_fetch(segment, {"row"}, expr, ids, 2,
                                                ids.size(), nullptr, state,
                                                &written)
                  .ok());
  ASSERT_EQ(written, 2u);
  EXPECT_EQ(ids[0], 3);
  EXPECT_EQ(ids[1], 4);
}

TEST_F(QueryBudgetTest, ReuseReleasesMaskBeforeArrowEvaluation) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto query = std::make_shared<QueryInfo>();
  FieldSchema field("row", DataType::INT32);
  query->add_forward_filter_schema_ptr("row", &field);
  auto expr = std::make_unique<cp::Expression>(
      cp::greater(cp::field_ref("row"), cp::literal(1)));
  DocFilter filter(segment, query, std::move(expr),
                   ForwardFilterMode::kPrecomputed);
  ASSERT_TRUE(filter.compute_filter(0).ok());
  EXPECT_GT(pool.external_used(), baseline);
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_EQ(filter.compute_filter(0).code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(pool.external_used(), baseline + pressure);
  }
  EXPECT_TRUE(filter.compute_filter(0).ok());
}

TEST_F(QueryBudgetTest, IteratorDeletionFilterChargesArrowOutput) {
  auto segment = std::make_shared<QuerySegment>(true);
  auto input = CreateTable(4).ValueOrDie();
  auto read = [&](const Segment &source) {
    return FilteringReader::Make(
        std::make_shared<arrow::TableBatchReader>(input),
        std::make_shared<MockIndexFilter>(), source.query_memory_pool());
  };
  std::shared_ptr<arrow::RecordBatch> output;
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_TRUE(read(*segment)->ReadNext(&output).IsOutOfMemory());
    EXPECT_TRUE(read(QuerySegment(false))->ReadNext(&output).ok());
    EXPECT_EQ(output->num_rows(), 2);
  }
  ASSERT_TRUE(read(*segment)->ReadNext(&output).ok());
  EXPECT_GT(pool.external_used(), baseline);
  output.reset();
  EXPECT_EQ(pool.external_used(), baseline);
}

TEST_F(QueryBudgetTest, WritingSegmentTakeOwnsBudgetAndReturnsArrowOom) {
  auto schema = std::make_shared<CollectionSchema>(
      "test", std::vector<FieldSchema::Ptr>{
                  std::make_shared<FieldSchema>("row", DataType::INT32)});
  const std::string path = "./query_budget_take.parquet";
  auto cleanup =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove(path); });
  // A zero cache threshold makes the input an already-built batch.
  MemForwardStore store(schema, path, FileFormat::PARQUET, 0);
  ASSERT_TRUE(store.open().ok());
  Doc doc;
  doc.set_pk("one");
  doc.set<int32_t>("row", 7);
  ASSERT_TRUE(store.insert(doc).ok());
  const auto before = pool.external_used();
  const std::vector<int> rows{0, 0};
  {
    const auto pressure = pool.available();
    ASSERT_TRUE(pool.try_charge_external(pressure));
    auto release =
        ailego::ScopeGuard::Make([&] { pool.release_external(pressure); });
    EXPECT_TRUE(store.fetch_result({"row"}, rows).status().IsOutOfMemory());
    EXPECT_TRUE(store.fetch_result({"row"}, 0).status().IsOutOfMemory());
  }
  {
    auto table = store.fetch_result({"row"}, rows);
    ASSERT_TRUE(table.ok()) << table.status();
    EXPECT_EQ((*table)->num_rows(), 2);
    EXPECT_GT(pool.external_used(), before);
  }
  EXPECT_EQ(pool.external_used(), before);
}

TEST_F(QueryBudgetTest, BufferedInMatchesArrowForNullsBitsAndCollisions) {
  cp::ExecContext ctx(QuerySegment(true).query_memory_pool());
  auto check = [&](const std::shared_ptr<arrow::Array> &input,
                   const std::shared_ptr<arrow::Array> &values) {
    cp::SetLookupOptions options(values, cp::SetLookupOptions::INCONCLUSIVE);
    auto expected = cp::CallFunction("is_in", {input}, &options);
    ASSERT_TRUE(expected.ok()) << expected.status();
    auto actual = cp::CallFunction(kBufferedIn, {input}, &options, &ctx);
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
    EXPECT_TRUE(cp::CallFunction(kBufferedIn, {text}, &options, &ctx)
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

}  // namespace
}  // namespace zvec::sqlengine
