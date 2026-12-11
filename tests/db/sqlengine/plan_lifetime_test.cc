// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <new>
#include <thread>
#include <vector>
#include <arrow/api.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include "db/sqlengine/planner/plan_info.h"
#include "db/sqlengine/planner/rank_batch.h"
#include "db/sqlengine/planner/topk_merge_node.h"
#include "db/sqlengine/sqlengine.h"
#include "mock_segment.h"

namespace {
thread_local int g_fail_alloc_remaining = 0;

struct ScopedAllocFail {
  explicit ScopedAllocFail(int count) {
    g_fail_alloc_remaining = count;
  }
  ~ScopedAllocFail() {
    g_fail_alloc_remaining = 0;
  }
};

struct TopKAllocationProbe {
  explicit TopKAllocationProbe(size_t fail_at = 0) : fail_at(fail_at) {
    current = this;
  }
  ~TopKAllocationProbe() {
    current = nullptr;
  }

  static thread_local TopKAllocationProbe *current;
  size_t fail_at;
  size_t allocations{0};
  size_t last_node_sized_allocation{0};
  bool armed{false};
};

thread_local TopKAllocationProbe *TopKAllocationProbe::current = nullptr;
}  // namespace

void *operator new(std::size_t size) {
  if (auto *probe = TopKAllocationProbe::current; probe && probe->armed) {
    ++probe->allocations;
    if (size >= sizeof(zvec::sqlengine::TopKMergeNode)) {
      probe->last_node_sized_allocation = probe->allocations;
    }
    if (probe->fail_at && probe->allocations >= probe->fail_at) {
      throw std::bad_alloc();
    }
  }
  if (g_fail_alloc_remaining > 0) {
    --g_fail_alloc_remaining;
    throw std::bad_alloc();
  }
  if (size == 0) size = 1;
  if (void *ptr = std::malloc(size)) {
    return ptr;
  }
  throw std::bad_alloc();
}

void operator delete(void *ptr) noexcept {
  std::free(ptr);
}

void operator delete(void *ptr, std::size_t) noexcept {
  std::free(ptr);
}

namespace zvec::sqlengine {
namespace {

class AllocationProbeSegment : public MockSegment {
 public:
  using MockSegment::fetch;

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) const override {
    auto table = MockSegment::fetch(columns, indices);
    if (auto *probe = TopKAllocationProbe::current; probe && indices.empty()) {
      probe->armed = true;
    }
    return table;
  }
};

TEST(PlanLifetimeTest, TopKMergeAllocationFailureReturnsInternalError) {
  auto schema = std::make_shared<CollectionSchema>("topk_allocation");
  auto id_field = std::make_shared<FieldSchema>("id", DataType::INT32, false);
  ASSERT_TRUE(schema->add_field(id_field).ok());
  auto vector_field = std::make_shared<FieldSchema>(
      "vector", DataType::SPARSE_VECTOR_FP32, false, 4,
      std::make_shared<FlatIndexParams>(MetricType::IP));
  ASSERT_TRUE(schema->add_field(vector_field).ok());
  std::vector<Segment::Ptr> segments{std::make_shared<AllocationProbeSegment>(),
                                     std::make_shared<MockSegment>()};
  SearchQuery query;
  query.target_.field_name_ = "vector";
  query.target_.set_sparse_vector("[0, 1]", "[1, 1]");
  query.topk_ = 2;
  query.include_vector_ = false;
  query.output_fields_ = {"id"};
  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto baseline = engine->execute(schema, query, segments);
  ASSERT_TRUE(baseline) << baseline.error().message();
  ASSERT_EQ(baseline->size(), 2u);

  auto output = std::make_shared<QueryInfo>();
  output->set_query_topn(query.topk_);
  size_t node_allocation;
  {
    // Calibrate the make_shared allocation after the schema fetch so this
    // test does not depend on the shared_ptr layout or Arrow's schema setup.
    TopKAllocationProbe probe;
    auto node = TopKMergeNode::Create({}, segments, output, true, nullptr);
    node_allocation = probe.last_node_sized_allocation;
    probe.armed = false;
    ASSERT_TRUE(node) << node.error().message();
  }
  ASSERT_GT(node_allocation, 0u);

  Result<DocPtrList> result;
  size_t allocations;
  {
    // Keep subsequent allocations failing until the query returns.
    TopKAllocationProbe probe(node_allocation);
    result = engine->execute(schema, query, segments);
    allocations = probe.allocations;
  }
  EXPECT_EQ(allocations, node_allocation);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_TRUE(result.error().message().empty());

  auto retry = engine->execute(schema, query, segments);
  ASSERT_TRUE(retry) << retry.error().message();
  EXPECT_EQ(retry->size(), 2u);
}

PlanInfo::Ptr MakePlan(std::weak_ptr<int> *owner, bool fail = false) {
  auto lease = std::make_shared<int>(1);
  *owner = lease;
  auto schema = arrow::schema({arrow::field("value", arrow::int32())});
  arrow::Int32Builder values;
  EXPECT_TRUE(values.Append(42).ok());
  auto batch =
      arrow::RecordBatch::Make(schema, 1, {values.Finish().ValueOrDie()});
  auto calls = std::make_shared<std::atomic<int>>(0);
  using Batch = std::optional<arrow::compute::ExecBatch>;
  arrow::AsyncGenerator<Batch> generator = [lease, calls, batch, fail] {
    if (fail)
      return arrow::Future<Batch>::MakeFinished(
          arrow::Status::IOError("injected source failure"));
    if (calls->fetch_add(1) == 0)
      return arrow::Future<Batch>::MakeFinished(
          arrow::compute::ExecBatch(*batch));
    return arrow::Future<Batch>::MakeFinished(std::nullopt);
  };
  return std::make_shared<PlanInfo>(
      arrow::acero::Declaration{"source",
                                arrow::acero::SourceNodeOptions{
                                    schema, std::move(generator),
                                    arrow::compute::Ordering::Implicit()}},
      schema);
}

TEST(PlanLifetimeTest, ConcurrentCompletionAndEarlyCloseReleaseSources) {
  const int capacity = arrow::GetCpuThreadPoolCapacity();
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 4; ++worker) {
    workers.emplace_back([&] {
      for (int iteration = 0; iteration < 512; ++iteration) {
        std::weak_ptr<int> source;
        auto plan = MakePlan(&source);
        auto result = plan->execute_to_reader();
        plan.reset();
        if (!result) {
          ++failures;
          continue;
        }
        auto reader = std::move(*result);
        std::shared_ptr<arrow::RecordBatch> batch;
        if (!reader->ReadNext(&batch).ok() || !batch ||
            batch->num_rows() != 1) {
          ++failures;
          continue;
        }
        if (iteration % 2 == 0) {
          if (!reader->ReadNext(&batch).ok() || batch) ++failures;
        } else if (!reader->Close().ok()) {
          ++failures;
        }
        reader.reset();
        // Completion may be publishing on another thread as the reader dies.
        // Sources must not become retained completion/plan ownership cycles.
        for (int attempt = 0; !source.expired() && attempt < 10000; ++attempt)
          std::this_thread::yield();
        if (!source.expired()) ++failures;
      }
    });
  }
  for (auto &worker : workers) worker.join();
  EXPECT_EQ(0, failures.load());
  EXPECT_EQ(capacity, arrow::GetCpuThreadPoolCapacity());
}

// Drop the reader on the readiness edge, without first consuming EOF or
// retaining another finished future. This exercises the notification race.
TEST(PlanLifetimeTest, ReleaseImmediatelyAfterReadiness) {
  struct ProbeOptions : arrow::acero::ExecNodeOptions {
    std::shared_ptr<arrow::Table> table;
    std::shared_ptr<std::atomic<arrow::acero::ExecPlan *>> plan;
  };
  static const auto registered =
      arrow::acero::default_exec_factory_registry()->AddFactory(
          "zvec_test_capture_plan",
          [](arrow::acero::ExecPlan *plan,
             std::vector<arrow::acero::ExecNode *> inputs,
             const arrow::acero::ExecNodeOptions &base)
              -> arrow::Result<arrow::acero::ExecNode *> {
            const auto &options = static_cast<const ProbeOptions &>(base);
            options.plan->store(plan);
            return arrow::acero::MakeExecNode(
                "table_source", plan, std::move(inputs),
                arrow::acero::TableSourceNodeOptions{options.table});
          });
  ASSERT_TRUE(registered.ok()) << registered;
  arrow::Int32Builder values;
  ASSERT_TRUE(values.Append(42).ok());
  auto table =
      arrow::Table::Make(arrow::schema({arrow::field("value", arrow::int32())}),
                         {values.Finish().ValueOrDie()});
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 4; ++worker) {
    workers.emplace_back([&] {
      for (int iteration = 0; iteration < 256; ++iteration) {
        auto probe =
            std::make_shared<std::atomic<arrow::acero::ExecPlan *>>(nullptr);
        auto options = std::make_shared<ProbeOptions>();
        options->table = table;
        options->plan = probe;
        PlanInfo info(
            arrow::acero::Declaration{
                "zvec_test_capture_plan",
                std::static_pointer_cast<arrow::acero::ExecNodeOptions>(
                    options)},
            table->schema());
        auto reader = info.execute_to_reader();
        if (!reader) {
          ++failures;
          continue;
        }
        auto *plan = probe->load();
        if (!plan) {
          ++failures;
          continue;
        }
        // The construction wrapper must add no execution node (just
        // source/sink).
        if (plan->nodes().size() != 2) ++failures;
        while (!plan->finished().is_finished()) std::this_thread::yield();
        reader->reset();
      }
    });
  }
  for (auto &worker : workers) worker.join();
  EXPECT_EQ(0, failures.load());
}

TEST(PlanLifetimeTest, SourceErrorReleasesPlanAndPropagates) {
  std::weak_ptr<int> source;
  {
    auto plan = MakePlan(&source, true);
    auto result = plan->execute_to_reader();
    ASSERT_TRUE(result) << result.error().message();
    plan.reset();
    std::shared_ptr<arrow::RecordBatch> batch;
    EXPECT_TRUE((*result)->ReadNext(&batch).IsIOError());
  }
  for (int attempt = 0; !source.expired() && attempt < 10000; ++attempt)
    std::this_thread::yield();
  EXPECT_TRUE(source.expired());
}

TEST(PlanLifetimeTest, FactoryFailureDoesNotRetainPlanOptions) {
  std::weak_ptr<int> source;
  {
    auto owner = std::make_shared<int>(1);
    source = owner;
    struct Options : arrow::acero::ExecNodeOptions {
      std::shared_ptr<int> owner;
    };
    auto options = std::make_shared<Options>();
    options->owner = std::move(owner);
    PlanInfo plan(
        arrow::acero::Declaration{
            "missing_zvec_test_factory",
            std::static_pointer_cast<arrow::acero::ExecNodeOptions>(options)},
        arrow::schema({}));
    auto reader = plan.execute_to_reader();
    ASSERT_TRUE(reader) << reader.error().message();
    std::shared_ptr<arrow::RecordBatch> batch;
    EXPECT_FALSE((*reader)->ReadNext(&batch).ok());
  }
  EXPECT_TRUE(source.expired());
}

PlanInfo::Ptr MakeRankBatchProbePlan(int total_batches, int batch_rows,
                                     int fetch_limit,
                                     std::shared_ptr<std::atomic<int>> produced,
                                     std::weak_ptr<int> *owner = nullptr) {
  auto lease = std::make_shared<int>(1);
  if (owner) *owner = lease;
  auto schema = MakeRankBatchSchema();
  arrow::Int32Builder row_builder;
  arrow::FloatBuilder score_builder;
  for (int i = 0; i < batch_rows; ++i) {
    EXPECT_TRUE(row_builder.Append(i).ok());
    EXPECT_TRUE(score_builder.Append(static_cast<float>(i)).ok());
  }
  auto batch = arrow::RecordBatch::Make(
      schema, batch_rows,
      {row_builder.Finish().ValueOrDie(), score_builder.Finish().ValueOrDie()});
  using Batch = std::optional<arrow::compute::ExecBatch>;
  arrow::AsyncGenerator<Batch> generator =
      [lease, produced, batch, total_batches]() -> arrow::Future<Batch> {
    const int idx = produced->fetch_add(1, std::memory_order_relaxed);
    if (idx >= total_batches) {
      produced->fetch_sub(1, std::memory_order_relaxed);
      return arrow::Future<Batch>::MakeFinished(std::nullopt);
    }
    return arrow::Future<Batch>::MakeFinished(
        arrow::compute::ExecBatch(*batch));
  };
  arrow::acero::Declaration node{
      "source",
      arrow::acero::SourceNodeOptions{schema, std::move(generator),
                                      arrow::compute::Ordering::Implicit()}};
  node =
      arrow::acero::Declaration{"fetch",
                                {std::move(node)},
                                arrow::acero::FetchNodeOptions{0, fetch_limit}};
  return std::make_shared<PlanInfo>(std::move(node), std::move(schema));
}

TEST(PlanLifetimeTest, BackpressureLimitsQueuedBatchesBeforeReadNext) {
  constexpr int kTotalBatches = 98;
  constexpr int kBatchRows = 1024;
  constexpr int kFetchLimit = 100000;
  for (const bool use_threads : {false, true}) {
    auto produced = std::make_shared<std::atomic<int>>(0);
    auto plan = MakeRankBatchProbePlan(kTotalBatches, kBatchRows, kFetchLimit,
                                       produced);
    PlanInfo::ReaderOptions options{
        arrow::acero::BackpressureOptions{16 * 1024, 32 * 1024}, use_threads};
    auto result = plan->execute_to_reader(options);
    ASSERT_TRUE(result) << result.error().message();
    plan.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const int queued_before_read = produced->load(std::memory_order_relaxed);
    if (!use_threads) {
      EXPECT_EQ(queued_before_read, 1);
    } else {
      EXPECT_LT(queued_before_read, kTotalBatches);
    }
    int64_t total_rows = 0;
    for (;;) {
      std::shared_ptr<arrow::RecordBatch> batch;
      ASSERT_TRUE((*result)->ReadNext(&batch).ok());
      if (!batch) break;
      total_rows += batch->num_rows();
    }
    ASSERT_TRUE((*result)->Close().ok());
    EXPECT_EQ(total_rows, kFetchLimit);
  }
}

TEST(PlanLifetimeTest, SerialBackpressureEarlyAbandonDoesNotDrainOrLeak) {
  std::weak_ptr<int> source;
  auto produced = std::make_shared<std::atomic<int>>(0);
  {
    auto plan = MakeRankBatchProbePlan(98, 1024, 100000, produced, &source);
    PlanInfo::ReaderOptions options{
        arrow::acero::BackpressureOptions{16 * 1024, 32 * 1024},
        /*use_threads=*/false};
    auto result = plan->execute_to_reader(options);
    ASSERT_TRUE(result) << result.error().message();
    plan.reset();
    EXPECT_EQ(produced->load(std::memory_order_relaxed), 1);
    // Drop reader without calling ReadNext() or Close().
  }
  EXPECT_LE(produced->load(std::memory_order_relaxed), 2);
  EXPECT_TRUE(source.expired());
}

TEST(PlanLifetimeTest, BackpressurePreservesValueCapturedGeneratorState) {
  auto schema = arrow::schema({arrow::field("value", arrow::int32())});
  using Batch = std::optional<arrow::compute::ExecBatch>;
  for (const bool use_threads : {false, true}) {
    arrow::AsyncGenerator<Batch> generator =
        [schema, cursor = int32_t{0}]() mutable -> arrow::Future<Batch> {
      if (cursor >= 3) {
        return arrow::Future<Batch>::MakeFinished(std::nullopt);
      }
      arrow::Int32Builder builder;
      EXPECT_TRUE(builder.Append(cursor++).ok());
      auto batch =
          arrow::RecordBatch::Make(schema, 1, {builder.Finish().ValueOrDie()});
      return arrow::Future<Batch>::MakeFinished(
          arrow::compute::ExecBatch(*batch));
    };
    PlanInfo plan(
        arrow::acero::Declaration{"source",
                                  arrow::acero::SourceNodeOptions{
                                      schema, std::move(generator),
                                      arrow::compute::Ordering::Implicit()}},
        schema);
    PlanInfo::ReaderOptions options{
        arrow::acero::BackpressureOptions{16 * 1024, 32 * 1024}, use_threads};
    auto reader = plan.execute_to_reader(options);
    ASSERT_TRUE(reader) << reader.error().message();
    std::vector<int32_t> values;
    for (;;) {
      std::shared_ptr<arrow::RecordBatch> batch;
      ASSERT_TRUE((*reader)->ReadNext(&batch).ok());
      if (!batch) break;
      ASSERT_EQ(batch->num_rows(), 1);
      auto col = std::static_pointer_cast<arrow::Int32Array>(batch->column(0));
      values.push_back(col->Value(0));
      ASSERT_LE(values.size(), 3u);
    }
    ASSERT_TRUE((*reader)->Close().ok());
    EXPECT_EQ(values, (std::vector<int32_t>{0, 1, 2}));
  }
}

TEST(PlanLifetimeTest, SourceThrowReturnsErrorWithoutDeadlock) {
  auto schema = arrow::schema({arrow::field("value", arrow::int32())});
  arrow::Int32Builder builder;
  ASSERT_TRUE(builder.Append(7).ok());
  auto batch =
      arrow::RecordBatch::Make(schema, 1, {builder.Finish().ValueOrDie()});
  using Batch = std::optional<arrow::compute::ExecBatch>;

  for (const bool use_threads : {false, true}) {
    for (const bool enable_backpressure : {false, true}) {
      for (const int throw_at : {0, 1}) {
        for (const int kind : {0, 1, 2}) {
          std::weak_ptr<int> source;
          {
            auto lease = std::make_shared<int>(1);
            source = lease;
            arrow::AsyncGenerator<Batch> generator =
                [lease, batch, throw_at, kind,
                 call = 0]() mutable -> arrow::Future<Batch> {
              if (call++ == throw_at) {
                if (kind == 0) throw std::bad_alloc();
                if (kind == 1)
                  throw std::runtime_error("injected generator exception");
                throw 42;
              }
              return arrow::Future<Batch>::MakeFinished(
                  arrow::compute::ExecBatch(*batch));
            };
            PlanInfo plan(
                arrow::acero::Declaration{
                    "source",
                    arrow::acero::SourceNodeOptions{
                        schema, std::move(generator),
                        arrow::compute::Ordering::Implicit()}},
                schema);
            PlanInfo::ReaderOptions options{
                enable_backpressure
                    ? arrow::acero::BackpressureOptions{16 * 1024, 32 * 1024}
                    : arrow::acero::BackpressureOptions{},
                use_threads};
            auto reader = plan.execute_to_reader(options);
            ASSERT_TRUE(reader) << reader.error().message();
            arrow::Status status = arrow::Status::OK();
            for (;;) {
              std::shared_ptr<arrow::RecordBatch> out;
              status = (*reader)->ReadNext(&out);
              if (!status.ok() || !out) break;
            }
            if (kind == 0) {
              EXPECT_TRUE(status.IsOutOfMemory()) << status.ToString();
            } else {
              EXPECT_TRUE(status.IsExecutionError()) << status.ToString();
            }
          }
          for (int attempt = 0; !source.expired() && attempt < 10000;
               ++attempt) {
            std::this_thread::yield();
          }
          EXPECT_TRUE(source.expired());
        }
      }
    }
  }
}

TEST(PlanLifetimeTest, ConsecutiveBadAllocsDuringStartProducingDoNotDeadlock) {
  auto schema = MakeRankBatchSchema();
  arrow::Int32Builder row_builder;
  arrow::FloatBuilder score_builder;
  ASSERT_TRUE(row_builder.Append(0).ok());
  ASSERT_TRUE(score_builder.Append(1.0f).ok());
  auto batch = arrow::RecordBatch::Make(
      schema, 1,
      {row_builder.Finish().ValueOrDie(), score_builder.Finish().ValueOrDie()});
  using Batch = std::optional<arrow::compute::ExecBatch>;

  // Inject 1 or 2 consecutive allocation failures on the same thread during
  // StartProducing():
  // - mode 0: 1st failure hits the generator's own allocation (mirroring
  //   FtsTopKHeap::reserve), 2nd hits Arrow's next allocation during startup.
  // - mode 1: 1st failure hits MakeFinished inside the generator, 2nd hits
  //   Arrow's next allocation during startup.
  // - mode 2: generator returns a preallocated valid first batch and arms
  //   failures so BeginExternalTask / Loop / FutureImpl::Make() fail mid-start.
  for (const bool use_threads : {false, true}) {
    for (const bool enable_backpressure : {false, true}) {
      for (const int mode : {0, 1, 2}) {
        for (const int fail_count : {1, 2}) {
          std::weak_ptr<int> source;
          int remaining_after = -1;
          {
            auto lease = std::make_shared<int>(1);
            source = lease;
            auto preallocated_first = arrow::Future<Batch>::MakeFinished(
                arrow::compute::ExecBatch(*batch));
            arrow::AsyncGenerator<Batch> generator =
                [lease, batch, preallocated_first, mode, fail_count,
                 called = false]() mutable -> arrow::Future<Batch> {
              if (!called) {
                called = true;
                if (mode == 0) {
                  g_fail_alloc_remaining = fail_count;
                  // Trigger allocation #1 inside the generator (e.g. heap
                  // reserve).
                  std::vector<int> probe;
                  probe.reserve(128);
                  return arrow::Future<Batch>::MakeFinished(std::nullopt);
                }
                if (mode == 1) {
                  g_fail_alloc_remaining = fail_count;
                  return arrow::Future<Batch>::MakeFinished(
                      arrow::compute::ExecBatch(*batch));
                }
                // Arm allocation failures right before returning a preallocated
                // valid batch so SafeSourceNode::StartProducing() hits
                // std::bad_alloc inside BeginExternalTask / Loop /
                // FutureImpl::Make().
                g_fail_alloc_remaining = fail_count;
                return preallocated_first;
              }
              return arrow::Future<Batch>::MakeFinished(std::nullopt);
            };
            arrow::acero::Declaration node{
                "source", arrow::acero::SourceNodeOptions{
                              schema, std::move(generator),
                              arrow::compute::Ordering::Implicit()}};
            node = arrow::acero::Declaration{
                "fetch",
                {std::move(node)},
                arrow::acero::FetchNodeOptions{0, 10}};
            PlanInfo plan(std::move(node), schema);
            PlanInfo::ReaderOptions options{
                enable_backpressure
                    ? arrow::acero::BackpressureOptions{16 * 1024, 32 * 1024}
                    : arrow::acero::BackpressureOptions{},
                use_threads};
            ScopedAllocFail cleanup(0);
            auto reader = plan.execute_to_reader(options);
            remaining_after = g_fail_alloc_remaining;
            g_fail_alloc_remaining = 0;
            ASSERT_TRUE(reader) << reader.error().message();
            arrow::Status status = arrow::Status::OK();
            for (;;) {
              std::shared_ptr<arrow::RecordBatch> out;
              status = (*reader)->ReadNext(&out);
              if (!status.ok() || !out) break;
            }
            EXPECT_TRUE(status.IsOutOfMemory())
                << "use_threads=" << use_threads
                << " backpressure=" << enable_backpressure << " mode=" << mode
                << " fail_count=" << fail_count
                << " status=" << status.ToString();
            EXPECT_EQ(remaining_after, 0)
                << "use_threads=" << use_threads
                << " backpressure=" << enable_backpressure << " mode=" << mode
                << " fail_count=" << fail_count;
          }
          for (int attempt = 0; !source.expired() && attempt < 10000;
               ++attempt) {
            std::this_thread::yield();
          }
          EXPECT_TRUE(source.expired());
        }
      }
    }
  }
}

}  // namespace
}  // namespace zvec::sqlengine
