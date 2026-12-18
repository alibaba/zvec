// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <string>
#include <thread>
#include <vector>
#include <arrow/api.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "db/sqlengine/planner/plan_info.h"
#include "db/sqlengine/sqlengine.h"
#include "zvec/db/collection.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string &prefix) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = "./" + prefix + "_" + std::to_string(ts);
    FileHelper::RemoveDirectory(path_);
    created_ = FileHelper::CreateDirectory(path_);
  }
  ~ScopedTempDir() {
    if (created_) {
      FileHelper::RemoveDirectory(path_);
    }
  }
  const std::string &path() const {
    return path_;
  }
  bool ok() const {
    return created_;
  }

 private:
  std::string path_;
  bool created_{false};
};

class FailingSchemaSegment : public MockSegment {
 public:
  using MockSegment::fetch;
  bool fail{true};
  bool return_oom{false};

  arrow::Result<TablePtr> fetch(
      const std::vector<std::string> &columns,
      const std::vector<int> &indices) const override {
    if (return_oom && indices.empty()) {
      return arrow::Status::OutOfMemory("schema read refused");
    }
    if (fail && indices.empty()) throw std::bad_alloc();
    return MockSegment::fetch(columns, indices);
  }
};

TEST(PlanLifetimeTest, SchemaReadPreservesAllocationFailureCodes) {
  auto schema = std::make_shared<CollectionSchema>("topk_allocation");
  auto id_field = std::make_shared<FieldSchema>("id", DataType::INT32, false);
  ASSERT_TRUE(schema->add_field(id_field).ok());
  auto vector_field = std::make_shared<FieldSchema>(
      "vector", DataType::SPARSE_VECTOR_FP32, false, 4,
      std::make_shared<FlatIndexParams>(MetricType::IP));
  ASSERT_TRUE(schema->add_field(vector_field).ok());
  auto segment = std::make_shared<FailingSchemaSegment>();
  std::vector<Segment::Ptr> segments{segment, std::make_shared<MockSegment>()};
  SearchQuery query;
  query.target_.field_name_ = "vector";
  query.target_.set_sparse_vector("[0, 1]", "[1, 1]");
  query.topk_ = 2;
  query.include_vector_ = false;
  query.output_fields_ = {"id"};
  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto result = engine->execute(schema, query, segments);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_TRUE(result.error().message().empty());

  segment->fail = false;
  segment->return_oom = true;
  for (size_t count : {1u, 2u}) {
    SCOPED_TRACE(count);
    std::vector<Segment::Ptr> inputs(segments.begin(),
                                     segments.begin() + count);
    auto refused = engine->execute(schema, query, inputs);
    ASSERT_FALSE(refused);
    EXPECT_EQ(refused.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(refused.error().message(), "schema read refused");
  }
  GroupByVectorQuery group;
  group.target_ = query.target_;
  group.output_fields_ = query.output_fields_;
  group.include_vector_ = false;
  group.group_by_field_name_ = "id";
  group.group_count_ = 2;
  group.topk_per_group_ = 1;
  auto grouped = engine->execute_group_by(schema, group, segments);
  ASSERT_FALSE(grouped);
  EXPECT_EQ(grouped.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_EQ(grouped.error().message(), "schema read refused");

  segment->return_oom = false;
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
                    options),
                "probe_source"},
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
        // The completion hook must preserve the source and its label.
        if (plan->nodes().size() != 2 ||
            plan->nodes().front()->label() != "probe_source") {
          ++failures;
        }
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

TEST(PlanLifetimeTest, AddColumnStandaloneBlockAllowsOldColumnIteration) {
  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap ? "mmap" : "buffered");
    ScopedTempDir tmp(mmap ? "ddl_scan_mmap" : "ddl_scan_buf");
    ASSERT_TRUE(tmp.ok());
    const std::string path = tmp.path() + "/col";
    CollectionSchema schema("ddl_scan_test");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    auto created =
        Collection::CreateAndOpen(path, schema, CollectionOptions{false, mmap});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();

    std::vector<Doc> docs;
    for (int i = 0; i < 10; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.f, 0.f, 0.f});
      docs.push_back(std::move(d));
    }
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    auto added_col =
        std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    ASSERT_TRUE(col->add_column(added_col, "age + 1").ok());

    // Project only the old column with include_vector=true (requests
    // LOCAL_ROW_ID on scan across both base block and add_column block).
    IteratorOptions iter_opts;
    iter_opts.output_fields_ = std::vector<std::string>{"age"};
    iter_opts.include_vector_ = true;
    auto iter_res = col->create_iterator(iter_opts);
    ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message();
    auto iter = std::move(iter_res.value());
    size_t count = 0;
    while (true) {
      auto doc_res = iter->next();
      ASSERT_TRUE(doc_res.has_value()) << doc_res.error().message();
      if (!doc_res.value()) {
        break;
      }
      EXPECT_TRUE(doc_res.value()->has("age"));
      EXPECT_TRUE(doc_res.value()->has("vec"));
      ++count;
    }
    EXPECT_EQ(count, 10u);
    iter->close();
    iter.reset();
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest, GroupByRejectsUnsupportedBinaryType) {
  auto schema = std::make_shared<CollectionSchema>("binary_group_reject");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "bin_grp", DataType::BINARY, true))
                  .ok());

  const std::vector<float> qv = {0.f, 0.f, 0.f, 0.f};
  std::string raw_qv(qv.size() * sizeof(float), '\0');
  std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());

  GroupByVectorQuery gq;
  gq.target_.field_name_ = "vec";
  gq.target_.set_vector(raw_qv);
  gq.group_by_field_name_ = "bin_grp";
  gq.group_count_ = 2;
  gq.topk_per_group_ = 1;
  gq.output_fields_ = std::vector<std::string>{};

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  std::vector<Segment::Ptr> segs{std::make_shared<MockSegment>()};
  auto res = engine->execute_group_by(schema, gq, segs);
  ASSERT_FALSE(res.has_value());
  EXPECT_EQ(res.error().code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(res.error().message().find("binary"), std::string::npos);
}

TEST(PlanLifetimeTest, WritingSegmentGetFilterObservesConcurrentFirstDelete) {
  ScopedTempDir tmp("writing_live_del");
  ASSERT_TRUE(tmp.ok());
  const std::string &path = tmp.path();
  CollectionSchema schema("writing_live_del");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  auto id_map =
      IDMap::CreateAndOpen("writing_del", path + "/id_map", true, false);
  ASSERT_NE(id_map, nullptr);
  auto deletes = std::make_shared<DeleteStore>("writing_del");
  Version v1;
  v1.set_schema(schema);
  v1.set_enable_mmap(true);
  FileHelper::CreateDirectory(path + "/manifest");
  auto vm = VersionManager::Create(path + "/manifest", v1);
  ASSERT_TRUE(vm.has_value());
  SegmentOptions opts;
  opts.read_only_ = false;
  opts.enable_mmap_ = true;
  auto seg_res = Segment::CreateAndOpen(path, schema, 0, 0, id_map, deletes,
                                        vm.value(), opts);
  ASSERT_TRUE(seg_res.has_value());
  auto seg = seg_res.value();

  Doc d;
  d.set_pk("pk_0");
  d.set_doc_id(0);
  d.set<int32_t>("age", 10);
  ASSERT_TRUE(seg->insert(d).ok());

  // Writable segment returns a live filter even before the first deletion so
  // any filter captured prior to the first mark_deleted() observes it.
  auto live_filter = seg->get_filter();
  ASSERT_NE(live_filter, nullptr);
  EXPECT_FALSE(live_filter->is_filtered(0));

  deletes->mark_deleted(0);
  EXPECT_TRUE(live_filter->is_filtered(0));

  // Once dumped and sealed with an empty delete store, get_filter() stays null.
  ScopedTempDir tmp_sealed("sealed_no_del");
  ASSERT_TRUE(tmp_sealed.ok());
  auto id_map2 = IDMap::CreateAndOpen(
      "sealed_no_del", tmp_sealed.path() + "/id_map", true, false);
  auto deletes2 = std::make_shared<DeleteStore>("sealed_no_del");
  FileHelper::CreateDirectory(tmp_sealed.path() + "/manifest");
  auto vm2 = VersionManager::Create(tmp_sealed.path() + "/manifest", v1);
  ASSERT_TRUE(vm2.has_value());
  auto seg2_res = Segment::CreateAndOpen(tmp_sealed.path(), schema, 0, 0,
                                         id_map2, deletes2, vm2.value(), opts);
  ASSERT_TRUE(seg2_res.has_value());
  auto seg2 = seg2_res.value();
  ASSERT_TRUE(seg2->insert(d).ok());
  ASSERT_TRUE(seg2->dump().ok());
  seg2->remove_writing_forward_block();
  EXPECT_EQ(seg2->get_filter(), nullptr);
}

TEST(PlanLifetimeTest, ConcurrentFtsQueryUpsertAndSegmentRolloverNoDeadlock) {
  ScopedTempDir tmp("fts_rollover_no_deadlock");
  ASSERT_TRUE(tmp.ok());
  const std::string path = tmp.path() + "/col";
  CollectionSchema schema("fts_rollover_no_deadlock");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());
  auto created =
      Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  {
    std::vector<Doc> init;
    init.reserve(980);
    for (int i = 0; i < 980; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      d.set<std::string>("content", "alpha common document");
      init.push_back(std::move(d));
    }
    auto ins = col->insert(init);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }

  std::atomic<bool> stop{false};
  std::atomic<int> query_errors{0};
  std::atomic<int> completed_queries{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 2; ++t) {
    readers.emplace_back([&, t]() {
      SearchQuery q;
      q.topk_ = 10;
      q.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = "alpha OR common";
      q.target_.clause_ = fts;
      if (t == 1) {
        q.filter_ = "age >= 0";
      }
      while (!stop.load(std::memory_order_relaxed)) {
        auto r = col->query(q);
        if (!r.has_value()) {
          query_errors.fetch_add(1, std::memory_order_relaxed);
        } else {
          completed_queries.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  // Trigger first delete via upsert and automatic segment rollover across the
  // 1000-doc threshold (dump() -> dump_fts_indexers() -> reset_side_cfs())
  // concurrently with active FTS queries.
  for (int round = 0; round < 60; ++round) {
    std::vector<Doc> batch;
    Doc d;
    d.set_pk("pk_" + std::to_string(round % 20));
    d.set<int32_t>("age", round);
    d.set<std::string>("content", "alpha common updated");
    batch.push_back(std::move(d));
    auto up = col->upsert(batch);
    ASSERT_TRUE(up.has_value()) << up.error().message();
    for (const auto &st : *up) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }
  stop.store(true, std::memory_order_relaxed);
  for (auto &th : readers) {
    th.join();
  }
  EXPECT_EQ(query_errors.load(), 0);
  EXPECT_GT(completed_queries.load(), 0);
  // Confirm automatic segment rollover actually created segment 1.
  EXPECT_TRUE(FileHelper::DirectoryExists(path + "/segment_1") ||
              FileHelper::DirectoryExists(path + "/1"));
  ASSERT_TRUE(col->close().ok());
}

}  // namespace
}  // namespace zvec::sqlengine
