// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <sys/stat.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <arrow/util/async_generator.h>
#include <arrow/util/thread_pool.h>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_query_ast.h"
#include "db/index/common/version_manager.h"
#include "db/sqlengine/planner/plan_info.h"
#include "db/sqlengine/sqlengine.h"
#include "zvec/db/collection.h"
#include "mock_segment.h"
#include "../fts_rollover_test_helper.h"

namespace {
thread_local std::size_t g_fail_next_alloc_bytes = 0;
thread_local std::size_t g_fail_alloc_skip = 0;
thread_local std::size_t g_fail_min_alloc_bytes = 0;
thread_local std::size_t g_fail_any_alloc_countdown = 0;
thread_local const char *g_fail_alloc_once_path_nonempty = nullptr;
thread_local const char *g_fail_alloc_require_path_missing = nullptr;
thread_local std::size_t g_fail_alloc_after_path_countdown = 0;
thread_local std::size_t g_fail_alloc_after_path_min_size = 0;
thread_local std::size_t g_fail_alloc_after_path_max_size = 0;

bool PathExists(const char *path) {
#if defined(_WIN32)
  struct _stat st {};
  return _stat(path, &st) == 0;
#else
  struct stat st {};
  return stat(path, &st) == 0;
#endif
}

bool PathExistsNonEmpty(const char *path) {
#if defined(_WIN32)
  struct _stat st {};
  return _stat(path, &st) == 0 && st.st_size > 0;
#else
  struct stat st {};
  return stat(path, &st) == 0 && st.st_size > 0;
#endif
}
}  // namespace

void *operator new(std::size_t size) {
  if (g_fail_alloc_once_path_nonempty != nullptr &&
      (g_fail_alloc_after_path_min_size == 0 ||
       size >= g_fail_alloc_after_path_min_size) &&
      (g_fail_alloc_after_path_max_size == 0 ||
       size <= g_fail_alloc_after_path_max_size) &&
      PathExistsNonEmpty(g_fail_alloc_once_path_nonempty) &&
      (g_fail_alloc_require_path_missing == nullptr ||
       !PathExists(g_fail_alloc_require_path_missing))) {
    if (g_fail_alloc_after_path_countdown <= 1) {
      g_fail_alloc_once_path_nonempty = nullptr;
      g_fail_alloc_require_path_missing = nullptr;
      g_fail_alloc_after_path_countdown = 0;
      g_fail_alloc_after_path_min_size = 0;
      g_fail_alloc_after_path_max_size = 0;
      throw std::bad_alloc();
    }
    --g_fail_alloc_after_path_countdown;
  }
  if (g_fail_any_alloc_countdown != 0 && --g_fail_any_alloc_countdown == 0) {
    throw std::bad_alloc();
  }
  if (g_fail_min_alloc_bytes != 0 && size >= g_fail_min_alloc_bytes) {
    g_fail_min_alloc_bytes = 0;
    throw std::bad_alloc();
  }
  if (g_fail_next_alloc_bytes != 0 && size == g_fail_next_alloc_bytes) {
    if (g_fail_alloc_skip == 0) {
      g_fail_next_alloc_bytes = 0;
      throw std::bad_alloc();
    }
    --g_fail_alloc_skip;
  }
  if (void *p = std::malloc(size ? size : 1)) {
    return p;
  }
  throw std::bad_alloc();
}
void *operator new[](std::size_t size) {
  return ::operator new(size);
}
void *operator new(std::size_t size, const std::nothrow_t &) noexcept {
  try {
    return ::operator new(size);
  } catch (...) {
    return nullptr;
  }
}
void *operator new[](std::size_t size, const std::nothrow_t &tag) noexcept {
  return ::operator new(size, tag);
}
void operator delete(void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete[](void *p, const std::nothrow_t &) noexcept {
  std::free(p);
}
void operator delete(void *p) noexcept {
  std::free(p);
}
void operator delete[](void *p) noexcept {
  std::free(p);
}
#if defined(__cpp_sized_deallocation)
void operator delete(void *p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void *p, std::size_t) noexcept {
  std::free(p);
}
#endif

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

class NullScanSegment : public MockSegment {
 public:
  class DummyFilter : public IndexFilter {
   public:
    bool is_filtered(uint64_t /*id*/) const override {
      return false;
    }
  };

  mutable int scan_calls{0};
  mutable int filter_calls{0};
  bool fail_on_second_scan_only{false};

  RecordBatchReaderPtr scan(
      const std::vector<std::string> &columns) const override {
    ++scan_calls;
    if (fail_on_second_scan_only && scan_calls == 1) {
      return MockSegment::scan(columns);
    }
    return nullptr;
  }

  const IndexFilter::Ptr get_filter() override {
    ++filter_calls;
    if (fail_on_second_scan_only && filter_calls >= 2) {
      return std::make_shared<DummyFilter>();
    }
    return nullptr;
  }
};

TEST(PlanLifetimeTest, NullScanReaderPropagatesErrorWithoutCrash) {
  auto schema = std::make_shared<CollectionSchema>("null_scan_test");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  ASSERT_TRUE(
      schema
          ->add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());

  auto engine = SQLEngine::create(std::make_shared<Profiler>());

  // 1. Scalar forward_scan: first scan() returns nullptr.
  {
    auto seg = std::make_shared<NullScanSegment>();
    SearchQuery q;
    q.topk_ = 5;
    q.output_fields_ = std::vector<std::string>{"age"};
    auto res = engine->execute(schema, q, {seg});
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
  }

  // 2. Scalar forward_scan: rescan after concurrent first delete returns null.
  {
    auto seg = std::make_shared<NullScanSegment>();
    seg->fail_on_second_scan_only = true;
    SearchQuery q;
    q.topk_ = 5;
    q.output_fields_ = std::vector<std::string>{"age"};
    auto res = engine->execute(schema, q, {seg});
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
    EXPECT_EQ(seg->scan_calls, 2);
  }

  // 3. Vector query with two-stage forward filter (build_doc_filter): both
  // single-segment and multi-segment merge_topk paths must fail cleanly.
  {
    const std::vector<float> qv = {1.f, 0.f, 0.f, 0.f};
    std::string raw_qv(qv.size() * sizeof(float), '\0');
    std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());
    SearchQuery q;
    q.topk_ = 5;
    q.filter_ = "age > 0";
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qv);
    q.output_fields_ = std::vector<std::string>{"age"};

    for (size_t seg_count : {1u, 2u}) {
      SCOPED_TRACE(seg_count);
      std::vector<Segment::Ptr> segs;
      for (size_t i = 0; i < seg_count; ++i) {
        segs.push_back(std::make_shared<NullScanSegment>());
      }
      auto res = engine->execute(schema, q, segs);
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
    }
  }

  // 4. FTS query with two-stage forward filter (build_doc_filter): both
  // single-segment and multi-segment merge_topk paths must fail cleanly.
  {
    SearchQuery q;
    q.topk_ = 5;
    q.filter_ = "age > 0";
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"alpha", ""};
    q.output_fields_ = std::vector<std::string>{"age"};

    for (size_t seg_count : {1u, 2u}) {
      SCOPED_TRACE(seg_count);
      std::vector<Segment::Ptr> segs;
      for (size_t i = 0; i < seg_count; ++i) {
        segs.push_back(std::make_shared<NullScanSegment>());
      }
      auto res = engine->execute(schema, q, segs);
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
    }
  }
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
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    ASSERT_EQ(ins->size(), docs.size());
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    ASSERT_TRUE(col->flush().ok());

    auto added_col =
        std::make_shared<FieldSchema>("extra", DataType::INT32, true);
    ASSERT_TRUE(col->add_column(added_col, "age + 1").ok());

    // Project only the old column with include_vector=true (requests
    // LOCAL_ROW_ID on scan across both base block and add_column block).
    {
      IteratorOptions iter_opts;
      iter_opts.output_fields_ = std::vector<std::string>{"age"};
      iter_opts.include_vector_ = true;
      auto iter_res = col->create_iterator(iter_opts);
      ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message();
      auto iter = std::move(iter_res.value());
      std::unordered_set<std::string> seen_pks;
      while (true) {
        auto doc_res = iter->next();
        ASSERT_TRUE(doc_res.has_value()) << doc_res.error().message();
        if (!doc_res.value()) {
          break;
        }
        const auto &doc = *doc_res.value();
        ASSERT_TRUE(doc.has("age"));
        ASSERT_TRUE(doc.has("vec"));
        const int32_t age = doc.get<int32_t>("age").value();
        EXPECT_EQ(doc.pk(), "pk_" + std::to_string(age));
        const auto vec = doc.get<std::vector<float>>("vec").value();
        ASSERT_EQ(vec.size(), 4u);
        EXPECT_FLOAT_EQ(vec[0], static_cast<float>(age));
        EXPECT_TRUE(seen_pks.insert(doc.pk()).second);
      }
      EXPECT_EQ(seen_pks.size(), 10u);
      iter->close();
    }

    // Also project both old and added columns with vectors to verify alignment.
    {
      IteratorOptions iter_opts;
      iter_opts.output_fields_ = std::vector<std::string>{"age", "extra"};
      iter_opts.include_vector_ = true;
      auto iter_res = col->create_iterator(iter_opts);
      ASSERT_TRUE(iter_res.has_value()) << iter_res.error().message();
      auto iter = std::move(iter_res.value());
      std::unordered_set<std::string> seen_pks;
      while (true) {
        auto doc_res = iter->next();
        ASSERT_TRUE(doc_res.has_value()) << doc_res.error().message();
        if (!doc_res.value()) {
          break;
        }
        const auto &doc = *doc_res.value();
        const int32_t age = doc.get<int32_t>("age").value();
        const int32_t extra = doc.get<int32_t>("extra").value();
        EXPECT_EQ(doc.pk(), "pk_" + std::to_string(age));
        EXPECT_EQ(extra, age + 1);
        const auto vec = doc.get<std::vector<float>>("vec").value();
        ASSERT_EQ(vec.size(), 4u);
        EXPECT_FLOAT_EQ(vec[0], static_cast<float>(age));
        EXPECT_TRUE(seen_pks.insert(doc.pk()).second);
      }
      EXPECT_EQ(seen_pks.size(), 10u);
      iter->close();
    }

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
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "int_grp", DataType::INT32, true))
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
  // Non-empty segments path (QueryAnalyzer::analyze).
  {
    std::vector<Segment::Ptr> segs{std::make_shared<MockSegment>()};
    auto res = engine->execute_group_by(schema, gq, segs);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(res.error().message().find("binary"), std::string::npos);
  }
  // Empty segments path in SQLEngine must also reject BINARY.
  {
    std::vector<Segment::Ptr> empty_segs;
    auto res = engine->execute_group_by(schema, gq, empty_segs);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(res.error().message().find("binary"), std::string::npos);
  }
  // Defensive UNDEFINED check on both empty and non-empty segments.
  {
    auto undef_schema = std::make_shared<CollectionSchema>(*schema);
    ASSERT_TRUE(undef_schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "undef_grp", DataType::INT32, true))
                    .ok());
    undef_schema->get_field("undef_grp")->set_data_type(DataType::UNDEFINED);
    GroupByVectorQuery uq = gq;
    uq.group_by_field_name_ = "undef_grp";
    for (bool empty : {false, true}) {
      SCOPED_TRACE(empty ? "empty_segments" : "non_empty_segments");
      std::vector<Segment::Ptr> segs;
      if (!empty) {
        segs.push_back(std::make_shared<MockSegment>());
      }
      auto res = engine->execute_group_by(undef_schema, uq, segs);
      ASSERT_FALSE(res.has_value());
      EXPECT_EQ(res.error().code(), StatusCode::INVALID_ARGUMENT);
      EXPECT_NE(res.error().message().find("undefined"), std::string::npos);
    }
  }
  // Empty Collection path: BINARY must be rejected, INT32 succeeds with empty.
  {
    ScopedTempDir tmp("empty_col_groupby");
    ASSERT_TRUE(tmp.ok());
    auto col_res = Collection::CreateAndOpen(tmp.path() + "/col", *schema,
                                             CollectionOptions{false, true});
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = col_res.value();

    auto bin_res = col->group_by_query(gq);
    ASSERT_FALSE(bin_res.has_value());
    EXPECT_EQ(bin_res.error().code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(bin_res.error().message().find("binary"), std::string::npos);

    GroupByVectorQuery ok_gq = gq;
    ok_gq.group_by_field_name_ = "int_grp";
    auto ok_res = col->group_by_query(ok_gq);
    ASSERT_TRUE(ok_res.has_value()) << ok_res.error().message();
    EXPECT_TRUE(ok_res->empty());

    ASSERT_TRUE(col->close().ok());
  }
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
  // Use a non-zero min_doc_id to verify local->global doc ID mapping.
  constexpr uint64_t kMinDocId = 100;
  auto seg_res = Segment::CreateAndOpen(path, schema, 0, kMinDocId, id_map,
                                        deletes, vm.value(), opts);
  ASSERT_TRUE(seg_res.has_value());
  auto seg = seg_res.value();

  Doc d0;
  d0.set_pk("pk_0");
  d0.set<int32_t>("age", 10);
  ASSERT_TRUE(seg->insert(d0).ok());

  // Writable segment returns a live filter even before the first deletion so
  // any filter captured prior to a cross-thread mark_deleted() observes it.
  auto live_filter = seg->get_filter();
  ASSERT_NE(live_filter, nullptr);
  EXPECT_FALSE(live_filter->is_filtered(0));

  std::atomic<bool> delete_done{false};
  std::thread deleter([&]() {
    deletes->mark_deleted(kMinDocId);
    delete_done.store(true, std::memory_order_release);
  });
  while (!delete_done.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  deleter.join();
  EXPECT_TRUE(live_filter->is_filtered(0));

  // After flush(), the writable segment still has a writing block and observes
  // subsequent deletions on newly inserted rows.
  ASSERT_TRUE(seg->flush().ok());
  Doc d1;
  d1.set_pk("pk_1");
  d1.set<int32_t>("age", 20);
  ASSERT_TRUE(seg->insert(d1).ok());
  auto post_flush_filter = seg->get_filter();
  ASSERT_NE(post_flush_filter, nullptr);
  EXPECT_FALSE(post_flush_filter->is_filtered(1));
  deletes->mark_deleted(kMinDocId + 1);
  EXPECT_TRUE(post_flush_filter->is_filtered(1));

  // Once dumped, sealed, and reopened with an empty delete store, get_filter()
  // preserves the null fast path.
  ScopedTempDir tmp_sealed("sealed_no_del");
  ASSERT_TRUE(tmp_sealed.ok());
  auto id_map2 = IDMap::CreateAndOpen(
      "sealed_no_del", tmp_sealed.path() + "/id_map", true, false);
  ASSERT_NE(id_map2, nullptr);
  auto deletes2 = std::make_shared<DeleteStore>("sealed_no_del");
  FileHelper::CreateDirectory(tmp_sealed.path() + "/manifest");
  auto vm2 = VersionManager::Create(tmp_sealed.path() + "/manifest", v1);
  ASSERT_TRUE(vm2.has_value());
  auto seg2_res =
      Segment::CreateAndOpen(tmp_sealed.path(), schema, 0, kMinDocId, id_map2,
                             deletes2, vm2.value(), opts);
  ASSERT_TRUE(seg2_res.has_value());
  auto seg2 = seg2_res.value();
  Doc d_sealed;
  d_sealed.set_pk("pk_0");
  d_sealed.set<int32_t>("age", 10);
  ASSERT_TRUE(seg2->insert(d_sealed).ok());
  ASSERT_TRUE(seg2->dump().ok());
  seg2->remove_writing_forward_block();
  EXPECT_EQ(seg2->get_filter(), nullptr);

  auto sealed_meta = *seg2->meta();
  seg2.reset();
  SegmentOptions ro_opts = opts;
  ro_opts.read_only_ = true;
  auto reopened = Segment::Open(tmp_sealed.path(), schema, sealed_meta, id_map2,
                                deletes2, vm2.value(), ro_opts);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_EQ(reopened.value()->get_filter(), nullptr);
}

TEST(PlanLifetimeTest, DeterministicFtsCallbackFetchDuringDumpNoDeadlock) {
  ScopedTempDir tmp("det_fts_dump_no_deadlock");
  ASSERT_TRUE(tmp.ok());
  const std::string &path = tmp.path();
  CollectionSchema schema("det_fts_dump");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());

  auto id_map =
      IDMap::CreateAndOpen("det_fts_dump", path + "/id_map", true, false);
  ASSERT_NE(id_map, nullptr);
  auto deletes = std::make_shared<DeleteStore>("det_fts_dump");
  Version v1;
  v1.set_schema(schema);
  v1.set_enable_mmap(true);
  FileHelper::CreateDirectory(path + "/manifest");
  auto vm = VersionManager::Create(path + "/manifest", v1);
  ASSERT_TRUE(vm.has_value());
  SegmentOptions opts;
  opts.read_only_ = false;
  opts.enable_mmap_ = true;
  auto seg_res = Segment::CreateAndOpen(path, schema, 0, 100, id_map, deletes,
                                        vm.value(), opts);
  ASSERT_TRUE(seg_res.has_value()) << seg_res.error().message();
  auto seg = seg_res.value();

  for (int i = 0; i < 6; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    d.set<int32_t>("age", 100 + i);
    d.set<std::string>("content", "alpha beta");
    ASSERT_TRUE(seg->insert(d).ok());
  }
  // Keep delete_store_ non-empty so live_filter->is_filtered() actually takes
  // the doc_ids_mtx_ -> get_global_doc_id() path instead of short-circuiting.
  deletes->mark_deleted(105);

  auto live_filter = seg->get_filter();
  ASSERT_NE(live_filter, nullptr);
  ASSERT_FALSE(live_filter->is_empty());
  ASSERT_TRUE(live_filter->is_filtered(5));

  // Watchdog ensures any deadlock fails loudly instead of hanging CI.
  std::atomic<bool> test_done{false};
  std::thread watchdog([&]() {
    for (int i = 0; i < 300 && !test_done.load(std::memory_order_acquire);
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (!test_done.load(std::memory_order_acquire)) {
      std::abort();
    }
  });
  auto stop_watchdog = ailego::ScopeGuard::Make([&]() {
    test_done.store(true, std::memory_order_release);
    if (watchdog.joinable()) {
      watchdog.join();
    }
  });

  std::mutex sync_mtx;
  std::condition_variable sync_cv;
  bool in_fts_callback = false;
  bool writer_entering_dump = false;
  std::atomic<bool> sealing_observed{false};
  std::atomic<bool> live_filter_checked{false};
  std::atomic<bool> callback_fetch_ok{false};
  std::atomic<bool> insert_rejected_during_seal{false};

  // Custom filter invoked inside FtsColumnIndexer::search() while a Roaring
  // TermDocIterator holds cf_counter_ > 0. It waits for dump() to start, then
  // deterministically observes sealing_ == true via flush() returning
  // NOT_SUPPORTED before acquiring both doc_ids_mtx_ (via non-empty live
  // filter) and shared seg_mtx_ (via segment->fetch()).
  class LockingCallbackFilter : public IndexFilter {
   public:
    LockingCallbackFilter(Segment::Ptr seg, IndexFilter::Ptr live_filter,
                          std::mutex &mtx, std::condition_variable &cv,
                          bool &in_cb, bool &dump_started,
                          std::atomic<bool> &sealing_seen,
                          std::atomic<bool> &filter_checked,
                          std::atomic<bool> &fetch_ok,
                          std::atomic<bool> &insert_rejected)
        : seg_(std::move(seg)),
          live_filter_(std::move(live_filter)),
          mtx_(mtx),
          cv_(cv),
          in_cb_(in_cb),
          dump_started_(dump_started),
          sealing_seen_(sealing_seen),
          live_filter_checked_(filter_checked),
          fetch_ok_(fetch_ok),
          insert_rejected_(insert_rejected) {}

    bool is_filtered(uint64_t id) const override {
      if (!triggered_.exchange(true)) {
        {
          std::unique_lock<std::mutex> lk(mtx_);
          in_cb_ = true;
          cv_.notify_all();
          cv_.wait(lk, [&]() { return dump_started_; });
        }
        // Poll flush() until dump() has set sealing_ = true and released
        // seg_mtx_ to enter FTS seal_all() (waiting on our cf_counter_ == 0).
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
          if (seg_->flush().code() == StatusCode::NOT_SUPPORTED) {
            sealing_seen_.store(true, std::memory_order_release);
            break;
          }
          std::this_thread::yield();
        }

        // Verify mutator is rejected while sealing_ is active.
        Doc extra;
        extra.set_pk("pk_during_seal");
        extra.set<int32_t>("age", 999);
        extra.set<std::string>("content", "alpha");
        Status ins_st = seg_->insert(extra);
        insert_rejected_.store(ins_st.code() == StatusCode::NOT_SUPPORTED,
                               std::memory_order_release);

        // Exercise doc_ids_mtx_ (with non-empty DeleteStore) and shared
        // seg_mtx_ while holding cf_counter_.
        const bool deleted_doc_filtered = live_filter_->is_filtered(5);
        const bool live_doc_filtered = live_filter_->is_filtered(0);
        live_filter_checked_.store(deleted_doc_filtered && !live_doc_filtered,
                                   std::memory_order_release);

        auto row = seg_->fetch({"age"}, static_cast<int>(id));
        if (row.ok() && *row && (*row)->values.size() == 1 &&
            (*row)->values[0].is_scalar()) {
          const auto &scalar =
              (*row)->values[0].scalar_as<arrow::Int32Scalar>();
          if (scalar.is_valid && scalar.value == 100 + static_cast<int>(id)) {
            fetch_ok_.store(true, std::memory_order_release);
          }
        }
      }
      return live_filter_->is_filtered(id);
    }

   private:
    Segment::Ptr seg_;
    IndexFilter::Ptr live_filter_;
    std::mutex &mtx_;
    std::condition_variable &cv_;
    bool &in_cb_;
    bool &dump_started_;
    std::atomic<bool> &sealing_seen_;
    std::atomic<bool> &live_filter_checked_;
    std::atomic<bool> &fetch_ok_;
    std::atomic<bool> &insert_rejected_;
    mutable std::atomic<bool> triggered_{false};
  };

  Status dump_status;
  std::thread dumper([&]() {
    {
      std::unique_lock<std::mutex> lk(sync_mtx);
      sync_cv.wait(lk, [&]() { return in_fts_callback; });
      writer_entering_dump = true;
      sync_cv.notify_all();
    }
    dump_status = seg->dump();
  });
  auto join_dumper = ailego::ScopeGuard::Make([&]() {
    {
      std::lock_guard<std::mutex> lk(sync_mtx);
      in_fts_callback = true;
      writer_entering_dump = true;
      sync_cv.notify_all();
    }
    if (dumper.joinable()) {
      dumper.join();
    }
  });

  fts::TermNode ast("alpha");
  fts::FtsQueryParams params;
  params.topk = 10;
  params.filter = std::make_shared<LockingCallbackFilter>(
      seg, live_filter, sync_mtx, sync_cv, in_fts_callback,
      writer_entering_dump, sealing_observed, live_filter_checked,
      callback_fetch_ok, insert_rejected_during_seal);

  auto res = seg->fts_search("content", ast, params);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  EXPECT_EQ(res->size(), 5u);

  dumper.join();
  ASSERT_TRUE(dump_status.ok()) << dump_status.message();
  EXPECT_TRUE(sealing_observed.load(std::memory_order_acquire));
  EXPECT_TRUE(live_filter_checked.load(std::memory_order_acquire));
  EXPECT_TRUE(callback_fetch_ok.load(std::memory_order_acquire));
  EXPECT_TRUE(insert_rejected_during_seal.load(std::memory_order_acquire));

  // Verify sealed BitPacked index remains searchable after dump().
  fts::FtsQueryParams post_params;
  post_params.topk = 10;
  post_params.filter = live_filter;
  auto post_res = seg->fts_search("content", ast, post_params);
  ASSERT_TRUE(post_res.has_value()) << post_res.error().message();
  EXPECT_EQ(post_res->size(), 5u);
}

TEST(PlanLifetimeTest, ConcurrentFtsQueryUpsertAndSegmentRolloverNoDeadlock) {
  ScopedTempDir tmp("fts_rollover_no_deadlock");
  ASSERT_TRUE(tmp.ok());
  zvec::test::FtsRolloverTestOptions opts;
  opts.schema_name = "fts_rollover_no_deadlock";
  opts.enable_mmap = true;
  opts.filter_all_readers = false;
  opts.close_collection = true;
  zvec::test::RunConcurrentFtsRolloverNoDeadlockTest(tmp.path() + "/col", opts);
}

TEST(PlanLifetimeTest,
     CreateFtsIndexFailureCleansUpAndSupportsEmptyAndAllNull) {
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");

  // 1. Empty segment scan() still yields a non-null schema with immediate EOF,
  // and create_fts_index() succeeds on an empty segment.
  {
    ScopedTempDir tmp("empty_seg_scan_fts");
    ASSERT_TRUE(tmp.ok());
    const std::string &path = tmp.path();
    CollectionSchema schema("empty_seg_fts");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, true))
                    .ok());
    auto id_map =
        IDMap::CreateAndOpen("empty_seg", path + "/id_map", true, false);
    ASSERT_NE(id_map, nullptr);
    auto deletes = std::make_shared<DeleteStore>("empty_seg");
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

    auto reader = seg->scan({"age", LOCAL_ROW_ID});
    ASSERT_NE(reader, nullptr);
    ASSERT_NE(reader->schema(), nullptr);
    ASSERT_EQ(reader->schema()->num_fields(), 2);
    EXPECT_EQ(reader->schema()->field(0)->name(), "age");
    EXPECT_EQ(reader->schema()->field(1)->name(), LOCAL_ROW_ID);
    auto batch = reader->Next();
    ASSERT_TRUE(batch.ok());
    EXPECT_EQ(*batch, nullptr);

    SegmentMeta::Ptr out_meta;
    FtsIndexer::Ptr out_indexer;
    ASSERT_TRUE(
        seg->create_fts_index("content", fts_params, &out_meta, &out_indexer)
            .ok());
    ASSERT_NE(out_indexer, nullptr);
  }

  // 2. All-NULL nullable STRING column succeeds in create_index().
  {
    ScopedTempDir tmp("all_null_fts");
    ASSERT_TRUE(tmp.ok());
    CollectionSchema schema("all_null_fts");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, true))
                    .ok());
    auto created = Collection::CreateAndOpen(tmp.path() + "/col", schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs;
    for (int i = 0; i < 5; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      docs.push_back(std::move(d));
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value());
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok());
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->create_index("content", fts_params).ok());

    SearchQuery q;
    q.topk_ = 10;
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"anything", ""};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
    ASSERT_TRUE(col->close().ok());
  }

  // 3. Multi-segment create_fts_index failure closes RocksDB before removing
  // temp dirs, rolls back already-built earlier segments, keeps existing FTS
  // index usable, and allows clean retry after fault is repaired.
  {
    ScopedTempDir tmp("fts_create_fail_rollback");
    ASSERT_TRUE(tmp.ok());
    const std::string col_path = tmp.path() + "/col";
    CollectionSchema schema("fts_create_fail_rollback");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "title", DataType::STRING, false, fts_params))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, false))
                    .ok());
    // Buffered Parquet mode so truncating segment 1's parquet file triggers a
    // clean scan Next() failure during create_fts_index.
    auto created = Collection::CreateAndOpen(col_path, schema,
                                             CollectionOptions{false, false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();

    // 2001 docs with max_doc_count=1000 creates persisted seg 0 (1000 docs),
    // persisted seg 1 (1000 docs), and writing seg 2 (1 doc).
    constexpr int kTotalDocs = 2001;
    for (int base = 0; base < kTotalDocs; base += 500) {
      std::vector<Doc> batch;
      const int end = std::min(base + 500, kTotalDocs);
      batch.reserve(end - base);
      for (int i = base; i < end; ++i) {
        Doc d;
        d.set_pk("pk_" + std::to_string(i));
        d.set<std::string>("title", "headline common");
        d.set<std::string>("content", "body token_" + std::to_string(i));
        batch.push_back(std::move(d));
      }
      auto ins = col->insert(batch);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      for (const auto &st : *ins) {
        ASSERT_TRUE(st.ok()) << st.message();
      }
    }
    ASSERT_TRUE(col->flush().ok());

    const std::string seg0_path = FileHelper::MakeSegmentPath(col_path, 0);
    const std::string seg1_path = FileHelper::MakeSegmentPath(col_path, 1);
    ASSERT_TRUE(FileHelper::DirectoryExists(seg0_path));
    ASSERT_TRUE(FileHelper::DirectoryExists(seg1_path));

    auto list_subdirs = [](const std::string &dir) {
      std::set<std::string> names;
      for (const auto &entry : std::filesystem::directory_iterator(dir)) {
        if (entry.is_directory()) {
          names.insert(entry.path().filename().string());
        }
      }
      return names;
    };
    const auto seg0_dirs_before = list_subdirs(seg0_path);
    const auto seg1_dirs_before = list_subdirs(seg1_path);

    // Find segment 1's parquet forward file, back up its bytes, and truncate.
    std::filesystem::path corrupted_parquet;
    for (const auto &entry : std::filesystem::directory_iterator(seg1_path)) {
      if (entry.path().extension() == ".parquet") {
        corrupted_parquet = entry.path();
        break;
      }
    }
    ASSERT_FALSE(corrupted_parquet.empty());
    std::string backup_bytes;
    {
      std::ifstream in(corrupted_parquet, std::ios::binary);
      ASSERT_TRUE(in.good());
      backup_bytes.assign(std::istreambuf_iterator<char>(in),
                          std::istreambuf_iterator<char>());
    }
    ASSERT_FALSE(backup_bytes.empty());
    std::filesystem::resize_file(corrupted_parquet, 0);

    // create_index("content") succeeds on seg 0, fails on seg 1 -> must fail
    // overall and clean up both seg 0's uncommitted dir and seg 1's temp dir.
    Status fail_status = col->create_index("content", fts_params);
    EXPECT_FALSE(fail_status.ok());
    EXPECT_EQ(list_subdirs(seg0_path), seg0_dirs_before);
    EXPECT_EQ(list_subdirs(seg1_path), seg1_dirs_before);
    {
      auto cur_schema = col->schema();
      ASSERT_TRUE(cur_schema.has_value());
      EXPECT_EQ(cur_schema->get_field("content")->index_params(), nullptr);
    }

    // Restore segment 1's parquet file.
    {
      std::ofstream out(corrupted_parquet, std::ios::binary | std::ios::trunc);
      ASSERT_TRUE(out.good());
      out.write(backup_bytes.data(),
                static_cast<std::streamsize>(backup_bytes.size()));
      ASSERT_TRUE(out.good());
    }

    // Existing FTS index on "title" remains intact and searchable, while
    // failed "content" index was not published.
    {
      SearchQuery tq;
      tq.topk_ = 20;
      tq.target_.field_name_ = "title";
      tq.target_.clause_ = FtsClause{"headline", ""};
      auto tres = col->query(tq);
      ASSERT_TRUE(tres.has_value()) << tres.error().message();
      EXPECT_EQ(tres->size(), 20u);

      SearchQuery cq_unindexed;
      cq_unindexed.topk_ = 5;
      cq_unindexed.target_.field_name_ = "content";
      cq_unindexed.target_.clause_ = FtsClause{"body", ""};
      auto unindexed_res = col->query(cq_unindexed);
      EXPECT_FALSE(unindexed_res.has_value());
    }

    // Retry create_index("content") now succeeds cleanly.
    Status retry_status = col->create_index("content", fts_params);
    ASSERT_TRUE(retry_status.ok()) << retry_status.message();

    // Verify FTS hits docs across all three segments (seg 0, seg 1, seg 2).
    for (int doc_idx : {0, 1000, 2000}) {
      SearchQuery cq;
      cq.topk_ = 5;
      cq.target_.field_name_ = "content";
      cq.target_.clause_ = FtsClause{"token_" + std::to_string(doc_idx), ""};
      auto cres = col->query(cq);
      ASSERT_TRUE(cres.has_value()) << cres.error().message();
      ASSERT_EQ(cres->size(), 1u);
      EXPECT_EQ((*cres)[0]->pk(), "pk_" + std::to_string(doc_idx));
    }

    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest, MultiBlockScanReaderFailureReturnsQueryError) {
  ScopedTempDir tmp_a("multi_block_scan_fail_a");
  ScopedTempDir tmp_b("multi_block_scan_fail_b");
  ASSERT_TRUE(tmp_a.ok());
  ASSERT_TRUE(tmp_b.ok());
  const std::string path_a = tmp_a.path() + "/col";
  const std::string path_b = tmp_b.path() + "/col";

  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");

  auto build_two_block_col = [&](const std::string &col_path,
                                 const std::string &int_field) {
    CollectionSchema schema("multi_block_scan_col");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        int_field, DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, false, fts_params))
                    .ok());
    auto created = Collection::CreateAndOpen(col_path, schema,
                                             CollectionOptions{false, true});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    for (int i = 0; i < 2; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>(int_field, 1);
      d.set<std::string>("content", "alpha");
      std::vector<Doc> one{std::move(d)};
      auto ins = col->insert(one);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
      ASSERT_TRUE(col->flush().ok());
    }
    ASSERT_TRUE(col->close().ok());
  };

  ASSERT_NO_FATAL_FAILURE(build_two_block_col(path_a, "age"));
  ASSERT_NO_FATAL_FAILURE(build_two_block_col(path_b, "alt"));

  auto list_ipc_blocks = [](const std::string &col_path) {
    std::vector<std::filesystem::path> files;
    const std::string seg0_path = FileHelper::MakeSegmentPath(col_path, 0);
    for (const auto &entry : std::filesystem::directory_iterator(seg0_path)) {
      if (entry.is_regular_file() && entry.path().extension() == ".ipc") {
        files.push_back(entry.path());
      }
    }
    std::sort(files.begin(), files.end());
    return files;
  };

  const auto blocks_a = list_ipc_blocks(path_a);
  const auto blocks_b = list_ipc_blocks(path_b);
  ASSERT_EQ(blocks_a.size(), 2u);
  ASSERT_EQ(blocks_b.size(), 2u);

  // Replace only collection A's second IPC block with B's mismatched-schema
  // block so block 0 opens cleanly while block 1 fails store->scan({"age"}).
  std::filesystem::copy_file(blocks_b[1], blocks_a[1],
                             std::filesystem::copy_options::overwrite_existing);

  auto reopened = Collection::Open(path_a, CollectionOptions{false, true});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto col = reopened.value();

  // Scalar forward_scan query must fail instead of returning partial rows or
  // crashing on a null reader.
  {
    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "age > 0";
    q.output_fields_ = std::vector<std::string>{"age"};
    auto res = col->query(q);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
  }

  // FTS query with a two-stage forward filter must also fail cleanly in
  // build_doc_filter().
  {
    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "age > 0";
    q.output_fields_ = std::vector<std::string>{"age"};
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"alpha", ""};
    auto res = col->query(q);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
  }

  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, DumpBadAllocDuringRolloverAllowsRetryAndFlush) {
  // 1. Direct Segment::dump() OOM: throwing on the very first heap allocation
  // inside dump() -> flush_unsafe() must not leave sealing_ stuck.
  {
    ScopedTempDir tmp("seg_dump_bad_alloc_retry");
    ASSERT_TRUE(tmp.ok());
    const std::string &path = tmp.path();
    CollectionSchema schema("seg_dump_bad_alloc");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false))
                    .ok());
    auto id_map =
        IDMap::CreateAndOpen("seg_dump_oom", path + "/id_map", true, false);
    ASSERT_NE(id_map, nullptr);
    auto deletes = std::make_shared<DeleteStore>("seg_dump_oom");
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

    for (int i = 0; i < 5; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      ASSERT_TRUE(seg->insert(d).ok());
    }

    bool threw = false;
    {
      auto disarm =
          ailego::ScopeGuard::Make([]() { g_fail_any_alloc_countdown = 0; });
      g_fail_any_alloc_countdown = 1;
      try {
        (void)seg->dump();
      } catch (const std::bad_alloc &) {
        threw = true;
      }
    }
    ASSERT_TRUE(threw);
    ASSERT_TRUE(seg->flush().ok());
    ASSERT_TRUE(seg->dump().ok());
  }

  // 2. Collection::insert() rollover OOM with FTS enabled: fill 1,000 rows and
  // flush so seg 0's forward block is already durable, then inject
  // std::bad_alloc strictly after sealing_ = true inside rollover dump() ->
  // dump_fts_indexers(), retry insert + flush, and verify reopen.
  ScopedTempDir tmp("dump_bad_alloc_retry");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";
  CollectionSchema schema("dump_bad_alloc_retry");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());

  auto created = Collection::CreateAndOpen(col_path, schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  {
    std::vector<Doc> init;
    init.reserve(1000);
    for (int i = 0; i < 1000; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("age", i);
      d.set<std::string>("content", "alpha doc_" + std::to_string(i));
      init.push_back(std::move(d));
    }
    auto ins = col->insert(init);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }
  ASSERT_TRUE(col->flush().ok());

  std::vector<Doc> extra;
  {
    Doc d;
    d.set_pk("pk_1000");
    d.set<int32_t>("age", 1000);
    d.set<std::string>("content", "alpha doc_1000");
    extra.push_back(std::move(d));
  }

  // With 1,000 docs flushed in seg 0, the next insert triggers rollover dump()
  // -> sealing_ = true -> dump_fts_indexers() -> convert_postings_to_bitpacked
  // which allocates >= 3,500 bytes (doc_lens / posting buffers), far larger
  // than validating the single tiny extra doc.
  bool threw_during_rollover = false;
  {
    auto disarm =
        ailego::ScopeGuard::Make([]() { g_fail_min_alloc_bytes = 0; });
    g_fail_min_alloc_bytes = 3500;
    try {
      (void)col->insert(extra);
    } catch (const std::bad_alloc &) {
      threw_during_rollover = true;
    }
  }
  ASSERT_TRUE(threw_during_rollover);
  EXPECT_FALSE(
      FileHelper::DirectoryExists(FileHelper::MakeSegmentPath(col_path, 1)));

  // Retry insert and explicit flush on the same collection: sealing_ must not
  // remain stuck after the thrown exception inside dump().
  auto retry_ins = col->insert(extra);
  ASSERT_TRUE(retry_ins.has_value()) << retry_ins.error().message();
  ASSERT_EQ(retry_ins->size(), 1u);
  ASSERT_TRUE((*retry_ins)[0].ok()) << (*retry_ins)[0].message();
  ASSERT_TRUE(col->flush().ok());
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto reopened = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto col2 = reopened.value();
  auto stats = col2->stats();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  EXPECT_EQ(stats->doc_count, 1001u);

  auto fetched = col2->fetch({"pk_0", "pk_999", "pk_1000"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(fetched->at("pk_0"), nullptr);
  ASSERT_NE(fetched->at("pk_999"), nullptr);
  ASSERT_NE(fetched->at("pk_1000"), nullptr);
  EXPECT_EQ(fetched->at("pk_1000")->get<int32_t>("age").value(), 1000);
  {
    SearchQuery fq;
    fq.topk_ = 5;
    fq.target_.field_name_ = "content";
    fq.target_.clause_ = FtsClause{"doc_1000", ""};
    auto fres = col2->query(fq);
    ASSERT_TRUE(fres.has_value()) << fres.error().message();
    ASSERT_EQ(fres->size(), 1u);
    EXPECT_EQ((*fres)[0]->pk(), "pk_1000");
  }
  ASSERT_TRUE(col2->close().ok());

  // 3. FTS-enabled Segment::dump() OOM after sealing_ = true: pre-flush so
  // flush_unsafe() returns immediately with zero heap allocations and the first
  // allocation inside dump() happens after sealing_ = true inside
  // dump_fts_indexers(). reset_sealing must clear sealing_ so subsequent
  // flush/insert/dump succeed and the sealed FTS index stays searchable.
  {
    ScopedTempDir fts_tmp("seg_dump_fts_sealing_oom");
    ASSERT_TRUE(fts_tmp.ok());
    const std::string &fts_path = fts_tmp.path();
    CollectionSchema fts_schema("seg_dump_fts_sealing_oom");
    fts_schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(
        fts_schema
            .add_field(std::make_shared<FieldSchema>(
                "content", DataType::STRING, false,
                std::make_shared<FtsIndexParams>(
                    "whitespace", std::vector<std::string>{"lowercase"}, "")))
            .ok());
    auto id_map =
        IDMap::CreateAndOpen("seg_fts_oom", fts_path + "/id_map", true, false);
    ASSERT_NE(id_map, nullptr);
    auto deletes = std::make_shared<DeleteStore>("seg_fts_oom");
    Version v1;
    v1.set_schema(fts_schema);
    v1.set_enable_mmap(true);
    FileHelper::CreateDirectory(fts_path + "/manifest");
    auto vm = VersionManager::Create(fts_path + "/manifest", v1);
    ASSERT_TRUE(vm.has_value());
    SegmentOptions opts;
    opts.read_only_ = false;
    opts.enable_mmap_ = true;
    auto seg_res = Segment::CreateAndOpen(fts_path, fts_schema, 0, 0, id_map,
                                          deletes, vm.value(), opts);
    ASSERT_TRUE(seg_res.has_value()) << seg_res.error().message();
    auto seg = seg_res.value();

    for (int i = 0; i < 5; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<std::string>("content", "alpha beta doc_" + std::to_string(i));
      ASSERT_TRUE(seg->insert(d).ok());
    }
    // Pre-flush so wal_file_->has_record() == false; dump() then skips
    // flush_unsafe() without allocating and sets sealing_ = true before
    // entering dump_fts_indexers().
    ASSERT_TRUE(seg->flush().ok());

    bool threw_during_fts_seal = false;
    for (std::size_t countdown = 1; countdown <= 64; ++countdown) {
      bool threw = false;
      {
        auto disarm =
            ailego::ScopeGuard::Make([]() { g_fail_any_alloc_countdown = 0; });
        g_fail_any_alloc_countdown = countdown;
        try {
          Status st = seg->dump();
          if (st.ok()) {
            break;
          }
        } catch (const std::bad_alloc &) {
          threw = true;
        }
      }
      if (threw) {
        threw_during_fts_seal = true;
        break;
      }
    }
    ASSERT_TRUE(threw_during_fts_seal);

    // sealing_ must have been reset by reset_sealing on unwind.
    ASSERT_TRUE(seg->flush().ok());
    Doc extra_doc;
    extra_doc.set_pk("pk_5");
    extra_doc.set<std::string>("content", "alpha gamma");
    ASSERT_TRUE(seg->insert(extra_doc).ok());
    ASSERT_TRUE(seg->dump().ok());

    fts::TermNode ast("alpha");
    fts::FtsQueryParams params;
    params.topk = 10;
    auto search_res = seg->fts_search("content", ast, params);
    ASSERT_TRUE(search_res.has_value()) << search_res.error().message();
    EXPECT_EQ(search_res->size(), 6u);
  }
}

TEST(PlanLifetimeTest,
     EmptyLiveDeleteFilterSkipsPerRowWorkAndRetriesOnConcurrentFirstDelete) {
  // 1. Real writable Segment's live filter reports is_empty() == true until the
  // first mark_deleted(), then flips to false.
  {
    ScopedTempDir tmp("live_filter_is_empty");
    ASSERT_TRUE(tmp.ok());
    const std::string &path = tmp.path();
    CollectionSchema schema("live_filter_is_empty");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false))
                    .ok());
    auto id_map =
        IDMap::CreateAndOpen("live_empty", path + "/id_map", true, false);
    ASSERT_NE(id_map, nullptr);
    auto deletes = std::make_shared<DeleteStore>("live_empty");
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
    d.set<int32_t>("age", 42);
    ASSERT_TRUE(seg->insert(d).ok());

    auto live_filter = seg->get_filter();
    ASSERT_NE(live_filter, nullptr);
    EXPECT_TRUE(live_filter->is_empty());
    deletes->mark_deleted(0);
    EXPECT_FALSE(live_filter->is_empty());
    EXPECT_TRUE(live_filter->is_filtered(0));
  }

  // 2. Verify scalar forward_scan, vector recall, and FTS recall skip per-row
  // filtering while a live deletion filter is empty, and re-run with filtering
  // when the first deletion arrives concurrently during the read.
  class ToggleDeleteFilter : public IndexFilter {
   public:
    std::atomic<bool> empty{true};
    mutable std::atomic<int> filtered_calls{0};

    bool is_empty() const override {
      return empty.load(std::memory_order_acquire);
    }

    bool is_filtered(uint64_t id) const override {
      filtered_calls.fetch_add(1, std::memory_order_relaxed);
      if (empty.load(std::memory_order_acquire)) {
        return false;
      }
      return id == 1;
    }
  };

  class SpyVectorIndexer : public CombinedVectorColumnIndexer {
   public:
    explicit SpyVectorIndexer(std::shared_ptr<ToggleDeleteFilter> filter)
        : filter_(std::move(filter)) {}

    bool trigger_delete_on_first_call{false};
    int search_calls{0};
    std::vector<bool> saw_non_null_filter;

    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData & /*vector_data*/,
        const vector_column_params::QueryParams &query_params) override {
      ++search_calls;
      saw_non_null_filter.push_back(query_params.filter != nullptr);
      if (trigger_delete_on_first_call && search_calls == 1) {
        filter_->empty.store(false, std::memory_order_release);
      }
      std::vector<idx_t> ids;
      std::vector<float> scores;
      for (idx_t id : {idx_t{0}, idx_t{1}, idx_t{2}}) {
        if (query_params.filter && query_params.filter->is_filtered(id)) {
          continue;
        }
        ids.push_back(id);
        scores.push_back(0.1f * static_cast<float>(id + 1));
      }
      return std::make_shared<MockIndexResult>(ids, scores);
    }

    Result<vector_column_params::VectorDataBuffer> fetch(
        uint32_t /*doc_id*/) const override {
      return tl::make_unexpected(Status::NotSupported("unused"));
    }

   private:
    std::shared_ptr<ToggleDeleteFilter> filter_;
  };

  class OptimisticFilterSegment : public MockSegment {
   public:
    OptimisticFilterSegment()
        : delete_filter_(std::make_shared<ToggleDeleteFilter>()),
          vector_indexer_(std::make_shared<SpyVectorIndexer>(delete_filter_)) {}

    std::shared_ptr<ToggleDeleteFilter> delete_filter_;
    std::shared_ptr<SpyVectorIndexer> vector_indexer_;
    bool trigger_delete_on_first_scan{false};
    bool trigger_delete_on_first_fts{false};
    mutable int scan_calls{0};
    mutable std::vector<bool> scan_requested_row_id;
    int fts_calls{0};
    std::vector<bool> fts_saw_non_null_filter;

    const IndexFilter::Ptr get_filter() override {
      return delete_filter_;
    }

    CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
        const std::string & /*field_name*/) const override {
      return vector_indexer_;
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      ++scan_calls;
      const bool has_row_id = std::find(columns.begin(), columns.end(),
                                        LOCAL_ROW_ID) != columns.end();
      scan_requested_row_id.push_back(has_row_id);
      if (trigger_delete_on_first_scan && scan_calls == 1) {
        delete_filter_->empty.store(false, std::memory_order_release);
      }
      auto table = CreateTable(3).ValueOrDie();
      return std::make_shared<arrow::TableBatchReader>(table);
    }

    Result<std::vector<fts::FtsResult>> fts_search(
        const std::string & /*field_name*/, const fts::FtsAstNode & /*ast*/,
        const fts::FtsQueryParams &params) override {
      ++fts_calls;
      fts_saw_non_null_filter.push_back(params.filter != nullptr);
      if (trigger_delete_on_first_fts && fts_calls == 1) {
        delete_filter_->empty.store(false, std::memory_order_release);
      }
      std::vector<fts::FtsResult> out;
      for (uint64_t id : {uint64_t{0}, uint64_t{1}, uint64_t{2}}) {
        if (params.filter && params.filter->is_filtered(id)) {
          continue;
        }
        out.push_back(fts::FtsResult{id, 1.0f / static_cast<float>(id + 1)});
      }
      return out;
    }
  };

  auto schema = std::make_shared<CollectionSchema>("optimistic_delete_test");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "id", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  ASSERT_TRUE(
      schema
          ->add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  const std::vector<float> qv = {1.f, 0.f, 0.f, 0.f};
  std::string raw_qv(qv.size() * sizeof(float), '\0');
  std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());

  // 2a. Zero-delete fast path: no LOCAL_ROW_ID on scalar scan, filter=nullptr
  // on vector/FTS recall, zero is_filtered() calls.
  {
    auto seg = std::make_shared<OptimisticFilterSegment>();

    SearchQuery sq;
    sq.topk_ = 5;
    sq.output_fields_ = std::vector<std::string>{"id"};
    auto sres = engine->execute(schema, sq, {seg});
    ASSERT_TRUE(sres.has_value()) << sres.error().message();
    EXPECT_EQ(sres->size(), 3u);
    EXPECT_EQ(seg->scan_calls, 1);
    ASSERT_EQ(seg->scan_requested_row_id.size(), 1u);
    EXPECT_FALSE(seg->scan_requested_row_id[0]);

    SearchQuery vq;
    vq.topk_ = 5;
    vq.target_.field_name_ = "vec";
    vq.target_.set_vector(raw_qv);
    vq.output_fields_ = std::vector<std::string>{"id"};
    auto vres = engine->execute(schema, vq, {seg});
    ASSERT_TRUE(vres.has_value()) << vres.error().message();
    EXPECT_EQ(vres->size(), 3u);
    EXPECT_EQ(seg->vector_indexer_->search_calls, 1);
    EXPECT_EQ(seg->vector_indexer_->saw_non_null_filter,
              (std::vector<bool>{false}));

    SearchQuery fq;
    fq.topk_ = 5;
    fq.target_.field_name_ = "content";
    fq.target_.clause_ = FtsClause{"alpha", ""};
    fq.output_fields_ = std::vector<std::string>{"id"};
    auto fres = engine->execute(schema, fq, {seg});
    ASSERT_TRUE(fres.has_value()) << fres.error().message();
    EXPECT_EQ(fres->size(), 3u);
    EXPECT_EQ(seg->fts_calls, 1);
    EXPECT_EQ(seg->fts_saw_non_null_filter, (std::vector<bool>{false}));

    EXPECT_EQ(seg->delete_filter_->filtered_calls.load(), 0);
  }

  // 2b. Concurrent first delete mid-scan/mid-search triggers rescan / retry and
  // excludes deleted doc 1 across scalar, vector, and FTS queries.
  {
    auto seg_s = std::make_shared<OptimisticFilterSegment>();
    seg_s->trigger_delete_on_first_scan = true;
    SearchQuery sq;
    sq.topk_ = 5;
    sq.output_fields_ = std::vector<std::string>{"id"};
    auto sres = engine->execute(schema, sq, {seg_s});
    ASSERT_TRUE(sres.has_value()) << sres.error().message();
    EXPECT_EQ(sres->size(), 2u);
    EXPECT_EQ(seg_s->scan_calls, 2);
    EXPECT_EQ(seg_s->scan_requested_row_id, (std::vector<bool>{false, true}));
    for (const auto &doc : *sres) {
      EXPECT_NE(doc->pk(), "uid_1");
    }

    auto seg_v = std::make_shared<OptimisticFilterSegment>();
    seg_v->vector_indexer_->trigger_delete_on_first_call = true;
    SearchQuery vq;
    vq.topk_ = 5;
    vq.target_.field_name_ = "vec";
    vq.target_.set_vector(raw_qv);
    vq.output_fields_ = std::vector<std::string>{"id"};
    auto vres = engine->execute(schema, vq, {seg_v});
    ASSERT_TRUE(vres.has_value()) << vres.error().message();
    EXPECT_EQ(vres->size(), 2u);
    EXPECT_EQ(seg_v->vector_indexer_->search_calls, 2);
    EXPECT_EQ(seg_v->vector_indexer_->saw_non_null_filter,
              (std::vector<bool>{false, true}));
    for (const auto &doc : *vres) {
      EXPECT_NE(doc->pk(), "uid_1");
    }

    auto seg_f = std::make_shared<OptimisticFilterSegment>();
    seg_f->trigger_delete_on_first_fts = true;
    SearchQuery fq;
    fq.topk_ = 5;
    fq.target_.field_name_ = "content";
    fq.target_.clause_ = FtsClause{"alpha", ""};
    fq.output_fields_ = std::vector<std::string>{"id"};
    auto fres = engine->execute(schema, fq, {seg_f});
    ASSERT_TRUE(fres.has_value()) << fres.error().message();
    EXPECT_EQ(fres->size(), 2u);
    EXPECT_EQ(seg_f->fts_calls, 2);
    EXPECT_EQ(seg_f->fts_saw_non_null_filter, (std::vector<bool>{false, true}));
    for (const auto &doc : *fres) {
      EXPECT_NE(doc->pk(), "uid_1");
    }
  }
}

TEST(PlanLifetimeTest,
     DropFtsIndexMultiSegmentFailureRollsBackEarlierSegments) {
  ScopedTempDir tmp("fts_drop_multi_seg_rollback");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");

  CollectionSchema schema("fts_drop_multi_seg_rollback");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "title", DataType::STRING, false, fts_params))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false, fts_params))
                  .ok());
  auto created = Collection::CreateAndOpen(col_path, schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  // 2001 docs creates persisted seg 0 (1000), persisted seg 1 (1000), and
  // writing seg 2 (1).
  constexpr int kTotalDocs = 2001;
  for (int base = 0; base < kTotalDocs; base += 500) {
    std::vector<Doc> batch;
    const int end = std::min(base + 500, kTotalDocs);
    batch.reserve(end - base);
    for (int i = base; i < end; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<std::string>("title", "headline token_" + std::to_string(i));
      d.set<std::string>("content", "body marker_" + std::to_string(i));
      batch.push_back(std::move(d));
    }
    auto ins = col->insert(batch);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }
  ASSERT_TRUE(col->flush().ok());

  const std::string seg0_path = FileHelper::MakeSegmentPath(col_path, 0);
  const std::string seg1_path = FileHelper::MakeSegmentPath(col_path, 1);
  ASSERT_TRUE(FileHelper::DirectoryExists(seg0_path));
  ASSERT_TRUE(FileHelper::DirectoryExists(seg1_path));

  auto list_subdirs = [](const std::string &dir) {
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.is_directory()) {
        names.insert(entry.path().filename().string());
      }
    }
    return names;
  };
  const auto seg0_dirs_before = list_subdirs(seg0_path);
  const auto seg1_dirs_before = list_subdirs(seg1_path);

  // Place regular files at candidate next FTS snapshot paths in seg 1 so seg 0
  // builds its uncommitted snapshot directory while seg 1 fails in
  // create_snapshot().
  std::vector<std::string> blocker_files;
  for (BlockID bid = 0; bid < 32; ++bid) {
    const std::string candidate = FileHelper::MakeFtsIndexPath(seg1_path, bid);
    if (!std::filesystem::exists(candidate)) {
      std::ofstream out(candidate, std::ios::binary);
      ASSERT_TRUE(out.good());
      out << "block";
      blocker_files.push_back(candidate);
    }
  }
  ASSERT_FALSE(blocker_files.empty());
  auto remove_blockers = ailego::ScopeGuard::Make([&]() {
    for (const auto &f : blocker_files) {
      std::error_code ec;
      std::filesystem::remove(f, ec);
    }
  });

  // drop_index("content") keeps "title" FTS so both segments take the snapshot
  // path. Failure on seg 1 must roll back seg 0's uncommitted FTS dir.
  Status fail_status = col->drop_index("content");
  EXPECT_FALSE(fail_status.ok());
  EXPECT_EQ(list_subdirs(seg0_path), seg0_dirs_before);
  EXPECT_EQ(list_subdirs(seg1_path), seg1_dirs_before);
  {
    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value());
    EXPECT_NE(cur_schema->get_field("content")->index_params(), nullptr);
    EXPECT_NE(cur_schema->get_field("title")->index_params(), nullptr);
  }

  // Both FTS columns remain searchable across all three segments.
  for (int doc_idx : {0, 1000, 2000}) {
    SearchQuery cq;
    cq.topk_ = 5;
    cq.target_.field_name_ = "content";
    cq.target_.clause_ = FtsClause{"marker_" + std::to_string(doc_idx), ""};
    auto cres = col->query(cq);
    ASSERT_TRUE(cres.has_value()) << cres.error().message();
    ASSERT_EQ(cres->size(), 1u);
    EXPECT_EQ((*cres)[0]->pk(), "pk_" + std::to_string(doc_idx));
  }

  // Remove blockers and verify retry succeeds cleanly.
  for (const auto &f : blocker_files) {
    ASSERT_TRUE(std::filesystem::remove(f));
  }
  blocker_files.clear();

  Status retry_status = col->drop_index("content");
  ASSERT_TRUE(retry_status.ok()) << retry_status.message();
  {
    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value());
    EXPECT_EQ(cur_schema->get_field("content")->index_params(), nullptr);
    EXPECT_NE(cur_schema->get_field("title")->index_params(), nullptr);
  }
  for (int doc_idx : {0, 1000, 2000}) {
    SearchQuery tq;
    tq.topk_ = 5;
    tq.target_.field_name_ = "title";
    tq.target_.clause_ = FtsClause{"token_" + std::to_string(doc_idx), ""};
    auto tres = col->query(tq);
    ASSERT_TRUE(tres.has_value()) << tres.error().message();
    ASSERT_EQ(tres->size(), 1u);
    EXPECT_EQ((*tres)[0]->pk(), "pk_" + std::to_string(doc_idx));
  }
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, PostManifestCommitOomPreservesCommittedFtsIndex) {
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");

  auto latest_manifest_version = [](const std::string &dir) -> uint64_t {
    uint64_t max_ver = 0;
    bool found = false;
    const std::string prefix = "manifest.";
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      const std::string name = entry.path().filename().string();
      if (name.rfind(prefix, 0) == 0) {
        uint64_t ver = std::stoull(name.substr(prefix.size()));
        if (!found || ver > max_ver) {
          max_ver = ver;
          found = true;
        }
      }
    }
    EXPECT_TRUE(found);
    return max_ver;
  };

  // Use a temp prefix > 22 bytes so std::filesystem::path(current_path) in
  // VersionManager::save_locked() -> RemoveFile() allocates beyond SSO, and a
  // 1402-byte padded JSON extra_params on "title" so CollectionSchema cloning
  // in reload_fts_index() allocates a distinctive non-power-of-2 size in
  // [1403, 1424] across all STLs — well above Windows UTF-16 file paths inside
  // RocksDB::Close() (MAX_PATH * 2 = 520).
  ScopedTempDir tmp("fts_post_manifest_commit_oom_recovery");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/collection_dir";

  auto padded_title_fts = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"},
      "{" + std::string(1400, ' ') + "}");
  CollectionSchema schema("fts_post_manifest_oom");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "title", DataType::STRING, false, padded_title_fts))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "extra", DataType::STRING, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false))
                  .ok());

  auto created = Collection::CreateAndOpen(col_path, schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  {
    std::vector<Doc> docs;
    for (int i = 0; i < 5; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<std::string>("title", "headline alpha");
      d.set<std::string>("extra", "aux gamma");
      d.set<std::string>("content", "body beta");
      docs.push_back(std::move(d));
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }
  ASSERT_TRUE(col->flush().ok());

  auto disarm_all = []() {
    g_fail_alloc_once_path_nonempty = nullptr;
    g_fail_alloc_require_path_missing = nullptr;
    g_fail_alloc_after_path_countdown = 0;
    g_fail_alloc_after_path_min_size = 0;
    g_fail_alloc_after_path_max_size = 0;
  };

  // 1. First create_index("extra") switches seg 0 to persisted and leaves an
  // empty writing segment with FTS enabled, so subsequent DDL writes exactly
  // one new manifest (V -> V+1).
  // Inject std::bad_alloc right after manifest.(V+1) becomes non-empty (during
  // VersionManager::save_locked() -> FileHelper::RemoveFile(manifest.V)) for
  // create_index("content"): save_locked() must catch cleanup OOM and succeed
  // without rolling back the committed FTS directory.
  ASSERT_TRUE(col->create_index("extra", fts_params).ok());
  {
    const uint64_t cur_ver = latest_manifest_version(col_path);
    const std::string next_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver + 1);
    auto disarm = ailego::ScopeGuard::Make(disarm_all);
    g_fail_alloc_once_path_nonempty = next_manifest.c_str();
    g_fail_alloc_after_path_countdown = 1;

    Status st = col->create_index("content", fts_params);
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(g_fail_alloc_once_path_nonempty, nullptr);
  }
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto reopened1 = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened1.has_value()) << reopened1.error().message();
  col = std::move(reopened1.value());
  {
    SearchQuery q;
    q.topk_ = 10;
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"beta", ""};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(res->size(), 5u);
  }

  // 2. Same post-Version::Save RemoveFile OOM during drop_index("content"):
  // save_locked() must catch cleanup OOM and preserve the committed snapshot.
  {
    const uint64_t cur_ver = latest_manifest_version(col_path);
    const std::string next_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver + 1);
    auto disarm = ailego::ScopeGuard::Make(disarm_all);
    g_fail_alloc_once_path_nonempty = next_manifest.c_str();
    g_fail_alloc_after_path_countdown = 1;

    Status st = col->drop_index("content");
    ASSERT_TRUE(st.ok()) << st.message();
    EXPECT_EQ(g_fail_alloc_once_path_nonempty, nullptr);
  }
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto reopened2 = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened2.has_value()) << reopened2.error().message();
  col = std::move(reopened2.value());
  {
    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value());
    EXPECT_EQ(cur_schema->get_field("content")->index_params(), nullptr);
    EXPECT_NE(cur_schema->get_field("title")->index_params(), nullptr);
  }

  // 3. Post-commit std::bad_alloc unwinding create_index("content") after the
  // new manifest is durably written and old manifest removed: unpublished
  // artifacts are already disarmed so rollback does NOT delete the committed
  // FTS directory.
  {
    const uint64_t cur_ver = latest_manifest_version(col_path);
    const std::string prev_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver);
    const std::string next_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver + 1);
    bool threw = false;
    {
      auto disarm = ailego::ScopeGuard::Make(disarm_all);
      g_fail_alloc_once_path_nonempty = next_manifest.c_str();
      g_fail_alloc_require_path_missing = prev_manifest.c_str();
      g_fail_alloc_after_path_countdown = 1;
      g_fail_alloc_after_path_min_size = 1403;
      g_fail_alloc_after_path_max_size = 1424;
      try {
        (void)col->create_index("content", fts_params);
      } catch (const std::bad_alloc &) {
        threw = true;
      }
    }
    ASSERT_TRUE(threw);
  }
  col.reset();

  auto reopened3 = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened3.has_value()) << reopened3.error().message();
  col = std::move(reopened3.value());
  {
    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value());
    EXPECT_NE(cur_schema->get_field("content")->index_params(), nullptr);

    SearchQuery q;
    q.topk_ = 10;
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"beta", ""};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(res->size(), 5u);
  }

  // 4. Post-commit std::bad_alloc unwinding drop_index("content") after the
  // new manifest is durably written and old manifest removed: unpublished
  // artifacts are already disarmed so rollback does NOT delete the committed
  // snapshot directory.
  {
    const uint64_t cur_ver = latest_manifest_version(col_path);
    const std::string prev_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver);
    const std::string next_manifest =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, cur_ver + 1);
    bool threw = false;
    {
      auto disarm = ailego::ScopeGuard::Make(disarm_all);
      g_fail_alloc_once_path_nonempty = next_manifest.c_str();
      g_fail_alloc_require_path_missing = prev_manifest.c_str();
      g_fail_alloc_after_path_countdown = 1;
      g_fail_alloc_after_path_min_size = 1403;
      g_fail_alloc_after_path_max_size = 1424;
      try {
        (void)col->drop_index("content");
      } catch (const std::bad_alloc &) {
        threw = true;
      }
    }
    ASSERT_TRUE(threw);
  }
  col.reset();

  auto reopened4 = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened4.has_value()) << reopened4.error().message();
  col = std::move(reopened4.value());
  {
    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value());
    EXPECT_EQ(cur_schema->get_field("content")->index_params(), nullptr);
    EXPECT_NE(cur_schema->get_field("title")->index_params(), nullptr);
    EXPECT_NE(cur_schema->get_field("extra")->index_params(), nullptr);

    SearchQuery q;
    q.topk_ = 10;
    q.target_.field_name_ = "title";
    q.target_.clause_ = FtsClause{"alpha", ""};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(res->size(), 5u);
  }
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest,
     PreManifestCommitOomAllowsSubsequentWriteCheckpointAndReopen) {
  auto base_fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");
  auto rebuild_fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{}, "");

  auto list_subdirs = [](const std::string &dir) {
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.is_directory()) {
        names.insert(entry.path().filename().string());
      }
    }
    return names;
  };

  auto has_tmp_manifest = [](const std::string &dir) {
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      if (entry.path().extension() == ".tmp") {
        return true;
      }
    }
    return false;
  };

  auto run_case = [&](const std::string &name, bool rebuild) {
    SCOPED_TRACE(name);
    ScopedTempDir tmp(name);
    ASSERT_TRUE(tmp.ok());
    const std::string col_path = tmp.path() + "/col";

    CollectionSchema schema(name);
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "title", DataType::STRING, false, base_fts_params))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "extra", DataType::STRING, false))
                    .ok());

    auto created = Collection::CreateAndOpen(col_path, schema,
                                             CollectionOptions{false, true});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = std::move(created.value());

    {
      Doc d;
      d.set_pk("pk_0");
      d.set<std::string>("title", "alpha");
      d.set<std::string>("extra", "gamma");
      std::vector<Doc> docs;
      docs.push_back(std::move(d));
      auto ins = col->insert(docs);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      ASSERT_EQ(ins->size(), 1u);
      ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->create_index("extra", base_fts_params).ok());

    const std::string seg0_path = FileHelper::MakeSegmentPath(col_path, 0);
    ASSERT_TRUE(FileHelper::DirectoryExists(seg0_path));
    const auto seg0_dirs_before = list_subdirs(seg0_path);

    // Inject std::bad_alloc inside Version::Save before manifest publication.
    // VersionManager::commit() must leave current_version_ unchanged while
    // UnpublishedArtifactGuard removes the candidate FTS directory.
    {
      auto clear_hook = ailego::ScopeGuard::Make(
          []() { Version::before_save_for_test = nullptr; });
      Version::before_save_for_test = []() {
        Version::before_save_for_test = nullptr;
        throw std::bad_alloc();
      };
      if (rebuild) {
        EXPECT_THROW((void)col->create_index("extra", rebuild_fts_params),
                     std::bad_alloc);
      } else {
        EXPECT_THROW((void)col->drop_index("extra"), std::bad_alloc);
      }
      EXPECT_EQ(Version::before_save_for_test, nullptr);
    }

    EXPECT_EQ(list_subdirs(seg0_path), seg0_dirs_before);
    EXPECT_FALSE(has_tmp_manifest(col_path));

    // A subsequent write + checkpoint must NOT publish a manifest pointing to
    // the removed candidate FTS directory; reopen must succeed with the
    // original schema and both documents searchable via FTS.
    {
      Doc d;
      d.set_pk("pk_1");
      d.set<std::string>("title", rebuild ? "ALPHA" : "alpha");
      d.set<std::string>("extra", rebuild ? "GAMMA" : "gamma");
      std::vector<Doc> docs;
      docs.push_back(std::move(d));
      auto ins = col->insert(docs);
      ASSERT_TRUE(ins.has_value()) << ins.error().message();
      ASSERT_EQ(ins->size(), 1u);
      ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->close().ok());
    col.reset();

    auto reopened = Collection::Open(col_path, CollectionOptions{false, true});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    col = std::move(reopened.value());

    auto cur_schema = col->schema();
    ASSERT_TRUE(cur_schema.has_value()) << cur_schema.error().message();
    ASSERT_NE(cur_schema->get_field("title")->index_params(), nullptr);
    ASSERT_NE(cur_schema->get_field("extra")->index_params(), nullptr);
    EXPECT_EQ(*cur_schema->get_field("title")->index_params(),
              *base_fts_params);
    EXPECT_EQ(*cur_schema->get_field("extra")->index_params(),
              *base_fts_params);

    auto query_fts = [&](const std::string &field, const std::string &term) {
      SearchQuery q;
      q.topk_ = 10;
      q.target_.field_name_ = field;
      q.target_.clause_ = FtsClause{term, ""};
      return col->query(q);
    };
    auto title_res = query_fts("title", "alpha");
    ASSERT_TRUE(title_res.has_value()) << title_res.error().message();
    EXPECT_EQ(title_res->size(), 2u);

    auto extra_res = query_fts("extra", "gamma");
    ASSERT_TRUE(extra_res.has_value()) << extra_res.error().message();
    EXPECT_EQ(extra_res->size(), 2u);

    ASSERT_TRUE(col->close().ok());
  };

  run_case("fts_pre_commit_oom_drop", /*rebuild=*/false);
  run_case("fts_pre_commit_oom_rebuild", /*rebuild=*/true);
}

TEST(PlanLifetimeTest,
     RealFlushUpsertRetryReacquiresVectorIndexerAndInvertedCandidates) {
  class HookedCombinedVectorIndexer : public CombinedVectorColumnIndexer {
   public:
    HookedCombinedVectorIndexer(
        CombinedVectorColumnIndexer::Ptr inner,
        std::function<void(const vector_column_params::QueryParams &)> on_call)
        : inner_(std::move(inner)), on_call_(std::move(on_call)) {}

    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &vector_data,
        const vector_column_params::QueryParams &query_params) override {
      auto res = inner_->search(vector_data, query_params);
      if (on_call_) {
        on_call_(query_params);
      }
      return res;
    }

    Result<vector_column_params::VectorDataBuffer> fetch(
        uint32_t doc_id) const override {
      return inner_->fetch(doc_id);
    }

   private:
    CombinedVectorColumnIndexer::Ptr inner_;
    std::function<void(const vector_column_params::QueryParams &)> on_call_;
  };

  class ForwardingSegment : public MockSegment {
   public:
    explicit ForwardingSegment(Segment::Ptr real) : real_(std::move(real)) {}

    mutable int get_vector_indexer_calls{0};
    mutable int vector_search_calls{0};
    mutable std::vector<bool> vector_saw_non_null_filter;
    mutable std::vector<std::vector<uint64_t>> vector_bf_pks_history;
    int fts_search_calls{0};
    std::vector<bool> fts_saw_non_null_filter;
    std::vector<std::vector<uint64_t>> fts_candidate_ids_history;
    std::function<void()> on_first_vector_search;
    std::function<void()> on_first_fts_search;

    SegmentID id() const override {
      return real_->id();
    }
    bool has_identity_doc_ids() const override {
      return real_->has_identity_doc_ids();
    }
    Status get_global_doc_ids(std::vector<int64_t> &doc_ids) const override {
      return real_->get_global_doc_ids(doc_ids);
    }
    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      return real_->fetch(columns, indices);
    }
    arrow::Result<ExecBatchPtr> fetch(const std::vector<std::string> &columns,
                                      int segment_doc_id) const override {
      return real_->fetch(columns, segment_doc_id);
    }
    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool with_deletion) override {
      return real_->prepare_forward_read(columns, with_deletion);
    }
    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      return real_->scan(columns);
    }
    const IndexFilter::Ptr get_filter() override {
      return real_->get_filter();
    }
    CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
        const std::string &field_name) const override {
      ++get_vector_indexer_calls;
      auto inner = real_->get_combined_vector_indexer(field_name);
      return std::make_shared<HookedCombinedVectorIndexer>(
          std::move(inner),
          [this](const vector_column_params::QueryParams &qp) {
            ++vector_search_calls;
            vector_saw_non_null_filter.push_back(qp.filter != nullptr);
            if (!qp.bf_pks.empty()) {
              vector_bf_pks_history.push_back(qp.bf_pks[0]);
            }
            if (vector_search_calls == 1 && on_first_vector_search) {
              on_first_vector_search();
            }
          });
    }
    CombinedVectorColumnIndexer::Ptr get_quant_combined_vector_indexer(
        const std::string &field_name) const override {
      return real_->get_quant_combined_vector_indexer(field_name);
    }
    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return real_->get_scalar_indexer(field_name);
    }
    fts::FtsColumnIndexerPtr get_fts_indexer(
        const std::string &field_name) const override {
      return real_->get_fts_indexer(field_name);
    }
    Result<std::vector<fts::FtsResult>> fts_search(
        const std::string &field_name, const fts::FtsAstNode &ast,
        const fts::FtsQueryParams &params) override {
      ++fts_search_calls;
      fts_saw_non_null_filter.push_back(params.filter != nullptr);
      if (params.candidate_ids.has_value()) {
        fts_candidate_ids_history.push_back(*params.candidate_ids);
      }
      auto res = real_->fts_search(field_name, ast, params);
      if (fts_search_calls == 1 && on_first_fts_search) {
        on_first_fts_search();
      }
      return res;
    }
    SegmentMeta::Ptr meta() const override {
      return real_->meta();
    }
    void doc_id_range(uint64_t *min_id, uint64_t *max_id) const override {
      real_->doc_id_range(min_id, max_id);
    }
    uint64_t doc_count_snapshot() const override {
      return real_->doc_count_snapshot();
    }
    uint64_t doc_count(const IndexFilter::Ptr filter = nullptr) override {
      return real_->doc_count(filter);
    }
    bool has_record() override {
      return real_->has_record();
    }

   private:
    Segment::Ptr real_;
  };

  auto make_schema = []() {
    auto schema = std::make_shared<CollectionSchema>("real_flush_upsert_retry");
    schema->set_max_doc_count_per_segment(1000);
    EXPECT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false,
                        std::make_shared<InvertIndexParams>(true)))
                    .ok());
    EXPECT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false))
                    .ok());
    EXPECT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "grp", DataType::STRING, false))
                    .ok());
    EXPECT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    EXPECT_TRUE(
        schema
            ->add_field(std::make_shared<FieldSchema>(
                "content", DataType::STRING, false,
                std::make_shared<FtsIndexParams>(
                    "whitespace", std::vector<std::string>{"lowercase"}, "")))
            .ok());
    return schema;
  };

  auto create_flushed_segment =
      [](const std::string &dir, const CollectionSchema &schema, int num_docs) {
        auto id_map =
            IDMap::CreateAndOpen("real_retry", dir + "/id_map", true, false);
        EXPECT_NE(id_map, nullptr);
        auto deletes = std::make_shared<DeleteStore>("real_retry");
        Version v1;
        v1.set_schema(schema);
        v1.set_enable_mmap(true);
        FileHelper::CreateDirectory(dir + "/manifest");
        auto vm = VersionManager::Create(dir + "/manifest", v1);
        EXPECT_TRUE(vm.has_value());
        SegmentOptions opts;
        opts.read_only_ = false;
        opts.enable_mmap_ = true;
        auto seg_res = Segment::CreateAndOpen(dir, schema, 0, 0, id_map,
                                              deletes, vm.value(), opts);
        EXPECT_TRUE(seg_res.has_value());
        auto seg = seg_res.value();
        for (int i = 0; i < num_docs; ++i) {
          Doc d;
          d.set_pk("pk_" + std::to_string(i));
          d.set<int32_t>("age", i == 0 ? 10 : 100 + i);
          d.set<int32_t>("tag", i);
          d.set<std::string>("grp", "g_" + std::to_string(i % 3));
          std::vector<float> v = {i == 0 ? 1.f : 0.f, i == 1 ? 1.f : 0.f,
                                  i == 2 ? 1.f : 0.f,
                                  static_cast<float>(i) * 0.01f};
          d.set<std::vector<float>>("vec", v);
          d.set<std::string>("content", "alpha doc_" + std::to_string(i));
          EXPECT_TRUE(seg->insert(d).ok());
        }
        // Flush so persisted vector blocks exist and memory vector block is
        // cleared; a subsequent upsert creates a fresh memory vector block.
        EXPECT_TRUE(seg->flush().ok());
        return seg;
      };

  auto schema = make_schema();
  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  const std::vector<float> qv = {1.f, 0.f, 0.f, 0.f};
  std::string raw_qv(qv.size() * sizeof(float), '\0');
  std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());

  // 1. Vector query after flush() + concurrent upsert creating a new memory
  // vector block: retry must re-acquire CombinedVectorColumnIndexer so pk_0
  // is returned with its updated tag rather than disappearing.
  {
    ScopedTempDir tmp("real_flush_upsert_vec");
    ASSERT_TRUE(tmp.ok());
    auto real_seg = create_flushed_segment(tmp.path(), *schema, 3);
    auto wrapped = std::make_shared<ForwardingSegment>(real_seg);
    wrapped->on_first_vector_search = [&]() {
      Doc up;
      up.set_pk("pk_0");
      up.set<int32_t>("age", 10);
      up.set<int32_t>("tag", 777);
      up.set<std::string>("grp", "g_0");
      up.set<std::vector<float>>("vec", {1.f, 0.f, 0.f, 0.f});
      up.set<std::string>("content", "alpha updated");
      EXPECT_TRUE(real_seg->upsert(up).ok());
    };

    SearchQuery vq;
    vq.topk_ = 5;
    vq.target_.field_name_ = "vec";
    vq.target_.set_vector(raw_qv);
    vq.output_fields_ = std::vector<std::string>{"tag"};
    auto res = engine->execute(schema, vq, {wrapped});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(wrapped->get_vector_indexer_calls, 2);
    EXPECT_EQ(wrapped->vector_search_calls, 2);
    EXPECT_EQ(wrapped->vector_saw_non_null_filter,
              (std::vector<bool>{false, true}));
    ASSERT_EQ(res->size(), 3u);
    std::unordered_map<std::string, int32_t> tags;
    for (const auto &doc : *res) {
      tags[doc->pk()] = doc->get<int32_t>("tag").value();
    }
    ASSERT_EQ(tags.count("pk_0"), 1u);
    EXPECT_EQ(tags["pk_0"], 777);
  }

  // 2. GroupBy vector query after flush() + concurrent upsert: retry must also
  // re-acquire CombinedVectorColumnIndexer so pk_0 appears in its group.
  {
    ScopedTempDir tmp("real_flush_upsert_groupby");
    ASSERT_TRUE(tmp.ok());
    auto real_seg = create_flushed_segment(tmp.path(), *schema, 3);
    auto wrapped = std::make_shared<ForwardingSegment>(real_seg);
    wrapped->on_first_vector_search = [&]() {
      Doc up;
      up.set_pk("pk_0");
      up.set<int32_t>("age", 10);
      up.set<int32_t>("tag", 888);
      up.set<std::string>("grp", "g_updated");
      up.set<std::vector<float>>("vec", {1.f, 0.f, 0.f, 0.f});
      up.set<std::string>("content", "alpha updated");
      EXPECT_TRUE(real_seg->upsert(up).ok());
    };

    GroupByVectorQuery gq;
    gq.target_.field_name_ = "vec";
    gq.target_.set_vector(raw_qv);
    gq.group_by_field_name_ = "grp";
    gq.group_count_ = 10;
    gq.topk_per_group_ = 2;
    gq.output_fields_ = std::vector<std::string>{"tag", "grp"};
    auto res = engine->execute_group_by(schema, gq, {wrapped});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(wrapped->get_vector_indexer_calls, 2);
    EXPECT_EQ(wrapped->vector_search_calls, 2);
    EXPECT_EQ(wrapped->vector_saw_non_null_filter,
              (std::vector<bool>{false, true}));
    bool found_pk0 = false;
    for (const auto &grp : *res) {
      for (const auto &doc : grp.docs_) {
        if (doc.pk() == "pk_0") {
          found_pk0 = true;
          EXPECT_EQ(grp.group_by_value_, "g_updated");
          EXPECT_EQ(doc.get<int32_t>("tag").value(), 888);
        }
      }
    }
    EXPECT_TRUE(found_pk0);
  }

  // 3. Vector brute-force-by-keys (1/25 = 0.04 <= 0.1) + concurrent upsert
  // matching the same inverted predicate (age == 10): retry must recompute
  // inverted candidates (bf_pks) and re-acquire the vector indexer.
  {
    ScopedTempDir tmp("real_flush_upsert_vec_bf");
    ASSERT_TRUE(tmp.ok());
    auto real_seg = create_flushed_segment(tmp.path(), *schema, 25);
    auto wrapped = std::make_shared<ForwardingSegment>(real_seg);
    wrapped->on_first_vector_search = [&]() {
      Doc up;
      up.set_pk("pk_0");
      up.set<int32_t>("age", 10);
      up.set<int32_t>("tag", 901);
      up.set<std::string>("grp", "g_0");
      up.set<std::vector<float>>("vec", {1.f, 0.f, 0.f, 0.f});
      up.set<std::string>("content", "alpha updated");
      EXPECT_TRUE(real_seg->upsert(up).ok());
    };

    SearchQuery vq;
    vq.topk_ = 5;
    vq.filter_ = "age = 10";
    vq.target_.field_name_ = "vec";
    vq.target_.set_vector(raw_qv);
    vq.output_fields_ = std::vector<std::string>{"tag"};
    auto res = engine->execute(schema, vq, {wrapped});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(wrapped->get_vector_indexer_calls, 2);
    EXPECT_EQ(wrapped->vector_search_calls, 2);
    EXPECT_EQ(wrapped->vector_saw_non_null_filter,
              (std::vector<bool>{false, true}));
    ASSERT_EQ(wrapped->vector_bf_pks_history.size(), 2u);
    EXPECT_EQ(wrapped->vector_bf_pks_history[0], (std::vector<uint64_t>{0}));
    EXPECT_EQ(wrapped->vector_bf_pks_history[1],
              (std::vector<uint64_t>{0, 25}));
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0]->pk(), "pk_0");
    EXPECT_EQ((*res)[0]->get<int32_t>("tag").value(), 901);
  }

  // 4. FTS brute-force-by-keys (1/50 = 0.02 and 2/51 <= 0.05) + concurrent
  // upsert matching the same inverted predicate (age = 10): retry must
  // recompute candidate_ids so the newly upserted row is scored and returned.
  {
    ScopedTempDir tmp("real_flush_upsert_fts_bf");
    ASSERT_TRUE(tmp.ok());
    auto real_seg = create_flushed_segment(tmp.path(), *schema, 50);
    auto wrapped = std::make_shared<ForwardingSegment>(real_seg);
    wrapped->on_first_fts_search = [&]() {
      Doc up;
      up.set_pk("pk_0");
      up.set<int32_t>("age", 10);
      up.set<int32_t>("tag", 902);
      up.set<std::string>("grp", "g_0");
      up.set<std::vector<float>>("vec", {1.f, 0.f, 0.f, 0.f});
      up.set<std::string>("content", "alpha updated");
      EXPECT_TRUE(real_seg->upsert(up).ok());
    };

    SearchQuery fq;
    fq.topk_ = 5;
    fq.filter_ = "age = 10";
    fq.target_.field_name_ = "content";
    fq.target_.clause_ = FtsClause{"alpha", ""};
    fq.output_fields_ = std::vector<std::string>{"tag"};
    auto res = engine->execute(schema, fq, {wrapped});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(wrapped->fts_search_calls, 2);
    EXPECT_EQ(wrapped->fts_saw_non_null_filter,
              (std::vector<bool>{false, true}));
    ASSERT_EQ(wrapped->fts_candidate_ids_history.size(), 2u);
    EXPECT_EQ(wrapped->fts_candidate_ids_history[0],
              (std::vector<uint64_t>{0}));
    EXPECT_EQ(wrapped->fts_candidate_ids_history[1],
              (std::vector<uint64_t>{0, 50}));
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0]->pk(), "pk_0");
    EXPECT_EQ((*res)[0]->get<int32_t>("tag").value(), 902);
  }
}

TEST(PlanLifetimeTest,
     InvertRecallNodeRechecksFirstDeleteAfterCollectAndFetch) {
  class ConfigurableDeleteFilter : public IndexFilter {
   public:
    std::atomic<bool> empty{true};
    std::unordered_set<uint64_t> deleted_ids;
    mutable std::atomic<int> filtered_calls{0};

    bool is_empty() const override {
      return empty.load(std::memory_order_acquire);
    }

    bool is_filtered(uint64_t id) const override {
      filtered_calls.fetch_add(1, std::memory_order_relaxed);
      if (empty.load(std::memory_order_acquire)) {
        return false;
      }
      return deleted_ids.count(id) > 0;
    }
  };

  class HookedInvertedResult : public InvertedSearchResult {
   public:
    HookedInvertedResult(std::vector<idx_t> ids,
                         std::function<void(size_t)> on_next)
        : ids_(std::move(ids)), on_next_(std::move(on_next)) {}

    size_t count() const override {
      return ids_.size();
    }

    IteratorUPtr create_iterator() override {
      return std::make_unique<Iter>(*this);
    }

   private:
    struct Iter : public IndexResults::Iterator {
      explicit Iter(HookedInvertedResult &parent) : parent_(parent) {}
      idx_t doc_id() const override {
        return parent_.ids_[pos_];
      }
      float score() const override {
        return 0.0f;
      }
      void next() override {
        ++pos_;
        if (parent_.on_next_) {
          parent_.on_next_(pos_);
        }
      }
      bool valid() const override {
        return pos_ < parent_.ids_.size();
      }
      const std::string &group_id() const override {
        static const std::string kEmpty;
        return kEmpty;
      }
      HookedInvertedResult &parent_;
      size_t pos_{0};
    };

    std::vector<idx_t> ids_;
    std::function<void(size_t)> on_next_;
  };

  class HookedInvertIndexer : public InvertedColumnIndexer {
   public:
    HookedInvertIndexer(std::vector<idx_t> ids,
                        std::function<void(size_t)> on_next)
        : InvertedColumnIndexer(ctx_),
          ids_(std::move(ids)),
          on_next_(std::move(on_next)) {}

    InvertedSearchResult::Ptr search(const std::string & /*value*/,
                                     CompareOp /*op*/) const override {
      return std::make_shared<HookedInvertedResult>(ids_, on_next_);
    }

    InvertedSearchResult::Ptr search_null() const override {
      return std::make_shared<HookedInvertedResult>(ids_, on_next_);
    }

    InvertedSearchResult::Ptr search_non_null() const override {
      return std::make_shared<HookedInvertedResult>(ids_, on_next_);
    }

   private:
    RocksdbContext ctx_;
    std::vector<idx_t> ids_;
    std::function<void(size_t)> on_next_;
  };

  class InvertRaceSegment : public MockSegment {
   public:
    InvertRaceSegment(std::shared_ptr<ConfigurableDeleteFilter> filter,
                      InvertedColumnIndexer::Ptr indexer)
        : delete_filter_(std::move(filter)), indexer_(std::move(indexer)) {}

    std::shared_ptr<ConfigurableDeleteFilter> delete_filter_;
    InvertedColumnIndexer::Ptr indexer_;
    std::function<void(int)> on_nonempty_fetch;
    mutable int nonempty_fetch_calls{0};
    mutable std::vector<std::vector<int>> fetched_batches;

    const IndexFilter::Ptr get_filter() override {
      return delete_filter_;
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string & /*field_name*/) const override {
      return indexer_;
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      if (!indices.empty()) {
        ++nonempty_fetch_calls;
        fetched_batches.push_back(indices);
        if (on_nonempty_fetch) {
          on_nonempty_fetch(nonempty_fetch_calls);
        }
      }
      return MockSegment::fetch(columns, indices);
    }
  };

  auto schema = std::make_shared<CollectionSchema>("invert_recheck_test");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "id", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  auto engine = SQLEngine::create(std::make_shared<Profiler>());

  SearchQuery q;
  q.topk_ = 2;
  q.filter_ = "id >= 0";
  q.output_fields_ = std::vector<std::string>{"id"};

  // 1. Zero-delete fast path: zero is_filtered() calls, single fetch of {0, 1}.
  {
    auto filter = std::make_shared<ConfigurableDeleteFilter>();
    auto indexer = std::make_shared<HookedInvertIndexer>(
        std::vector<idx_t>{0, 1, 2, 3}, nullptr);
    auto seg = std::make_shared<InvertRaceSegment>(filter, indexer);
    auto res = engine->execute(schema, q, {seg});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 2u);
    EXPECT_EQ((*res)[0]->pk(), "uid_0");
    EXPECT_EQ((*res)[1]->pk(), "uid_1");
    EXPECT_EQ(filter->filtered_calls.load(), 0);
    ASSERT_FALSE(seg->fetched_batches.empty());
    EXPECT_EQ(seg->fetched_batches[0], (std::vector<int>{0, 1}));
  }

  // 2. First deletion arrives during batch collection and deletes the entire
  // first batch {0, 1}: post-collect recheck must prune {0, 1} without
  // fetching it and continue to the next batch {2, 3}.
  {
    auto filter = std::make_shared<ConfigurableDeleteFilter>();
    filter->deleted_ids = {0, 1};
    auto indexer = std::make_shared<HookedInvertIndexer>(
        std::vector<idx_t>{0, 1, 2, 3}, [&](size_t pos) {
          if (pos == 2) {
            filter->empty.store(false, std::memory_order_release);
          }
        });
    auto seg = std::make_shared<InvertRaceSegment>(filter, indexer);
    auto res = engine->execute(schema, q, {seg});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 2u);
    EXPECT_EQ((*res)[0]->pk(), "uid_2");
    EXPECT_EQ((*res)[1]->pk(), "uid_3");
    EXPECT_EQ(seg->fetched_batches, (std::vector<std::vector<int>>{{2, 3}}));
  }

  // 3. First deletion arrives during fetch_record_batch(), deleting doc 1 out
  // of {0, 1}: post-fetch recheck must re-fetch {0} and never emit uid_1.
  {
    auto filter = std::make_shared<ConfigurableDeleteFilter>();
    filter->deleted_ids = {1};
    auto indexer = std::make_shared<HookedInvertIndexer>(
        std::vector<idx_t>{0, 1, 2, 3}, nullptr);
    auto seg = std::make_shared<InvertRaceSegment>(filter, indexer);
    seg->on_nonempty_fetch = [&](int call) {
      if (call == 1) {
        filter->empty.store(false, std::memory_order_release);
      }
    };
    auto res = engine->execute(schema, q, {seg});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 2u);
    EXPECT_EQ((*res)[0]->pk(), "uid_0");
    EXPECT_EQ((*res)[1]->pk(), "uid_2");
    ASSERT_GE(seg->fetched_batches.size(), 2u);
    EXPECT_EQ(seg->fetched_batches[0], (std::vector<int>{0, 1}));
    EXPECT_EQ(seg->fetched_batches[1], (std::vector<int>{0}));
  }

  // 4. First deletion arrives during fetch_record_batch(), deleting the entire
  // first batch {0, 1}: post-fetch recheck must discard batch 1 and continue
  // to batch 2 {2, 3}.
  {
    auto filter = std::make_shared<ConfigurableDeleteFilter>();
    filter->deleted_ids = {0, 1};
    auto indexer = std::make_shared<HookedInvertIndexer>(
        std::vector<idx_t>{0, 1, 2, 3}, nullptr);
    auto seg = std::make_shared<InvertRaceSegment>(filter, indexer);
    seg->on_nonempty_fetch = [&](int call) {
      if (call == 1) {
        filter->empty.store(false, std::memory_order_release);
      }
    };
    auto res = engine->execute(schema, q, {seg});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 2u);
    EXPECT_EQ((*res)[0]->pk(), "uid_2");
    EXPECT_EQ((*res)[1]->pk(), "uid_3");
    EXPECT_EQ(seg->fetched_batches,
              (std::vector<std::vector<int>>{{0, 1}, {2, 3}}));
  }
}

}  // namespace
}  // namespace zvec::sqlengine
