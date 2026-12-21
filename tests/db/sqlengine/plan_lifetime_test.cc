// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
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
#include <zvec/ailego/logger/logger.h>
#include "db/common/file_helper.h"
#include "db/fts_writing_collection.h"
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
std::atomic<std::size_t> g_fail_worker_alloc_min_bytes{0};
std::size_t g_fail_worker_alloc_max_bytes = 0;
std::thread::id g_worker_alloc_exclude_tid{};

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
  if (const std::size_t worker_min =
          g_fail_worker_alloc_min_bytes.load(std::memory_order_acquire);
      worker_min != 0 && size >= worker_min &&
      size <= g_fail_worker_alloc_max_bytes &&
      std::this_thread::get_id() != g_worker_alloc_exclude_tid) {
    std::size_t expected = worker_min;
    if (g_fail_worker_alloc_min_bytes.compare_exchange_strong(
            expected, 0, std::memory_order_acq_rel)) {
      throw std::bad_alloc();
    }
  }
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

  const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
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
    ASSERT_TRUE(seg->create_fts_index("content", fts_params, false, &out_meta,
                                      &out_indexer)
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

  auto created = internal::CreateLegacyFtsCollection(
      col_path, schema, CollectionOptions{false, true});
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
  auto created = internal::CreateLegacyFtsCollection(
      col_path, schema, CollectionOptions{false, true});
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

  auto list_entries = [](const std::string &dir) {
    std::set<std::string> names;
    for (const auto &entry : std::filesystem::directory_iterator(dir)) {
      names.insert(entry.path().filename().string());
    }
    return names;
  };
  const auto seg0_entries_before = list_entries(seg0_path);
  const auto seg1_entries_before = list_entries(seg1_path);

  // Place regular files at candidate next FTS snapshot paths in seg 1 so seg 0
  // builds its uncommitted candidate while seg 1 fails during preparation.
  std::vector<std::string> blocker_files;
  for (BlockID bid = 0; bid < 32; ++bid) {
    std::string candidate = FileHelper::MakeFtsIndexPath(seg1_path, bid);
    if (!std::filesystem::exists(candidate)) {
      std::ofstream out(candidate, std::ios::binary);
      ASSERT_TRUE(out.good());
      out << "block";
      blocker_files.push_back(candidate);
    }
  }
  const auto seg1_entries_with_blockers = list_entries(seg1_path);
  ASSERT_FALSE(blocker_files.empty());
  auto remove_blockers = ailego::ScopeGuard::Make([&]() {
    for (const auto &f : blocker_files) {
      std::error_code ec;
      std::filesystem::remove(f, ec);
    }
  });

  // drop_index("content") keeps "title" FTS so both segments take the rebuild
  // path. Failure on seg 1 must roll back seg 0's uncommitted FTS candidate.
  Status fail_status = col->drop_index("content");
  EXPECT_FALSE(fail_status.ok());
  EXPECT_EQ(list_entries(seg0_path), seg0_entries_before);
  EXPECT_EQ(list_entries(seg1_path), seg1_entries_with_blockers);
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
        const std::string suffix = name.substr(prefix.size());
        if (suffix.empty() ||
            !std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) {
              return std::isdigit(c) != 0;
            })) {
          continue;
        }
        uint64_t ver = std::stoull(suffix);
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

  auto created = internal::CreateLegacyFtsCollection(
      col_path, schema, CollectionOptions{false, true});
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
      Status st;
      try {
        st = col->create_index("content", fts_params);
      } catch (const std::bad_alloc &) {
        threw = true;
      }
      if (!threw) {
        ASSERT_TRUE(st.ok()) << st.message();
      }
    }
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
      Status st;
      try {
        st = col->drop_index("content");
      } catch (const std::bad_alloc &) {
        threw = true;
      }
      if (!threw) {
        ASSERT_TRUE(st.ok()) << st.message();
      }
    }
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
     ConcurrentFirstUpsertRetriesWholeQueryAcrossSegmentBoundaries) {
  class QueryBarrierProbe final : public ailego::Logger {
   public:
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      char text[4096];
      vsnprintf(text, sizeof(text), format, args);
      const std::string message(text);
      if (message.find("Making plan for collection[") != std::string::npos) {
        plan_count.fetch_add(1, std::memory_order_relaxed);
      }
      std::unique_lock<std::mutex> lock(mutex);
      if (block && !triggered && !trigger.empty() &&
          message.find(trigger) != std::string::npos) {
        triggered = true;
        entered = true;
        cv.notify_all();
        cv.wait(lock, [&]() { return !block; });
      }
    }
    void arm(std::string trigger_substr) {
      std::lock_guard<std::mutex> lock(mutex);
      plan_count.store(0, std::memory_order_relaxed);
      trigger = std::move(trigger_substr);
      triggered = false;
      entered = false;
      block = true;
    }
    bool wait_entered() {
      std::unique_lock<std::mutex> lock(mutex);
      return cv.wait_for(lock, std::chrono::seconds(10),
                         [&]() { return entered; });
    }
    void release() {
      std::lock_guard<std::mutex> lock(mutex);
      block = false;
      cv.notify_all();
    }
    void disarm() {
      std::lock_guard<std::mutex> lock(mutex);
      block = false;
      trigger.clear();
      cv.notify_all();
    }

    std::atomic<int> plan_count{0};
    std::mutex mutex;
    std::condition_variable cv;
    std::string trigger;
    bool triggered{false};
    bool entered{false};
    bool block{false};
  };

  auto probe = std::make_shared<QueryBarrierProbe>();
  auto previous_logger = ailego::LoggerBroker::Register(probe);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  auto restore_logger = ailego::ScopeGuard::Make([&]() {
    probe->disarm();
    ailego::LoggerBroker::Register(previous_logger);
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
  });

  const std::vector<float> zero_vec = {0.f, 0.f, 0.f, 0.f};
  std::string raw_zero_vec(zero_vec.size() * sizeof(float), '\0');
  std::memcpy(raw_zero_vec.data(), zero_vec.data(), raw_zero_vec.size());

  auto make_doc = [](int i, int tag) {
    Doc d;
    d.set_pk("p" + std::to_string(i));
    d.set<int32_t>("tag", tag);
    d.set<int32_t>("age", i);
    d.set<std::string>("grp", "g_" + std::to_string(i));
    d.set<std::string>("content", (i == 0 || i == 1) ? "hit" : "miss");
    d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.f, 0.f, 0.f});
    return d;
  };

  auto create_collection = [&](const std::string &dir, int num_rows) {
    CollectionSchema schema("first_upsert_retry");
    schema.set_max_doc_count_per_segment(1000);
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false))
                    .ok());
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false,
                        std::make_shared<InvertIndexParams>(true)))
                    .ok());
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "grp", DataType::STRING, false))
                    .ok());
    EXPECT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                "content", DataType::STRING, false,
                std::make_shared<FtsIndexParams>(
                    "whitespace", std::vector<std::string>{"lowercase"}, "")))
            .ok());
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    auto created =
        Collection::CreateAndOpen(dir, schema, CollectionOptions{false, true});
    EXPECT_TRUE(created.has_value()) << created.error().message();
    auto col = std::move(created.value());

    for (int base = 0; base < num_rows; base += 500) {
      std::vector<Doc> batch;
      const int end = std::min(base + 500, num_rows);
      batch.reserve(end - base);
      for (int i = base; i < end; ++i) {
        batch.push_back(make_doc(i, i));
      }
      auto ins = col->insert(batch);
      EXPECT_TRUE(ins.has_value()) << ins.error().message();
      for (const auto &st : *ins) {
        EXPECT_TRUE(st.ok()) << st.message();
      }
    }
    EXPECT_TRUE(col->flush().ok());
    return col;
  };

  auto verify_docs = [](const DocPtrList &docs,
                        const std::unordered_map<std::string, int32_t> &want) {
    ASSERT_EQ(docs.size(), want.size());
    std::unordered_set<std::string> seen;
    for (const auto &doc : docs) {
      ASSERT_NE(doc, nullptr);
      EXPECT_TRUE(seen.insert(doc->pk()).second)
          << "Duplicate PK: " << doc->pk();
      auto it = want.find(doc->pk());
      ASSERT_NE(it, want.end()) << "Unexpected PK: " << doc->pk();
      auto tag = doc->get<int32_t>("tag");
      ASSERT_TRUE(tag.has_value());
      EXPECT_EQ(tag.value(), it->second) << "Wrong tag for PK: " << doc->pk();
    }
  };

  auto verify_groups =
      [](const GroupResults &groups,
         const std::unordered_map<std::string, int32_t> &want) {
        std::unordered_set<std::string> seen;
        for (const auto &grp : groups) {
          for (const auto &doc : grp.docs_) {
            EXPECT_TRUE(seen.insert(doc.pk()).second)
                << "Duplicate PK in GroupBy: " << doc.pk();
            auto it = want.find(doc.pk());
            ASSERT_NE(it, want.end()) << "Unexpected PK: " << doc.pk();
            auto tag = doc.get<int32_t>("tag");
            ASSERT_TRUE(tag.has_value());
            EXPECT_EQ(tag.value(), it->second)
                << "Wrong tag for PK: " << doc.pk();
          }
        }
        EXPECT_EQ(seen.size(), want.size());
      };

  auto run_search_barrier =
      [&](const std::string &case_name, int num_rows,
          const std::string &trigger, const SearchQuery &q, bool do_delete,
          const std::unordered_map<std::string, int32_t> &want) {
        SCOPED_TRACE(case_name);
        ScopedTempDir tmp(case_name);
        ASSERT_TRUE(tmp.ok());
        auto col = create_collection(tmp.path() + "/col", num_rows);

        const bool fts_serialized = q.target_.get_fts_clause() != nullptr;
        probe->arm(trigger);
        Result<DocPtrList> q_res = tl::make_unexpected(
            Status::InternalError("query did not complete"));
        std::thread reader([&]() { q_res = col->query(q); });
        auto cleanup = ailego::ScopeGuard::Make([&]() {
          probe->disarm();
          if (reader.joinable()) {
            reader.join();
          }
        });

        ASSERT_TRUE(probe->wait_entered());
        if (fts_serialized) {
          // Writable FTS queries hold shared write_mtx_ across execution, so a
          // concurrent write waits for the query barrier instead of mutating
          // delete_store_ mid-query. Verify serialization, duplicate-free
          // snapshot visibility, and subsequent post-write visibility.
          Result<WriteResults> w_res = tl::make_unexpected(
              Status::InternalError("writer did not complete"));
          std::thread writer([&]() {
            if (do_delete) {
              w_res = col->delete_({"p0"});
            } else {
              std::vector<Doc> up;
              up.push_back(make_doc(0, 9999));
              w_res = col->upsert(up);
            }
          });
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          probe->release();
          reader.join();
          writer.join();

          ASSERT_TRUE(w_res.has_value()) << w_res.error().message();
          ASSERT_EQ(w_res->size(), 1u);
          ASSERT_TRUE((*w_res)[0].ok()) << (*w_res)[0].message();
          ASSERT_TRUE(q_res.has_value()) << q_res.error().message();
          std::unordered_map<std::string, int32_t> pre_want = want;
          if (pre_want.count("p0")) {
            pre_want["p0"] = 0;
          }
          verify_docs(q_res.value(), pre_want);
          auto after_res = col->query(q);
          ASSERT_TRUE(after_res.has_value()) << after_res.error().message();
          verify_docs(after_res.value(), want);
          ASSERT_TRUE(col->close().ok());
          return;
        }
        if (do_delete) {
          auto del = col->delete_({"p0"});
          ASSERT_TRUE(del.has_value()) << del.error().message();
          ASSERT_EQ(del->size(), 1u);
          ASSERT_TRUE((*del)[0].ok()) << (*del)[0].message();
        } else {
          std::vector<Doc> up;
          up.push_back(make_doc(0, 9999));
          auto res = col->upsert(up);
          ASSERT_TRUE(res.has_value()) << res.error().message();
          ASSERT_EQ(res->size(), 1u);
          ASSERT_TRUE((*res)[0].ok()) << (*res)[0].message();
        }
        probe->release();
        reader.join();

        ASSERT_TRUE(q_res.has_value()) << q_res.error().message();
        EXPECT_EQ(probe->plan_count.load(), 2);
        verify_docs(q_res.value(), want);
        ASSERT_TRUE(col->close().ok());
      };

  auto run_groupby_barrier =
      [&](const std::string &case_name, int num_rows,
          const std::string &trigger,
          const std::unordered_map<std::string, int32_t> &want) {
        SCOPED_TRACE(case_name);
        ScopedTempDir tmp(case_name);
        ASSERT_TRUE(tmp.ok());
        auto col = create_collection(tmp.path() + "/col", num_rows);

        GroupByVectorQuery gq;
        gq.target_.field_name_ = "vec";
        gq.target_.set_vector(raw_zero_vec);
        gq.group_by_field_name_ = "grp";
        gq.group_count_ = 2;
        gq.topk_per_group_ = 2;
        gq.output_fields_ = std::vector<std::string>{"tag"};

        probe->arm(trigger);
        Result<GroupResults> g_res = tl::make_unexpected(
            Status::InternalError("groupby did not complete"));
        std::thread reader([&]() { g_res = col->group_by_query(gq); });
        auto cleanup = ailego::ScopeGuard::Make([&]() {
          probe->disarm();
          if (reader.joinable()) {
            reader.join();
          }
        });

        ASSERT_TRUE(probe->wait_entered());
        std::vector<Doc> up;
        up.push_back(make_doc(0, 9999));
        auto res = col->upsert(up);
        ASSERT_TRUE(res.has_value()) << res.error().message();
        ASSERT_EQ(res->size(), 1u);
        ASSERT_TRUE((*res)[0].ok()) << (*res)[0].message();
        probe->release();
        reader.join();

        ASSERT_TRUE(g_res.has_value()) << g_res.error().message();
        EXPECT_EQ(probe->plan_count.load(), 2);
        verify_groups(g_res.value(), want);
        ASSERT_TRUE(col->close().ok());
      };

  SearchQuery vec_q;
  vec_q.topk_ = 2;
  vec_q.target_.field_name_ = "vec";
  vec_q.target_.set_vector(raw_zero_vec);
  vec_q.output_fields_ = std::vector<std::string>{"tag"};

  SearchQuery fts_q;
  fts_q.topk_ = 3;
  fts_q.target_.field_name_ = "content";
  fts_q.target_.clause_ = FtsClause{"hit", ""};
  fts_q.output_fields_ = std::vector<std::string>{"tag"};

  const std::unordered_map<std::string, int32_t> kUpdatedTop2{{"p0", 9999},
                                                              {"p1", 1}};
  const std::unordered_map<std::string, int32_t> kUpdatedP0Only{{"p0", 9999}};

  // 1. Sealed S0 + writing S1 (1,001 rows): concurrent first upsert moves p0
  // from S0 into S1. Whole-query retry must neither duplicate p0 nor lose p1.
  run_search_barrier("f4_1001_vec", 1001, "Doc: ", vec_q, false, kUpdatedTop2);
  run_search_barrier("f4_1001_fts", 1001, "Doc: ", fts_q, false, kUpdatedTop2);
  run_groupby_barrier("f4_1001_groupby", 1001, "Group: ", kUpdatedTop2);
  {
    SCOPED_TRACE("f4_1001_multiquery");
    ScopedTempDir tmp("f4_1001_multiquery");
    ASSERT_TRUE(tmp.ok());
    auto col = create_collection(tmp.path() + "/col", 1001);

    MultiQuery mq;
    SubQuery sq_vec;
    sq_vec.target_.field_name_ = "vec";
    sq_vec.target_.set_vector(raw_zero_vec);
    sq_vec.num_candidates_ = 2;
    SubQuery sq_fts;
    sq_fts.target_.field_name_ = "content";
    sq_fts.target_.clause_ = FtsClause{"hit", ""};
    sq_fts.num_candidates_ = 3;
    mq.queries = {sq_vec, sq_fts};
    mq.topk = 2;
    mq.output_fields = std::vector<std::string>{"tag"};

    probe->arm("Doc: ");
    Result<DocPtrList> m_res = tl::make_unexpected(
        Status::InternalError("multiquery did not complete"));
    std::thread reader([&]() { m_res = col->query(mq); });
    auto cleanup = ailego::ScopeGuard::Make([&]() {
      probe->disarm();
      if (reader.joinable()) {
        reader.join();
      }
    });

    ASSERT_TRUE(probe->wait_entered());
    Result<WriteResults> w_res =
        tl::make_unexpected(Status::InternalError("writer did not complete"));
    std::thread writer([&]() {
      std::vector<Doc> up;
      up.push_back(make_doc(0, 9999));
      w_res = col->upsert(up);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    probe->release();
    reader.join();
    writer.join();

    ASSERT_TRUE(w_res.has_value()) << w_res.error().message();
    ASSERT_EQ(w_res->size(), 1u);
    ASSERT_TRUE((*w_res)[0].ok()) << (*w_res)[0].message();
    ASSERT_TRUE(m_res.has_value()) << m_res.error().message();
    verify_docs(m_res.value(), {{"p0", 0}, {"p1", 1}});
    auto after_res = col->query(mq);
    ASSERT_TRUE(after_res.has_value()) << after_res.error().message();
    verify_docs(after_res.value(), kUpdatedTop2);
    ASSERT_TRUE(col->close().ok());
  }

  // 2. Rollover boundary (1,000 rows in S0): concurrent first upsert seals S0
  // and inserts the replacement p0 into new writing segment S1. Pausing after
  // segments={S0} is captured ensures Attempt 0 runs without S1 and Attempt 1
  // reacquires {S0, S1} rather than dropping p0.
  run_search_barrier("f4_1000_rollover_vec", 1000,
                     "Making plan for collection[", vec_q, false, kUpdatedTop2);
  run_search_barrier("f4_1000_rollover_fts", 1000,
                     "Making plan for collection[", fts_q, false, kUpdatedTop2);
  run_groupby_barrier("f4_1000_rollover_groupby", 1000,
                      "Making plan for collection[", kUpdatedTop2);

  // 3. Single-segment (99 rows) filtered queries: inverted recall, forward
  // filter, vector/FTS brute-force-by-keys, and concurrent first delete.
  {
    SearchQuery inv_q;
    inv_q.topk_ = 5;
    inv_q.filter_ = "age = 0";
    inv_q.output_fields_ = std::vector<std::string>{"tag"};
    run_search_barrier("f4_99_invert_upsert", 99, "Doc: ", inv_q, false,
                       kUpdatedP0Only);
    run_search_barrier("f4_99_invert_delete", 99, "Doc: ", inv_q, true, {});

    SearchQuery fwd_vec_q = vec_q;
    fwd_vec_q.filter_ = "tag >= 0";
    run_search_barrier("f4_99_fwd_vec_upsert", 99, "Doc: ", fwd_vec_q, false,
                       kUpdatedTop2);

    SearchQuery bf_vec_q = vec_q;
    bf_vec_q.filter_ = "age = 0";
    run_search_barrier("f4_99_bf_vec_upsert", 99, "Doc: ", bf_vec_q, false,
                       kUpdatedP0Only);

    SearchQuery bf_fts_q = fts_q;
    bf_fts_q.filter_ = "age = 0";
    run_search_barrier("f4_99_bf_fts_upsert", 99, "Doc: ", bf_fts_q, false,
                       kUpdatedP0Only);
  }

  // 4. Zero-deletion fast path: without a concurrent deletion, query runs once.
  {
    ScopedTempDir tmp("f4_zero_delete_no_retry");
    ASSERT_TRUE(tmp.ok());
    auto col = create_collection(tmp.path() + "/col", 99);
    probe->plan_count.store(0, std::memory_order_relaxed);
    auto res = col->query(vec_q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(probe->plan_count.load(), 1);
    verify_docs(res.value(), {{"p0", 0}, {"p1", 1}});
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest,
     SingleSegmentMultiQueryWorkerCopyOomReturnsResourceExhausted) {
  ScopedTempDir tmp("single_seg_multiquery_worker_oom");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  CollectionSchema schema("single_seg_multiquery_worker_oom");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(
      schema
          .add_field(std::make_shared<FieldSchema>(
              "content", DataType::STRING, false,
              std::make_shared<FtsIndexParams>(
                  "whitespace", std::vector<std::string>{"lowercase"}, "")))
          .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());

  auto created = internal::CreateLegacyFtsCollection(
      col_path, schema, CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = std::move(created.value());

  std::vector<Doc> docs;
  for (int i = 0; i < 5; ++i) {
    Doc d;
    d.set_pk("p" + std::to_string(i));
    d.set<int32_t>("tag", i);
    d.set<std::string>("content", i < 2 ? "hit" : "miss");
    d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.f, 0.f, 0.f});
    docs.push_back(std::move(d));
  }
  auto ins = col->insert(docs);
  ASSERT_TRUE(ins.has_value()) << ins.error().message();
  for (const auto &st : *ins) {
    ASSERT_TRUE(st.ok()) << st.message();
  }
  ASSERT_TRUE(col->flush().ok());

  const std::vector<float> zero_vec = {0.f, 0.f, 0.f, 0.f};
  std::string raw_zero_vec(zero_vec.size() * sizeof(float), '\0');
  std::memcpy(raw_zero_vec.data(), zero_vec.data(), raw_zero_vec.size());

  // Use a 1531-byte filter string so copying SearchQuery::filter_ into
  // SQLEngine::execute() by value on a single-segment query worker allocates a
  // distinctive non-power-of-2 size in [1532, 1568] across all STLs.
  MultiQuery mq;
  SubQuery sq_vec;
  sq_vec.target_.field_name_ = "vec";
  sq_vec.target_.set_vector(raw_zero_vec);
  sq_vec.num_candidates_ = 2;
  SubQuery sq_fts;
  sq_fts.target_.field_name_ = "content";
  sq_fts.target_.clause_ = FtsClause{"hit", ""};
  sq_fts.num_candidates_ = 2;
  mq.queries = {sq_vec, sq_fts};
  mq.topk = 2;
  mq.filter = "tag >= 0" + std::string(1523, ' ');
  mq.output_fields = std::vector<std::string>{"tag"};

  {
    auto disarm = ailego::ScopeGuard::Make([]() {
      g_fail_worker_alloc_min_bytes.store(0, std::memory_order_release);
    });
    g_worker_alloc_exclude_tid = std::this_thread::get_id();
    g_fail_worker_alloc_max_bytes = 1568;
    g_fail_worker_alloc_min_bytes.store(1532, std::memory_order_release);

    auto res = col->query(mq);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(g_fail_worker_alloc_min_bytes.load(std::memory_order_acquire),
              0u);
  }

  // Subsequent MultiQuery on the same collection succeeds cleanly.
  auto retry_res = col->query(mq);
  ASSERT_TRUE(retry_res.has_value()) << retry_res.error().message();
  ASSERT_EQ(retry_res->size(), 2u);
  std::unordered_set<std::string> pks;
  for (const auto &doc : *retry_res) {
    ASSERT_NE(doc, nullptr);
    pks.insert(doc->pk());
  }
  EXPECT_EQ(pks, (std::unordered_set<std::string>{"p0", "p1"}));
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest,
     PostRenameDirectorySyncErrorWithOomPreservesCheckpointRecovery) {
  ScopedTempDir tmp("fts_post_rename_sync_oom_recovery");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  CollectionSchema schema("fts_post_rename_sync_oom");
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
  auto col = std::move(created.value());

  {
    std::vector<Doc> docs(2);
    docs[0].set_pk("p0");
    docs[0].set<std::string>("content", "alpha baseline");
    docs[1].set_pk("p1");
    docs[1].set<std::string>("content", "beta deleted");
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    for (const auto &st : *ins) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
    ASSERT_TRUE(col->flush().ok());
  }

  // Stage a delete snapshot plus a new FTS run and WAL epoch for the next
  // checkpoint.
  auto del = col->delete_({"p1"});
  ASSERT_TRUE(del.has_value() && del->size() == 1u && del->front().ok());
  {
    std::vector<Doc> docs(1);
    docs[0].set_pk("p2");
    docs[0].set<std::string>("content", "gamma checkpoint");
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value() && ins->size() == 1u && ins->front().ok());
  }

  // Fail directory sync after manifest.current has been renamed with a long
  // (> SSO) error message, while arming OOM on any >= 2048-byte allocation.
  // Any copy of Status on the return path would throw std::bad_alloc and
  // bypass requires_recovery_ + file preservation.
  bool injected = false;
  Status flush_status;
  {
    auto disarm = ailego::ScopeGuard::Make([]() {
      g_fail_min_alloc_bytes = 0;
      Version::save_hook_for_test = {};
    });
    Version::save_hook_for_test = [&](DurableFile::Stage stage,
                                      const std::string &target) -> Status {
      if (stage == DurableFile::Stage::kDirectorySync &&
          target.find("manifest.current") != std::string::npos && !injected) {
        injected = true;
        Status err = Status::InternalError(std::string(2048, 'e'));
        g_fail_min_alloc_bytes = 2048;
        return err;
      }
      return Status::OK();
    };
    flush_status = col->flush();
  }
  ASSERT_TRUE(injected);
  EXPECT_EQ(flush_status.code(), StatusCode::INTERNAL_ERROR);
  EXPECT_EQ(flush_status.message().size(), 2048u);

  // Uncertain commit must freeze further writes until reopen.
  {
    std::vector<Doc> docs(1);
    docs[0].set_pk("p3");
    docs[0].set<std::string>("content", "delta blocked");
    auto blocked = col->insert(docs);
    ASSERT_FALSE(blocked.has_value());
    EXPECT_EQ(blocked.error().code(), StatusCode::FAILED_PRECONDITION);
  }
  col.reset();

  // Reopen must recover cleanly with all committed checkpoint files intact.
  auto reopened = Collection::Open(col_path, CollectionOptions{false, true});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());

  auto fetched = col->fetch({"p0", "p1", "p2"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  EXPECT_NE(fetched->at("p0"), nullptr);
  EXPECT_EQ(fetched->at("p1"), nullptr);
  EXPECT_NE(fetched->at("p2"), nullptr);

  SearchQuery q;
  q.topk_ = 10;
  q.target_.field_name_ = "content";
  q.target_.clause_ = FtsClause{"gamma", ""};
  auto res = col->query(q);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res->size(), 1u);
  EXPECT_EQ(res->front()->pk(), "p2");
  ASSERT_TRUE(col->close().ok());
}

}  // namespace
}  // namespace zvec::sqlengine
