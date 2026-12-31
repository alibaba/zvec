// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <sys/stat.h>
#ifdef __APPLE__
#include <malloc/malloc.h>
#endif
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
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <ailego/pattern/defer.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/compute/initialize.h>
#include <gtest/gtest.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/index/column/fts_column/fts_query_ast.h"
#include "db/index/common/doc_field_converter.h"
#include "db/index/common/version_manager.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/flat_bitset.h"
#include "db/sqlengine/executor/forward_candidate_filter.h"
#include "db/sqlengine/executor/group_key_reader.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/executor/scalar_scan.h"
#include "db/sqlengine/executor/segment_planner.h"
#include "db/sqlengine/planner/doc_filter.h"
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
std::atomic<bool> g_fail_all_worker_allocs{false};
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
  if (g_fail_all_worker_allocs.load(std::memory_order_acquire) &&
      std::this_thread::get_id() != g_worker_alloc_exclude_tid) {
    throw std::bad_alloc();
  }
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

class FailingFetchSegment : public MockSegment {
 public:
  using MockSegment::fetch;
  bool fail{true};
  bool return_oom{false};

  arrow::Result<TablePtr> fetch(
      const std::vector<std::string> &columns,
      const std::vector<int> &indices) const override {
    if (return_oom) {
      return arrow::Status::OutOfMemory("schema read refused");
    }
    if (fail) throw std::bad_alloc();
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
  auto segment = std::make_shared<FailingFetchSegment>();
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
  group.topk_per_group_ = 2;
  for (size_t count : {1u, 2u}) {
    SCOPED_TRACE(count);
    std::vector<Segment::Ptr> inputs(segments.begin(),
                                     segments.begin() + count);
    auto grouped = engine->execute_group_by(schema, group, inputs);
    ASSERT_FALSE(grouped);
    EXPECT_EQ(grouped.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(grouped.error().message(), "schema read refused");
  }

  segment->return_oom = false;
  auto retry = engine->execute(schema, query, segments);
  ASSERT_TRUE(retry) << retry.error().message();
  EXPECT_EQ(retry->size(), 2u);
}

TEST(PlanLifetimeTest, GroupByAllocationFailureReturnsInternalError) {
  auto schema = std::make_shared<CollectionSchema>("groupby_allocation");
  auto id_field = std::make_shared<FieldSchema>("id", DataType::INT32, false);
  ASSERT_TRUE(schema->add_field(id_field).ok());
  auto vector_field = std::make_shared<FieldSchema>(
      "vector", DataType::SPARSE_VECTOR_FP32, false, 4,
      std::make_shared<FlatIndexParams>(MetricType::IP));
  ASSERT_TRUE(schema->add_field(vector_field).ok());
  auto segment = std::make_shared<FailingFetchSegment>();
  std::vector<Segment::Ptr> segments{segment};
  GroupByVectorQuery gq;
  gq.target_.field_name_ = "vector";
  gq.target_.set_sparse_vector("[0, 1]", "[1, 1]");
  gq.group_by_field_name_ = "id";
  gq.group_count_ = 2;
  gq.topk_per_group_ = 2;
  gq.output_fields_ = {"id"};

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto result = engine->execute_group_by(schema, gq, segments);
  ASSERT_FALSE(result);
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_TRUE(result.error().message().empty());
}

TEST(PlanLifetimeTest, ConcurrentNativeExecutionReleasesTasksAndHandlesErrors) {
  ailego::ThreadPool pool(4, false);
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 4; ++worker) {
    workers.emplace_back([&] {
      auto seg0 = std::make_shared<MockSegment>();
      auto seg1 = std::make_shared<MockSegment>();
      std::vector<Segment::Ptr> segments{seg0, seg1};
      QueryInfo output_info;
      output_info.set_query_topn(2);

      for (int iter = 0; iter < 128; ++iter) {
        auto lease = std::make_shared<int>(iter);
        std::weak_ptr<int> weak_lease = lease;
        const bool inject_error = (iter % 3 == 2);

        std::vector<NativeExecutor::RecallTask> tasks;
        tasks.push_back([lease]() -> Result<IndexResults::Ptr> {
          return std::make_shared<FtsIndexResults>(
              std::vector<fts::FtsResult>{{0, 1.5f}});
        });
        tasks.push_back([lease, inject_error]() -> Result<IndexResults::Ptr> {
          if (inject_error) {
            return tl::make_unexpected(
                Status::InternalError("injected recall error"));
          }
          return std::make_shared<FtsIndexResults>(
              std::vector<fts::FtsResult>{{1, 2.5f}});
        });
        lease.reset();

        auto res = NativeExecutor::execute_ranked_tasks(
            std::move(tasks), segments, output_info, true, &pool);
        if (inject_error) {
          if (res.has_value() ||
              res.error().message().find("injected recall error") ==
                  std::string::npos) {
            ++failures;
          }
        } else if (!res.has_value() || res->size() != 2u) {
          ++failures;
        }
        if (!weak_lease.expired()) {
          ++failures;
        }
      }
    });
  }
  for (auto &w : workers) w.join();
  EXPECT_EQ(0, failures.load());
}

TEST(PlanLifetimeTest, FlatBitsetBoundariesAndNonZeroSliceOffset) {
  for (size_t total : {0u, 1u, 63u, 64u, 65u, 127u, 128u, 129u}) {
    for (int64_t slice_off : {0, 1, 7, 13}) {
      arrow::BooleanBuilder builder;
      const int64_t raw_len = static_cast<int64_t>(total) + slice_off;
      for (int64_t i = 0; i < raw_len; ++i) {
        if (i % 5 == 0) {
          ASSERT_TRUE(builder.AppendNull().ok());
        } else {
          ASSERT_TRUE(builder.Append((i % 3) == 1).ok());
        }
      }
      std::shared_ptr<arrow::Array> raw_arr;
      ASSERT_TRUE(builder.Finish(&raw_arr).ok());
      auto sliced = std::static_pointer_cast<arrow::BooleanArray>(
          raw_arr->Slice(slice_off, static_cast<int64_t>(total)));

      FlatBitset bs;
      append_arrow_boolean_array(*sliced, &bs);
      ASSERT_EQ(bs.size(), total);
      size_t expected_count = 0;
      for (size_t i = 0; i < total; ++i) {
        const int64_t orig = static_cast<int64_t>(i) + slice_off;
        const bool expected = (orig % 5 != 0) && ((orig % 3) == 1);
        EXPECT_EQ(bs.test(i), expected)
            << "total=" << total << " off=" << slice_off << " i=" << i;
        expected_count += expected;
      }
      // Out-of-bounds and tail padding bits must always test false.
      EXPECT_FALSE(bs.test(total));
      EXPECT_FALSE(bs.test(total + 1));
      EXPECT_FALSE(bs.test(total + 64));
      EXPECT_EQ(bs.count(), expected_count);
    }
  }
}

TEST(PlanLifetimeTest, GroupByPreservesEmptyStringGroupAndCatchesWorkerError) {
  // 1. Empty string group "" must be preserved (not silently dropped).
  ScopedTempDir tmp("native_exec_empty_group_test_col");
  ASSERT_TRUE(tmp.ok());
  const std::string path = tmp.path() + "/col";
  {
    CollectionSchema schema("empty_group_test");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "grp", DataType::STRING, true))
                    .ok());
    auto created =
        Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs;
    {
      Doc d;
      d.set_pk("pk_empty");
      d.set<std::string>("grp", "");
      d.set<std::vector<float>>("vec", {0.0f, 0.0f, 0.0f, 0.0f});
      docs.push_back(std::move(d));
    }
    {
      Doc d;
      d.set_pk("pk_a");
      d.set<std::string>("grp", "A");
      d.set<std::vector<float>>("vec", {10.0f, 0.0f, 0.0f, 0.0f});
      docs.push_back(std::move(d));
    }
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    const std::vector<float> qv = {0.0f, 0.0f, 0.0f, 0.0f};
    std::string raw_qv(qv.size() * sizeof(float), '\0');
    std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());

    GroupByVectorQuery gq;
    gq.target_.field_name_ = "vec";
    gq.target_.set_vector(raw_qv);
    gq.group_by_field_name_ = "grp";
    gq.group_count_ = 1;
    gq.topk_per_group_ = 1;
    gq.output_fields_ = {"grp"};
    auto res = col->group_by_query(gq);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0].group_by_value_, "");
    ASSERT_EQ((*res)[0].docs_.size(), 1u);
    EXPECT_EQ((*res)[0].docs_[0].pk(), "pk_empty");
    ASSERT_TRUE(col->close().ok());
  }

  // 2. Worker std::runtime_error in execute_group_by must return Status error
  //    instead of escaping as an uncaught C++ exception.
  class ThrowingVectorIndexer : public CombinedVectorColumnIndexer {
   public:
    Result<IndexResults::Ptr> search(
        const vector_column_params::VectorData &,
        const vector_column_params::QueryParams &) override {
      throw std::runtime_error("injected group_by worker error");
    }
    Result<vector_column_params::VectorDataBuffer> fetch(
        uint32_t) const override {
      return tl::make_unexpected(Status::InternalError("unused"));
    }
  };
  class ThrowingGroupSegment : public MockSegment {
   public:
    CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
        const std::string &) const override {
      return std::make_shared<ThrowingVectorIndexer>();
    }
  };

  auto schema = std::make_shared<CollectionSchema>("groupby_worker_err");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "id", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vector", DataType::SPARSE_VECTOR_FP32, false, 4,
                      std::make_shared<FlatIndexParams>(MetricType::IP)))
                  .ok());
  std::vector<Segment::Ptr> segments{std::make_shared<MockSegment>(),
                                     std::make_shared<ThrowingGroupSegment>()};
  GroupByVectorQuery gq;
  gq.target_.field_name_ = "vector";
  gq.target_.set_sparse_vector("[0, 1]", "[1, 1]");
  gq.group_by_field_name_ = "id";
  gq.group_count_ = 2;
  gq.topk_per_group_ = 2;
  gq.output_fields_ = {"id"};

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  auto res = engine->execute_group_by(schema, gq, segments);
  ASSERT_FALSE(res.has_value());
  EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_NE(res.error().message().find("injected group_by worker error"),
            std::string::npos);
}

TEST(PlanLifetimeTest, FtsAllFilteredStillRejectsInvalidRootMustNot) {
  ScopedTempDir tmp("native_exec_fts_must_not_test_col");
  ASSERT_TRUE(tmp.ok());
  const std::string path = tmp.path() + "/col";
  {
    CollectionSchema schema("fts_must_not_test");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT32, false,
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
    Doc d;
    d.set_pk("pk_0");
    d.set<int32_t>("tag", 1);
    d.set<std::string>("content", "hello world");
    std::vector<Doc> docs;
    docs.push_back(std::move(d));
    ASSERT_TRUE(col->insert(docs).has_value());

    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "tag = 999";  // zero inverted hits
    q.target_.field_name_ = "content";
    FtsClause fts;
    fts.query_string_ = "-(hello AND world)";
    q.target_.clause_ = fts;
    auto res = col->query(q);
    EXPECT_FALSE(res.has_value());
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest, ConcurrentFirstDeleteObservedByDocFilterAndUnfiltered) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  ScopedTempDir tmp("native_exec_first_delete_test_col");
  ASSERT_TRUE(tmp.ok());
  const std::string &path = tmp.path();
  {
    CollectionSchema schema("first_delete_test");
    schema.set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 2, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    auto id_map =
        IDMap::CreateAndOpen("first_del", path + "/id_map", true, false);
    ASSERT_NE(id_map, nullptr);
    auto deletes = std::make_shared<DeleteStore>("first_del");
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
    for (int i = 0; i < 10; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set_doc_id(static_cast<uint64_t>(i));
      d.set<int32_t>("age", i);
      d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.0f});
      ASSERT_TRUE(seg->insert(d).ok());
    }
    // Dump and seal with an empty DeleteStore so seg->get_filter() is genuinely
    // nullptr when DocFilter is constructed.
    ASSERT_TRUE(seg->dump().ok());
    seg->remove_writing_forward_block();
    ASSERT_EQ(seg->get_filter(), nullptr);

    // Construct DocFilter BEFORE any deletion exists (delete_filter_ == null).
    auto qinfo = std::make_shared<QueryInfo>();
    qinfo->add_forward_filter_schema_ptr("age", schema.get_field("age"));
    DocFilter df(
        seg, qinfo,
        std::make_unique<arrow::compute::Expression>(
            arrow::compute::greater_equal(arrow::compute::field_ref("age"),
                                          arrow::compute::literal(int32_t{0}))),
        ForwardFilterMode::kPrecomputed);

    // Inject the first delete right after planning observes get_filter() ==
    // nullptr (leaving doc_filter == nullptr) and before recall executes,
    // exercising the unfiltered concurrent-first-delete check through the
    // public SQLEngine/NativeExecutor::execute() entry point.
    class FirstDeleteAfterPlanningSegment final : public MockSegment {
     public:
      FirstDeleteAfterPlanningSegment(Segment::Ptr inner,
                                      DeleteStore::Ptr deletes)
          : inner_(std::move(inner)), deletes_(std::move(deletes)) {}

      SegmentID id() const override {
        return inner_->id();
      }
      SegmentMeta::Ptr meta() const override {
        return inner_->meta();
      }
      uint64_t doc_count_snapshot() const override {
        return inner_->doc_count_snapshot();
      }
      const IndexFilter::Ptr get_filter(bool stable_rows = false) override {
        if (++get_filter_calls_ == 1) {
          auto filter = inner_->get_filter(stable_rows);
          EXPECT_EQ(filter, nullptr);
          deletes_->mark_deleted(3);
          return nullptr;
        }
        return inner_->get_filter(stable_rows);
      }
      CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
          const std::string &field_name) const override {
        return inner_->get_combined_vector_indexer(field_name);
      }
      arrow::Result<ForwardReadState> prepare_forward_read(
          const std::vector<std::string> &columns,
          bool with_deletion) override {
        return inner_->prepare_forward_read(columns, with_deletion);
      }
      arrow::Result<TablePtr> fetch(
          const std::vector<std::string> &columns,
          const std::vector<int> &indices) const override {
        return inner_->fetch(columns, indices);
      }
      arrow::Result<ExecBatchPtr> fetch(const std::vector<std::string> &columns,
                                        int segment_doc_id) const override {
        return inner_->fetch(columns, segment_doc_id);
      }

      size_t get_filter_calls_{0};

     private:
      Segment::Ptr inner_;
      DeleteStore::Ptr deletes_;
    };

    auto wrapped_seg =
        std::make_shared<FirstDeleteAfterPlanningSegment>(seg, deletes);
    const std::vector<float> qv = {3.0f, 0.0f};
    std::string raw_qv(qv.size() * sizeof(float), '\0');
    std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());
    SearchQuery vec_query;
    vec_query.topk_ = 10;
    vec_query.output_fields_ = std::vector<std::string>{"age"};
    vec_query.target_.field_name_ = "vec";
    vec_query.target_.set_vector(raw_qv);

    auto engine = SQLEngine::create(std::make_shared<Profiler>());
    auto vec_res = engine->execute(std::make_shared<CollectionSchema>(schema),
                                   vec_query, {wrapped_seg});
    ASSERT_TRUE(vec_res.has_value()) << vec_res.error().message();
    EXPECT_GE(wrapped_seg->get_filter_calls_, 2u);
    ASSERT_EQ(vec_res.value().size(), 9u);
    for (const auto &doc : vec_res.value()) {
      EXPECT_NE(doc->pk(), "pk_3");
    }

    // DocFilter constructed before the first delete must also observe it.
    ASSERT_TRUE(df.compute_filter().ok());
    EXPECT_TRUE(df.is_filtered(3));
    EXPECT_FALSE(df.is_filtered(2));
  }
}

TEST(PlanLifetimeTest, DeleteByFilterFetchFailureAbortsWithoutDeleting) {
  // Simulate a segment whose filter-column fetch fails: execute_doc_ids must
  // return an error rather than returning stale/null doc IDs.
  class FailingFilterFetchSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      for (const auto &c : columns) {
        if (c == "opt_age") {
          return arrow::Status::ExecutionError("opt_age fetch failed");
        }
      }
      return MockSegment::fetch(columns, indices);
    }
  };
  auto schema = std::make_shared<CollectionSchema>("del_fail_test");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "opt_age", DataType::INT32, true))
                  .ok());
  SearchQuery q;
  q.filter_ = "tag = 1 and opt_age is null";
  q.topk_ = INT32_MAX;
  q.output_fields_ = std::vector<std::string>{};
  q.include_doc_id_ = true;

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  std::vector<Segment::Ptr> segments{
      std::make_shared<FailingFilterFetchSegment>()};
  auto res = engine->execute_doc_ids(schema, q, segments);
  ASSERT_FALSE(res.has_value());
}

TEST(PlanLifetimeTest, ExplicitVectorOutputWithoutIncludeVectorReturnsError) {
  auto schema = std::make_shared<CollectionSchema>("vec_output_contract");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::SPARSE_VECTOR_FP32, false, 4,
                      std::make_shared<FlatIndexParams>(MetricType::IP)))
                  .ok());
  SearchQuery q;
  q.target_.field_name_ = "vec";
  q.target_.set_sparse_vector("[0, 1]", "[1, 1]");
  q.topk_ = 2;
  q.include_vector_ = false;
  q.output_fields_ = std::vector<std::string>{"vec"};

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  std::vector<Segment::Ptr> segments{std::make_shared<MockSegment>()};
  auto res = engine->execute(schema, q, segments);
  ASSERT_FALSE(res.has_value());
}

TEST(PlanLifetimeTest, DeleteByFilterRejectsVectorConditionWithoutDeleting) {
  ScopedTempDir tmp("native_exec_delete_vec_reject");
  ASSERT_TRUE(tmp.ok());
  const std::string path = tmp.path() + "/col";
  CollectionSchema schema("del_vec_reject");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 2, true,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  auto created =
      Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  std::vector<Doc> docs;
  for (int i = 0; i < 4; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    d.set<int32_t>("age", 20 + i);
    if (i < 3) {
      d.set<std::vector<float>>("vec", {static_cast<float>(i), 1.0f});
    }
    docs.push_back(std::move(d));
  }
  ASSERT_TRUE(col->insert(docs).has_value());

  // Both pure vector and mixed vector+scalar filters must be rejected without
  // deleting any document (including rows with null vectors).
  EXPECT_FALSE(col->delete_by_filter("vec = [0.0, 1.0]").ok());
  EXPECT_FALSE(col->delete_by_filter("vec = [0.0, 1.0] and age > 10").ok());

  auto fetched = col->fetch({"pk_0", "pk_1", "pk_2", "pk_3"});
  ASSERT_TRUE(fetched.has_value());
  ASSERT_EQ(fetched->size(), 4u);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NE(fetched->at("pk_" + std::to_string(i)), nullptr);
  }
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, NullOrShortGlobalDocIdAbortsDeleteScan) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  class BadGlobalDocIdSegment : public MockSegment {
   public:
    explicit BadGlobalDocIdSegment(bool emit_null) : emit_null_(emit_null) {}
    using MockSegment::fetch;
    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      if (columns.size() == 1 && columns[0] == GLOBAL_DOC_ID) {
        arrow::UInt64Builder b;
        const size_t n = emit_null_
                             ? indices.size()
                             : (indices.empty() ? 0 : indices.size() - 1);
        for (size_t i = 0; i < n; ++i) {
          if (emit_null_ && i == 0) {
            (void)b.AppendNull();
          } else {
            (void)b.Append(static_cast<uint64_t>(indices[i]));
          }
        }
        std::shared_ptr<arrow::Array> arr;
        (void)b.Finish(&arr);
        auto sch =
            arrow::schema({arrow::field(GLOBAL_DOC_ID, arrow::uint64())});
        return arrow::Table::Make(sch, {arr}, static_cast<int64_t>(n));
      }
      return MockSegment::fetch(columns, indices);
    }

   private:
    bool emit_null_;
  };

  auto schema = std::make_shared<CollectionSchema>("bad_doc_id");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  SearchQuery q;
  q.filter_ = "tag = 1";
  q.topk_ = INT32_MAX;
  q.output_fields_ = std::vector<std::string>{};
  q.include_doc_id_ = true;

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  for (bool emit_null : {true, false}) {
    std::vector<Segment::Ptr> segs{
        std::make_shared<BadGlobalDocIdSegment>(emit_null)};
    auto res = engine->execute_doc_ids(schema, q, segs);
    EXPECT_FALSE(res.has_value());
  }
}

TEST(PlanLifetimeTest,
     CallbackFetchErrorPropagatesFromGroupKeyReaderAndFilter) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  class FailingFetchSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      ForwardReadState st;
      st.schema = arrow::schema({arrow::field("grp", arrow::utf8())});
      st.num_rows = 10;
      return st;
    }
    arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                  const std::vector<int> &) const override {
      return arrow::Status::IOError("injected fetch failure");
    }
  };
  auto seg = std::make_shared<FailingFetchSegment>();
  auto field = std::make_shared<FieldSchema>("grp", DataType::STRING, true);
  auto reader = GroupKeyReader::Create(seg, "grp", field.get());
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->read(0), "");
  EXPECT_FALSE(reader->error().ok());

  auto qinfo = std::make_shared<QueryInfo>();
  qinfo->add_forward_filter_schema_ptr("grp", field.get());
  DocFilter df(
      seg, qinfo,
      std::make_unique<arrow::compute::Expression>(arrow::compute::equal(
          arrow::compute::field_ref("grp"), arrow::compute::literal("a"))),
      ForwardFilterMode::kPerCandidate);
  ASSERT_TRUE(df.compute_filter().ok());
  EXPECT_TRUE(df.is_filtered(0));
  EXPECT_FALSE(df.callback_error().ok());
}

TEST(PlanLifetimeTest, OutputColumnLengthAndTypeMismatchReturnsError) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  class CorruptedOutputSegment : public MockSegment {
   public:
    enum class Mode {
      kOversizedOutputCol,
      kWrongOutputColType,
      kShortDocIdCol
    };
    explicit CorruptedOutputSegment(Mode mode) : mode_(mode) {}
    using MockSegment::fetch;
    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      if (mode_ == Mode::kShortDocIdCol && columns.size() == 1 &&
          columns[0] == GLOBAL_DOC_ID) {
        arrow::UInt64Builder b;
        // Fewer elements in column than declared table num_rows (indices.size).
        for (size_t i = 0; i + 1 < indices.size(); ++i) {
          (void)b.Append(static_cast<uint64_t>(indices[i]));
        }
        std::shared_ptr<arrow::Array> arr;
        (void)b.Finish(&arr);
        auto sch =
            arrow::schema({arrow::field(GLOBAL_DOC_ID, arrow::uint64())});
        return arrow::Table::Make(sch, {arr},
                                  static_cast<int64_t>(indices.size()));
      }
      arrow::StringBuilder uid_b;
      (void)uid_b.Append("pk_0");
      std::shared_ptr<arrow::Array> uid_arr;
      (void)uid_b.Finish(&uid_arr);

      if (mode_ == Mode::kOversizedOutputCol) {
        arrow::Int32Builder age_b;
        (void)age_b.Append(10);
        (void)age_b.Append(20);  // 2 rows while table declares 1 row
        std::shared_ptr<arrow::Array> age_arr;
        (void)age_b.Finish(&age_arr);
        auto sch = arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                                  arrow::field("age", arrow::int32())});
        return arrow::Table::Make(sch, {uid_arr, age_arr}, 1);
      }
      arrow::StringBuilder wrong_b;
      (void)wrong_b.Append("not_an_int");
      std::shared_ptr<arrow::Array> wrong_arr;
      (void)wrong_b.Finish(&wrong_arr);
      auto sch = arrow::schema({arrow::field(USER_ID, arrow::utf8()),
                                arrow::field("age", arrow::utf8())});
      return arrow::Table::Make(sch, {uid_arr, wrong_arr}, 1);
    }

   private:
    Mode mode_;
  };

  auto schema = std::make_shared<CollectionSchema>("corrupt_col");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, true))
                  .ok());

  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  {
    SearchQuery q;
    q.filter_ = "tag = 1";
    q.topk_ = 1;
    q.output_fields_ = std::vector<std::string>{"age"};
    for (auto mode : {CorruptedOutputSegment::Mode::kOversizedOutputCol,
                      CorruptedOutputSegment::Mode::kWrongOutputColType}) {
      std::vector<Segment::Ptr> segs{
          std::make_shared<CorruptedOutputSegment>(mode)};
      auto res = engine->execute(schema, q, segs);
      EXPECT_FALSE(res.has_value());
    }
  }
  {
    SearchQuery q;
    q.filter_ = "tag = 1";
    q.topk_ = INT32_MAX;
    q.output_fields_ = std::vector<std::string>{};
    q.include_doc_id_ = true;
    std::vector<Segment::Ptr> segs{std::make_shared<CorruptedOutputSegment>(
        CorruptedOutputSegment::Mode::kShortDocIdCol)};
    auto res = engine->execute_doc_ids(schema, q, segs);
    EXPECT_FALSE(res.has_value());
  }
}

TEST(PlanLifetimeTest, GroupKeyReaderRejectsUnsupportedBinaryType) {
  auto schema = std::make_shared<CollectionSchema>("binary_group_reject");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "bin_grp", DataType::BINARY, true))
                  .ok());

  class SingleBinaryRowSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    arrow::Result<TablePtr> fetch(const std::vector<std::string> &,
                                  const std::vector<int> &) const override {
      arrow::BinaryBuilder b;
      (void)b.Append("abc");
      std::shared_ptr<arrow::Array> arr;
      (void)b.Finish(&arr);
      auto sch = arrow::schema({arrow::field("bin_grp", arrow::binary())});
      return arrow::Table::Make(sch, {arr}, 1);
    }
  };
  auto seg = std::make_shared<SingleBinaryRowSegment>();
  auto reader =
      GroupKeyReader::Create(seg, "bin_grp", schema->get_field("bin_grp"));
  ASSERT_NE(reader, nullptr);
  EXPECT_EQ(reader->read(0), "");
  EXPECT_FALSE(reader->error().ok());
}

TEST(PlanLifetimeTest, DeleteByFilterRejectsFoldedVectorCondition) {
  ScopedTempDir tmp("native_exec_delete_folded_vec");
  ASSERT_TRUE(tmp.ok());
  const std::string path = tmp.path() + "/col";
  CollectionSchema schema("del_folded_vec");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "age", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tags", DataType::ARRAY_STRING, true))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 2, true,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  auto created =
      Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  std::vector<Doc> docs;
  for (int i = 0; i < 3; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    d.set<int32_t>("age", 20 + i);
    d.set<std::vector<std::string>>("tags", {"a"});
    d.set<std::vector<float>>("vec", {static_cast<float>(i), 1.0f});
    docs.push_back(std::move(d));
  }
  ASSERT_TRUE(col->insert(docs).has_value());

  // Constant folding eliminates `tags contain_any () and vec = ...`, leaving
  // `age > 10`. Raw AST validation must reject both forms before rewriting.
  EXPECT_FALSE(
      col->delete_by_filter("((tags contain_any ()) and vec = 1) or age > 10")
          .ok());
  EXPECT_FALSE(
      col->delete_by_filter(
             "((tags contain_any ()) and vec = [0.0, 1.0]) or age > 10")
          .ok());

  auto fetched = col->fetch({"pk_0", "pk_1", "pk_2"});
  ASSERT_TRUE(fetched.has_value());
  ASSERT_EQ(fetched->size(), 3u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NE(fetched->at("pk_" + std::to_string(i)), nullptr);
  }
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest,
     DocMaterializerBatchesLargeFallbackFetchAndPreservesOrder) {
  class BatchedFetchSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    mutable std::vector<size_t> batch_sizes;
    mutable std::vector<bool> batch_sorted;
    size_t capacity_error_threshold{0};
    size_t payload_padding_bytes{0};

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      batch_sizes.push_back(indices.size());
      batch_sorted.push_back(std::is_sorted(indices.begin(), indices.end()));
      if (capacity_error_threshold > 0 &&
          indices.size() > capacity_error_threshold) {
        return arrow::Status::CapacityError(
            "simulated 2 GiB StringBuilder capacity overflow");
      }

      arrow::FieldVector fields;
      arrow::ArrayVector arrays;
      const std::string pad(payload_padding_bytes, 'x');
      for (const auto &col : columns) {
        if (col == USER_ID) {
          arrow::StringBuilder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(b.Append("pk_" + std::to_string(row)));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field(USER_ID, arrow::utf8()));
          arrays.push_back(std::move(arr));
        } else if (col == GLOBAL_DOC_ID) {
          arrow::UInt64Builder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(
                b.Append(100000ULL + static_cast<uint64_t>(row)));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64()));
          arrays.push_back(std::move(arr));
        } else if (col == "payload") {
          arrow::StringBuilder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(b.Append("val_" + std::to_string(row) + pad));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field("payload", arrow::utf8()));
          arrays.push_back(std::move(arr));
        }
      }
      return arrow::Table::Make(arrow::schema(std::move(fields)),
                                std::move(arrays),
                                static_cast<int64_t>(indices.size()));
    }
  };

  auto payload_field =
      std::make_shared<FieldSchema>("payload", DataType::STRING, false);
  QueryInfo qinfo;
  qinfo.set_include_doc_id(true);
  qinfo.add_select_item_schema_ptr("payload", payload_field.get());

  // 1) Multi-batch fallback fetch on unsorted input: every fetch call must be
  // capped at <= 4096 rows, receive monotonically sorted row IDs, and preserve
  // the caller's exact output order.
  {
    BatchedFetchSegment seg;
    constexpr size_t kTotal = 4096 * 2 + 17;
    std::vector<int> rows(kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
      rows[i] = static_cast<int>(kTotal - 1 - i);
    }
    std::vector<Doc> docs(kTotal);
    std::vector<Doc *> doc_ptrs(kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
      doc_ptrs[i] = &docs[i];
    }

    auto st = DocMaterializer::materialize_single_segment(
        seg, qinfo, rows, nullptr, doc_ptrs.data());
    ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_EQ(seg.batch_sizes.size(), 3u);
    for (size_t sz : seg.batch_sizes) {
      EXPECT_LE(sz, 4096u);
    }
    for (bool sorted : seg.batch_sorted) {
      EXPECT_TRUE(sorted);
    }
    for (size_t i = 0; i < kTotal; ++i) {
      ASSERT_EQ(docs[i].pk(), "pk_" + std::to_string(rows[i]));
      ASSERT_EQ(docs[i].doc_id(), 100000ULL + static_cast<uint64_t>(rows[i]));
      auto val = docs[i].get<std::string>("payload");
      ASSERT_TRUE(val.has_value());
      ASSERT_EQ(*val, "val_" + std::to_string(rows[i]));
    }
  }

  // 2) CapacityError backoff + byte-budget adaptation on wide rows: recovers
  // from Arrow CapacityError by halving batch size and adapts subsequent
  // batches down to stay within the 32 MiB per-batch budget.
  {
    BatchedFetchSegment seg;
    seg.capacity_error_threshold = 64;
    seg.payload_padding_bytes = 1024 * 1024;  // 1 MiB per row
    constexpr size_t kTotal = 128;
    std::vector<int> rows(kTotal);
    std::vector<Doc> docs(kTotal);
    std::vector<Doc *> doc_ptrs(kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
      rows[i] = static_cast<int>(kTotal - 1 - i);
      doc_ptrs[i] = &docs[i];
    }

    auto st = DocMaterializer::materialize_single_segment(
        seg, qinfo, rows, nullptr, doc_ptrs.data());
    ASSERT_TRUE(st.ok()) << st.message();
    // 128 fails with CapacityError -> sorts rows before splitting, backs off
    // to 64 (64 MiB), which succeeds and adapts subsequent batches down to
    // <= 32 rows (<= 32 MiB), with every retry batch monotonically sorted.
    ASSERT_GE(seg.batch_sizes.size(), 4u);
    EXPECT_EQ(seg.batch_sizes[0], 128u);
    EXPECT_EQ(seg.batch_sizes[1], 64u);
    for (size_t i = 1; i < seg.batch_sorted.size(); ++i) {
      EXPECT_TRUE(seg.batch_sorted[i]) << "retry batch " << i << " unsorted";
    }
    for (size_t i = 2; i < seg.batch_sizes.size(); ++i) {
      EXPECT_LE(seg.batch_sizes[i], 32u);
    }
    for (size_t i = 0; i < kTotal; ++i) {
      ASSERT_EQ(docs[i].pk(), "pk_" + std::to_string(rows[i]));
      auto val = docs[i].get<std::string>("payload");
      ASSERT_TRUE(val.has_value());
      const std::string expected_prefix = "val_" + std::to_string(rows[i]);
      ASSERT_EQ(val->size(),
                expected_prefix.size() + seg.payload_padding_bytes);
      ASSERT_EQ(val->compare(0, expected_prefix.size(), expected_prefix), 0)
          << "payload prefix mismatch at index " << i;
    }
  }

  // 3) materialize_global_doc_ids also batches fallback fetch calls at <= 4096
  // rows and preserves row order.
  {
    BatchedFetchSegment seg;
    constexpr size_t kTotal = 4096 * 2 + 5;
    std::vector<int> rows(kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
      rows[i] = static_cast<int>(i);
    }
    std::vector<uint64_t> out_ids;
    auto st = DocMaterializer::materialize_global_doc_ids(seg, rows, &out_ids);
    ASSERT_TRUE(st.ok()) << st.message();
    ASSERT_EQ(seg.batch_sizes.size(), 3u);
    for (size_t sz : seg.batch_sizes) {
      EXPECT_LE(sz, 4096u);
    }
    ASSERT_EQ(out_ids.size(), kTotal);
    for (size_t i = 0; i < kTotal; ++i) {
      ASSERT_EQ(out_ids[i], 100000ULL + static_cast<uint64_t>(rows[i]));
    }
  }
}

TEST(PlanLifetimeTest, ZeroHitFilterReusesEmptyBfCandidates) {
  ScopedTempDir dir("zero_hit_empty_bf_test");
  ASSERT_TRUE(dir.ok());

  CollectionSchema schema("hnsw_zero_hit_empty_bf");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "score_val", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<HnswIndexParams>(MetricType::L2)))
                  .ok());

  auto col_res = Collection::CreateAndOpen(dir.path() + "/col", schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
  auto col = col_res.value();

  std::vector<Doc> docs;
  for (int i = 0; i < 8; ++i) {
    Doc d;
    d.set_pk("doc_" + std::to_string(i));
    d.set<int32_t>("tag", 1);
    d.set<int32_t>("score_val", i);
    d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.0f, 0.0f, 0.0f});
    docs.push_back(std::move(d));
  }
  auto ins = col->insert(docs);
  ASSERT_TRUE(ins.has_value());
  ASSERT_TRUE(col->flush().ok());
  ASSERT_TRUE(col->optimize().ok());

  const std::vector<float> qvec{0.0f, 0.0f, 0.0f, 0.0f};
  const std::string raw_qvec(reinterpret_cast<const char *>(qvec.data()),
                             qvec.size() * sizeof(float));

  // Passing base QueryParams(IndexType::HNSW) still fails on matching queries.
  {
    SearchQuery q;
    q.topk_ = 4;
    q.filter_ = "tag = 1";
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qvec);
    q.target_.query_params_ = std::make_shared<QueryParams>(IndexType::HNSW);
    auto res = col->query(q);
    EXPECT_FALSE(res.has_value());
  }

  // Zero-hit inverted, pure-forward, and hybrid filters all short-circuit via
  // empty BF candidates and return an empty result cleanly.
  for (const char *filter :
       {"tag = 999", "score_val = 999", "tag = 1 and score_val = 999"}) {
    SCOPED_TRACE(filter);
    SearchQuery valid_q;
    valid_q.topk_ = 4;
    valid_q.filter_ = filter;
    valid_q.target_.field_name_ = "vec";
    valid_q.target_.set_vector(raw_qvec);
    valid_q.target_.query_params_ = std::make_shared<HnswQueryParams>(32);
    auto valid_res = col->query(valid_q);
    ASSERT_TRUE(valid_res.has_value()) << valid_res.error().message();
    EXPECT_TRUE(valid_res.value().empty());
  }

  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, DocFilterBfFallbackBacksOffOnArrowCapacityError) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  class WideBfInvertIndexer : public InvertedColumnIndexer {
   public:
    explicit WideBfInvertIndexer(size_t count)
        : InvertedColumnIndexer(ctx_), count_(count) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *bm = roaring_bitmap_create();
      for (size_t i = 0; i < count_; ++i) {
        roaring_bitmap_add(bm, static_cast<uint32_t>(i));
      }
      return std::make_shared<InvertedSearchResult>(bm);
    }

   private:
    RocksdbContext ctx_;
    size_t count_;
  };

  class WideBfFallbackSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    explicit WideBfFallbackSegment(size_t count)
        : count_(count), inv_(std::make_shared<WideBfInvertIndexer>(count)) {}

    mutable std::vector<size_t> batch_sizes;
    size_t capacity_error_threshold{32};
    size_t payload_padding_bytes{1024 * 1024};

    const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return count_;
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "tag" ? inv_ : nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      ForwardReadState st;
      st.schema = arrow::schema({arrow::field("payload", arrow::utf8())});
      st.num_rows = count_;
      return st;
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      batch_sizes.push_back(indices.size());
      if (indices.size() > capacity_error_threshold) {
        return arrow::Status::CapacityError(
            "simulated 2 GiB StringBuilder capacity overflow in BF filter");
      }
      arrow::StringBuilder b;
      const std::string pad(payload_padding_bytes, 'x');
      for (int row : indices) {
        const std::string prefix =
            (row % 2 == 0 ? "a_" : "z_") + std::to_string(row) + "_";
        ARROW_RETURN_NOT_OK(b.Append(prefix + pad));
      }
      std::shared_ptr<arrow::Array> arr;
      ARROW_RETURN_NOT_OK(b.Finish(&arr));
      return arrow::Table::Make(
          arrow::schema({arrow::field("payload", arrow::utf8())}),
          {std::move(arr)}, static_cast<int64_t>(indices.size()));
    }

   private:
    size_t count_;
    InvertedColumnIndexer::Ptr inv_;
  };

  constexpr size_t kTotal = 128;
  auto seg = std::make_shared<WideBfFallbackSegment>(kTotal);
  auto payload_field =
      std::make_shared<FieldSchema>("payload", DataType::STRING, false);
  auto qinfo = std::make_shared<QueryInfo>();
  auto inv_cond = std::make_shared<QueryRelNode>();
  inv_cond->set_op(QueryNodeOp::Q_EQ);
  auto lhs = std::make_shared<QueryIDNode>("tag");
  lhs->set_op(QueryNodeOp::Q_ID);
  auto rhs = std::make_shared<QueryConstantNode>("1");
  rhs->set_op(QueryNodeOp::Q_INT_VALUE);
  inv_cond->set_left(lhs);
  inv_cond->set_right(rhs);
  qinfo->set_invert_cond(inv_cond);
  qinfo->add_forward_filter_schema_ptr("payload", payload_field.get());

  DocFilter df(
      seg, qinfo,
      std::make_unique<arrow::compute::Expression>(arrow::compute::less(
          arrow::compute::field_ref("payload"), arrow::compute::literal("m"))),
      ForwardFilterMode::kPrecomputed);
  auto st = df.compute_filter(/*bf_ratio=*/1.0f);
  ASSERT_TRUE(st.ok()) << st.message();
  // 128 -> 64 fail with CapacityError; 32 succeeds and remaining batches stay
  // <= 32 rows.
  ASSERT_GE(seg->batch_sizes.size(), 6u);
  EXPECT_EQ(seg->batch_sizes[0], 128u);
  EXPECT_EQ(seg->batch_sizes[1], 64u);
  for (size_t i = 2; i < seg->batch_sizes.size(); ++i) {
    EXPECT_LE(seg->batch_sizes[i], 32u);
  }
  auto keys = df.get_bf_by_keys_and_update(1.0f);
  ASSERT_TRUE(keys.has_value());
  ASSERT_EQ(keys->size(), kTotal / 2);
  for (size_t i = 0; i < keys->size(); ++i) {
    EXPECT_EQ((*keys)[i], i * 2);
  }
}

TEST(PlanLifetimeTest, HybridInvertedForwardFilterToleratesConcurrentInsert) {
  ScopedTempDir tmp("hybrid_filter_concurrent_insert");
  ASSERT_TRUE(tmp.ok());

  CollectionSchema schema("hybrid_filter_concurrent_insert");
  schema.set_max_doc_count_per_segment(10000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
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
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());

  auto col_res = Collection::CreateAndOpen(tmp.path() + "/col", schema,
                                           CollectionOptions{false, true});
  ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
  auto col = col_res.value();

  auto make_doc = [](int id) {
    Doc d;
    d.set_pk("pk_" + std::to_string(id));
    d.set<int32_t>("tag", 1);
    d.set<int32_t>("age", id);
    d.set<std::string>("content", "common alpha");
    d.set<std::vector<float>>("vec", {static_cast<float>(id), 0.f, 0.f, 0.f});
    return d;
  };

  // Seed 120 docs with tag=1 so `tag = 1` matches 100% (well above BF ratio),
  // forcing the hybrid inverted + precomputed forward bitmap path.
  std::vector<Doc> seed;
  seed.reserve(120);
  for (int i = 0; i < 120; ++i) {
    seed.push_back(make_doc(i));
  }
  auto ins = col->insert(seed);
  ASSERT_TRUE(ins.has_value()) << ins.error().message();

  const std::vector<float> qv = {150.f, 0.f, 0.f, 0.f};
  const std::string raw_qv(reinterpret_cast<const char *>(qv.data()),
                           qv.size() * sizeof(float));

  std::atomic<bool> stop{false};
  std::atomic<int> ready{0};
  std::atomic<int> query_errors{0};
  std::atomic<int> bad_results{0};
  std::atomic<int> completed{0};

  std::vector<std::thread> readers;
  auto join_readers = ailego::ScopeGuard::Make([&]() {
    stop.store(true, std::memory_order_release);
    for (auto &th : readers) {
      if (th.joinable()) th.join();
    }
  });

  for (int t = 0; t < 2; ++t) {
    readers.emplace_back([&, t]() {
      SearchQuery q;
      q.topk_ = 10;
      q.filter_ = "tag = 1 and age > 10";
      q.output_fields_ = std::vector<std::string>{"tag", "age"};
      if (t == 0) {
        q.target_.field_name_ = "vec";
        q.target_.set_vector(raw_qv);
      } else {
        q.target_.field_name_ = "content";
        q.target_.clause_ = FtsClause{"common", ""};
      }
      bool signaled = false;
      while (!stop.load(std::memory_order_acquire)) {
        auto r = col->query(q);
        if (!r.has_value()) {
          query_errors.fetch_add(1, std::memory_order_relaxed);
        } else {
          if (r->empty()) {
            bad_results.fetch_add(1, std::memory_order_relaxed);
          } else {
            for (const auto &doc : *r) {
              if (!doc || doc->get<int32_t>("tag").value_or(-1) != 1 ||
                  doc->get<int32_t>("age").value_or(-1) <= 10) {
                bad_results.fetch_add(1, std::memory_order_relaxed);
                break;
              }
            }
          }
          completed.fetch_add(1, std::memory_order_relaxed);
        }
        if (!signaled) {
          signaled = true;
          ready.fetch_add(1, std::memory_order_release);
        }
      }
    });
  }

  while (ready.load(std::memory_order_acquire) < 2) {
    std::this_thread::yield();
  }

  // Concurrently insert rows while hybrid inverted+forward queries run.
  for (int i = 120; i < 280; ++i) {
    std::vector<Doc> batch;
    batch.push_back(make_doc(i));
    auto res = col->insert(batch);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_TRUE((*res)[0].ok()) << (*res)[0].message();
  }

  stop.store(true, std::memory_order_release);
  for (auto &th : readers) {
    th.join();
  }

  EXPECT_EQ(query_errors.load(), 0);
  EXPECT_EQ(bad_results.load(), 0);
  EXPECT_GT(completed.load(), 0);
  ASSERT_TRUE(col->close().ok());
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

TEST(PlanLifetimeTest, NativeFtsRecallPreservesDeletionFilterAndStatus) {
  class ProbeSegment final : public MockSegment {
   public:
    explicit ProbeSegment(bool initially_deleted)
        : has_deletions_(initially_deleted) {}

    const IndexFilter::Ptr get_filter(bool stable_rows = false) override {
      EXPECT_TRUE(stable_rows);
      if (!has_deletions_) {
        // Exercise the execution-time recheck after an unfiltered plan.
        has_deletions_ = true;
        return nullptr;
      }
      return std::make_shared<NullScanSegment::DummyFilter>();
    }

    Result<std::vector<fts::FtsResult>> fts_search(
        const std::string &, const fts::FtsAstNode &,
        const fts::FtsQueryParams &params) override {
      EXPECT_TRUE(params.budget_checked);
      EXPECT_NE(nullptr, params.filter);
      EXPECT_TRUE(params.bitmap_filter);
      return tl::make_unexpected(Status::NotSupported("injected FTS error"));
    }

   private:
    bool has_deletions_;
  };

  auto schema = std::make_shared<CollectionSchema>("fts_recall");
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>("whitespace")))
                  .ok());
  auto engine = SQLEngine::create(std::make_shared<Profiler>());
  SearchQuery q;
  q.topk_ = 5;
  q.target_.field_name_ = "content";
  q.target_.clause_ = FtsClause{"alpha", ""};
  for (bool initially_deleted : {true, false}) {
    SCOPED_TRACE(initially_deleted);
    auto seg = std::make_shared<ProbeSegment>(initially_deleted);
    auto result = engine->execute(schema, q, {seg});
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(StatusCode::NOT_SUPPORTED, result.error().code());
    EXPECT_EQ("injected FTS error", result.error().message());
  }
}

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

  // 2. Scalar execute_doc_ids: null scan() also fails cleanly without crashing.
  {
    auto seg = std::make_shared<NullScanSegment>();
    SearchQuery q;
    q.topk_ = 5;
    q.output_fields_ = std::vector<std::string>{};
    q.include_doc_id_ = true;
    auto res = engine->execute_doc_ids(schema, q, {seg});
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::INTERNAL_ERROR);
    EXPECT_EQ(seg->scan_calls, 1);
  }

  // 2b. Native single-pass forward scan observes a concurrent first delete
  // without issuing a redundant second scan().
  {
    auto scan_schema = std::make_shared<CollectionSchema>("single_pass_scan");
    ASSERT_TRUE(scan_schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "age", DataType::INT64, false))
                    .ok());
    auto seg = std::make_shared<NullScanSegment>();
    seg->fail_on_second_scan_only = true;
    SearchQuery q;
    q.topk_ = 5;
    q.output_fields_ = std::vector<std::string>{"age"};
    auto res = engine->execute(scan_schema, q, {seg});
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_EQ(seg->scan_calls, 1);
    EXPECT_GE(seg->filter_calls, 2);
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

TEST(PlanLifetimeTest, BfUncompilableForwardExprBatchedOverForwardReadView) {
  ScopedTempDir tmp("bf_uncompilable_fwd_view");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto hnsw_params = std::make_shared<HnswIndexParams>(MetricType::L2, 8, 32);
  CollectionSchema schema(
      "bf_uncompilable",
      {
          std::make_shared<FieldSchema>("inv_bucket", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, false),
          std::make_shared<FieldSchema>("text", DataType::STRING, false),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32, 4, false,
                                        hnsw_params),
      });
  schema.set_max_doc_count_per_segment(10000);

  constexpr int kNumDocs = 600;
  {
    auto created = Collection::CreateAndOpen(
        col_path, schema, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    // Insert in small batches so sealed IPC spans multiple chunks.
    std::vector<Doc> batch;
    for (int i = 0; i < kNumDocs; ++i) {
      Doc d;
      d.set_pk("p" + std::to_string(i));
      d.set<int32_t>("inv_bucket", i % 100);
      d.set<std::vector<int32_t>>("tags", {i % 10, (i * 3 + 1) % 10});
      d.set<std::string>("text", "item_" + std::to_string(i % 100) + "_end");
      d.set<std::vector<float>>(
          "vec",
          {static_cast<float>(i % 17), static_cast<float>(i / 17), 0.1f, 0.2f});
      batch.push_back(std::move(d));
      const bool should_flush = ((i + 1) % 200 == 0);
      if (batch.size() == 64 || should_flush || i + 1 == kNumDocs) {
        auto ins = col->insert(batch);
        ASSERT_TRUE(ins.has_value()) << ins.error().message();
        batch.clear();
        if (should_flush) {
          ASSERT_TRUE(col->flush().ok());
        }
      }
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto opened = Collection::Open(col_path, CollectionOptions{true, true});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = opened.value();

  const std::vector<float> qvec{0.f, 0.f, 0.1f, 0.2f};
  std::string raw_qvec(qvec.size() * sizeof(float), '\0');
  std::memcpy(raw_qvec.data(), qvec.data(), raw_qvec.size());

  auto run_vec = [&](const std::string &filter) {
    SearchQuery q;
    q.topk_ = 100;
    q.filter_ = filter;
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qvec);
    q.target_.query_params_ = std::make_shared<HnswQueryParams>(64);
    q.output_fields_ = std::vector<std::string>{"inv_bucket"};
    return col->query(q);
  };

  // inv_bucket < 10 -> 60 candidates (10% <= BF threshold, > 16 -> batched
  // ForwardReadView Take path across multiple chunks).
  {
    auto res = run_vec("inv_bucket < 10 and tags contain_any (1, 2)");
    ASSERT_TRUE(res.has_value()) << res.error().message();
    std::unordered_set<std::string> got, expected;
    for (const auto &doc : *res) got.insert(doc->pk());
    for (int i = 0; i < kNumDocs; ++i) {
      int t0 = i % 10;
      int t1 = (i * 3 + 1) % 10;
      if ((i % 100) < 10 && (t0 == 1 || t0 == 2 || t1 == 1 || t1 == 2)) {
        expected.insert("p" + std::to_string(i));
      }
    }
    EXPECT_GT(expected.size(), 16u);
    EXPECT_EQ(got, expected);
  }
  {
    auto res = run_vec("inv_bucket < 10 and text like 'item___end'");
    ASSERT_TRUE(res.has_value()) << res.error().message();
    std::unordered_set<std::string> got, expected;
    for (const auto &doc : *res) got.insert(doc->pk());
    for (int i = 0; i < kNumDocs; ++i) {
      if ((i % 100) < 10) {
        expected.insert("p" + std::to_string(i));
      }
    }
    EXPECT_EQ(got.size(), 60u);
    EXPECT_EQ(got, expected);
  }
  // inv_bucket = 1 -> 6 candidates (<= 16 -> small BF scalar path).
  {
    auto res = run_vec("inv_bucket = 1 and tags contain_any (1)");
    ASSERT_TRUE(res.has_value()) << res.error().message();
    std::unordered_set<std::string> got, expected;
    for (const auto &doc : *res) got.insert(doc->pk());
    for (int i = 0; i < kNumDocs; ++i) {
      if ((i % 100) == 1) expected.insert("p" + std::to_string(i));
    }
    EXPECT_EQ(got.size(), 6u);
    EXPECT_EQ(got, expected);
  }

  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, HybridInvPlusForwardLazyDualCheckAndEmptyIntersection) {
  ScopedTempDir tmp("hybrid_lazy_dual_check");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto fts_params = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"lowercase"}, "");
  auto hnsw_params = std::make_shared<HnswIndexParams>(MetricType::L2, 8, 32);
  CollectionSchema schema(
      "hybrid_lazy",
      {
          std::make_shared<FieldSchema>("inv_bucket", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("fwd_val", DataType::INT32, false),
          std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                        fts_params),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32, 4, false,
                                        hnsw_params),
      });
  schema.set_max_doc_count_per_segment(10000);

  constexpr int kNumDocs = 400;
  {
    auto created = Collection::CreateAndOpen(
        col_path, schema, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs;
    for (int i = 0; i < kNumDocs; ++i) {
      Doc d;
      d.set_pk("p" + std::to_string(i));
      d.set<int32_t>("inv_bucket", i % 100);
      d.set<int32_t>("fwd_val", (i % 100) < 30 ? 10 : 50);
      d.set<std::string>("content", (i % 4 == 0) ? "rarehit doc" : "common");
      d.set<std::vector<float>>(
          "vec",
          {static_cast<float>(i % 19), static_cast<float>(i / 19), 0.5f, 0.1f});
      docs.push_back(std::move(d));
    }
    auto ins = col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto opened = Collection::Open(col_path, CollectionOptions{true, true});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = opened.value();

  const std::vector<float> qvec{0.f, 0.f, 0.5f, 0.1f};
  std::string raw_qvec(qvec.size() * sizeof(float), '\0');
  std::memcpy(raw_qvec.data(), qvec.data(), raw_qvec.size());

  // 30% inv (> 10% BF) + high forward selectivity: every returned doc must
  // satisfy both predicates via lazy dual-check.
  {
    SearchQuery q;
    q.topk_ = 20;
    q.filter_ = "inv_bucket < 30 and fwd_val < 20";
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qvec);
    q.target_.query_params_ = std::make_shared<HnswQueryParams>(64);
    q.output_fields_ = std::vector<std::string>{"inv_bucket", "fwd_val"};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 20u);
    for (const auto &doc : *res) {
      EXPECT_LT(doc->get<int32_t>("inv_bucket").value(), 30);
      EXPECT_LT(doc->get<int32_t>("fwd_val").value(), 20);
    }
  }
  // Disjoint non-empty inv (30%) and non-empty fwd (70%): intersection is
  // empty and must return 0 docs cleanly for both HNSW and FTS.
  {
    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "inv_bucket < 30 and fwd_val >= 50";
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qvec);
    q.target_.query_params_ = std::make_shared<HnswQueryParams>(64);
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
  }
  {
    SearchQuery q;
    q.topk_ = 10;
    q.filter_ = "inv_bucket < 30 and fwd_val >= 50";
    q.target_.field_name_ = "content";
    q.target_.clause_ = FtsClause{"rarehit", ""};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
  }

  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, SmallTopkForwardScanProbeBoundaryNoSkipOrDuplicate) {
  ScopedTempDir tmp("small_topk_probe_boundary");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  CollectionSchema schema(
      "probe_boundary",
      {
          std::make_shared<FieldSchema>("special", DataType::INT32, false),
          std::make_shared<FieldSchema>("row_num", DataType::INT32, false),
      });
  schema.set_max_doc_count_per_segment(50000);

  constexpr int kNumDocs = 12000;
  const std::unordered_set<int> kHitRows{100, 8191, 8192, 8193, 11999};
  {
    auto created = Collection::CreateAndOpen(
        col_path, schema, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> batch;
    batch.reserve(1024);
    for (int i = 0; i < kNumDocs; ++i) {
      Doc d;
      d.set_pk("p" + std::to_string(i));
      d.set<int32_t>("special", kHitRows.count(i) ? 1 : 0);
      d.set<int32_t>("row_num", i);
      batch.push_back(std::move(d));
      if (batch.size() == 1024 || i + 1 == kNumDocs) {
        auto ins = col->insert(batch);
        ASSERT_TRUE(ins.has_value()) << ins.error().message();
        batch.clear();
      }
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto query_rows = [&](const Collection::Ptr &col, int topk) {
    SearchQuery q;
    q.topk_ = topk;
    q.filter_ = "special = 1";
    q.output_fields_ = std::vector<std::string>{"row_num"};
    auto res = col->query(q);
    EXPECT_TRUE(res.has_value())
        << (res.has_value() ? "" : res.error().message());
    std::vector<int32_t> out;
    if (res.has_value()) {
      for (const auto &doc : *res) {
        out.push_back(doc->get<int32_t>("row_num").value());
      }
    }
    return out;
  };

  {
    auto opened = Collection::Open(col_path, CollectionOptions{true, true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    // Crosses the 8192-row row_interpreter -> Arrow Compute SIMD switch.
    EXPECT_EQ(query_rows(col, 10),
              (std::vector<int32_t>{100, 8191, 8192, 8193, 11999}));
    EXPECT_EQ(query_rows(col, 3), (std::vector<int32_t>{100, 8191, 8192}));
    EXPECT_EQ(query_rows(col, 2), (std::vector<int32_t>{100, 8191}));
    ASSERT_TRUE(col->close().ok());
  }

  // Delete the exact boundary row 8191 and re-verify with live deletion active.
  {
    auto opened = Collection::Open(
        col_path, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    auto del = col->delete_({"p8191"});
    ASSERT_TRUE(del.has_value()) << del.error().message();
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
  }
  {
    auto opened = Collection::Open(col_path, CollectionOptions{true, true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    EXPECT_EQ(query_rows(col, 10),
              (std::vector<int32_t>{100, 8192, 8193, 11999}));
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest,
     ParallelMultiSegmentScalarScanPreservesLifoOrderAndDeleteByFilter) {
  ScopedTempDir tmp("parallel_multiseg_scalar_lifo");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  // 4 segments x 17,000 rows = 68,000 rows (>= 65,536 parallel threshold).
  constexpr int kSegDocs = 17000;
  constexpr int kNumSegs = 4;
  constexpr int kTotalDocs = kSegDocs * kNumSegs;

  CollectionSchema schema(
      "parallel_ms",
      {
          std::make_shared<FieldSchema>("id", DataType::INT32, false),
          std::make_shared<FieldSchema>("tag", DataType::INT32, false),
      });
  schema.set_max_doc_count_per_segment(kSegDocs);

  // Place markers across segments:
  //   tag == 10 (Case A: 0 hits in newest seg 3; hits in seg 2, 1, 0)
  //   tag == 20 (Case B: 2 partial hits in newest seg 3; hits in seg 2, 1)
  //   tag == 30 (Case C: 1 hit in each of the 4 segments for delete_by_filter)
  const std::unordered_set<int> kTag10{
      0 * kSegDocs + 5, 0 * kSegDocs + 9,                    // seg 0
      1 * kSegDocs + 2, 1 * kSegDocs + 4, 1 * kSegDocs + 8,  // seg 1
      2 * kSegDocs + 3, 2 * kSegDocs + 7,                    // seg 2
  };
  const std::unordered_set<int> kTag20{
      1 * kSegDocs + 10, 1 * kSegDocs + 20,  // seg 1
      2 * kSegDocs + 10, 2 * kSegDocs + 20,  // seg 2
      3 * kSegDocs + 10, 3 * kSegDocs + 20,  // seg 3 (newest)
  };
  const std::unordered_set<int> kTag30{
      0 * kSegDocs + 50,
      1 * kSegDocs + 50,
      2 * kSegDocs + 50,
      3 * kSegDocs + 50,
  };

  {
    auto created = Collection::CreateAndOpen(
        col_path, schema, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> batch;
    batch.reserve(1024);
    for (int i = 0; i < kTotalDocs; ++i) {
      Doc d;
      d.set_pk("p" + std::to_string(i));
      d.set<int32_t>("id", i);
      int32_t tag = 0;
      if (kTag10.count(i)) {
        tag = 10;
      } else if (kTag20.count(i)) {
        tag = 20;
      } else if (kTag30.count(i)) {
        tag = 30;
      }
      d.set<int32_t>("tag", tag);
      batch.push_back(std::move(d));
      if (batch.size() == 1024 || i + 1 == kTotalDocs) {
        auto ins = col->insert(batch);
        ASSERT_TRUE(ins.has_value()) << ins.error().message();
        batch.clear();
      }
    }
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
  }

  auto query_ids = [&](const Collection::Ptr &col, const std::string &filter,
                       int topk) {
    SearchQuery q;
    q.topk_ = topk;
    q.filter_ = filter;
    q.output_fields_ = std::vector<std::string>{"id"};
    auto res = col->query(q);
    EXPECT_TRUE(res.has_value())
        << (res.has_value() ? "" : res.error().message());
    std::vector<int32_t> out;
    if (res.has_value()) {
      for (const auto &doc : *res) {
        out.push_back(doc->get<int32_t>("id").value());
      }
    }
    return out;
  };

  {
    auto opened = Collection::Open(col_path, CollectionOptions{true, true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();

    // Case A: 0 hits in seg 3 -> parallel window across seg 2, 1, 0 in LIFO
    // order, truncated cleanly to topk=5.
    EXPECT_EQ(query_ids(col, "tag = 10", 5),
              (std::vector<int32_t>{2 * kSegDocs + 3, 2 * kSegDocs + 7,
                                    1 * kSegDocs + 2, 1 * kSegDocs + 4,
                                    1 * kSegDocs + 8}));
    // Case B: partial hits in seg 3 -> parallel window across seg 2, 1, 0 in
    // LIFO order, truncated cleanly to topk=5.
    EXPECT_EQ(query_ids(col, "tag = 20", 5),
              (std::vector<int32_t>{3 * kSegDocs + 10, 3 * kSegDocs + 20,
                                    2 * kSegDocs + 10, 2 * kSegDocs + 20,
                                    1 * kSegDocs + 10}));
    ASSERT_TRUE(col->close().ok());
  }

  // Case C: parallel delete_by_filter deletes all 4 matching docs across all 4
  // segments.
  {
    auto opened = Collection::Open(
        col_path, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();
    ASSERT_TRUE(col->delete_by_filter("tag = 30").ok());
    EXPECT_TRUE(query_ids(col, "tag = 30", 10).empty());
    auto st = col->stats();
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->doc_count, static_cast<uint64_t>(kTotalDocs - 4));
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest,
     ParallelScalarScanDefersMaterializationAndMatchesSerialErrors) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  enum class SecondBatchFailure { kNone, kStatusError, kThrowException };

  class FailAfterFirstBatchReader : public arrow::RecordBatchReader {
   public:
    FailAfterFirstBatchReader(std::shared_ptr<arrow::Schema> schema,
                              std::shared_ptr<arrow::RecordBatch> first_batch,
                              SecondBatchFailure fail_mode)
        : schema_(std::move(schema)),
          first_batch_(std::move(first_batch)),
          fail_mode_(fail_mode) {}

    std::shared_ptr<arrow::Schema> schema() const override {
      return schema_;
    }

    arrow::Status ReadNext(std::shared_ptr<arrow::RecordBatch> *out) override {
      if (step_ == 0) {
        ++step_;
        *out = first_batch_;
        return arrow::Status::OK();
      }
      if (step_ == 1 && fail_mode_ != SecondBatchFailure::kNone) {
        ++step_;
        if (fail_mode_ == SecondBatchFailure::kThrowException) {
          throw std::runtime_error("simulated batch-2 exception");
        }
        return arrow::Status::IOError("simulated batch-2 read failure");
      }
      *out = nullptr;
      return arrow::Status::OK();
    }

   private:
    std::shared_ptr<arrow::Schema> schema_;
    std::shared_ptr<arrow::RecordBatch> first_batch_;
    SecondBatchFailure fail_mode_;
    int step_{0};
  };

  class ParallelTestSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    ParallelTestSegment(std::string prefix, size_t total_rows,
                        std::vector<int> match_rows,
                        SecondBatchFailure fail_mode, uint64_t gid_base = 0)
        : prefix_(std::move(prefix)),
          total_rows_(total_rows),
          match_rows_(match_rows.begin(), match_rows.end()),
          fail_mode_(fail_mode),
          gid_base_(gid_base) {}

    mutable std::atomic<int> fetch_calls{0};
    mutable std::atomic<size_t> fetched_rows{0};

    const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return total_rows_;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      return arrow::Status::NotImplemented("non-view segment");
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      // Batch 1 covers the first 64 rows (containing all configured
      // match_rows). Honor every requested column so single-threaded serial
      // fallback (`run_single_pass_forward_scan`) works identically to
      // multi-threaded parallel mode.
      constexpr int64_t kFirstBatchRows = 64;
      arrow::FieldVector fields;
      arrow::ArrayVector arrays;
      for (const auto &col : columns) {
        if (col == USER_ID) {
          arrow::StringBuilder b;
          for (int i = 0; i < kFirstBatchRows; ++i) {
            if (!b.Append(prefix_ + "_" + std::to_string(i)).ok()) {
              return nullptr;
            }
          }
          std::shared_ptr<arrow::Array> arr;
          if (!b.Finish(&arr).ok()) return nullptr;
          fields.push_back(arrow::field(USER_ID, arrow::utf8()));
          arrays.push_back(std::move(arr));
        } else if (col == GLOBAL_DOC_ID) {
          arrow::UInt64Builder b;
          for (int i = 0; i < kFirstBatchRows; ++i) {
            if (!b.Append(gid_base_ + static_cast<uint64_t>(i)).ok()) {
              return nullptr;
            }
          }
          std::shared_ptr<arrow::Array> arr;
          if (!b.Finish(&arr).ok()) return nullptr;
          fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64()));
          arrays.push_back(std::move(arr));
        } else if (col == "tag") {
          arrow::Int32Builder b;
          for (int i = 0; i < kFirstBatchRows; ++i) {
            if (!b.Append(match_rows_.count(i) ? 1 : 0).ok()) return nullptr;
          }
          std::shared_ptr<arrow::Array> arr;
          if (!b.Finish(&arr).ok()) return nullptr;
          fields.push_back(arrow::field("tag", arrow::int32()));
          arrays.push_back(std::move(arr));
        }
      }
      auto sch = arrow::schema(fields);
      auto batch = arrow::RecordBatch::Make(sch, kFirstBatchRows, arrays);
      return std::make_shared<FailAfterFirstBatchReader>(
          std::move(sch), std::move(batch), fail_mode_);
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      fetch_calls.fetch_add(1, std::memory_order_relaxed);
      fetched_rows.fetch_add(indices.size(), std::memory_order_relaxed);
      arrow::FieldVector fields;
      arrow::ArrayVector arrays;
      for (const auto &col : columns) {
        if (col == USER_ID) {
          arrow::StringBuilder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(b.Append(prefix_ + "_" + std::to_string(row)));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field(USER_ID, arrow::utf8()));
          arrays.push_back(std::move(arr));
        } else if (col == GLOBAL_DOC_ID) {
          arrow::UInt64Builder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(
                b.Append(gid_base_ + static_cast<uint64_t>(row)));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field(GLOBAL_DOC_ID, arrow::uint64()));
          arrays.push_back(std::move(arr));
        } else if (col == "tag") {
          arrow::Int32Builder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(b.Append(match_rows_.count(row) ? 1 : 0));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          fields.push_back(arrow::field("tag", arrow::int32()));
          arrays.push_back(std::move(arr));
        }
      }
      return arrow::Table::Make(arrow::schema(fields), arrays,
                                static_cast<int64_t>(indices.size()));
    }

   private:
    std::string prefix_;
    size_t total_rows_;
    std::unordered_set<int> match_rows_;
    SecondBatchFailure fail_mode_;
    uint64_t gid_base_;
  };

  auto schema = std::make_shared<CollectionSchema>(
      "parallel_defer_and_err",
      std::vector<FieldSchema::Ptr>{
          std::make_shared<FieldSchema>("tag", DataType::INT32, false)});

  auto make_qinfo = [&](size_t topk) {
    auto qinfo = std::make_shared<QueryInfo>();
    qinfo->set_query_topn(topk);
    qinfo->add_select_item_schema_ptr("tag", schema->get_field("tag"));
    qinfo->add_forward_filter_schema_ptr("tag", schema->get_field("tag"));
    auto cond = std::make_shared<QueryRelNode>();
    cond->set_op(QueryNodeOp::Q_EQ);
    auto lhs = std::make_shared<QueryIDNode>("tag");
    lhs->set_op(QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<QueryConstantNode>("1");
    rhs->set_op(QueryNodeOp::Q_INT_VALUE);
    cond->set_left(lhs);
    cond->set_right(rhs);
    qinfo->set_filter_cond(cond);
    return qinfo;
  };

  const bool has_parallel_pool =
      GlobalResource::Instance().query_thread_pool() != nullptr &&
      GlobalResource::Instance().query_thread_pool()->count() > 1;

  // Test both parallel-threshold (25,000 rows/seg = 75,000 >= 65,536) and
  // forced-serial (1,000 rows/seg = 3,000 < 65,536) regimes for BOTH Status
  // errors and thrown C++ exceptions after partial batch-1 hits.
  for (size_t seg_rows : {size_t{25000}, size_t{1000}}) {
    const bool expect_parallel = (seg_rows * 3 >= 65536) && has_parallel_pool;
    for (auto fail_mode : {SecondBatchFailure::kStatusError,
                           SecondBatchFailure::kThrowException}) {
      SCOPED_TRACE(seg_rows);
      auto seg0 = std::make_shared<ParallelTestSegment>(
          "s0", seg_rows, std::vector<int>{5}, fail_mode);
      auto seg1 = std::make_shared<ParallelTestSegment>(
          "s1", seg_rows, std::vector<int>{10, 20, 30, 40},
          SecondBatchFailure::kNone);
      auto seg2 = std::make_shared<ParallelTestSegment>(
          "s2", seg_rows, std::vector<int>{}, SecondBatchFailure::kNone);

      // topk = 5: seg1 supplies 4, seg0 supplies 1 from batch 1 -> exact serial
      // early-stop before batch 2, so query succeeds with 5 docs even though
      // seg0 fails/throws on batch 2.
      auto res5 = ScalarScanExecutor::execute(*schema, {seg0, seg1, seg2},
                                              make_qinfo(5));
      ASSERT_TRUE(res5.has_value()) << res5.error().message();
      ASSERT_EQ(res5->size(), 5u);
      EXPECT_EQ((*res5)[0]->pk(), "s1_10");
      EXPECT_EQ((*res5)[3]->pk(), "s1_40");
      EXPECT_EQ((*res5)[4]->pk(), "s0_5");
      if (expect_parallel) {
        EXPECT_EQ(seg0->fetched_rows.load(), 1u);
      } else {
        EXPECT_EQ(seg0->fetch_calls.load(), 0);
      }

      // topk = 6: seg1 supplies 4, seg0 needs 2 -> batch-2 Status or exception
      // must surface.
      if (fail_mode == SecondBatchFailure::kThrowException) {
        EXPECT_THROW((void)ScalarScanExecutor::execute(
                         *schema, {seg0, seg1, seg2}, make_qinfo(6)),
                     std::runtime_error);
      } else {
        auto res6 = ScalarScanExecutor::execute(*schema, {seg0, seg1, seg2},
                                                make_qinfo(6));
        EXPECT_FALSE(res6.has_value());
      }
    }
  }

  // Deferred materialization memory bound: when seg1 already satisfies topk=5,
  // seg0 must never materialize any documents (fetch_calls == 0).
  {
    auto seg0 = std::make_shared<ParallelTestSegment>(
        "s0", 25000, std::vector<int>{1, 2, 3, 4, 5, 6},
        SecondBatchFailure::kNone);
    auto seg1 = std::make_shared<ParallelTestSegment>(
        "s1", 25000, std::vector<int>{1, 2, 3, 4, 5, 6},
        SecondBatchFailure::kNone);
    auto seg2 = std::make_shared<ParallelTestSegment>(
        "s2", 25000, std::vector<int>{}, SecondBatchFailure::kNone);

    auto res =
        ScalarScanExecutor::execute(*schema, {seg0, seg1, seg2}, make_qinfo(5));
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 5u);
    if (has_parallel_pool) {
      EXPECT_EQ(seg1->fetched_rows.load(), 5u);
    }
    EXPECT_EQ(seg0->fetch_calls.load(), 0);
    EXPECT_EQ(seg0->fetched_rows.load(), 0u);
  }

  // Unbounded delete_by_filter (execute_doc_ids with topn = INT32_MAX) streams
  // global doc IDs directly in single-pass scan without accumulating full
  // local_rows or issuing redundant fetch() calls.
  {
    auto seg0 = std::make_shared<ParallelTestSegment>(
        "s0", 25000, std::vector<int>{5, 15}, SecondBatchFailure::kNone, 100);
    auto seg1 = std::make_shared<ParallelTestSegment>(
        "s1", 25000, std::vector<int>{10, 20}, SecondBatchFailure::kNone, 200);
    auto seg2 = std::make_shared<ParallelTestSegment>(
        "s2", 25000, std::vector<int>{}, SecondBatchFailure::kNone, 300);

    auto ids = ScalarScanExecutor::execute_doc_ids(
        *schema, {seg0, seg1, seg2},
        make_qinfo(static_cast<size_t>(std::numeric_limits<int32_t>::max())));
    ASSERT_TRUE(ids.has_value()) << ids.error().message();
    EXPECT_EQ(*ids, (std::vector<uint64_t>{210, 220, 105, 115}));
    EXPECT_EQ(seg0->fetch_calls.load(), 0);
    EXPECT_EQ(seg1->fetch_calls.load(), 0);
  }
}

TEST(PlanLifetimeTest, InvertArrowFallbackExponentialRampAndByteBudgetCap) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  class ManyInvertIndexer : public InvertedColumnIndexer {
   public:
    explicit ManyInvertIndexer(size_t count)
        : InvertedColumnIndexer(ctx_), count_(count) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *bm = roaring_bitmap_create();
      for (size_t i = 0; i < count_; ++i) {
        roaring_bitmap_add(bm, static_cast<uint32_t>(i));
      }
      return std::make_shared<InvertedSearchResult>(bm);
    }

   private:
    RocksdbContext ctx_;
    size_t count_;
  };

  class RecordingFallbackSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    RecordingFallbackSegment(size_t count, size_t payload_bytes)
        : count_(count),
          payload_bytes_(payload_bytes),
          inv_(std::make_shared<ManyInvertIndexer>(count)) {}

    mutable std::vector<size_t> fetch_sizes;

    const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      return count_;
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "tag" ? inv_ : nullptr;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      return arrow::Status::NotImplemented("parquet fallback");
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      fetch_sizes.push_back(indices.size());
      if (columns.size() == 1 && columns[0] == "fwd_num") {
        arrow::Int32Builder b;
        for (size_t i = 0; i < indices.size(); ++i) {
          ARROW_RETURN_NOT_OK(b.Append(0));
        }
        std::shared_ptr<arrow::Array> arr;
        ARROW_RETURN_NOT_OK(b.Finish(&arr));
        return arrow::Table::Make(
            arrow::schema({arrow::field("fwd_num", arrow::int32())}),
            {std::move(arr)}, static_cast<int64_t>(indices.size()));
      }
      arrow::StringBuilder b;
      const std::string pad(payload_bytes_, 'a');
      for (size_t i = 0; i < indices.size(); ++i) {
        ARROW_RETURN_NOT_OK(b.Append(pad));
      }
      std::shared_ptr<arrow::Array> arr;
      ARROW_RETURN_NOT_OK(b.Finish(&arr));
      return arrow::Table::Make(
          arrow::schema({arrow::field("payload", arrow::utf8())}),
          {std::move(arr)}, static_cast<int64_t>(indices.size()));
    }

   private:
    size_t count_;
    size_t payload_bytes_;
    InvertedColumnIndexer::Ptr inv_;
  };

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto schema = std::make_shared<CollectionSchema>(
      "invert_ramp_budget",
      std::vector<FieldSchema::Ptr>{
          std::make_shared<FieldSchema>("tag", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("fwd_num", DataType::INT32, false),
          std::make_shared<FieldSchema>("payload", DataType::STRING, false),
      });

  auto make_qinfo = [&](const std::string &fwd_col, QueryNodeOp op,
                        const std::string &rhs_val, QueryNodeOp val_op,
                        size_t topn = 10) {
    auto qinfo = std::make_shared<QueryInfo>();
    qinfo->set_query_topn(topn);
    qinfo->add_select_item_schema_ptr("tag", schema->get_field("tag"));
    auto inv_cond = std::make_shared<QueryRelNode>();
    inv_cond->set_op(QueryNodeOp::Q_EQ);
    auto il = std::make_shared<QueryIDNode>("tag");
    il->set_op(QueryNodeOp::Q_ID);
    auto ir = std::make_shared<QueryConstantNode>("1");
    ir->set_op(QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(il);
    inv_cond->set_right(ir);
    qinfo->set_invert_cond(inv_cond);

    qinfo->add_forward_filter_schema_ptr(fwd_col, schema->get_field(fwd_col));
    auto fwd_cond = std::make_shared<QueryRelNode>();
    fwd_cond->set_op(op);
    auto fl = std::make_shared<QueryIDNode>(fwd_col);
    fl->set_op(QueryNodeOp::Q_ID);
    auto fr = std::make_shared<QueryConstantNode>(rhs_val);
    fr->set_op(val_op);
    fwd_cond->set_left(fl);
    fwd_cond->set_right(fr);
    qinfo->set_filter_cond(fwd_cond);
    return qinfo;
  };

  // Subtest A: Narrow INT32 filter column with 0 matches ramps exponentially
  // 256 -> 512 -> 1024 -> 2048 -> 4096 -> 8192 -> 16384.
  {
    constexpr size_t kCandidates = 40000;
    auto seg = std::make_shared<RecordingFallbackSegment>(kCandidates, 0);
    auto res = ScalarScanExecutor::execute(
        *schema, {seg},
        make_qinfo("fwd_num", QueryNodeOp::Q_EQ, "999",
                   QueryNodeOp::Q_INT_VALUE));
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
    ASSERT_GE(seg->fetch_sizes.size(), 7u);
    EXPECT_EQ(seg->fetch_sizes[0], 256u);
    EXPECT_EQ(seg->fetch_sizes[1], 512u);
    EXPECT_EQ(seg->fetch_sizes[2], 1024u);
    EXPECT_EQ(seg->fetch_sizes[3], 2048u);
    EXPECT_EQ(seg->fetch_sizes[4], 4096u);
    EXPECT_EQ(seg->fetch_sizes[5], 8192u);
    EXPECT_EQ(seg->fetch_sizes[6], 16384u);
  }

  // Subtest B: Wide 128 KiB STRING filter column (~32 MiB / 128 KiB = 256
  // rows) persists its byte-budget cap across batches so exponential ramp never
  // inflates fetches toward 16384 rows (which would take 2 GiB).
  {
    constexpr size_t kCandidates = 1500;
    auto seg =
        std::make_shared<RecordingFallbackSegment>(kCandidates, 128 * 1024);
    auto res = ScalarScanExecutor::execute(
        *schema, {seg},
        make_qinfo("payload", QueryNodeOp::Q_EQ, "nomatch",
                   QueryNodeOp::Q_STRING_VALUE));
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
    ASSERT_GE(seg->fetch_sizes.size(), 5u);
    for (size_t sz : seg->fetch_sizes) {
      EXPECT_LE(sz, 256u)
          << "Expected persistent 32 MiB byte budget to cap wide-column batch";
    }
  }

  // Subtest C: Large TopK / delete_by_filter (topn = 20,000) on a wide 128 KiB
  // STRING column must cap initial batch 0 at <= 1024 rows (never 16,384) and
  // immediately adapt subsequent batches to <= 256 rows (~32 MiB budget).
  {
    constexpr size_t kCandidates = 2000;
    auto seg =
        std::make_shared<RecordingFallbackSegment>(kCandidates, 128 * 1024);
    auto res = ScalarScanExecutor::execute(
        *schema, {seg},
        make_qinfo("payload", QueryNodeOp::Q_EQ, "nomatch",
                   QueryNodeOp::Q_STRING_VALUE, /*topn=*/20000));
    ASSERT_TRUE(res.has_value()) << res.error().message();
    EXPECT_TRUE(res->empty());
    ASSERT_GE(seg->fetch_sizes.size(), 4u);
    EXPECT_LE(seg->fetch_sizes[0], 1024u);
    for (size_t i = 1; i < seg->fetch_sizes.size(); ++i) {
      EXPECT_LE(seg->fetch_sizes[i], 256u)
          << "Expected persistent 32 MiB budget after initial wide probe";
    }
  }
}

TEST(PlanLifetimeTest, RankedWorkerBadAllocReturnsResourceExhausted) {
  QueryInfo output_info;
  output_info.set_query_topn(4);

  // Single-segment inline path.
  {
    std::vector<Segment::Ptr> segments{std::make_shared<MockSegment>()};
    std::vector<NativeExecutor::RecallTask> tasks{
        []() -> Result<IndexResults::Ptr> { throw std::bad_alloc(); }};
    auto res = NativeExecutor::execute_ranked_tasks(
        std::move(tasks), segments, output_info, /*descending=*/false, nullptr);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }

  // Multi-segment bounded-window path (both inline and thread-pool dispatch).
  ailego::ThreadPool pool(2, false);
  for (ailego::ThreadPool *exec_pool :
       {static_cast<ailego::ThreadPool *>(nullptr), &pool}) {
    std::vector<Segment::Ptr> segments{std::make_shared<MockSegment>(),
                                       std::make_shared<MockSegment>()};
    std::vector<NativeExecutor::RecallTask> tasks{
        []() -> Result<IndexResults::Ptr> { throw std::bad_alloc(); },
        []() -> Result<IndexResults::Ptr> {
          return std::make_shared<MockIndexResult>(std::vector<idx_t>{0},
                                                   std::vector<float>{1.0f});
        }};
    auto res = NativeExecutor::execute_ranked_tasks(
        std::move(tasks), segments, output_info,
        /*descending=*/false, exec_pool);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }

  // Persistent OOM inside worker thread: every operator new on worker threads
  // throws std::bad_alloc. The worker catch path must perform zero heap
  // allocations so it never throws a second exception into ThreadPool::worker
  // (which would call std::terminate()).
  {
    std::vector<Segment::Ptr> segments{std::make_shared<MockSegment>(),
                                       std::make_shared<MockSegment>()};
    std::vector<NativeExecutor::RecallTask> tasks{
        []() -> Result<IndexResults::Ptr> {
          auto p = std::make_unique<int>(42);
          (void)p;
          return std::make_shared<MockIndexResult>(std::vector<idx_t>{0},
                                                   std::vector<float>{1.0f});
        },
        []() -> Result<IndexResults::Ptr> {
          auto p = std::make_unique<int>(7);
          (void)p;
          return std::make_shared<MockIndexResult>(std::vector<idx_t>{0},
                                                   std::vector<float>{1.0f});
        }};
    g_worker_alloc_exclude_tid = std::this_thread::get_id();
    g_fail_all_worker_allocs.store(true, std::memory_order_release);
    AILEGO_DEFER([&] {
      g_fail_all_worker_allocs.store(false, std::memory_order_release);
    });
    auto res = NativeExecutor::execute_ranked_tasks(
        std::move(tasks), segments, output_info, /*descending=*/false, &pool);
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  }
}

TEST(PlanLifetimeTest,
     ConcurrentInsertWithInvertQueryNeverFailsDocCountSnapshot) {
  ScopedTempDir tmp("concurrent_insert_inv_snapshot");
  ASSERT_TRUE(tmp.ok());
  const std::string col_path = tmp.path() + "/col";

  auto inv_params = std::make_shared<InvertIndexParams>(true);
  auto vec_params = std::make_shared<FlatIndexParams>(MetricType::L2);
  CollectionSchema schema(
      "concurrent_inv_snap",
      {
          std::make_shared<FieldSchema>("tag", DataType::INT32, false,
                                        inv_params),
          std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32, 4, false,
                                        vec_params),
      });
  schema.set_max_doc_count_per_segment(10000);

  auto created = Collection::CreateAndOpen(
      col_path, schema, CollectionOptions{false, true, 64 * 1024 * 1024, 0});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = created.value();

  std::atomic<bool> done{false};
  std::atomic<int> reader_errors{0};
  std::string first_error;
  std::mutex err_mtx;

  const std::vector<float> qvec{1.f, 0.f, 0.f, 0.f};
  std::string raw_qvec(qvec.size() * sizeof(float), '\0');
  std::memcpy(raw_qvec.data(), qvec.data(), raw_qvec.size());

  auto reader_fn = [&](bool with_vec) {
    while (!done.load(std::memory_order_acquire)) {
      SearchQuery q;
      q.topk_ = 16;
      q.filter_ = "tag = 1";
      q.output_fields_ = std::vector<std::string>{"tag"};
      if (with_vec) {
        q.target_.field_name_ = "vec";
        q.target_.set_vector(raw_qvec);
      }
      auto res = col->query(q);
      if (!res.has_value()) {
        if (reader_errors.fetch_add(1, std::memory_order_relaxed) == 0) {
          std::lock_guard<std::mutex> lock(err_mtx);
          first_error = res.error().message();
        }
      }
    }
  };

  std::thread t_scalar(reader_fn, false);
  std::thread t_vec(reader_fn, true);
  AILEGO_DEFER([&] {
    done.store(true, std::memory_order_release);
    if (t_scalar.joinable()) t_scalar.join();
    if (t_vec.joinable()) t_vec.join();
  });

  for (int i = 0; i < 400; ++i) {
    Doc d;
    d.set_pk("pk_" + std::to_string(i));
    d.set<int32_t>("tag", 1);
    d.set<std::vector<float>>("vec", {static_cast<float>(i), 0.f, 0.f, 0.f});
    std::vector<Doc> one;
    one.push_back(std::move(d));
    auto ins = col->insert(one);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    ASSERT_EQ(ins->size(), 1u);
    ASSERT_TRUE((*ins)[0].ok()) << (*ins)[0].message();
  }
  done.store(true, std::memory_order_release);
  t_scalar.join();
  t_vec.join();

  EXPECT_EQ(reader_errors.load(), 0) << "First query error: " << first_error;
  ASSERT_TRUE(col->close().ok());
}

TEST(PlanLifetimeTest, UnifiedDocFieldConverterVectorAndZeroSliceLists) {
  // 1. Unified dense/sparse vector conversion: legacy sets empty vectors,
  // checked leaves empty buffers unset and rejects mismatched dim/alignment.
  {
    auto dense_field =
        std::make_shared<FieldSchema>("v", DataType::VECTOR_FP32, 2, true);
    vector_column_params::VectorDataBuffer empty_dense;
    empty_dense.vector_buffer = vector_column_params::DenseVectorBuffer{""};
    Doc d_legacy, d_checked;
    ASSERT_TRUE(
        ConvertVectorDataBufferToDocField(dense_field, empty_dense, &d_legacy)
            .ok());
    EXPECT_TRUE(d_legacy.has("v"));
    EXPECT_TRUE(d_legacy.get<std::vector<float>>("v")->empty());
    ASSERT_TRUE(ConvertVectorDataBufferToDocFieldChecked(
                    *dense_field, empty_dense, &d_checked)
                    .ok());
    EXPECT_FALSE(d_checked.has("v"));

    // Wrong dimension (3 floats instead of 2) fails checked conversion.
    std::vector<float> bad_vals{1.f, 2.f, 3.f};
    vector_column_params::VectorDataBuffer bad_dense;
    bad_dense.vector_buffer = vector_column_params::DenseVectorBuffer{
        std::string(reinterpret_cast<const char *>(bad_vals.data()),
                    bad_vals.size() * sizeof(float))};
    EXPECT_EQ(ConvertVectorDataBufferToDocFieldChecked(*dense_field, bad_dense,
                                                       &d_checked)
                  .code(),
              StatusCode::INVALID_ARGUMENT);

    // Valid 2-dim dense vector succeeds on both paths.
    std::vector<float> good_vals{1.5f, -2.5f};
    vector_column_params::VectorDataBuffer good_dense;
    good_dense.vector_buffer = vector_column_params::DenseVectorBuffer{
        std::string(reinterpret_cast<const char *>(good_vals.data()),
                    good_vals.size() * sizeof(float))};
    ASSERT_TRUE(ConvertVectorDataBufferToDocFieldChecked(*dense_field,
                                                         good_dense, &d_checked)
                    .ok());
    EXPECT_EQ(*d_checked.get<std::vector<float>>("v"), good_vals);

    // Sparse vector empty vs misaligned vs valid.
    auto sparse_field = std::make_shared<FieldSchema>(
        "sv", DataType::SPARSE_VECTOR_FP32, 0, true);
    vector_column_params::VectorDataBuffer empty_sparse;
    empty_sparse.vector_buffer =
        vector_column_params::SparseVectorBuffer{"", ""};
    Doc ds_legacy, ds_checked;
    ASSERT_TRUE(ConvertVectorDataBufferToDocField(sparse_field, empty_sparse,
                                                  &ds_legacy)
                    .ok());
    EXPECT_TRUE(ds_legacy.has("sv"));
    ASSERT_TRUE(ConvertVectorDataBufferToDocFieldChecked(
                    *sparse_field, empty_sparse, &ds_checked)
                    .ok());
    EXPECT_FALSE(ds_checked.has("sv"));

    vector_column_params::VectorDataBuffer bad_sparse;
    bad_sparse.vector_buffer =
        vector_column_params::SparseVectorBuffer{"1234", "12"};
    EXPECT_EQ(ConvertVectorDataBufferToDocFieldChecked(*sparse_field,
                                                       bad_sparse, &ds_checked)
                  .code(),
              StatusCode::INVALID_ARGUMENT);
  }

  // 2. Sliced multi-chunk ListArray zero-slice conversion across all Arrow
  // converter entrypoints + single-dispatch type mismatch rejection.
  {
    auto sb = std::make_shared<arrow::StringBuilder>();
    arrow::ListBuilder lb(arrow::default_memory_pool(), sb);
    // Row 0: ["skip"], Row 1: ["a", "bb"], Row 2: NULL, Row 3: ["ccc"]
    ASSERT_TRUE(lb.Append().ok());
    ASSERT_TRUE(sb->Append("skip").ok());
    ASSERT_TRUE(lb.Append().ok());
    ASSERT_TRUE(sb->Append("a").ok());
    ASSERT_TRUE(sb->Append("bb").ok());
    ASSERT_TRUE(lb.AppendNull().ok());
    ASSERT_TRUE(lb.Append().ok());
    ASSERT_TRUE(sb->Append("ccc").ok());
    std::shared_ptr<arrow::Array> full_list;
    ASSERT_TRUE(lb.Finish(&full_list).ok());

    // Slice starting at offset 1 (length 3: ["a","bb"], NULL, ["ccc"]).
    auto sliced = full_list->Slice(1, 3);
    FieldSchema str_list_field("tags", DataType::ARRAY_STRING, true);
    FieldSchema wrong_field("tags", DataType::ARRAY_INT32, true);

    // ConvertArrowColumnToDocPtrs (checked single-dispatch).
    Doc d0, d1, d2;
    std::vector<Doc *> ptrs{&d0, &d1, &d2};
    ASSERT_TRUE(
        ConvertArrowColumnToDocPtrs(sliced.get(), str_list_field, ptrs.data())
            .ok());
    EXPECT_EQ(*d0.get<std::vector<std::string>>("tags"),
              (std::vector<std::string>{"a", "bb"}));
    EXPECT_FALSE(d1.has("tags"));
    EXPECT_EQ(*d2.get<std::vector<std::string>>("tags"),
              (std::vector<std::string>{"ccc"}));
    EXPECT_FALSE(
        ConvertArrowColumnToDocPtrs(sliced.get(), wrong_field, ptrs.data())
            .ok());

    // ConvertArrowChunkRowsToDocPtrs across 2 chunks (chunk 0 sliced, chunk 1
    // full) with out-of-bounds and type-mismatch checks.
    Doc c0, c1, c2;
    std::vector<Doc *> cptrs{&c0, &c1, &c2};
    std::vector<const arrow::Array *> chunks{sliced.get(), full_list.get()};
    std::vector<ArrowChunkLocation> locs{{0, 0}, {0, 1}, {1, 3}};
    ASSERT_TRUE(ConvertArrowChunkRowsToDocPtrs(chunks, str_list_field,
                                               locs.data(), locs.size(),
                                               cptrs.data())
                    .ok());
    EXPECT_EQ(*c0.get<std::vector<std::string>>("tags"),
              (std::vector<std::string>{"a", "bb"}));
    EXPECT_FALSE(c1.has("tags"));
    EXPECT_EQ(*c2.get<std::vector<std::string>>("tags"),
              (std::vector<std::string>{"ccc"}));
    EXPECT_FALSE(ConvertArrowChunkRowsToDocPtrs(chunks, wrong_field,
                                                locs.data(), locs.size(),
                                                cptrs.data())
                     .ok());
  }

  // 3. BufferPoolForwardStore (Parquet enable_mmap=false) fetch on ARRAY_*
  // exercises the shared ExtractTypedArraySlice path in ReadListDocField.
  {
    ScopedTempDir tmp("bp_list_slice_check");
    ASSERT_TRUE(tmp.ok());
    CollectionSchema schema(
        "bp_list",
        {
            std::make_shared<FieldSchema>("tags", DataType::ARRAY_STRING, true),
            std::make_shared<FieldSchema>("nums", DataType::ARRAY_INT32, true),
        });
    auto created = Collection::CreateAndOpen(
        tmp.path() + "/col", schema,
        CollectionOptions{/*read_only=*/false, /*enable_mmap=*/false});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();
    std::vector<Doc> docs;
    for (int i = 0; i < 4; ++i) {
      Doc d;
      d.set_pk("p" + std::to_string(i));
      d.set<std::vector<std::string>>("tags", {"t" + std::to_string(i), "x"});
      d.set<std::vector<int32_t>>("nums", {i, i * 10});
      docs.push_back(std::move(d));
    }
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->close().ok());

    auto reopened = Collection::Open(
        tmp.path() + "/col",
        CollectionOptions{/*read_only=*/true, /*enable_mmap=*/false});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto fetched = reopened.value()->fetch({"p1", "p3"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    EXPECT_EQ(*(*fetched)["p1"]->get<std::vector<std::string>>("tags"),
              (std::vector<std::string>{"t1", "x"}));
    EXPECT_EQ(*(*fetched)["p3"]->get<std::vector<int32_t>>("nums"),
              (std::vector<int32_t>{3, 30}));
    ASSERT_TRUE(reopened.value()->close().ok());
  }
}

TEST(PlanLifetimeTest,
     ScalarScanSkipsUpfrontVectorIndexerAndSnapshotOnUntouchedSegments) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  class SpyScalarSegment : public MockSegment {
   public:
    SpyScalarSegment(std::string prefix, bool has_hits, bool fail_vec_indexer)
        : prefix_(std::move(prefix)),
          has_hits_(has_hits),
          fail_vec_indexer_(fail_vec_indexer) {}

    mutable std::atomic<int> vec_indexer_calls{0};
    mutable std::atomic<int> doc_count_calls{0};

    const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
      return nullptr;
    }

    uint64_t doc_count_snapshot() const override {
      doc_count_calls.fetch_add(1, std::memory_order_relaxed);
      return 100000;
    }

    CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
        const std::string &field_name) const override {
      vec_indexer_calls.fetch_add(1, std::memory_order_relaxed);
      if (fail_vec_indexer_) {
        return nullptr;
      }
      return MockSegment::get_combined_vector_indexer(field_name);
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      return arrow::Status::NotImplemented("scan fallback");
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      constexpr int64_t kRows = 4;
      arrow::FieldVector fields;
      arrow::ArrayVector arrays;
      for (const auto &col : columns) {
        if (col == USER_ID) {
          arrow::StringBuilder b;
          for (int i = 0; i < kRows; ++i) {
            if (!b.Append(prefix_ + "_" + std::to_string(i)).ok()) {
              return nullptr;
            }
          }
          std::shared_ptr<arrow::Array> arr;
          if (!b.Finish(&arr).ok()) return nullptr;
          fields.push_back(arrow::field(USER_ID, arrow::utf8()));
          arrays.push_back(std::move(arr));
        } else if (col == "tag") {
          arrow::Int32Builder b;
          for (int i = 0; i < kRows; ++i) {
            if (!b.Append(has_hits_ ? 1 : 0).ok()) return nullptr;
          }
          std::shared_ptr<arrow::Array> arr;
          if (!b.Finish(&arr).ok()) return nullptr;
          fields.push_back(arrow::field("tag", arrow::int32()));
          arrays.push_back(std::move(arr));
        }
      }
      auto sch = arrow::schema(fields);
      auto batch = arrow::RecordBatch::Make(sch, kRows, arrays);
      auto reader = arrow::RecordBatchReader::Make({std::move(batch)}, sch);
      return reader.ok() ? reader.MoveValueUnsafe() : nullptr;
    }

   private:
    std::string prefix_;
    bool has_hits_;
    bool fail_vec_indexer_;
  };

  auto schema = std::make_shared<CollectionSchema>(
      "spy_skip_upfront",
      std::vector<FieldSchema::Ptr>{
          std::make_shared<FieldSchema>("tag", DataType::INT32, false),
          std::make_shared<FieldSchema>(
              "vec", DataType::SPARSE_VECTOR_FP32, 4, false,
              std::make_shared<FlatIndexParams>(MetricType::IP)),
      });
  auto qinfo = std::make_shared<QueryInfo>();
  qinfo->set_query_topn(2);
  qinfo->set_include_vector(true);
  qinfo->add_select_item_schema_ptr("tag", schema->get_field("tag"));
  qinfo->add_select_item_schema_ptr("vec", schema->get_field("vec"));
  qinfo->add_forward_filter_schema_ptr("tag", schema->get_field("tag"));
  auto cond = std::make_shared<QueryRelNode>();
  cond->set_op(QueryNodeOp::Q_EQ);
  auto lhs = std::make_shared<QueryIDNode>("tag");
  lhs->set_op(QueryNodeOp::Q_ID);
  auto rhs = std::make_shared<QueryConstantNode>("1");
  rhs->set_op(QueryNodeOp::Q_INT_VALUE);
  cond->set_left(lhs);
  cond->set_right(rhs);
  qinfo->set_filter_cond(cond);

  // seg1 (newest) satisfies topn=2 on its own; seg0 (older) has a missing
  // vector indexer and must never be probed for vector indexers or doc_count.
  auto seg0 = std::make_shared<SpyScalarSegment>("s0", false, true);
  auto seg1 = std::make_shared<SpyScalarSegment>("s1", true, false);
  auto res = ScalarScanExecutor::execute(*schema, {seg0, seg1}, qinfo);
  ASSERT_TRUE(res.has_value()) << res.error().message();
  ASSERT_EQ(res->size(), 2u);
  EXPECT_EQ((*res)[0]->pk(), "s1_0");
  EXPECT_EQ((*res)[1]->pk(), "s1_1");
  EXPECT_EQ(seg0->vec_indexer_calls.load(), 0);
  EXPECT_EQ(seg0->doc_count_calls.load(), 0);
}

TEST(PlanLifetimeTest, SegmentPlannerAndMultiBatchArrowBindReuse) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());

  // 1. Multi-batch inverted+forward Arrow fallback with residual IN predicate
  // reuses the segment-local bound expression across outer flush_arrow()
  // batches and safely re-binds when a batch schema changes.
  {
    class SeqInvertIndexer : public InvertedColumnIndexer {
     public:
      explicit SeqInvertIndexer(size_t n)
          : InvertedColumnIndexer(ctx_), n_(n) {}

      InvertedSearchResult::Ptr search(const std::string &,
                                       CompareOp) const override {
        roaring_bitmap_t *bm = roaring_bitmap_create();
        for (size_t i = 0; i < n_; ++i) {
          roaring_bitmap_add(bm, static_cast<uint32_t>(i));
        }
        return std::make_shared<InvertedSearchResult>(bm);
      }

     private:
      RocksdbContext ctx_;
      size_t n_;
    };

    class MultiBatchInSegment : public MockSegment {
     public:
      using MockSegment::fetch;
      MultiBatchInSegment(size_t n, bool flip_nullable_on_second_fetch)
          : n_(n),
            flip_nullable_(flip_nullable_on_second_fetch),
            inv_(std::make_shared<SeqInvertIndexer>(n)) {}

      mutable std::atomic<int> filter_fetches{0};

      const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
        return nullptr;
      }

      uint64_t doc_count_snapshot() const override {
        return n_;
      }

      InvertedColumnIndexer::Ptr get_scalar_indexer(
          const std::string &field_name) const override {
        return field_name == "tag" ? inv_ : nullptr;
      }

      arrow::Result<ForwardReadState> prepare_forward_read(
          const std::vector<std::string> &, bool) override {
        return arrow::Status::NotImplemented("parquet fallback");
      }

      arrow::Result<TablePtr> fetch(
          const std::vector<std::string> &columns,
          const std::vector<int> &indices) const override {
        if (columns.size() == 1 && columns[0] == "val") {
          const int call_idx =
              filter_fetches.fetch_add(1, std::memory_order_relaxed);
          const bool nullable = !(flip_nullable_ && call_idx == 0);
          arrow::Int32Builder b;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(b.Append(row));
          }
          std::shared_ptr<arrow::Array> arr;
          ARROW_RETURN_NOT_OK(b.Finish(&arr));
          return arrow::Table::Make(
              arrow::schema({arrow::field("val", arrow::int32(), nullable)}),
              {std::move(arr)}, static_cast<int64_t>(indices.size()));
        }
        arrow::FieldVector fields;
        arrow::ArrayVector arrays;
        for (const auto &col : columns) {
          if (col == USER_ID) {
            arrow::StringBuilder b;
            for (int row : indices) {
              ARROW_RETURN_NOT_OK(b.Append("pk_" + std::to_string(row)));
            }
            std::shared_ptr<arrow::Array> arr;
            ARROW_RETURN_NOT_OK(b.Finish(&arr));
            fields.push_back(arrow::field(USER_ID, arrow::utf8()));
            arrays.push_back(std::move(arr));
          } else if (col == "val") {
            arrow::Int32Builder b;
            for (int row : indices) {
              ARROW_RETURN_NOT_OK(b.Append(row));
            }
            std::shared_ptr<arrow::Array> arr;
            ARROW_RETURN_NOT_OK(b.Finish(&arr));
            fields.push_back(arrow::field("val", arrow::int32()));
            arrays.push_back(std::move(arr));
          }
        }
        return arrow::Table::Make(arrow::schema(fields), arrays,
                                  static_cast<int64_t>(indices.size()));
      }

     private:
      size_t n_;
      bool flip_nullable_;
      InvertedColumnIndexer::Ptr inv_;
    };

    auto inv_params = std::make_shared<InvertIndexParams>(true);
    auto schema = std::make_shared<CollectionSchema>(
        "multibatch_in_bind",
        std::vector<FieldSchema::Ptr>{
            std::make_shared<FieldSchema>("tag", DataType::INT32, false,
                                          inv_params),
            std::make_shared<FieldSchema>("val", DataType::INT32, false),
        });

    auto make_in_qinfo = [&]() {
      auto qinfo = std::make_shared<QueryInfo>();
      qinfo->set_query_topn(10);
      qinfo->add_select_item_schema_ptr("val", schema->get_field("val"));
      auto inv_cond = std::make_shared<QueryRelNode>();
      inv_cond->set_op(QueryNodeOp::Q_EQ);
      auto il = std::make_shared<QueryIDNode>("tag");
      il->set_op(QueryNodeOp::Q_ID);
      auto ir = std::make_shared<QueryConstantNode>("1");
      ir->set_op(QueryNodeOp::Q_INT_VALUE);
      inv_cond->set_left(il);
      inv_cond->set_right(ir);
      qinfo->set_invert_cond(inv_cond);

      qinfo->add_forward_filter_schema_ptr("val", schema->get_field("val"));
      auto in_cond = std::make_shared<QueryRelNode>();
      in_cond->set_op(QueryNodeOp::Q_IN);
      auto fl = std::make_shared<QueryIDNode>("val");
      fl->set_op(QueryNodeOp::Q_ID);
      auto list = std::make_shared<QueryListNode>();
      list->set_op(QueryNodeOp::Q_LIST_VALUE);
      for (int target : {500, 1500, 2999}) {
        auto c = std::make_shared<QueryConstantNode>(std::to_string(target));
        c->set_op(QueryNodeOp::Q_INT_VALUE);
        list->add_value_expr(std::move(c));
      }
      in_cond->set_left(fl);
      in_cond->set_right(list);
      qinfo->set_filter_cond(in_cond);
      return qinfo;
    };

    for (bool flip_nullable : {false, true}) {
      auto seg = std::make_shared<MultiBatchInSegment>(3500, flip_nullable);
      auto res = ScalarScanExecutor::execute(*schema, {seg}, make_in_qinfo());
      ASSERT_TRUE(res.has_value()) << res.error().message();
      ASSERT_GE(seg->filter_fetches.load(), 3);
      ASSERT_EQ(res->size(), 3u);
      EXPECT_EQ((*res)[0]->pk(), "pk_500");
      EXPECT_EQ((*res)[1]->pk(), "pk_1500");
      EXPECT_EQ((*res)[2]->pk(), "pk_2999");
    }
  }

  // 2. SegmentPlanner shares per-segment cloning, rewrite detection, and
  // unbound expression caching cleanly across low-ratio (kept inverted) and
  // high-ratio (rewritten to forward) segments.
  {
    class RatioInvertIndexer : public InvertedColumnIndexer {
     public:
      explicit RatioInvertIndexer(uint64_t range_size)
          : InvertedColumnIndexer(ctx_), range_size_(range_size) {}

      Status evaluate_ratio(const std::string &, CompareOp,
                            uint64_t *total_size,
                            uint64_t *range_size) const override {
        *total_size = 1000;
        *range_size = range_size_;
        return Status::OK();
      }

     private:
      RocksdbContext ctx_;
      uint64_t range_size_;
    };

    class RatioSegment : public MockSegment {
     public:
      explicit RatioSegment(uint64_t range_size)
          : inv_(std::make_shared<RatioInvertIndexer>(range_size)) {}
      InvertedColumnIndexer::Ptr get_scalar_indexer(
          const std::string &field_name) const override {
        return field_name == "tag" ? inv_ : nullptr;
      }

     private:
      InvertedColumnIndexer::Ptr inv_;
    };

    auto inv_params = std::make_shared<InvertIndexParams>(true);
    CollectionSchema schema("seg_planner_shared",
                            {std::make_shared<FieldSchema>(
                                "tag", DataType::INT32, false, inv_params)});
    auto base = std::make_shared<QueryInfo>();
    auto inv_cond = std::make_shared<QueryRelNode>();
    inv_cond->set_op(QueryNodeOp::Q_GT);
    auto lhs = std::make_shared<QueryIDNode>("tag");
    lhs->set_op(QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<QueryConstantNode>("0");
    rhs->set_op(QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(lhs);
    inv_cond->set_right(rhs);
    base->set_invert_cond(inv_cond);

    auto seg_low_ratio = std::make_shared<RatioSegment>(10);
    auto seg_high_ratio = std::make_shared<RatioSegment>(990);
    SegmentPlanner planner(schema, base, 2);

    auto p1 = planner.prepare(seg_low_ratio);
    ASSERT_TRUE(p1.has_value()) << p1.error().message();
    EXPECT_NE(p1->query_info->invert_cond(), nullptr);
    EXPECT_EQ(p1->query_info->filter_cond(), nullptr);
    EXPECT_FALSE(p1->forward_expr.has_value());
    EXPECT_FALSE(p1->inverted_only_to_forward_only);

    auto p2 = planner.prepare(seg_high_ratio);
    ASSERT_TRUE(p2.has_value()) << p2.error().message();
    EXPECT_EQ(p2->query_info->invert_cond(), nullptr);
    EXPECT_NE(p2->query_info->filter_cond(), nullptr);
    EXPECT_TRUE(p2->forward_expr.has_value());
    EXPECT_TRUE(p2->inverted_only_to_forward_only);
  }

  // 3. Wide scalar projection (64 fields) over sealed IPC ForwardReadView
  // exercises O(1) ViewColMeta lookup via QueryInfo::all_fetched_schemas().
  {
    ScopedTempDir tmp("wide_projection_view_meta");
    ASSERT_TRUE(tmp.ok());
    std::vector<FieldSchema::Ptr> fields;
    std::vector<std::string> output_fields;
    constexpr int kNumCols = 64;
    for (int c = 0; c < kNumCols; ++c) {
      std::string name = "f_" + std::to_string(c);
      fields.push_back(std::make_shared<FieldSchema>(name, DataType::INT32));
      output_fields.push_back(std::move(name));
    }
    CollectionSchema schema("wide_proj", std::move(fields));
    {
      auto created = Collection::CreateAndOpen(tmp.path() + "/col", schema,
                                               CollectionOptions{false, true});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      Doc d;
      d.set_pk("wide_0");
      for (int c = 0; c < kNumCols; ++c) {
        d.set<int32_t>(output_fields[c], c * 10 + 1);
      }
      std::vector<Doc> one{std::move(d)};
      ASSERT_TRUE(created.value()->insert(one).has_value());
      ASSERT_TRUE(created.value()->flush().ok());
      ASSERT_TRUE(created.value()->close().ok());
    }
    auto opened =
        Collection::Open(tmp.path() + "/col", CollectionOptions{true, true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    SearchQuery q;
    q.topk_ = 4;
    q.output_fields_ = output_fields;
    auto res = opened.value()->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), 1u);
    EXPECT_EQ((*res)[0]->pk(), "wide_0");
    for (int c = 0; c < kNumCols; ++c) {
      EXPECT_EQ((*res)[0]->get<int32_t>(output_fields[c]), c * 10 + 1);
    }
    ASSERT_TRUE(opened.value()->close().ok());
  }
}

TEST(PlanLifetimeTest,
     ZeroHitForwardFilterReturnsEmptyBfKeysAndSkipsVectorSearch) {
  auto make_qvec = []() {
    const std::vector<float> v{1.f, 0.f, 0.f, 0.f};
    return std::string(reinterpret_cast<const char *>(v.data()),
                       v.size() * sizeof(float));
  };
  const std::string raw_qvec = make_qvec();

  auto populate_and_optimize = [&](const std::string &name,
                                   const IndexParams::Ptr &vec_params,
                                   int num_docs) {
    ScopedTempDir tmp(name);
    EXPECT_TRUE(tmp.ok());
    CollectionSchema schema(
        name,
        {std::make_shared<FieldSchema>("category", DataType::INT32, false),
         std::make_shared<FieldSchema>("grp", DataType::STRING, false),
         std::make_shared<FieldSchema>("vec", DataType::VECTOR_FP32, 4, false,
                                       vec_params)});
    schema.set_max_doc_count_per_segment(10000);
    auto created = Collection::CreateAndOpen(tmp.path() + "/col", schema,
                                             CollectionOptions{false, true});
    EXPECT_TRUE(created.has_value())
        << (created ? "" : created.error().message());
    auto col = created.value();
    std::vector<Doc> docs;
    docs.reserve(num_docs);
    for (int i = 0; i < num_docs; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("category", i % 4);
      d.set<std::string>("grp", "g_" + std::to_string(i % 3));
      d.set<std::vector<float>>(
          "vec", {static_cast<float>(i + 1), static_cast<float>(i % 7),
                  static_cast<float>(i % 5), 1.f});
      docs.push_back(std::move(d));
    }
    auto ins = col->insert(docs);
    EXPECT_TRUE(ins.has_value()) << (ins ? "" : ins.error().message());
    EXPECT_TRUE(col->flush().ok());
    EXPECT_TRUE(col->optimize().ok());
    return std::pair<std::shared_ptr<ScopedTempDir>, Collection::Ptr>{
        std::make_shared<ScopedTempDir>(std::move(tmp)), std::move(col)};
  };

  // 1. Direct DocFilter check: pure-forward zero-hit returns an empty vector
  // (skip search), while matching forward returns std::nullopt (normal search).
  {
    auto seg = std::make_shared<MockSegment>();
    auto qinfo = std::make_shared<QueryInfo>();
    static const FieldSchema id_schema("id", DataType::INT32, false);
    qinfo->add_forward_filter_schema_ptr("id", &id_schema);

    auto zero_expr = std::make_unique<arrow::compute::Expression>(
        arrow::compute::greater(arrow::compute::field_ref("id"),
                                arrow::compute::literal(int32_t{999999})));
    DocFilter zero_df(seg, qinfo, std::move(zero_expr),
                      ForwardFilterMode::kPrecomputed);
    ASSERT_TRUE(zero_df.compute_filter(0.1f).ok());
    auto zero_bf = zero_df.get_bf_by_keys_and_update(0.1f);
    ASSERT_TRUE(zero_bf.has_value());
    EXPECT_TRUE(zero_bf->empty());

    auto hit_expr = std::make_unique<arrow::compute::Expression>(
        arrow::compute::greater(arrow::compute::field_ref("id"),
                                arrow::compute::literal(int32_t{0})));
    DocFilter hit_df(seg, qinfo, std::move(hit_expr),
                     ForwardFilterMode::kPrecomputed);
    ASSERT_TRUE(hit_df.compute_filter(0.1f).ok());
    EXPECT_FALSE(hit_df.get_bf_by_keys_and_update(0.1f).has_value());
  }

  // 2. Optimized FLAT: matching filter still validates refine scale and
  // GroupBy+refiner; zero-hit unindexed filter returns empty cleanly.
  {
    auto [tmp, col] = populate_and_optimize(
        "zero_hit_val_flat", std::make_shared<FlatIndexParams>(MetricType::L2),
        16);
    {
      SearchQuery bad_scale;
      bad_scale.topk_ = 4;
      bad_scale.filter_ = "category = 0";
      bad_scale.target_.field_name_ = "vec";
      bad_scale.target_.set_vector(raw_qvec);
      bad_scale.target_.query_params_ =
          std::make_shared<FlatQueryParams>(true, -1.f);
      EXPECT_FALSE(col->query(bad_scale).has_value());

      GroupByVectorQuery bad_gb_refine;
      bad_gb_refine.filter_ = "category = 0";
      bad_gb_refine.group_by_field_name_ = "grp";
      bad_gb_refine.group_count_ = 2;
      bad_gb_refine.topk_per_group_ = 2;
      bad_gb_refine.target_.field_name_ = "vec";
      bad_gb_refine.target_.set_vector(raw_qvec);
      bad_gb_refine.target_.query_params_ =
          std::make_shared<FlatQueryParams>(true, 2.f);
      EXPECT_FALSE(col->group_by_query(bad_gb_refine).has_value());
    }

    SearchQuery valid_q;
    valid_q.topk_ = 4;
    valid_q.filter_ = "category = 999";
    valid_q.target_.field_name_ = "vec";
    valid_q.target_.set_vector(raw_qvec);
    valid_q.target_.query_params_ = std::make_shared<FlatQueryParams>();
    auto ok_res = col->query(valid_q);
    ASSERT_TRUE(ok_res.has_value()) << ok_res.error().message();
    EXPECT_TRUE(ok_res->empty());

    GroupByVectorQuery valid_gb;
    valid_gb.filter_ = "category = 999";
    valid_gb.group_by_field_name_ = "grp";
    valid_gb.group_count_ = 2;
    valid_gb.topk_per_group_ = 2;
    valid_gb.target_.field_name_ = "vec";
    valid_gb.target_.set_vector(raw_qvec);
    valid_gb.target_.query_params_ = std::make_shared<FlatQueryParams>();
    auto ok_gb = col->group_by_query(valid_gb);
    ASSERT_TRUE(ok_gb.has_value()) << ok_gb.error().message();
    EXPECT_TRUE(ok_gb->empty());
    ASSERT_TRUE(col->close().ok());
  }

  // 3. Optimized HNSW: matching filter still validates ef_search = 0; zero-hit
  // unindexed forward filter returns empty via empty BF candidates.
  {
    auto [tmp, col] = populate_and_optimize(
        "zero_hit_val_hnsw",
        std::make_shared<HnswIndexParams>(MetricType::L2, 8, 32), 16);
    SearchQuery bad_q;
    bad_q.topk_ = 4;
    bad_q.filter_ = "category = 0";
    bad_q.target_.field_name_ = "vec";
    bad_q.target_.set_vector(raw_qvec);
    bad_q.target_.query_params_ = std::make_shared<HnswQueryParams>(0);
    EXPECT_FALSE(col->query(bad_q).has_value());

    SearchQuery ok_q;
    ok_q.topk_ = 4;
    ok_q.filter_ = "category = 999";
    ok_q.target_.field_name_ = "vec";
    ok_q.target_.set_vector(raw_qvec);
    ok_q.target_.query_params_ = std::make_shared<HnswQueryParams>(16);
    auto ok_res = col->query(ok_q);
    ASSERT_TRUE(ok_res.has_value()) << ok_res.error().message();
    EXPECT_TRUE(ok_res->empty());
    ASSERT_TRUE(col->close().ok());
  }
}

TEST(PlanLifetimeTest, WideNullableProjectionCapsFieldMapReservation) {
  constexpr int kNumCols = 256;
  constexpr int kNumRows = 2048;

  std::vector<FieldSchema::Ptr> fields;
  std::vector<std::string> output_fields;
  fields.reserve(kNumCols);
  output_fields.reserve(kNumCols);
  for (int c = 0; c < kNumCols; ++c) {
    std::string name = "b_" + std::to_string(c);
    fields.push_back(std::make_shared<FieldSchema>(name, DataType::BOOL, true));
    output_fields.push_back(std::move(name));
  }

  // Test both all-null (0 buckets reserved) and sparse-null (row 0 populated,
  // capped at 8 buckets rather than 256) on sealed IPC (ForwardReadView +
  // batch scan paths).
  for (bool sparse_one_row : {false, true}) {
    SCOPED_TRACE(sparse_one_row ? "sparse_one_row" : "all_null");
    ScopedTempDir tmp(sparse_one_row ? "wide_nullable_sparse"
                                     : "wide_nullable_all_null");
    ASSERT_TRUE(tmp.ok());
    CollectionSchema schema("wide_null", fields);
    schema.set_max_doc_count_per_segment(10000);
    {
      auto created = Collection::CreateAndOpen(tmp.path() + "/col", schema,
                                               CollectionOptions{false, true});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      constexpr int kInsertChunk = 256;
      for (int base = 0; base < kNumRows; base += kInsertChunk) {
        std::vector<Doc> docs(kInsertChunk);
        for (int i = 0; i < kInsertChunk; ++i) {
          const int r = base + i;
          docs[i].set_pk("p_" + std::to_string(r));
          if (sparse_one_row && r == 0) {
            for (int c = 0; c < kNumCols; ++c) {
              docs[i].set<bool>(output_fields[c], (c % 2) == 0);
            }
          }
        }
        auto ins = created.value()->insert(docs);
        ASSERT_TRUE(ins.has_value()) << ins.error().message();
        for (const auto &st : *ins) {
          ASSERT_TRUE(st.ok()) << st.message();
        }
      }
      ASSERT_TRUE(created.value()->flush().ok());
      ASSERT_TRUE(created.value()->optimize().ok());
      ASSERT_TRUE(created.value()->close().ok());
    }

    auto opened =
        Collection::Open(tmp.path() + "/col", CollectionOptions{true, true});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();

    SearchQuery q;
    q.topk_ = kNumRows;
    q.output_fields_ = output_fields;

    auto res = opened.value()->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(res->size(), static_cast<size_t>(kNumRows));

    for (const auto &doc : *res) {
      if (sparse_one_row && doc->pk() == "p_0") {
        EXPECT_EQ(doc->field_names().size(), static_cast<size_t>(kNumCols));
        EXPECT_EQ(doc->get<bool>("b_0"), true);
        EXPECT_EQ(doc->get<bool>("b_1"), false);
      } else {
        EXPECT_TRUE(doc->is_empty());
      }
    }

#ifdef __APPLE__
    // Measure heap bytes released when clearing the DocPtrList. Uncapped
    // reserve(256) retained 2,048 bytes/doc (> 4 MiB for 2,048 docs); null-
    // aware capping keeps released bytes well below 1.5 MiB.
    malloc_statistics_t before_clear{};
    malloc_zone_statistics(nullptr, &before_clear);
    res->clear();
    res->shrink_to_fit();
    malloc_statistics_t after_clear{};
    malloc_zone_statistics(nullptr, &after_clear);
    const size_t released =
        before_clear.size_in_use > after_clear.size_in_use
            ? before_clear.size_in_use - after_clear.size_in_use
            : 0;
    EXPECT_LT(released, 1536u << 10)
        << "Expected capped field-map reservation, released=" << released;
#endif

    ASSERT_TRUE(opened.value()->close().ok());
  }
}

TEST(PlanLifetimeTest,
     MultirowFetchOomHalvesAndClampsAcrossMaterializeBfAndScalarScan) {
  class OomBatchMockSegment : public MockSegment {
   public:
    explicit OomBatchMockSegment(size_t max_ok_rows, int total_rows)
        : max_ok_rows_(max_ok_rows), total_rows_(total_rows) {}

    uint64_t doc_count_snapshot() const override {
      return static_cast<uint64_t>(total_rows_);
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      seen_batch_sizes_.push_back(indices.size());
      if (indices.size() > max_ok_rows_) {
        return arrow::Status::OutOfMemory("mock pool refused");
      }
      arrow::FieldVector fields;
      std::vector<std::shared_ptr<arrow::Array>> arrays;
      for (const auto &col : columns) {
        if (col == USER_ID) {
          fields.push_back(arrow::field(col, arrow::utf8()));
          arrow::StringBuilder sb;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(sb.Append("pk_" + std::to_string(row)));
          }
          ARROW_ASSIGN_OR_RAISE(auto arr, sb.Finish());
          arrays.push_back(std::move(arr));
        } else if (col == "val") {
          fields.push_back(arrow::field(col, arrow::int32()));
          arrow::Int32Builder ib;
          for (int row : indices) {
            ARROW_RETURN_NOT_OK(ib.Append(row));
          }
          ARROW_ASSIGN_OR_RAISE(auto arr, ib.Finish());
          arrays.push_back(std::move(arr));
        } else {
          return arrow::Status::Invalid("Unexpected column: " + col);
        }
      }
      return arrow::Table::Make(arrow::schema(std::move(fields)),
                                std::move(arrays),
                                static_cast<int64_t>(indices.size()));
    }

    const std::vector<size_t> &seen_batch_sizes() const {
      return seen_batch_sizes_;
    }
    void clear_seen() const {
      seen_batch_sizes_.clear();
    }

   private:
    size_t max_ok_rows_;
    int total_rows_;
    mutable std::vector<size_t> seen_batch_sizes_;
  };

  // 1. DocMaterializer multi-row OOM halves (16 -> 8 -> 4) and clamps
  // subsequent batches to <= 4 without repeating OOM retries.
  {
    OomBatchMockSegment seg(/*max_ok_rows=*/4, /*total_rows=*/16);
    QueryInfo qinfo;
    FieldSchema val_schema("val", DataType::INT32, false);
    qinfo.add_select_item_schema_ptr("val", &val_schema);
    std::vector<int> rows(16);
    std::iota(rows.begin(), rows.end(), 0);
    std::vector<float> scores(16, 1.0f);
    DocPtrList docs(16);
    std::vector<Doc *> ptrs(16);
    for (int i = 0; i < 16; ++i) {
      docs[i] = std::make_shared<Doc>();
      ptrs[i] = docs[i].get();
    }
    auto s = DocMaterializer::materialize_single_segment(
        seg, qinfo, rows, scores.data(), ptrs.data());
    ASSERT_TRUE(s.ok()) << s.message();
    for (int i = 0; i < 16; ++i) {
      EXPECT_EQ(docs[i]->pk(), "pk_" + std::to_string(i));
      EXPECT_EQ(docs[i]->get<int32_t>("val"), i);
    }
    // Expected batch sequence: 16 (OOM), 8 (OOM), 4, 4, 4, 4 (clamped).
    const std::vector<size_t> expected{16, 8, 4, 4, 4, 4};
    EXPECT_EQ(seg.seen_batch_sizes(), expected);
  }

  // 2. Single-row OOM (max_ok_rows = 0) preserves RESOURCE_EXHAUSTED.
  {
    OomBatchMockSegment seg(/*max_ok_rows=*/0, /*total_rows=*/4);
    QueryInfo qinfo;
    FieldSchema val_schema("val", DataType::INT32, false);
    qinfo.add_select_item_schema_ptr("val", &val_schema);
    std::vector<int> rows{0, 1, 2, 3};
    std::vector<float> scores(4, 1.0f);
    DocPtrList docs(4);
    std::vector<Doc *> ptrs(4);
    for (int i = 0; i < 4; ++i) {
      docs[i] = std::make_shared<Doc>();
      ptrs[i] = docs[i].get();
    }
    auto s = DocMaterializer::materialize_single_segment(
        seg, qinfo, rows, scores.data(), ptrs.data());
    ASSERT_FALSE(s.ok());
    EXPECT_EQ(s.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_EQ(s.message(), "mock pool refused");
    const std::vector<size_t> expected{4, 2, 1};
    EXPECT_EQ(seg.seen_batch_sizes(), expected);
  }
}

TEST(PlanLifetimeTest, DocFilterOutOfBitmapAndInvertedMaxId) {
  // 1. Non-Roaring InvertedSearchResult that does not override max_id() must
  // not trigger an iterator scan during validate_invert_max_id().
  {
    class NoScanInvertResult : public InvertedSearchResult {
     public:
      size_t count() const override {
        return 10;
      }
      IteratorUPtr create_iterator() override {
        ++iterator_calls;
        return nullptr;
      }
      int iterator_calls{0};
    };
    NoScanInvertResult inv;
    EXPECT_FALSE(inv.max_id().has_value());
    EXPECT_TRUE(validate_invert_max_id(inv, 4).ok());
    EXPECT_EQ(inv.iterator_calls, 0);

    // Roaring InvertedSearchResult exposes exact O(1) max_id().
    roaring_bitmap_t *rb = roaring_bitmap_create();
    roaring_bitmap_add(rb, 1);
    roaring_bitmap_add(rb, 5);
    InvertedSearchResult roaring_inv(rb);
    ASSERT_TRUE(roaring_inv.max_id().has_value());
    EXPECT_EQ(*roaring_inv.max_id(), 5u);
    EXPECT_TRUE(validate_invert_max_id(roaring_inv, 6).ok());
    EXPECT_EQ(validate_invert_max_id(roaring_inv, 5).code(),
              StatusCode::INTERNAL_ERROR);
  }

  // 2. Out-of-bitmap handling in DocFilter::is_filtered():
  // - Hybrid (validated invert + forward static_mask_): row >=
  // static_mask_.size()
  //   is excluded cleanly with no callback error (concurrent insert parity).
  // - Pure forward (no invert_cond): deleted out-of-bitmap row is excluded
  //   cleanly, while live out-of-bitmap row records an INTERNAL_ERROR.
  class SingleRowDelFilter : public IndexFilter {
   public:
    explicit SingleRowDelFilter(uint64_t deleted_row)
        : deleted_row_(deleted_row) {}
    bool is_filtered(uint64_t id) const override {
      return id == deleted_row_;
    }

   private:
    uint64_t deleted_row_;
  };

  class FixedScanSegment : public MockSegment {
   public:
    FixedScanSegment(int rows, InvertedColumnIndexer::Ptr inv,
                     IndexFilter::Ptr del)
        : rows_(rows), inv_(std::move(inv)), del_(std::move(del)) {}

    uint64_t doc_count_snapshot() const override {
      return static_cast<uint64_t>(rows_);
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &field_name) const override {
      return field_name == "tag" ? inv_ : nullptr;
    }

    const IndexFilter::Ptr get_filter(bool /*stable_rows*/ = false) override {
      return del_;
    }

    RecordBatchReaderPtr scan(
        const std::vector<std::string> &columns) const override {
      arrow::FieldVector fields;
      std::vector<std::shared_ptr<arrow::Array>> arrays;
      for (const auto &col : columns) {
        fields.push_back(arrow::field(col, arrow::int32()));
        arrow::Int32Builder ib;
        for (int i = 0; i < rows_; ++i) {
          EXPECT_TRUE(ib.Append(i + 1).ok());
        }
        auto arr = ib.Finish().ValueOrDie();
        arrays.push_back(std::move(arr));
      }
      auto schema = arrow::schema(std::move(fields));
      auto batch = arrow::RecordBatch::Make(schema, rows_, std::move(arrays));
      return arrow::RecordBatchReader::Make({std::move(batch)}, schema)
          .ValueOrDie();
    }

   private:
    int rows_;
    InvertedColumnIndexer::Ptr inv_;
    IndexFilter::Ptr del_;
  };

  class FixedRoaringIndexer : public InvertedColumnIndexer {
   public:
    explicit FixedRoaringIndexer(std::vector<uint32_t> hits)
        : InvertedColumnIndexer(ctx_), hits_(std::move(hits)) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *rb = roaring_bitmap_create();
      for (uint32_t id : hits_) roaring_bitmap_add(rb, id);
      return std::make_shared<InvertedSearchResult>(rb);
    }

   private:
    RocksdbContext ctx_;
    std::vector<uint32_t> hits_;
  };

  auto make_gt_zero_expr = []() {
    return std::make_unique<arrow::compute::Expression>(arrow::compute::greater(
        arrow::compute::field_ref("age"), arrow::compute::literal(0)));
  };
  static const FieldSchema age_schema("age", DataType::INT32, false);

  // Hybrid invert + forward: row 4 (>= static_mask_.size() == 4) excluded with
  // OK callback_error even without any deletion filter.
  {
    auto inv = std::make_shared<FixedRoaringIndexer>(
        std::vector<uint32_t>{0, 1, 2, 3});
    auto seg = std::make_shared<FixedScanSegment>(4, inv, nullptr);
    auto qinfo = std::make_shared<QueryInfo>();
    auto inv_cond = std::make_shared<QueryRelNode>();
    inv_cond->set_op(QueryNodeOp::Q_EQ);
    auto lhs = std::make_shared<QueryIDNode>("tag");
    lhs->set_op(QueryNodeOp::Q_ID);
    auto rhs = std::make_shared<QueryConstantNode>("1");
    rhs->set_op(QueryNodeOp::Q_INT_VALUE);
    inv_cond->set_left(lhs);
    inv_cond->set_right(rhs);
    qinfo->set_invert_cond(inv_cond);
    qinfo->add_forward_filter_schema_ptr("age", &age_schema);

    DocFilter df(seg, qinfo, make_gt_zero_expr(),
                 ForwardFilterMode::kPrecomputed);
    ASSERT_TRUE(df.compute_filter(-1.0f).ok());
    EXPECT_FALSE(df.is_filtered(0));
    EXPECT_TRUE(df.is_filtered(4));
    EXPECT_TRUE(df.callback_error().ok()) << df.callback_error().message();
  }

  // Pure forward: deleted out-of-bitmap row 4 excluded cleanly; live
  // out-of-bitmap row 5 records INTERNAL_ERROR.
  {
    auto del = std::make_shared<SingleRowDelFilter>(4);
    auto seg = std::make_shared<FixedScanSegment>(4, nullptr, del);
    auto qinfo = std::make_shared<QueryInfo>();
    qinfo->add_forward_filter_schema_ptr("age", &age_schema);

    DocFilter df(seg, qinfo, make_gt_zero_expr(),
                 ForwardFilterMode::kPrecomputed);
    ASSERT_TRUE(df.compute_filter(-1.0f).ok());
    EXPECT_FALSE(df.is_filtered(0));
    EXPECT_TRUE(df.is_filtered(4));
    EXPECT_TRUE(df.callback_error().ok()) << df.callback_error().message();
    EXPECT_TRUE(df.is_filtered(5));
    EXPECT_EQ(df.callback_error().code(), StatusCode::INTERNAL_ERROR);
    EXPECT_NE(df.callback_error().message().find("Row outside forward bitmap"),
              std::string::npos);
  }
}

TEST(PlanLifetimeTest, BfArrowFallbackBoundsBuffersAndReusesStateAcrossChunks) {
  constexpr size_t kTotalRows = 10000;
  constexpr size_t kBfCandidates = 9000;
  constexpr size_t kOomThreshold = 1024;

  class ChunkedFallbackSegment : public MockSegment {
   public:
    ChunkedFallbackSegment(size_t total_rows, InvertedColumnIndexer::Ptr inv)
        : total_rows_(total_rows), inv_(std::move(inv)) {}

    uint64_t doc_count_snapshot() const override {
      return total_rows_;
    }

    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &) const override {
      return inv_;
    }

    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &columns, bool) override {
      ForwardReadState st;
      st.num_rows = total_rows_;
      std::vector<std::shared_ptr<arrow::Field>> fields;
      for (const auto &c : columns) {
        fields.push_back(arrow::field(c, arrow::int32()));
      }
      st.schema = arrow::schema(std::move(fields));
      return st;  // view == nullptr forces Arrow-fetch fallback.
    }

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      fetch_sizes_.push_back(indices.size());
      if (indices.size() > kOomThreshold) {
        ++oom_count_;
        return arrow::Status::OutOfMemory("simulated multirow pool refusal");
      }
      std::vector<std::shared_ptr<arrow::Field>> fields;
      std::vector<std::shared_ptr<arrow::Array>> arrays;
      for (const auto &c : columns) {
        fields.push_back(arrow::field(c, arrow::int32()));
        arrow::Int32Builder b;
        ARROW_RETURN_NOT_OK(b.Reserve(static_cast<int64_t>(indices.size())));
        for (int idx : indices) {
          ARROW_RETURN_NOT_OK(b.Append(idx % 3 == 0 ? 1 : 0));
        }
        ARROW_ASSIGN_OR_RAISE(auto arr, b.Finish());
        arrays.push_back(std::move(arr));
      }
      return arrow::Table::Make(arrow::schema(std::move(fields)),
                                std::move(arrays));
    }

    mutable std::vector<size_t> fetch_sizes_;
    mutable size_t oom_count_{0};

   private:
    size_t total_rows_;
    InvertedColumnIndexer::Ptr inv_;
  };

  class RangeRoaringIndexer : public InvertedColumnIndexer {
   public:
    explicit RangeRoaringIndexer(uint32_t count)
        : InvertedColumnIndexer(ctx_), count_(count) {}

    InvertedSearchResult::Ptr search(const std::string &,
                                     CompareOp) const override {
      roaring_bitmap_t *rb = roaring_bitmap_create();
      roaring_bitmap_add_range(rb, 0, count_);
      return std::make_shared<InvertedSearchResult>(rb);
    }

   private:
    RocksdbContext ctx_;
    uint32_t count_;
  };

  auto inv = std::make_shared<RangeRoaringIndexer>(kBfCandidates);
  auto seg = std::make_shared<ChunkedFallbackSegment>(kTotalRows, inv);
  auto qinfo = std::make_shared<QueryInfo>();
  auto inv_cond = std::make_shared<QueryRelNode>();
  inv_cond->set_op(QueryNodeOp::Q_EQ);
  auto lhs = std::make_shared<QueryIDNode>("tag");
  lhs->set_op(QueryNodeOp::Q_ID);
  auto rhs = std::make_shared<QueryConstantNode>("1");
  rhs->set_op(QueryNodeOp::Q_INT_VALUE);
  inv_cond->set_left(lhs);
  inv_cond->set_right(rhs);
  qinfo->set_invert_cond(inv_cond);
  static const FieldSchema age_schema("age", DataType::INT32, false);
  qinfo->add_forward_filter_schema_ptr("age", &age_schema);

  auto expr =
      std::make_unique<arrow::compute::Expression>(arrow::compute::greater(
          arrow::compute::field_ref("age"), arrow::compute::literal(0)));
  DocFilter df(seg, qinfo, std::move(expr), ForwardFilterMode::kPrecomputed);
  ASSERT_TRUE(df.compute_filter(1.0f).ok());

  auto bf_keys = df.get_bf_by_keys_and_update(1.0f);
  ASSERT_TRUE(bf_keys.has_value());
  ASSERT_EQ(bf_keys->size(), kBfCandidates / 3);
  for (size_t i = 0; i < bf_keys->size(); ++i) {
    EXPECT_EQ((*bf_keys)[i], i * 3);
  }

  // First outer chunk backs off 4096 -> 2048 -> 1024 (2 OOMs total); all
  // subsequent outer chunks reuse the tightened 1024 cap without retrying.
  ASSERT_FALSE(seg->fetch_sizes_.empty());
  for (size_t sz : seg->fetch_sizes_) {
    EXPECT_LE(sz, kMaxBfFetchBatchRows);
  }
  EXPECT_EQ(seg->oom_count_, 2u);
  for (size_t i = 2; i < seg->fetch_sizes_.size(); ++i) {
    EXPECT_LE(seg->fetch_sizes_[i], kOomThreshold);
  }
}

TEST(PlanLifetimeTest, HighDeletionHeavyBatchPreFiltersLiveRows) {
  // 1. Direct unit tests on extract_batch_selected_offsets():
  //    verify 100%-deleted skip, 95%-deleted compaction with unreferenced
  //    columns, 50%-deleted fallback, and fixed-width numeric bypass.
  class CountingDelFilter final : public IndexFilter {
   public:
    explicit CountingDelFilter(std::function<bool(uint64_t)> pred)
        : pred_(std::move(pred)) {}

    bool is_filtered(uint64_t id) const override {
      return pred_(id);
    }

    bool collect_unfiltered_offsets_bounded(
        uint64_t base_row, size_t count, size_t max_live,
        std::vector<uint32_t> *out_offsets) const override {
      ++collect_calls_;
      return IndexFilter::collect_unfiltered_offsets_bounded(
          base_row, count, max_live, out_offsets);
    }

    mutable size_t collect_calls_{0};

   private:
    std::function<bool(uint64_t)> pred_;
  };

  constexpr int64_t kRows = 200;
  arrow::StringBuilder text_b;
  arrow::StringBuilder extra_b;
  arrow::Int32Builder num_b;
  for (int64_t i = 0; i < kRows; ++i) {
    ASSERT_TRUE(
        text_b.Append(i % 2 == 0 ? "prefix_needle_suffix" : "prefix_other")
            .ok());
    ASSERT_TRUE(extra_b.Append(std::string(256, 'z')).ok());
    ASSERT_TRUE(num_b.Append(static_cast<int32_t>(i)).ok());
  }
  auto text_arr = text_b.Finish().ValueOrDie();
  auto extra_arr = extra_b.Finish().ValueOrDie();
  auto num_arr = num_b.Finish().ValueOrDie();
  auto schema = arrow::schema({arrow::field("text", arrow::utf8()),
                               arrow::field("extra", arrow::utf8()),
                               arrow::field("num", arrow::int32())});
  auto batch =
      arrow::RecordBatch::Make(schema, kRows, {text_arr, extra_arr, num_arr});

  auto like_unbound =
      arrow::compute::call("match_like", {arrow::compute::field_ref("text")},
                           arrow::compute::MatchSubstringOptions("%needle%"));
  auto like_bound = bind_bool_filter_expr(like_unbound, *schema).value();
  auto num_unbound = arrow::compute::greater_equal(
      arrow::compute::field_ref("num"), arrow::compute::literal(100));
  auto num_bound = bind_bool_filter_expr(num_unbound, *schema).value();

  arrow::compute::ExecContext exec_ctx(arrow::default_memory_pool());
  std::vector<uint32_t> offsets;

  // 100% deleted heavy STRING batch -> skipped cleanly via pre-filter.
  {
    CountingDelFilter del([](uint64_t) { return true; });
    ASSERT_TRUE(extract_batch_selected_offsets(*batch, 0, &like_bound,
                                               &exec_ctx, &del, 100, &offsets)
                    .ok());
    EXPECT_EQ(del.collect_calls_, 1u);
    EXPECT_TRUE(offsets.empty());
  }

  // 95% deleted heavy STRING batch (only multiples of 20 live: 0,20,...,180,
  // all even so all match "%needle%"); verify max_take=4 and exact offsets.
  {
    CountingDelFilter del([](uint64_t id) { return (id % 20) != 0; });
    ASSERT_TRUE(extract_batch_selected_offsets(*batch, 0, &like_bound,
                                               &exec_ctx, &del, 4, &offsets)
                    .ok());
    EXPECT_EQ(del.collect_calls_, 1u);
    EXPECT_EQ(offsets, (std::vector<uint32_t>{0, 20, 40, 60}));
  }

  // 50% deleted heavy STRING batch -> bounded collect aborts early & falls
  // back to full-batch evaluation with exact results.
  {
    CountingDelFilter del([](uint64_t id) { return (id % 2) == 1; });
    ASSERT_TRUE(extract_batch_selected_offsets(*batch, 0, &like_bound,
                                               &exec_ctx, &del, 5, &offsets)
                    .ok());
    EXPECT_EQ(del.collect_calls_, 1u);
    EXPECT_EQ(offsets, (std::vector<uint32_t>{0, 2, 4, 6, 8}));
  }

  // 95% deleted pure INT32 batch -> skips heavy-column pre-filter entirely.
  {
    CountingDelFilter del([](uint64_t id) { return (id % 20) != 0; });
    ASSERT_TRUE(extract_batch_selected_offsets(*batch, 0, &num_bound, &exec_ctx,
                                               &del, 10, &offsets)
                    .ok());
    EXPECT_EQ(del.collect_calls_, 0u);
    EXPECT_EQ(offsets, (std::vector<uint32_t>{100, 120, 140, 160, 180}));
  }

  // 2. End-to-end real Collection verification on BOTH sealed IPC
  //    (SealedDeletionFilter) and Parquet (SegmentIndexFilter) with 98% and
  //    100% deletions.
  for (bool enable_mmap : {true, false}) {
    ScopedTempDir tmp(enable_mmap ? "high_del_ipc" : "high_del_parquet");
    ASSERT_TRUE(tmp.ok());
    const std::string col_path = tmp.path() + "/col";

    CollectionSchema col_schema(
        "high_del_col",
        {
            std::make_shared<FieldSchema>("keep", DataType::INT32, false),
            std::make_shared<FieldSchema>("text", DataType::STRING, false),
            std::make_shared<FieldSchema>("tags", DataType::ARRAY_INT32, false),
        });
    col_schema.set_max_doc_count_per_segment(5000);
    auto created = Collection::CreateAndOpen(
        col_path, col_schema,
        CollectionOptions{false, enable_mmap, 64 * 1024 * 1024, 0});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = created.value();

    constexpr int kSealedDocs = 1500;
    constexpr int kWritingDocs = 500;
    const std::string pad(512, 'x');
    auto make_docs = [&](int begin, int end) {
      std::vector<Doc> docs;
      docs.reserve(static_cast<size_t>(end - begin));
      for (int i = begin; i < end; ++i) {
        Doc d;
        d.set_pk("pk_" + std::to_string(i));
        const bool live = (i % 50 == 0);  // 2% live (98% deleted).
        d.set<int32_t>("keep", live ? 1 : 0);
        d.set<std::string>("text",
                           pad + (live ? "_live_hit_end" : "_dead_end"));
        d.set<std::vector<int32_t>>("tags",
                                    live ? std::vector<int32_t>{10, 20, 30}
                                         : std::vector<int32_t>{10, 20, 99});
        docs.push_back(std::move(d));
      }
      return docs;
    };
    auto insert_range = [&](int begin, int end) {
      constexpr int kBatch = 500;
      for (int pos = begin; pos < end; pos += kBatch) {
        auto chunk = make_docs(pos, std::min(end, pos + kBatch));
        auto ins = col->insert(chunk);
        ASSERT_TRUE(ins.has_value()) << ins.error().message();
      }
    };
    // First segment sealed via optimize() (exercises SealedDeletionFilter on
    // IPC and sealed Parquet path); second segment left unsealed (exercises
    // SegmentIndexFilter).
    insert_range(0, kSealedDocs);
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->optimize().ok());
    insert_range(kSealedDocs, kSealedDocs + kWritingDocs);
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->delete_by_filter("keep = 0").ok());
    ASSERT_TRUE(col->flush().ok());
    ASSERT_TRUE(col->close().ok());

    auto reopened =
        Collection::Open(col_path, CollectionOptions{true, enable_mmap});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto rcol = reopened.value();

    auto run_q = [&](const std::string &filter, int topk) {
      SearchQuery q;
      q.topk_ = topk;
      q.filter_ = filter;
      q.output_fields_ = std::vector<std::string>{"keep"};
      return rcol->query(q);
    };

    auto r0 = run_q("text like '%dead_end%'", 10);
    ASSERT_TRUE(r0.has_value()) << r0.error().message();
    EXPECT_EQ(r0->size(), 0u);

    auto r1 = run_q("text like '%live_hit%'", 15);
    ASSERT_TRUE(r1.has_value()) << r1.error().message();
    EXPECT_EQ(r1->size(), 15u);

    auto r2 = run_q("tags contain_all (10, 20, 30)", 100);
    ASSERT_TRUE(r2.has_value()) << r2.error().message();
    EXPECT_EQ(r2->size(), 40u);

    auto r3 = run_q("tags contain_any (99)", 100);
    ASSERT_TRUE(r3.has_value()) << r3.error().message();
    EXPECT_EQ(r3->size(), 0u);

    ASSERT_TRUE(rcol->close().ok());

    // Delete remaining 2% (100% deleted) and verify clean 0-row return.
    auto rw = Collection::Open(col_path, CollectionOptions{false, enable_mmap});
    ASSERT_TRUE(rw.has_value()) << rw.error().message();
    ASSERT_TRUE(rw.value()->delete_by_filter("keep = 1").ok());
    ASSERT_TRUE(rw.value()->flush().ok());
    SearchQuery q_all;
    q_all.topk_ = 10;
    q_all.filter_ = "text like '%live_hit%'";
    q_all.output_fields_ = std::vector<std::string>{"keep"};
    auto r_empty = rw.value()->query(q_all);
    ASSERT_TRUE(r_empty.has_value()) << r_empty.error().message();
    EXPECT_EQ(r_empty->size(), 0u);
    ASSERT_TRUE(rw.value()->close().ok());
  }
}

}  // namespace
}  // namespace zvec::sqlengine
