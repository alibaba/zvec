// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstring>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/compute/initialize.h>
#include <gtest/gtest.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/common/file_helper.h"
#include "db/index/column/fts_column/fts_index_results.h"
#include "db/sqlengine/executor/doc_materializer.h"
#include "db/sqlengine/executor/flat_bitset.h"
#include "db/sqlengine/executor/group_key_reader.h"
#include "db/sqlengine/executor/native_executor.h"
#include "db/sqlengine/planner/doc_filter.h"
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
      bs.append_arrow_boolean_array(*sliced);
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

    // Prepare an unfiltered vector QueryInfo BEFORE any deletion exists, then
    // trigger the first delete before recall_vector() executes.
    const std::vector<float> qv = {3.0f, 0.0f};
    std::string raw_qv(qv.size() * sizeof(float), '\0');
    std::memcpy(raw_qv.data(), qv.data(), raw_qv.size());
    auto vec_qinfo = std::make_shared<QueryInfo>();
    vec_qinfo->set_query_topn(10);
    auto vec_cond = std::make_shared<QueryInfo::QueryVectorCondInfo>(
        schema.get_field("vec"), std::string_view(raw_qv),
        core::IndexMeta::DataType::DT_FP32, 2, std::string_view{},
        std::string_view{}, nullptr);
    vec_qinfo->set_vector_cond_info(vec_cond);

    // First delete arrives AFTER DocFilter construction, BEFORE compute_filter
    // and unfiltered vector recall.
    deletes->mark_deleted(3);
    ASSERT_TRUE(df.compute_filter().ok());
    EXPECT_TRUE(df.is_filtered(3));
    EXPECT_FALSE(df.is_filtered(2));

    auto vec_res = NativeExecutor::recall_vector(seg, vec_qinfo, nullptr);
    ASSERT_TRUE(vec_res.has_value()) << vec_res.error().message();
    auto it = vec_res.value()->create_iterator();
    size_t vec_count = 0;
    for (; it && it->valid(); it->next()) {
      EXPECT_NE(it->doc_id(), 3u);
      ++vec_count;
    }
    EXPECT_EQ(vec_count, 9u);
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
     FtsDisallowedLockedPerCandidateFallsBackToPrecomputedBitset) {
  ASSERT_TRUE(arrow::compute::Initialize().ok());
  class FetchCountingSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    arrow::Result<ForwardReadState> prepare_forward_read(
        const std::vector<std::string> &, bool) override {
      ForwardReadState st;
      st.schema = arrow::schema({arrow::field("age", arrow::int32())});
      st.num_rows = 4;
      // No lock-free ForwardReadView and writable (simulates Writing segment).
      st.is_writable = true;
      return st;
    }
    RecordBatchReaderPtr scan(const std::vector<std::string> &) const override {
      arrow::Int32Builder b;
      for (int i = 0; i < 4; ++i) {
        (void)b.Append(i * 10);
      }
      std::shared_ptr<arrow::Array> arr;
      (void)b.Finish(&arr);
      auto sch = arrow::schema({arrow::field("age", arrow::int32())});
      auto batch = arrow::RecordBatch::Make(sch, 4, {arr});
      return arrow::RecordBatchReader::Make({batch}, sch).ValueOrDie();
    }
    const IndexFilter::Ptr get_filter() override {
      return nullptr;
    }
    arrow::Result<TablePtr> fetch(const std::vector<std::string> &cols,
                                  const std::vector<int> &rows) const override {
      fetch_calls.fetch_add(1, std::memory_order_relaxed);
      return MockSegment::fetch(cols, rows);
    }
    arrow::Result<ExecBatchPtr> fetch(const std::vector<std::string> &cols,
                                      int row) const override {
      fetch_calls.fetch_add(1, std::memory_order_relaxed);
      return MockSegment::fetch(cols, row);
    }
    mutable std::atomic<int> fetch_calls{0};
  };

  auto seg = std::make_shared<FetchCountingSegment>();
  auto age_field = std::make_shared<FieldSchema>("age", DataType::INT32, false);
  auto qinfo = std::make_shared<QueryInfo>();
  qinfo->add_forward_filter_schema_ptr("age", age_field.get());
  DocFilter df(
      seg, qinfo,
      std::make_unique<arrow::compute::Expression>(
          arrow::compute::greater(arrow::compute::field_ref("age"),
                                  arrow::compute::literal(int32_t{15}))),
      ForwardFilterMode::kPerCandidate,
      /*allow_locked_per_candidate=*/false);

  ASSERT_TRUE(df.compute_filter().ok());
  EXPECT_TRUE(df.is_filtered(0));   // age=0
  EXPECT_TRUE(df.is_filtered(1));   // age=10
  EXPECT_FALSE(df.is_filtered(2));  // age=20
  EXPECT_FALSE(df.is_filtered(3));  // age=30
  // Never invokes locked segment->fetch() inside is_filtered() callbacks.
  EXPECT_EQ(seg->fetch_calls.load(), 0);
}

TEST(PlanLifetimeTest,
     DocMaterializerBatchesLargeFallbackFetchAndPreservesOrder) {
  class BatchedFetchSegment : public MockSegment {
   public:
    using MockSegment::fetch;
    mutable std::vector<size_t> batch_sizes;
    mutable bool saw_unsorted{false};
    size_t capacity_error_threshold{0};
    size_t payload_padding_bytes{0};

    arrow::Result<TablePtr> fetch(
        const std::vector<std::string> &columns,
        const std::vector<int> &indices) const override {
      batch_sizes.push_back(indices.size());
      if (!std::is_sorted(indices.begin(), indices.end())) {
        saw_unsorted = true;
      }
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
    EXPECT_FALSE(seg.saw_unsorted);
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
    // 128 fails with CapacityError -> backs off to 64 (64 MiB), which succeeds
    // and adapts subsequent batches down to <= 32 rows (<= 32 MiB).
    ASSERT_GE(seg.batch_sizes.size(), 4u);
    EXPECT_EQ(seg.batch_sizes[0], 128u);
    EXPECT_EQ(seg.batch_sizes[1], 64u);
    for (size_t i = 2; i < seg.batch_sizes.size(); ++i) {
      EXPECT_LE(seg.batch_sizes[i], 32u);
    }
    for (size_t i = 0; i < kTotal; ++i) {
      ASSERT_EQ(docs[i].pk(), "pk_" + std::to_string(rows[i]));
      auto val = docs[i].get<std::string>("payload");
      ASSERT_TRUE(val.has_value());
      ASSERT_EQ(val->size(),
                std::string("val_" + std::to_string(rows[i])).size() +
                    seg.payload_padding_bytes);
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

TEST(PlanLifetimeTest, AllFilteredVectorQueryStillValidatesQueryParams) {
  ScopedTempDir dir("all_filtered_param_validation_test");
  ASSERT_TRUE(dir.ok());

  CollectionSchema schema("hnsw_param_validation");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "tag", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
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

  // Passing base QueryParams(IndexType::HNSW) instead of HnswQueryParams must
  // fail identically whether the filter matches documents or filters all out.
  for (const std::string &filter : {"tag = 1", "tag = 999"}) {
    SCOPED_TRACE(filter);
    SearchQuery q;
    q.topk_ = 4;
    q.filter_ = filter;
    q.target_.field_name_ = "vec";
    q.target_.set_vector(raw_qvec);
    q.target_.query_params_ = std::make_shared<QueryParams>(IndexType::HNSW);
    auto res = col->query(q);
    EXPECT_FALSE(res.has_value())
        << "Expected invalid base QueryParams to be rejected for filter: "
        << filter;
  }

  // Valid HnswQueryParams with zero-hit filter still succeeds with empty
  // result.
  SearchQuery valid_q;
  valid_q.topk_ = 4;
  valid_q.filter_ = "tag = 999";
  valid_q.target_.field_name_ = "vec";
  valid_q.target_.set_vector(raw_qvec);
  valid_q.target_.query_params_ = std::make_shared<HnswQueryParams>(32);
  auto valid_res = col->query(valid_q);
  ASSERT_TRUE(valid_res.has_value()) << valid_res.error().message();
  EXPECT_TRUE(valid_res.value().empty());

  ASSERT_TRUE(col->close().ok());
}

}  // namespace
}  // namespace zvec::sqlengine
