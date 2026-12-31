// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <atomic>
#include <cmath>
#include <limits>
#include <random>
#include <thread>
#include <utility>
#include <gtest/gtest.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/collection.h>
#include "db/common/file_helper.h"
#include "db/index/common/version_manager.h"
#include "../ailego/buffer/pool_payload_budget.h"

using namespace zvec;

namespace {

SearchQuery MakeSearchQuery(const std::string &field,
                            const std::vector<float> &vector,
                            const QueryParams::Ptr &params, int topk) {
  SearchQuery query;
  query.topk_ = topk;
  query.target_.field_name_ = field;
  query.target_.query_params_ = params;
  query.target_.set_vector(
      std::string(reinterpret_cast<const char *>(vector.data()),
                  vector.size() * sizeof(float)));
  return query;
}

}  // namespace

TEST(QueryInternalIdsTest, NativeTopkMatchesQueryBounds) {
  const std::string path = "test_query_internal_ids_topk_bounds";
  FileHelper::RemoveDirectory(path);
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  CollectionSchema schema("fast_topk_bounds");
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, uint32_t{8}, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  ASSERT_TRUE(created);
  ASSERT_TRUE(created.value()->close().ok());
  auto opened = Collection::Open(path, CollectionOptions{true, true});
  ASSERT_TRUE(opened);
  auto reader = std::move(opened.value());
  std::vector<float> vector(8, 0.0f);
  auto query = MakeSearchQuery("vector", vector, nullptr, 0);
  for (int topk : {-1, std::numeric_limits<int>::min(), 100001,
                   std::numeric_limits<int>::max()}) {
    query.topk_ = topk;
    auto normal = reader->query(query);
    auto internal_ids = reader->query_internal_ids(query);
    ASSERT_FALSE(normal);
    ASSERT_FALSE(internal_ids);
    EXPECT_EQ(normal.error().code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(internal_ids.error().code(), normal.error().code());
    EXPECT_EQ(internal_ids.error().message(), normal.error().message());
  }
  // Native query allows zero; the public Python API requires a positive int.
  for (int topk : {0, 1, 100000}) {
    query.topk_ = topk;
    auto normal = reader->query(query);
    auto internal_ids = reader->query_internal_ids(query);
    ASSERT_TRUE(normal);
    ASSERT_TRUE(internal_ids);
    EXPECT_TRUE(normal->empty());
    EXPECT_EQ(internal_ids->ids.size(), static_cast<size_t>(topk));
    for (auto id : internal_ids->ids) EXPECT_EQ(id, -1);
  }
  // This projection always returns internal IDs, so include_doc_id is
  // redundant rather than an unsupported materialization request.
  query.topk_ = 1;
  query.include_doc_id_ = true;
  ASSERT_TRUE(reader->query_internal_ids(query));
  // Zero must not bypass vector validation.
  auto invalid_query =
      MakeSearchQuery("vector", std::vector<float>(7), nullptr, 0);
  auto invalid = reader->query_internal_ids(invalid_query);
  ASSERT_FALSE(invalid);
  EXPECT_EQ(invalid.error().code(), StatusCode::INVALID_ARGUMENT);
  auto resolved = reader->resolve_internal_ids({-1, 0, 42});
  ASSERT_TRUE(resolved) << resolved.error().message();
  ASSERT_EQ(resolved->size(), 3);
  EXPECT_FALSE((*resolved)[0].has_value());
  EXPECT_FALSE((*resolved)[1].has_value());
  EXPECT_FALSE((*resolved)[2].has_value());
  auto invalid_id = reader->resolve_internal_ids({-2});
  ASSERT_FALSE(invalid_id);
  EXPECT_EQ(invalid_id.error().code(), StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(reader->close().ok());
  reader.reset();
  FileHelper::RemoveDirectory(path);
}

TEST(QueryInternalIdsTest, ConcurrentFieldsFromFirstQueryThroughClose) {
  const std::string path = "test_query_internal_ids_concurrent_fields";
  FileHelper::RemoveDirectory(path);
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  CollectionSchema schema("query_internal_ids_fields");
  schema.add_field(std::make_shared<FieldSchema>(
      "flat", DataType::VECTOR_FP32, uint32_t{32}, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  schema.add_field(std::make_shared<FieldSchema>(
      "graph", DataType::VECTOR_FP32, uint32_t{64}, false,
      std::make_shared<HnswIndexParams>(MetricType::L2, 16, 64)));
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  ASSERT_TRUE(created) << created.error().message();
  auto writer = std::move(created.value());
  std::mt19937 rng(761);
  std::normal_distribution<float> normal;
  auto make_vector = [&](size_t dimension) {
    std::vector<float> vector(dimension);
    for (auto &value : vector) value = normal(rng);
    return vector;
  };
  std::vector<Doc> docs;
  for (int i = 0; i < 128; ++i) {
    Doc doc;
    doc.set_pk("doc-" + std::to_string(i));
    doc.set<std::vector<float>>("flat", make_vector(32));
    doc.set<std::vector<float>>("graph", make_vector(64));
    docs.push_back(std::move(doc));
  }
  auto inserted = writer->insert(docs);
  ASSERT_TRUE(inserted) << inserted.error().message();
  for (const auto &status : inserted.value()) ASSERT_TRUE(status.ok());
  ASSERT_TRUE(writer->optimize(OptimizeOptions{1}).ok());

  struct Request {
    std::string field;
    std::vector<float> vector;
    QueryParams::Ptr params;
    int topk;
    InternalIdsQueryResult expected;
  };
  std::vector<Request> requests{
      {"flat", make_vector(32), nullptr, 1, {}},
      {"graph", make_vector(64), std::make_shared<HnswQueryParams>(32), 7, {}},
      {"graph", make_vector(64), std::make_shared<HnswQueryParams>(64), 13, {}},
      {"graph", make_vector(64), nullptr, 17, {}}};
  // Compute expectations on the writer so the reader below has never searched.
  for (auto &request : requests) {
    SearchQuery query;
    query.topk_ = request.topk;
    query.target_.field_name_ = request.field;
    query.target_.query_params_ = request.params;
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(request.vector.data()),
                    request.vector.size() * sizeof(float)));
    auto expected = writer->query(query);
    ASSERT_TRUE(expected) << expected.error().message();
    ASSERT_EQ(expected->size(), request.topk);
    for (const auto &doc : expected.value()) {
      request.expected.ids.push_back(std::stoll(doc->pk().substr(4)));
      request.expected.scores.push_back(doc->score());
    }
  }
  ASSERT_TRUE(writer->close().ok());
  writer.reset();
  auto opened = Collection::Open(path, CollectionOptions{true, true});
  ASSERT_TRUE(opened) << opened.error().message();
  auto reader = std::move(opened.value());
  for (const auto &request : requests) {
    auto resolved = reader->resolve_internal_ids(request.expected.ids);
    ASSERT_TRUE(resolved) << resolved.error().message();
    ASSERT_EQ(resolved->size(), request.expected.ids.size());
    for (size_t i = 0; i < resolved->size(); ++i) {
      ASSERT_TRUE((*resolved)[i].has_value());
      EXPECT_EQ((*resolved)[i].value(),
                "doc-" + std::to_string(request.expected.ids[i]));
    }
  }

  std::atomic<bool> start{false}, closing{false}, stop{false}, failed{false};
  std::atomic<size_t> completed{0};
  std::vector<std::thread> threads;
  for (size_t worker = 0; worker < requests.size(); ++worker) {
    threads.emplace_back([&, worker] {
      while (!start.load()) std::this_thread::yield();
      for (size_t repeat = 0; !stop.load(); ++repeat) {
        const auto &request = requests[(worker + repeat) % requests.size()];
        const auto query = MakeSearchQuery(request.field, request.vector,
                                           request.params, request.topk);
        auto result = reader->query_internal_ids(query, true);
        if (!result) {
          EXPECT_TRUE(closing.load()) << result.error().message();
          EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
          EXPECT_NE(result.error().message().find("closed"), std::string::npos);
          failed.store(true);
          break;
        }
        EXPECT_EQ(result->ids, request.expected.ids);
        for (size_t i = 0; i < result->scores.size(); ++i) {
          EXPECT_NEAR(result->scores[i], request.expected.scores[i], 1e-4f);
        }
        ++completed;
      }
    });
  }
  start.store(true);
  while (completed.load() < 128 && !failed.load()) std::this_thread::yield();
  closing.store(true);
  const auto closed = reader->close();
  stop.store(true);
  for (auto &thread : threads) thread.join();
  EXPECT_TRUE(closed.ok()) << closed.message();
  const auto after_close_query = MakeSearchQuery(
      "flat", requests[0].vector, requests[0].params, requests[0].topk);
  auto after_close = reader->query_internal_ids(after_close_query);
  ASSERT_FALSE(after_close);
  EXPECT_NE(after_close.error().message().find("closed"), std::string::npos);
  auto resolve_after_close = reader->resolve_internal_ids({0});
  ASSERT_FALSE(resolve_after_close);
  EXPECT_NE(resolve_after_close.error().message().find("closed"),
            std::string::npos);
  reader.reset();
  FileHelper::RemoveDirectory(path);
}

TEST(QueryInternalIdsTest, PreservesOrdinalsAfterReopenAndCompaction) {
  const std::string path = "test_query_internal_ids_identity_doc_ids";
  FileHelper::RemoveDirectory(path);
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  CollectionSchema schema("query_internal_ids_identity");
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, uint32_t{32}, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  ASSERT_TRUE(created) << created.error().message();
  auto writer = std::move(created.value());
  auto insert_range = [&](int begin, int end) {
    std::vector<Doc> docs;
    for (int i = begin; i < end; ++i) {
      Doc doc;
      doc.set_pk(std::to_string(i));
      doc.set<std::vector<float>>("vector", std::vector<float>(32, i));
      docs.push_back(std::move(doc));
    }
    auto inserted = writer->insert(docs);
    ASSERT_TRUE(inserted) << inserted.error().message();
    for (const auto &status : inserted.value()) ASSERT_TRUE(status.ok());
  };
  auto reopen_writer = [&] {
    auto reopened = Collection::Open(path, CollectionOptions{});
    ASSERT_TRUE(reopened) << reopened.error().message();
    writer = std::move(reopened.value());
  };
  auto erase = [&](const std::vector<std::string> &keys) {
    auto deleted = writer->delete_(keys);
    ASSERT_TRUE(deleted) << deleted.error().message();
    for (const auto &status : deleted.value()) ASSERT_TRUE(status.ok());
  };
  auto check_reader = [&](size_t live_rows, int64_t nearest, int64_t farthest) {
    ASSERT_TRUE(writer->close().ok());
    writer.reset();
    auto opened = Collection::Open(path, CollectionOptions{true, true});
    ASSERT_TRUE(opened) << opened.error().message();
    auto reader = std::move(opened.value());
    const auto query =
        MakeSearchQuery("vector", std::vector<float>(32, 4.1f), nullptr, 20);
    auto expected = reader->query(query);
    ASSERT_TRUE(expected) << expected.error().message();
    ASSERT_EQ(expected->size(), live_rows);
    for (bool scores : {false, true}) {
      auto actual = reader->query_internal_ids(query, scores);
      ASSERT_TRUE(actual) << actual.error().message();
      ASSERT_EQ(actual->ids.size(), query.topk_);
      EXPECT_EQ(actual->ids.front(), nearest);
      EXPECT_EQ(actual->ids[live_rows - 1], farthest);
      auto resolved = reader->resolve_internal_ids(actual->ids);
      ASSERT_TRUE(resolved) << resolved.error().message();
      ASSERT_EQ(resolved->size(), actual->ids.size());
      for (size_t i = 0; i < actual->ids.size(); ++i) {
        if (i < expected->size()) {
          EXPECT_EQ(actual->ids[i], std::stoll(expected.value()[i]->pk()));
          ASSERT_TRUE((*resolved)[i].has_value());
          EXPECT_EQ((*resolved)[i].value(), expected.value()[i]->pk());
          if (scores) {
            EXPECT_FLOAT_EQ(actual->scores[i], expected.value()[i]->score());
          }
        } else {
          EXPECT_EQ(actual->ids[i], -1);
          EXPECT_FALSE((*resolved)[i].has_value());
          if (scores) EXPECT_TRUE(std::isnan(actual->scores[i]));
        }
      }
    }
    ASSERT_TRUE(reader->close().ok());
  };

  ASSERT_NO_FATAL_FAILURE(insert_range(0, 16));
  ASSERT_TRUE(writer->optimize(OptimizeOptions{1}).ok());
  ASSERT_NO_FATAL_FAILURE(check_reader(16, 4, 15));

  // Cross the purge threshold while keeping both ends of the ID range.
  ASSERT_NO_FATAL_FAILURE(reopen_writer());
  ASSERT_NO_FATAL_FAILURE(erase({"1", "3", "5", "7", "9", "11"}));
  ASSERT_NO_FATAL_FAILURE(check_reader(10, 4, 15));

  ASSERT_NO_FATAL_FAILURE(reopen_writer());
  ASSERT_TRUE(writer->optimize(OptimizeOptions{1}).ok());
  ASSERT_NO_FATAL_FAILURE(check_reader(10, 4, 15));

  // The compacted segment now filters local row 2 (global ID 4).
  // The next segment must still return its own row 2 (global ID 18).
  ASSERT_NO_FATAL_FAILURE(reopen_writer());
  ASSERT_NO_FATAL_FAILURE(erase({"4"}));
  ASSERT_NO_FATAL_FAILURE(insert_range(16, 19));
  ASSERT_NO_FATAL_FAILURE(check_reader(12, 6, 18));

  // A stale count equal to all seven tombstones must not hide the live
  // deletion of ID 4. The compacted segment has only six physical holes.
  {
    auto manager = VersionManager::Recovery(path);
    ASSERT_TRUE(manager) << manager.error().message();
    auto version = (*manager)->get_current_version();
    auto metas = version.persisted_segment_metas();
    ASSERT_FALSE(metas.empty());
    ASSERT_EQ(metas.front()->compacted_deletes(), 6u);
    metas.front()->set_compacted_deletes(7);
    ASSERT_TRUE((*manager)->commit(std::move(version)).ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen_writer());
  ASSERT_NO_FATAL_FAILURE(check_reader(12, 6, 18));
  FileHelper::RemoveDirectory(path);
}

TEST(QueryInternalIdsTest, ReadsRefineParametersOnEveryCall) {
  const std::string path = "test_fast_search_refine_scale";
  FileHelper::RemoveDirectory(path);
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  CollectionSchema schema("fast_search");
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, uint32_t{32}, false,
      std::make_shared<FlatIndexParams>(MetricType::L2, QuantizeType::INT8)));
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  ASSERT_TRUE(created) << created.error().message();
  auto writer = std::move(created.value());
  std::mt19937 rng(712);
  std::normal_distribution<float> normal;
  std::vector<Doc> docs;
  for (int i = 0; i < 512; ++i) {
    Doc doc;
    doc.set_pk(std::to_string(i));
    std::vector<float> vector(32);
    for (auto &v : vector) v = normal(rng);
    doc.set<std::vector<float>>("vector", vector);
    docs.push_back(std::move(doc));
  }
  auto inserted = writer->insert(docs);
  ASSERT_TRUE(inserted) << inserted.error().message();
  for (const auto &status : inserted.value()) ASSERT_TRUE(status.ok());
  ASSERT_TRUE(writer->optimize(OptimizeOptions{1}).ok());
  ASSERT_TRUE(writer->close().ok());
  auto opened = Collection::Open(path, CollectionOptions{true, true});
  ASSERT_TRUE(opened) << opened.error().message();
  auto reader = std::move(opened.value());
  auto param = std::make_shared<FlatQueryParams>(true);
  for (float scale : {1.0f, 3.0f, 7.0f, 1.0f}) {
    param->set_scale_factor(scale);
    for (int repeat = 0; repeat < 10; ++repeat) {
      std::vector<float> vector(32);
      for (auto &v : vector) v = normal(rng);
      const auto query = MakeSearchQuery("vector", vector, param, 10);
      auto expected = reader->query(query);
      ASSERT_TRUE(expected) << expected.error().message();
      auto actual = reader->query_internal_ids(query, true);
      ASSERT_TRUE(actual) << actual.error().message();
      ASSERT_EQ(actual->ids.size(), expected->size());
      for (size_t i = 0; i < expected->size(); ++i) {
        EXPECT_EQ(actual->ids[i], std::stoll(expected.value()[i]->pk()));
        EXPECT_FLOAT_EQ(actual->scores[i], expected.value()[i]->score());
      }
    }
  }
  // Simultaneous calls must not share mutable topk/refiner parameters, even
  // when one caller requests defaults and another switches refinement off.
  const std::vector<int> topks{1, 17, 3, 10};
  const std::vector<QueryParams::Ptr> params{
      nullptr, std::make_shared<FlatQueryParams>(false),
      std::make_shared<FlatQueryParams>(true, 3.0f),
      std::make_shared<FlatQueryParams>(true, 7.0f)};
  std::vector<std::vector<float>> queries(4, std::vector<float>(32));
  std::vector<InternalIdsQueryResult> expected;
  for (size_t i = 0; i < queries.size(); ++i) {
    for (auto &value : queries[i]) value = normal(rng);
    const auto query =
        MakeSearchQuery("vector", queries[i], params[i], topks[i]);
    auto result = reader->query_internal_ids(query, true);
    ASSERT_TRUE(result) << result.error().message();
    expected.push_back(std::move(result.value()));
  }
  std::atomic<bool> start{false};
  std::vector<std::thread> threads;
  for (size_t worker = 0; worker < queries.size(); ++worker) {
    threads.emplace_back([&, worker] {
      while (!start.load()) std::this_thread::yield();
      for (size_t repeat = 0; repeat < 40; ++repeat) {
        const size_t i = (worker + repeat) % queries.size();
        const auto query =
            MakeSearchQuery("vector", queries[i], params[i], topks[i]);
        auto result = reader->query_internal_ids(query, true);
        ASSERT_TRUE(result) << result.error().message();
        EXPECT_EQ(result->ids, expected[i].ids);
        EXPECT_EQ(result->scores, expected[i].scores);
      }
    });
  }
  start.store(true);
  for (auto &thread : threads) thread.join();

  ASSERT_TRUE(reader->close().ok());
  reader.reset();
  FileHelper::RemoveDirectory(path);
}
