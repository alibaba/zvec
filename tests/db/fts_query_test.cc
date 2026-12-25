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

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_encoder_pool.h"
#include "db/index/column/fts_column/fts_file_lifetime.h"
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/local_wal_file.h"
#include "db/index/storage/wal/wal_file.h"
#include "zvec/db/collection.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/options.h"
#include "zvec/db/schema.h"
#include "zvec/db/status.h"
#include "zvec/db/type.h"

using namespace zvec;

static const std::string kTestPath = "./test_fts_query";

class FtsQueryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64u << 20));
    FileHelper::RemoveDirectory(kTestPath);
  }
  void TearDown() override {
    FileHelper::RemoveDirectory(kTestPath);
  }

  // Create a schema with one STRING field (for forward) and one FTS field.
  static CollectionSchema::Ptr CreateFtsSchema() {
    auto schema = std::make_shared<CollectionSchema>("fts_demo");
    // A simple scalar field for forward store
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    // FTS indexed field
    schema->add_field(
        std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                      std::make_shared<FtsIndexParams>()));
    // A vector field is required for Collection to work (segment open expects
    // at least one vector field in the normal schema path).
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return schema;
  }

  static CollectionSchema::Ptr CreateNGramFtsSchema() {
    auto schema = std::make_shared<CollectionSchema>("ngram_fts_demo");
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    auto fts_params = std::make_shared<FtsIndexParams>(
        "ngram", std::vector<std::string>{},
        R"({"ngram_min":2,"ngram_max":2,"token_chars":["letter"]})");
    schema->add_field(std::make_shared<FieldSchema>(
        "content", DataType::STRING, false, std::move(fts_params)));
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return schema;
  }

  static Doc MakeDoc(uint64_t id, const std::string &title,
                     const std::string &content) {
    Doc doc;
    doc.set_pk("pk_" + std::to_string(id));
    doc.set<std::string>("title", title);
    doc.set<std::string>("content", content);
    // dummy vector
    doc.set<std::vector<float>>("vec", std::vector<float>(4, float(id + 0.1)));
    return doc;
  }
};

TEST_F(FtsQueryTest,
       NewCollectionPersistsFormatAndOptimizePublishesSealedIndex) {
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(collection);
  std::vector<Doc> docs{MakeDoc(0, "one", "searchable")};
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE((*collection)->close().ok());
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection);
  auto optimized = (*collection)->optimize({});
  ASSERT_TRUE(optimized.ok()) << optimized.message();
  ASSERT_TRUE((*collection)->close().ok());
  auto recovered = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(recovered);
  const auto version = (*recovered)->get_current_version();
  EXPECT_TRUE(version.prefer_sealed_fts());
  EXPECT_TRUE(version.use_fts_runs());
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  const auto &blocks =
      version.persisted_segment_metas().front()->persisted_blocks();
  EXPECT_TRUE(std::any_of(blocks.begin(), blocks.end(), [](const auto &block) {
    return block.fts_base_.has_value();
  }));
}

TEST_F(FtsQueryTest, WalSyncFollowsRunWriterAcrossCheckpointsAndReopen) {
  CollectionOptions options{false, true, DEFAULT_MAX_BUFFER_SIZE, 0};
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), options);
  ASSERT_TRUE(collection) << collection.error().message();

  auto insert = [&](uint64_t id) {
    std::vector<Doc> docs{MakeDoc(id, "one", "searchable")};
    auto inserted = (*collection)->insert(docs);
    ASSERT_TRUE(inserted && inserted->front().ok());
  };
  for (uint64_t id = 0; id < 2; ++id) {
    const auto before = LocalWalFile::TotalSyncCount();
    ASSERT_NO_FATAL_FAILURE(insert(id));
    ASSERT_TRUE((*collection)->sync_wal().ok());
    ASSERT_TRUE((*collection)->sync_wal().ok());
    EXPECT_EQ(before + 1, LocalWalFile::TotalSyncCount());
    // The checkpoint must sync the empty successor epoch before publishing it.
    ASSERT_TRUE((*collection)->flush().ok());
    EXPECT_EQ(before + 2, LocalWalFile::TotalSyncCount());
    ASSERT_TRUE((*collection)->sync_wal().ok());
    EXPECT_EQ(before + 2, LocalWalFile::TotalSyncCount());
  }
  ASSERT_TRUE((*collection)->close().ok());
  options.wal_sync_interval_ms_ = 20;
  collection = Collection::Open(kTestPath, options);
  ASSERT_TRUE(collection) << collection.error().message();
  for (uint64_t id = 2; id < 4; ++id) {
    const auto before = LocalWalFile::TotalSyncCount();
    ASSERT_NO_FATAL_FAILURE(insert(id));
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (LocalWalFile::TotalSyncCount() == before &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    EXPECT_GT(LocalWalFile::TotalSyncCount(), before);
    ASSERT_TRUE((*collection)->flush().ok());
  }
  ASSERT_TRUE((*collection)->close().ok());
}

TEST_F(FtsQueryTest, UnrelatedDeletionAndTopKDoNotChangeOrScores) {
  for (bool mmap : {false, true}) {
    auto collection = Collection::CreateAndOpen(
        kTestPath + (mmap ? "/mapped" : "/pool"), *CreateFtsSchema(),
        CollectionOptions{false, mmap});
    ASSERT_TRUE(collection);
    std::vector<Doc> docs;
    for (uint32_t i = 0; i < 900; ++i) {
      const char *text = i == 0 || i == 512 ? "rare blue green"
                         : i == 899         ? "misc spare words"
                                            : "other blue green";
      docs.push_back(MakeDoc(i, "title", text));
    }
    auto inserted = (*collection)->insert(docs);
    ASSERT_TRUE(inserted);
    for (const auto &row : *inserted) {
      ASSERT_TRUE(row.ok());
    }
    ASSERT_TRUE((*collection)->optimize().ok());
    SearchQuery query;
    query.target_.field_name_ = "content";
    query.target_.clause_ = FtsClause{"", "rare blue green"};
    float expected = 0;
    for (bool deleted : {false, true}) {
      if (deleted) {
        auto status = (*collection)->delete_({"pk_899"});
        ASSERT_TRUE(status && status->front().ok());
      }
      for (int k : {1, 2}) {
        query.topk_ = k;
        auto hits = (*collection)->query(query);
        ASSERT_TRUE(hits);
        ASSERT_EQ(static_cast<size_t>(k), hits->size());
        if (k == 1) {
          EXPECT_EQ("pk_0", hits->front()->pk());
          if (!deleted) {
            expected = hits->front()->score();
          }
        }
        for (const auto &hit : *hits) {
          EXPECT_TRUE(hit->pk() == "pk_0" || hit->pk() == "pk_512");
          EXPECT_EQ(expected, hit->score());
        }
      }
    }
  }
}

TEST_F(FtsQueryTest, DeletedAndReplacedHitsDoNotConsumeFilteredTopK) {
  auto schema = CreateFtsSchema();
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "bucket", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>()))
                  .ok());
  auto collection = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(collection);
  auto make = [](int id, const std::string &text, int bucket) {
    auto doc = MakeDoc(id, "title", text);
    doc.set<int32_t>("bucket", bucket);
    return doc;
  };
  std::vector<Doc> docs{make(0, "red fox red fox", 1), make(1, "red fox", 1),
                        make(2, "red", 1), make(3, "red fox", 0)};
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE((*collection)->optimize().ok());
  auto removed = (*collection)->delete_({"pk_0"});
  ASSERT_TRUE(removed && removed->front().ok());
  std::vector<Doc> updates{make(1, "unrelated", 1), make(4, "red", 1)};
  auto replaced = (*collection)->upsert(updates);
  ASSERT_TRUE(replaced && replaced->front().ok() && replaced->back().ok());
  for (const auto *text : {"red", "red fox"}) {
    SearchQuery query;
    query.target_.field_name_ = "content";
    query.target_.clause_ = FtsClause{"", text};
    query.topk_ = 3;
    auto remaining = (*collection)->query(query);
    ASSERT_TRUE(remaining) << remaining.error().message();
    ASSERT_EQ(3u, remaining->size());
    for (const auto &hit : *remaining) {
      EXPECT_NE("pk_0", hit->pk());
      EXPECT_NE("pk_1", hit->pk());
    }
    query.filter_ = "bucket = 1";
    query.topk_ = 2;
    auto filtered = (*collection)->query(query);
    ASSERT_TRUE(filtered) << filtered.error().message();
    ASSERT_EQ(2u, filtered->size());
    EXPECT_NE(filtered->front()->pk(), filtered->back()->pk());
    for (const auto &hit : *filtered) {
      EXPECT_TRUE(hit->pk() == "pk_2" || hit->pk() == "pk_4");
    }
  }
}

TEST_F(FtsQueryTest, HybridRerankerCanWaitForInsertAndFlush) {
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> batch{MakeDoc(0, "before", "searchable")};
  auto inserted = (*collection)->insert(batch);
  ASSERT_TRUE(inserted && inserted->front().ok());

  MultiQuery query;
  query.queries.resize(2);
  auto &text = query.queries[0].target_;
  text.field_name_ = "content";
  text.clause_ = FtsClause{"", "searchable"};
  auto &vector = query.queries[1].target_;
  vector.field_name_ = "vec";
  const std::vector<float> values(4, 1.0f);
  vector.set_vector(std::string(reinterpret_cast<const char *>(values.data()),
                                values.size() * sizeof(float)));

  std::future<Status> write;
  query.rerank =
      reranker::CallbackParams{[&](const std::vector<DocPtrList> &results,
                                   const std::vector<FieldSchema::Ptr> &, int) {
        write = std::async(std::launch::async, [&]() -> Status {
          std::vector<Doc> next{MakeDoc(1, "after", "searchable")};
          auto result = (*collection)->insert(next);
          if (!result || !result->front().ok()) {
            return result ? result->front() : result.error();
          }
          return (*collection)->flush();
        });
        EXPECT_EQ(std::future_status::ready,
                  write.wait_for(std::chrono::seconds(10)));
        return results.front();
      }};
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_TRUE(write.valid());
  ASSERT_TRUE(write.get().ok());
  ASSERT_EQ(1u, hits->size());
  EXPECT_EQ("pk_0", hits->front()->pk_ref());
}

TEST_F(FtsQueryTest, ReopenRecoversZeroFilledEpochTailAfterLength) {
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(collection);
  std::vector<Doc> batch{MakeDoc(0, "before", "searchable")};
  auto inserted = (*collection)->insert(batch);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  {
    auto manager = VersionManager::Recovery(kTestPath);
    ASSERT_TRUE(manager);
    auto writing = (*manager)->get_current_version().writing_segment_meta();
    ASSERT_TRUE(writing && writing->writing_fts_checkpoint());
    auto path = FileHelper::MakeWalEpochPath(
        FileHelper::MakeSegmentPath(kTestPath, writing->id()),
        writing->writing_fts_checkpoint()->wal_epoch);
    std::ofstream out(path, std::ios::app | std::ios::binary);
    out.write("\x00\x02\x00\x00", 4);
    out.close();
    ASSERT_TRUE(out);
    std::filesystem::resize_file(path, std::filesystem::file_size(path) + 8192);
  }
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection) << collection.error().message();
  batch = {MakeDoc(1, "after", "searchable")};
  inserted = (*collection)->insert(batch);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection) << collection.error().message();
  SearchQuery query;
  query.target_.field_name_ = "content";
  query.target_.clause_ = FtsClause{"", "searchable"};
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  std::set<std::string> keys;
  for (const auto &hit : *hits) {
    keys.insert(hit->pk());
  }
  EXPECT_EQ((std::set<std::string>{"pk_0", "pk_1"}), keys);
}

TEST_F(FtsQueryTest, QueryLimitsApplyBeforeDedupAndEmptyPlans) {
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(collection);
  std::string repeated, unique;
  for (size_t i = 0; i <= fts::kMaxQueryTerms; ++i) {
    repeated += "red ";
    unique += "word" + std::to_string(i) + " ";
  }
  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 1;
  for (const char *filter : {"", "title = 'absent'"}) {
    query.filter_ = filter;
    for (const auto &clause : {FtsClause{"", repeated}, FtsClause{"", unique},
                               FtsClause{repeated, ""}}) {
      query.target_.clause_ = clause;
      auto hits = (*collection)->query(query);
      ASSERT_FALSE(hits);
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, hits.error().code());
    }
    std::vector<Doc> docs{MakeDoc(0, "one", "red")};
    if (query.filter_.empty()) {
      ASSERT_TRUE((*collection)->insert(docs)->front().ok());
    }
  }
  query.filter_.clear();
  repeated.resize(repeated.size() - 4);
  query.target_.clause_ = FtsClause{"", repeated};
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits && hits->size() == 1);
}

TEST_F(FtsQueryTest, GroupByRejectsFtsTargetOnWritingSegment) {
  auto collection =
      Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> batch{MakeDoc(0, "group", "searchable")};
  auto inserted = (*collection)->insert(batch);
  ASSERT_TRUE(inserted && inserted->front().ok());

  GroupByVectorQuery query;
  query.group_by_field_name_ = "title";
  query.target_.field_name_ = "content";
  FtsClause clause;
  clause.match_string_ = "searchable";
  query.target_.clause_ = std::move(clause);
  auto groups = (*collection)->group_by_query(query);
  ASSERT_FALSE(groups);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, groups.error().code());
}

TEST_F(FtsQueryTest, LowercasesLongWordsBeforeAndAfterFlush) {
  CollectionSchema schema("long_lowercase");
  for (const auto *name : {"whitespace", "standard"}) {
    auto params = std::make_shared<FtsIndexParams>(
        name, std::vector<std::string>{"lowercase"},
        std::string_view(name) == "standard" ? R"({"max_token_length":1048576})"
                                             : "");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, false, params))
                    .ok());
  }
  auto collection = Collection::CreateAndOpen(kTestPath, schema, {});
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs;
  const std::array<size_t, 3> sizes{512u, 2000u, fts::kMaxTokenBytes};
  for (size_t size : sizes) {
    Doc doc;
    doc.set_pk(std::to_string(size));
    doc.set("whitespace", std::string(size, 'A'));
    doc.set("standard", std::string(size, 'A'));
    docs.push_back(std::move(doc));
  }
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted) << inserted.error().message();
  ASSERT_EQ(sizes.size(), inserted->size());
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  auto check = [&] {
    for (const auto *field : {"whitespace", "standard"}) {
      for (size_t size : sizes) {
        for (char letter : {'a', 'A'}) {
          SearchQuery query;
          query.target_.field_name_ = field;
          query.target_.clause_ = FtsClause{"", std::string(size, letter)};
          query.topk_ = 2;
          auto hits = (*collection)->query(query);
          ASSERT_TRUE(hits) << hits.error().message();
          ASSERT_EQ(1u, hits->size());
          EXPECT_EQ(std::to_string(size), hits->front()->pk_ref());
        }
      }
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE((*collection)->flush().ok());
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_F(FtsQueryTest, MatchStringFindsLongTokenBeforeAndAfterSeal) {
  CollectionSchema schema("long_token");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>("whitespace")))
                  .ok());
  const std::string key(fts::kMaxTokenBytes, 'q');
  Doc doc;
  doc.set_pk("long");
  doc.set("body", key);
  std::vector<Doc> batch{std::move(doc)};
  SearchQuery query;
  query.target_.field_name_ = "body";
  FtsClause clause;
  clause.match_string_ = key;
  query.target_.clause_ = std::move(clause);
  query.topk_ = 1;
  for (bool mmap : {false, true}) {
    SCOPED_TRACE(mmap);
    auto collection =
        Collection::CreateAndOpen(kTestPath, schema, {false, mmap});
    ASSERT_TRUE(collection) << collection.error().message();
    auto check = [&] {
      auto hits = (*collection)->query(query);
      ASSERT_TRUE(hits) << hits.error().message();
      ASSERT_EQ(1u, hits->size());
      EXPECT_EQ("long", hits->front()->pk_ref());
    };
    auto inserted = (*collection)->insert(batch);
    ASSERT_TRUE(inserted && inserted->front().ok());
    ASSERT_NO_FATAL_FAILURE(check());
    ASSERT_TRUE((*collection)->flush().ok());
    ASSERT_TRUE((*collection)->close().ok());
    collection = Collection::Open(kTestPath, {false, mmap});
    ASSERT_TRUE(collection) << collection.error().message();
    ASSERT_NO_FATAL_FAILURE(check());
    ASSERT_TRUE((*collection)->optimize().ok());
    ASSERT_NO_FATAL_FAILURE(check());
    ASSERT_TRUE((*collection)->destroy().ok());
  }
}

TEST_F(FtsQueryTest, FirstIndexAfterCreationSelectsRunWriter) {
  auto schema = CreateFtsSchema();
  ASSERT_TRUE(schema->drop_index("content").ok());
  auto collection = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(collection);
  std::vector<Doc> batch{MakeDoc(0, "one", "before")};
  ASSERT_TRUE((*collection)->insert(batch)->front().ok());
  auto status =
      (*collection)
          ->create_index("content", std::make_shared<FtsIndexParams>());
  ASSERT_TRUE(status.ok()) << status.message();
  batch = {MakeDoc(1, "two", "after")};
  ASSERT_TRUE((*collection)->insert(batch)->front().ok());
  ASSERT_TRUE((*collection)->close().ok());
  auto recovered = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(recovered);
  EXPECT_TRUE((*recovered)->get_current_version().use_fts_runs());
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection);
  SearchQuery request;
  request.target_.field_name_ = "content";
  FtsClause clause;
  clause.query_string_ = "after";
  request.target_.clause_ = clause;
  request.topk_ = 10;
  auto results = (*collection)->query(request);
  ASSERT_TRUE(results && results->size() == 1);
  EXPECT_EQ(results->front()->pk_ref(), "pk_1");
  clause.query_string_ = "before";
  request.target_.clause_ = clause;
  results = (*collection)->query(request);
  ASSERT_TRUE(results && results->size() == 1);
  EXPECT_EQ(results->front()->pk_ref(), "pk_0");
}

TEST_F(FtsQueryTest, BasicFtsQuery) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();

  // Insert documents
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world from zvec"));
  docs.push_back(MakeDoc(1, "guide", "hello foo bar"));
  docs.push_back(MakeDoc(2, "faq", "baz qux nothing here"));
  docs.push_back(MakeDoc(3, "tips", "hello hello hello world"));

  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value()) << insert_res.error().message();

  // FTS query: search for "hello"
  SearchQuery vq;
  vq.target_.field_name_ = "content";
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "hello";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_TRUE(query_res.has_value()) << query_res.error().message();

  auto &results = query_res.value();
  // Documents 0, 1, 3 contain "hello"; document 2 does not.
  ASSERT_GE(results.size(), 2u);
  ASSERT_LE(results.size(), 3u);
}

TEST_F(FtsQueryTest, RunWriterCheckpointReplacementAndSeal) {
  for (bool mmap : {false, true}) {
    SCOPED_TRACE(mmap);
    auto schema = CreateFtsSchema();
    schema->set_max_doc_count_per_segment(1000);
    CollectionOptions options{false, mmap};
    auto created = Collection::CreateAndOpen(kTestPath, *schema, options);
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    auto check = [&](const std::string &term,
                     const std::set<std::string> &expected) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      FtsClause clause;
      clause.query_string_ = term;
      query.target_.clause_ = clause;
      query.topk_ = 10;
      auto result = collection->query(query);
      ASSERT_TRUE(result) << result.error().message();
      std::set<std::string> actual;
      for (const auto &doc : *result) {
        actual.insert(doc->pk_ref());
      }
      EXPECT_EQ(actual, expected);
    };
    std::vector<Doc> docs{MakeDoc(1, "one", "red red"),
                          MakeDoc(2, "two", "red blue")};
    auto written = collection->insert(docs);
    ASSERT_TRUE(written) << written.error().message();
    ASSERT_EQ(written->size(), 2);
    ASSERT_TRUE(written->at(0).ok());
    ASSERT_TRUE(written->at(1).ok());
    check("red", {"pk_1", "pk_2"});
    const auto dir = FileHelper::MakeSegmentPath(kTestPath, 0);
    const auto epoch = FileHelper::MakeWalEpochPath(dir, 1);
    auto queue = fts::FtsRetirementQueue::ForDirectory(kTestPath);
    auto pin = queue->track(epoch, false, false);
    const auto wal_bytes = std::filesystem::file_size(epoch);
    ASSERT_GT(wal_bytes, 0u);
    auto status = collection->flush();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(wal_bytes, queue->retired_bytes());
    EXPECT_TRUE(FileHelper::FileExists(epoch));
    pin.reset();
    ASSERT_TRUE(collection->flush().ok());
    EXPECT_EQ(0u, queue->retired_bytes());
    EXPECT_FALSE(FileHelper::FileExists(epoch));
    check("red", {"pk_1", "pk_2"});
    docs = {MakeDoc(1, "replaced", "green")};
    auto changed = collection->upsert(docs);
    ASSERT_TRUE(changed && changed->front().ok());
    check("red", {"pk_2"});
    check("green", {"pk_1"});
    status = collection->close();
    ASSERT_TRUE(status.ok()) << status.message();
    collection.reset();
    auto reopened = Collection::Open(kTestPath, options);
    ASSERT_TRUE(reopened) << reopened.error().message();
    collection = std::move(*reopened);
    check("green", {"pk_1"});
    auto deleted = collection->delete_({"pk_2"});
    ASSERT_TRUE(deleted && deleted->front().ok());
    status = collection->flush();  // delete-only epoch
    ASSERT_TRUE(status.ok()) << status.message();
    check("red", {});
    docs = {MakeDoc(3, "new", "green")};
    for (uint64_t id = 5; id < 1001; ++id) {
      docs.push_back(MakeDoc(id, "padding", "neutral"));
    }
    docs.push_back(MakeDoc(4, "successor", "green"));
    written = collection->insert(docs);
    ASSERT_TRUE(written) << written.error().message();
    for (const auto &entry : *written) {
      ASSERT_TRUE(entry.ok()) << entry.message();
    }
    check("green", {"pk_1", "pk_3", "pk_4"});
    for (const auto &entry : std::filesystem::directory_iterator(
             FileHelper::MakeSegmentPath(kTestPath, 0))) {
      EXPECT_NE(0u, entry.path().filename().u8string().find("wal.epoch."))
          << entry.path();
    }
    status = collection->close();
    ASSERT_TRUE(status.ok()) << status.message();
    collection.reset();
    auto version = VersionManager::Recovery(kTestPath);
    ASSERT_TRUE(version) << version.error().message();
    auto current = (*version)->get_current_version();
    EXPECT_TRUE(current.use_fts_runs());
    ASSERT_TRUE(current.writing_segment_meta()->writing_fts_checkpoint());
    EXPECT_EQ(
        current.writing_segment_meta()->writing_fts_checkpoint()->row_frontier,
        1);
    ASSERT_EQ(current.persisted_segment_metas().size(), 1);
    bool sealed = false;
    for (const auto &block :
         current.persisted_segment_metas().front()->persisted_blocks()) {
      if (block.type() == BlockType::FTS_INDEX) {
        sealed = block.fts_base_.has_value();
      }
    }
    EXPECT_TRUE(sealed);
    FileHelper::RemoveDirectory(kTestPath);
  }
}

TEST_F(FtsQueryTest, ReopensAndOptimizesLegacyManifestOver64MiB) {
  auto schema = CreateFtsSchema();
  schema->set_max_doc_count_per_segment(1000);
  auto collection = internal::CreateLegacyFtsCollection(kTestPath, *schema, {});
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs;
  std::vector<std::string> deleted;
  for (size_t i = 0; i <= 1000; ++i) {
    docs.push_back(MakeDoc(i, "old", i == 0 ? "searchable" : "other"));
    if (i > 0 && i <= 600) {
      deleted.push_back(docs.back().pk());
    }
  }
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  auto removed = (*collection)->delete_(deleted);
  ASSERT_TRUE(removed);
  for (const auto &status : *removed) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();

  const auto manifest = kTestPath + "/manifest.999";
  {
    auto manager = VersionManager::Recovery(kTestPath);
    ASSERT_TRUE(manager);
    ASSERT_TRUE(
        Version::Save(manifest, (*manager)->get_current_version()).ok());
    // A valid unknown length-delimited protobuf field containing 64 MiB.
    std::ofstream out(manifest, std::ios::binary | std::ios::app);
    out.write("\xA2\x06\x80\x80\x80\x20", 6);
    out.close();
    ASSERT_TRUE(out);
    std::filesystem::resize_file(
        manifest, std::filesystem::file_size(manifest) + (64u << 20));
  }
  ASSERT_FALSE(std::filesystem::exists(kTestPath + "/manifest.current"));
  SearchQuery query;
  query.target_.field_name_ = "content";
  query.target_.clause_ = FtsClause{"", "searchable"};
  for (bool read_only : {true, false}) {
    collection = Collection::Open(kTestPath, {read_only, true});
    ASSERT_TRUE(collection) << collection.error().message();
    if (!read_only) {
      auto status = (*collection)->optimize();
      ASSERT_TRUE(status.ok()) << status.message();
    }
    auto hits = (*collection)->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ("pk_0", hits->front()->pk_ref());
    ASSERT_TRUE((*collection)->close().ok());
    collection->reset();
  }
  EXPECT_TRUE(std::filesystem::exists(kTestPath + "/manifest.current"));
  auto manager = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(manager);
  EXPECT_EQ(1u,
            (*manager)->get_current_version().persisted_segment_metas().size());
}

TEST_F(FtsQueryTest, ExplicitMigrationIncludesPersistedLegacySegments) {
  auto schema = CreateFtsSchema();
  schema->set_max_doc_count_per_segment(1000);
  auto collection = internal::CreateLegacyFtsCollection(kTestPath, *schema, {});
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs;
  for (uint32_t i = 0; i <= 1000; ++i) {
    docs.push_back(MakeDoc(i, "row", i % 1000 == 0 ? "rare" : "common"));
  }
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &row : *inserted) {
    ASSERT_TRUE(row.ok()) << row.message();
  }
  auto migrated = internal::MigrateFtsWritingCollection(**collection);
  ASSERT_TRUE(migrated.ok()) << migrated.message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  auto manager = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  EXPECT_TRUE(version.use_fts_runs());
  EXPECT_TRUE(version.prefer_sealed_fts());
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  ASSERT_NE(nullptr, version.writing_segment_meta()->writing_fts_checkpoint());
  auto reopened = Collection::Open(kTestPath, {});
  ASSERT_TRUE(reopened) << reopened.error().message();
  SearchQuery request;
  request.target_.field_name_ = "content";
  FtsClause clause;
  clause.query_string_ = "rare";
  request.target_.clause_ = clause;
  request.topk_ = 2;
  auto hits = (*reopened)->query(request);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(hits->size(), 2u);
  EXPECT_NE(hits->at(0)->pk_ref(), hits->at(1)->pk_ref());
}

TEST_F(FtsQueryTest, LegacyWideRowsRemainReadableAfterWriterUpgrade) {
  auto schema = CreateFtsSchema();
  auto collection = internal::CreateLegacyFtsCollection(kTestPath, *schema, {});
  ASSERT_TRUE(collection);
  {
    std::vector<Doc> docs{
        MakeDoc(0, std::string(WalOperation::kPayloadLimit, 'x'), "original")};
    auto result = (*collection)->insert(docs);
    ASSERT_TRUE(result && result->front().ok());
  }
  ASSERT_TRUE((*collection)->optimize().ok());
  ASSERT_TRUE((*collection)->close().ok());
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection);
  // A partial update inherits the large ordinary column from the old row.
  std::vector<Doc> patch(1);
  patch[0].set_pk("pk_0");
  patch[0].set("content", std::string("replacement"));
  auto result = (*collection)->update(patch);
  ASSERT_TRUE(result && !result->front().ok());
  EXPECT_NE(std::string::npos,
            result->front().message().find("epoch WAL payload limit"));
  SearchQuery query;
  query.target_.field_name_ = "content";
  query.target_.clause_ = FtsClause{"", "original"};
  query.topk_ = 1;
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits && hits->size() == 1);
  EXPECT_EQ("pk_0", hits->front()->pk());
  patch[0].set("title", std::string("small"));
  result = (*collection)->update(patch);
  ASSERT_TRUE(result && result->front().ok());
  ASSERT_TRUE((*collection)->flush().ok());
}

TEST_F(FtsQueryTest, LegacyMigrationAndIndependentSnapshot) {
  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap);
    auto schema = CreateFtsSchema();
    CollectionOptions options{false, mmap};
    auto created =
        internal::CreateLegacyFtsCollection(kTestPath, *schema, options);
    ASSERT_TRUE(created) << created.error().message();
    auto source = std::move(*created);
    std::vector<Doc> docs{MakeDoc(0, "one", "green green blue"),
                          MakeDoc(1, "two", "green blue")};
    auto inserted = source->insert(docs);
    ASSERT_TRUE(inserted && inserted->size() == 2);
    for (const auto &row : *inserted) {
      ASSERT_TRUE(row.ok()) << row.message();
    }
    SearchQuery query;
    query.target_.field_name_ = "content";
    FtsClause clause;
    clause.query_string_ = "green";
    query.target_.clause_ = clause;
    query.topk_ = 10;
    auto before = source->query(query);
    ASSERT_TRUE(before && before->size() == 2);
    ASSERT_TRUE(source->flush().ok());
    auto dir = FileHelper::MakeSegmentPath(kTestPath, 0);
    for (const uint64_t epoch : {1, 3}) {
      WalOptions abandoned;
      abandoned.epoch = epoch;
      abandoned.create_new = true;
      WalFilePtr wal;
      ASSERT_EQ(0,
                WalFile::CreateAndOpen(FileHelper::MakeWalEpochPath(dir, epoch),
                                       abandoned, &wal));
      ASSERT_EQ(0, wal->flush());
      ASSERT_EQ(0, wal->close());
    }
    ASSERT_TRUE(source->close().ok());
    source.reset();
    auto old = VersionManager::Recovery(kTestPath);
    ASSERT_TRUE(old);
    EXPECT_FALSE((*old)->get_current_version().use_fts_runs());
    EXPECT_FALSE((*old)->get_current_version().prefer_sealed_fts());
    auto legacy = Collection::Open(kTestPath, options);
    ASSERT_TRUE(legacy) << legacy.error().message();
    source = std::move(*legacy);
    auto status = source->optimize({});
    ASSERT_TRUE(status.ok()) << status.message();
    auto compare = [&](Collection &collection) {
      auto after = collection.query(query);
      ASSERT_TRUE(after) << after.error().message();
      ASSERT_EQ(after->size(), before->size());
      for (size_t i = 0; i < before->size(); ++i) {
        EXPECT_EQ(after->at(i)->pk_ref(), before->at(i)->pk_ref());
        EXPECT_EQ(after->at(i)->score(), before->at(i)->score());
      }
    };
    compare(*source);
    auto migrated = VersionManager::Recovery(kTestPath);
    ASSERT_TRUE(migrated);
    const auto current = (*migrated)->get_current_version();
    EXPECT_TRUE(current.use_fts_runs());
    EXPECT_TRUE(current.prefer_sealed_fts());
    auto snapshot = kTestPath + ".snapshot";
    FileHelper::RemoveDirectory(snapshot);
    status = internal::SnapshotFtsWritingCollection(*source, snapshot);
    ASSERT_TRUE(status.ok()) << status.message();
    auto deleted = source->delete_({"pk_0"});
    ASSERT_TRUE(deleted && deleted->front().ok());
    status = source->close();
    ASSERT_TRUE(status.ok()) << status.message();
    source.reset();
    FileHelper::RemoveDirectory(kTestPath);
    auto copy = Collection::Open(snapshot, CollectionOptions{true, !mmap});
    ASSERT_TRUE(copy) << copy.error().message();
    compare(**copy);
    status = (*copy)->close();
    ASSERT_TRUE(status.ok()) << status.message();
    FileHelper::RemoveDirectory(snapshot);
  }
}

TEST_F(FtsQueryTest, EmptyWritingSnapshotCanAcceptTheFirstRow) {
  auto schema = CreateFtsSchema();
  CollectionOptions options{false, true};
  auto source = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(source) << source.error().message();
  EXPECT_FALSE(
      internal::SnapshotFtsWritingCollection(**source, kTestPath + "/child")
          .ok());
  auto snapshot = kTestPath + ".snapshot";
  FileHelper::RemoveDirectory(snapshot);
  bool reached_manifest = false;
  const auto failed = internal::SnapshotFtsWritingCollection(
      **source, snapshot,
      [&](DurableFile::Stage stage, const std::string &path) {
        if (stage == DurableFile::Stage::kWrite &&
            path ==
                ailego::FileHelper::PathJoin(snapshot, "manifest.current")) {
          reached_manifest = true;
          return Status::InternalError("injected snapshot manifest failure");
        }
        return Status::OK();
      });
  ASSERT_TRUE(reached_manifest);
  EXPECT_FALSE(failed.ok());
  EXPECT_FALSE(std::filesystem::exists(snapshot));
  auto status = internal::SnapshotFtsWritingCollection(**source, snapshot);
  ASSERT_TRUE(status.ok()) << status.message();
  auto copy = Collection::Open(snapshot, options);
  ASSERT_TRUE(copy) << copy.error().message();
  std::vector<Doc> docs{MakeDoc(1, "first", "green")};
  auto inserted = (*copy)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  status = (*copy)->close();
  ASSERT_TRUE(status.ok()) << status.message();
  FileHelper::RemoveDirectory(snapshot);
}

TEST_F(FtsQueryTest, RunFormatRebuildsAndDropsIndexesAcrossRollover) {
  auto schema = CreateFtsSchema();
  CollectionOptions options{false, true};
  auto col = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> batch{MakeDoc(0, "quick fox", "red green")};
  ASSERT_TRUE((*col)->insert(batch)->front().ok());
  auto status =
      (*col)->create_index("title", std::make_shared<FtsIndexParams>());
  ASSERT_TRUE(status.ok()) << status.message();
  batch = {MakeDoc(1, "quick bird", "blue")};
  ASSERT_TRUE((*col)->insert(batch)->front().ok());
  auto query = [](const std::string &field, const std::string &text) {
    SearchQuery request;
    request.target_.field_name_ = field;
    FtsClause clause;
    clause.query_string_ = text;
    request.target_.clause_ = clause;
    request.topk_ = 10;
    return request;
  };
  auto both = (*col)->query(query("title", "quick"));
  ASSERT_TRUE(both) << both.error().message();
  ASSERT_EQ(both->size(), 2);
  status = (*col)->create_index("title",
                                std::make_shared<FtsIndexParams>("whitespace"));
  ASSERT_TRUE(status.ok()) << status.message();
  status = (*col)->drop_index("content");
  ASSERT_TRUE(status.ok()) << status.message();
  status = (*col)->close();
  ASSERT_TRUE(status.ok()) << status.message();
  col = Collection::Open(kTestPath, options);
  ASSERT_TRUE(col) << col.error().message();
  both = (*col)->query(query("title", "quick"));
  ASSERT_TRUE(both) << both.error().message();
  EXPECT_EQ(both->size(), 2);
  EXPECT_FALSE((*col)->query(query("content", "green")).has_value());
  status = (*col)->drop_index("title");
  ASSERT_TRUE(status.ok()) << status.message();
  status = (*col)->create_index("content", std::make_shared<FtsIndexParams>());
  ASSERT_TRUE(status.ok()) << status.message();
  auto one = (*col)->query(query("content", "green"));
  ASSERT_TRUE(one) << one.error().message();
  ASSERT_EQ(one->size(), 1);
  EXPECT_EQ(one->front()->pk_ref(), "pk_0");
}

TEST_F(FtsQueryTest, FailedCompactionMoveReleasesItsTemporaryDirectories) {
  auto col = Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(col);
  std::vector<Doc> docs{MakeDoc(1, "one", "first")};
  ASSERT_TRUE((*col)->insert(docs)->front().ok());
  ASSERT_TRUE((*col)->optimize().ok());
  auto versions = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(versions);
  const auto next = (*versions)->get_current_version().next_segment_id();
  docs = {MakeDoc(2, "two", "second")};
  ASSERT_TRUE((*col)->insert(docs)->front().ok());
  // Sealing the second writer consumes 'next'; compaction owns the following
  // ID.
  auto occupied = FileHelper::MakeSegmentPath(kTestPath, next + 1);
  ASSERT_TRUE(std::filesystem::create_directories(occupied + "/keep"));
  EXPECT_FALSE((*col)->optimize().ok());
  EXPECT_TRUE(std::filesystem::exists(occupied + "/keep"));
  for (const auto &entry : std::filesystem::directory_iterator(kTestPath)) {
    EXPECT_NE(entry.path().extension(), ".tmp") << entry.path();
  }
  auto found = (*col)->fetch({"pk_1", "pk_2"});
  ASSERT_TRUE(found);
  EXPECT_TRUE(found->at("pk_1") && found->at("pk_2"));
  ASSERT_TRUE(FileHelper::RemoveDirectory(occupied));
  EXPECT_TRUE((*col)->optimize().ok());
}

static void WriteLegacyVectorSegment(const CollectionSchema &schema,
                                     std::vector<Doc> &docs) {
  auto collection = internal::CreateLegacyFtsCollection(kTestPath, schema, {});
  ASSERT_TRUE(collection);
  auto written = (*collection)->insert(docs);
  ASSERT_TRUE(written);
  for (const auto &status : *written) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  auto cursor = (*collection)->create_iterator();
  ASSERT_TRUE(cursor);
  (*cursor)->close();
  cursor->reset();
  ASSERT_TRUE((*collection)->close().ok());
}

TEST_F(FtsQueryTest, ReopenedLegacyVectorDdlSkipsRawAndQuantizedOrphans) {
  auto schema = CreateFtsSchema();
  std::vector<Doc> docs;
  for (int i = 0; i < 16; ++i) {
    docs.push_back(MakeDoc(i, "legacy", "green"));
  }
  ASSERT_NO_FATAL_FAILURE(WriteLegacyVectorSegment(*schema, docs));

  auto versions = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(versions);
  ASSERT_FALSE((*versions)->uses_commit_record());
  auto metas = (*versions)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(1u, metas.size());
  const auto segment = metas.front()->id();
  BlockID next = 0;
  for (const auto &block : metas.front()->persisted_blocks()) {
    next = std::max(next, block.id() + 1);
  }
  const auto raw = [&](BlockID id) {
    return FileHelper::MakeVectorIndexPath(kTestPath, "vec", segment, id);
  };
  const auto quant = [&](BlockID id) {
    return FileHelper::MakeQuantizeVectorIndexPath(kTestPath, "vec", segment,
                                                   id);
  };
  auto collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection);
  // Simulate pre-existing / non-reclaimed occupied raw and quantized paths
  // present when vector DDL allocates its output block IDs.
  const std::vector<std::string> create_occupied{raw(next), quant(next + 2)};
  for (const auto &path : create_occupied) {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out << "keep");
  }
  // Changing IP to L2 rebuilds the raw Flat block as well as the quantized
  // graph.
  auto status =
      (*collection)
          ->create_index("vec", std::make_shared<HnswIndexParams>(
                                    MetricType::L2, 8, 32, QuantizeType::INT8));
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE(std::filesystem::is_regular_file(raw(next + 1)));
  ASSERT_TRUE(std::filesystem::is_regular_file(quant(next + 3)));
  for (const auto &path : create_occupied) {
    std::string contents;
    std::ifstream(path) >> contents;
    EXPECT_EQ("keep", contents);
  }
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();

  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection) << collection.error().message();
  // Writable recovery cleans up unpublished .proxima leftovers from earlier.
  for (const auto &path : create_occupied) {
    EXPECT_FALSE(std::filesystem::exists(path));
  }
  {
    std::ofstream out(raw(next + 4), std::ios::binary);
    ASSERT_TRUE(out << "keep");
  }
  status = (*collection)->drop_index("vec");
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE(std::filesystem::is_regular_file(raw(next + 5)));
  {
    std::string contents;
    std::ifstream(raw(next + 4)) >> contents;
    EXPECT_EQ("keep", contents);
  }
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection) << collection.error().message();
  EXPECT_FALSE(std::filesystem::exists(raw(next + 4)));
  auto found = (*collection)->fetch({docs.back().pk()});
  ASSERT_TRUE(found);
  ASSERT_TRUE(found->at(docs.back().pk()));
  EXPECT_EQ(docs.back().get<std::vector<float>>("vec"),
            found->at(docs.back().pk())->get<std::vector<float>>("vec"));
}

TEST_F(FtsQueryTest, ReopenedSingleSegmentOptimizeSkipsOccupiedVectorName) {
  auto schema = CreateFtsSchema();
  // A vector-only index change can use the legacy manifest throughout optimize.
  ASSERT_TRUE(schema->drop_index("content").ok());
  schema->get_vector_field("vec")->set_index_params(
      std::make_shared<HnswIndexParams>(MetricType::IP));
  std::vector<Doc> docs{MakeDoc(0, "legacy", "green")};
  ASSERT_NO_FATAL_FAILURE(WriteLegacyVectorSegment(*schema, docs));
  auto versions = VersionManager::Recovery(kTestPath);
  ASSERT_TRUE(versions);
  ASSERT_FALSE((*versions)->uses_commit_record());
  const auto metas =
      (*versions)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(1u, metas.size());
  BlockID next = 0;
  for (const auto &block : metas.front()->persisted_blocks()) {
    next = std::max(next, block.id() + 1);
  }
  const auto path = [&](BlockID id) {
    return FileHelper::MakeVectorIndexPath(kTestPath, "vec",
                                           metas.front()->id(), id);
  };
  // Occupancy includes directories. Never remove one while claiming a file.
  ASSERT_TRUE(std::filesystem::create_directory(path(next)));
  ASSERT_TRUE(std::ofstream(path(next) + "/keep") << "unrelated");
  auto collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection) << collection.error().message();
  auto status = (*collection)->optimize(OptimizeOptions{1});
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(std::filesystem::is_regular_file(path(next + 1)));
  EXPECT_TRUE(std::filesystem::is_regular_file(path(next) + "/keep"));
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  collection = Collection::Open(kTestPath, {});
  ASSERT_TRUE(collection);
  auto found = (*collection)->fetch({docs.front().pk()});
  ASSERT_TRUE(found && found->at(docs.front().pk()));
}

TEST_F(FtsQueryTest, DurableIndexDdlDiscardsFailedCandidatesAndReopens) {
  auto schema = CreateFtsSchema();
  schema->add_field(std::make_shared<FieldSchema>(
      "rank", DataType::INT32, true, std::make_shared<InvertIndexParams>()));
  auto col = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> docs{MakeDoc(1, "one", "shared")};
  docs.front().set<int32_t>("rank", 3);
  auto inserted = (*col)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE((*col)->optimize().ok());

  auto directories = [&] {
    std::set<std::string> out;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(kTestPath)) {
      const auto name = entry.path().filename().u8string();
      if (entry.is_directory() &&
          (name.find("scalar.index.") == 0 || name.find("fts.scalar.") == 0)) {
        out.insert(entry.path().u8string());
      }
    }
    return out;
  };
  auto before = directories();
  ASSERT_FALSE(before.empty());
  const auto fail_commit = kTestPath + "/manifest.current.pending";
  ASSERT_TRUE(std::filesystem::create_directory(fail_commit));
  EXPECT_FALSE(
      (*col)
          ->create_index("title", std::make_shared<InvertIndexParams>())
          .ok());
  EXPECT_EQ(before, directories());
  ASSERT_TRUE(std::filesystem::remove(fail_commit));
  auto status =
      (*col)->create_index("title", std::make_shared<InvertIndexParams>());
  ASSERT_TRUE(status.ok()) << status.message();
  auto created = directories();
  EXPECT_EQ(before.size(), created.size());
  EXPECT_NE(before, created);
  ASSERT_TRUE(std::filesystem::create_directory(fail_commit));
  EXPECT_FALSE((*col)->drop_index("rank").ok());
  EXPECT_EQ(created, directories());
  ASSERT_TRUE(std::filesystem::remove(fail_commit));
  status = (*col)->drop_index("rank");
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(before.size(), directories().size());
  status = (*col)->create_index(
      "vec", std::make_shared<HnswIndexParams>(MetricType::IP));
  ASSERT_TRUE(status.ok()) << status.message();
  auto vector_files = [&] {
    std::set<std::string> out;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(kTestPath)) {
      if (entry.path().extension() == ".proxima") {
        out.insert(entry.path().u8string());
      }
    }
    return out;
  };
  const auto old_vectors = vector_files();
  ASSERT_FALSE(old_vectors.empty());
  ASSERT_TRUE(std::filesystem::create_directory(fail_commit));
  EXPECT_FALSE((*col)->drop_index("vec").ok());
  EXPECT_EQ(old_vectors, vector_files());
  ASSERT_TRUE(std::filesystem::remove(fail_commit));
  ASSERT_TRUE((*col)->drop_index("vec").ok());
  ASSERT_TRUE((*col)->close().ok());
  col->reset();
  auto reopened = Collection::Open(kTestPath, {});
  ASSERT_TRUE(reopened) << reopened.error().message();
  SearchQuery query;
  query.filter_ = "title = 'one'";
  query.topk_ = 5;
  auto found = (*reopened)->query(query);
  ASSERT_TRUE(found) << found.error().message();
  ASSERT_EQ(1u, found->size());
  EXPECT_EQ("pk_1", found->front()->pk_ref());
}

TEST_F(FtsQueryTest, TransientRunEncodingFailureLeavesCheckpointRetryable) {
  auto col = Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> docs{MakeDoc(1, "first", "red")};
  auto inserted = (*col)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  const auto segment = FileHelper::MakeSegmentPath(kTestPath, 0);
  const auto scratch = std::filesystem::path(segment) / ".fts-tmp";
  std::filesystem::remove(scratch);
  ASSERT_TRUE(std::ofstream(scratch) << "block the encoder workspace");
  const auto failure = (*col)->flush();
  ASSERT_EQ(StatusCode::UNAVAILABLE, failure.code()) << failure.message();
  EXPECT_TRUE(
      std::filesystem::exists(FileHelper::MakeWalEpochPath(segment, 1)));
  EXPECT_FALSE(
      std::filesystem::exists(FileHelper::MakeWalEpochPath(segment, 2)));

  SearchQuery query;
  query.target_.field_name_ = "content";
  FtsClause clause;
  clause.query_string_ = "red";
  query.target_.clause_ = clause;
  query.topk_ = 10;
  auto found = (*col)->query(query);
  ASSERT_TRUE(found) << found.error().message();
  ASSERT_EQ(1u, found->size());
  EXPECT_EQ("pk_1", found->front()->pk_ref());
  docs = {MakeDoc(2, "second", "red")};
  inserted = (*col)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE(std::filesystem::remove(scratch));
  const auto retried = (*col)->flush();
  ASSERT_TRUE(retried.ok()) << retried.message();
  ASSERT_TRUE((*col)->close().ok());
  col->reset();
  col = Collection::Open(kTestPath, {});
  ASSERT_TRUE(col) << col.error().message();
  found = (*col)->query(query);
  ASSERT_TRUE(found) << found.error().message();
  ASSERT_EQ(2u, found->size());
  std::set<std::string> keys{found->at(0)->pk_ref(), found->at(1)->pk_ref()};
  EXPECT_EQ((std::set<std::string>{"pk_1", "pk_2"}), keys);
}

TEST_F(FtsQueryTest, FlushMakesProgressWhileVectorOptimizeWorkersAreBusy) {
  auto col = Collection::CreateAndOpen(kTestPath, *CreateFtsSchema(), {});
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> docs{MakeDoc(1, "one", "first")};
  auto inserted = (*col)->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());

  auto *pool = GlobalResource::Instance().optimize_thread_pool();
  auto jobs = pool->make_group();
  std::promise<void> release;
  auto gate = release.get_future().share();
  for (size_t i = 0; i < pool->count(); ++i) {
    jobs->execute([gate] { gate.wait(); });
  }
  // Any encoder submitted to this FIFO would be behind all blocked workers.
  auto flush = std::async(std::launch::async, [&] { return (*col)->flush(); });
  auto progress = flush.wait_for(std::chrono::seconds(10));
  release.set_value();
  jobs->wait_finish();
  EXPECT_EQ(progress, std::future_status::ready);
  EXPECT_TRUE(flush.get().ok());
}

TEST_F(FtsQueryTest, QueryReadsFullWriterWhileRolloverWaitsForEncoding) {
  auto schema = CreateFtsSchema();
  schema->set_max_doc_count_per_segment(1000);
  auto col = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> docs;
  for (size_t id = 0; id < 1000; ++id) {
    docs.push_back(MakeDoc(id, "title", id == 0 ? "needle" : "other"));
  }
  auto inserted = (*col)->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }

  auto pool = fts::FtsEncoderPool::Acquire();
  std::promise<void> release;
  auto gate = release.get_future().share();
  std::vector<std::promise<void>> started(pool->worker_count());
  for (auto &signal : started) {
    pool->submit([gate, &signal] {
      signal.set_value();
      gate.wait();
    });
  }
  for (auto &signal : started) {
    signal.get_future().wait();
  }
  auto write = std::async(std::launch::async, [&] {
    std::vector<Doc> next{MakeDoc(1000, "new", "needle")};
    return (*col)->insert(next);
  });
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!pool->pending_count() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  EXPECT_GT(pool->pending_count(), 0u);
  auto read = std::async(std::launch::async, [&] {
    SearchQuery query;
    query.target_.field_name_ = "content";
    query.target_.clause_ = FtsClause{"", "needle"};
    return (*col)->query(query);
  });
  auto progress = read.wait_for(std::chrono::seconds(5));
  release.set_value();
  EXPECT_EQ(std::future_status::ready, progress);
  auto hits = read.get();
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(1u, hits->size());
  EXPECT_EQ("pk_0", hits->front()->pk_ref());
  auto result = write.get();
  ASSERT_TRUE(result && result->front().ok());
}

TEST_F(FtsQueryTest, ConcurrentReadsNeverObserveAPartialReplacement) {
  auto schema = CreateFtsSchema();
  auto col = Collection::CreateAndOpen(kTestPath, *schema, {false, true});
  ASSERT_TRUE(col) << col.error().message();
  std::vector<Doc> docs{MakeDoc(1, "one", "shared first")};
  ASSERT_TRUE((*col)->insert(docs)->front().ok());
  ASSERT_TRUE((*col)->optimize().ok());
  SearchQuery query;
  query.target_.field_name_ = "content";
  FtsClause clause;
  clause.query_string_ = "shared";
  query.target_.clause_ = clause;
  query.topk_ = 10;
  std::atomic<bool> started{false};
  std::thread reader([&] {
    started = true;
    for (size_t i = 0; i < 100; ++i) {
      auto result = (*col)->query(query);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(1u, result->size());
      EXPECT_EQ("pk_1", result->front()->pk_ref());
      auto fetched = (*col)->fetch({"pk_1"});
      ASSERT_TRUE(fetched && fetched->at("pk_1"));
      EXPECT_EQ("pk_1", fetched->at("pk_1")->pk_ref());
    }
  });
  while (!started.load()) {
    std::this_thread::yield();
  }
  for (size_t i = 0; i < 30; ++i) {
    docs = {MakeDoc(1, "one", i % 2 ? "shared second" : "shared first")};
    auto written = (*col)->upsert(docs);
    EXPECT_TRUE(written && written->front().ok());
    if (i % 5 == 0) {
      EXPECT_TRUE((*col)->flush().ok());
    }
  }
  reader.join();
}

TEST_F(FtsQueryTest, ReadOnlyReopenPreservesPhraseMatches) {
  auto schema = CreateFtsSchema();
  schema->get_field("title")->set_index_params(FtsIndexParams{});
  CollectionOptions options;
  auto created = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto col = std::move(created.value());
  std::vector<Doc> docs{MakeDoc(0, "hello world", "world hello"),
                        MakeDoc(1, "world hello", "hello world"),
                        MakeDoc(2, "hello world", "hello world")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), docs.size());
  for (const auto &status : inserted.value()) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE(col->flush().ok());
  auto deleted = col->delete_({"pk_2"});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_EQ(deleted->size(), 1u);
  ASSERT_TRUE(deleted->front().ok());
  ASSERT_TRUE(col->close().ok());

  options.read_only_ = true;
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto check_phrase = [&](const std::string &field, const std::string &pk) {
    SearchQuery query;
    query.target_.field_name_ = field;
    query.topk_ = 10;
    FtsClause clause;
    clause.query_string_ = R"("hello world")";
    query.target_.clause_ = clause;
    auto hits = reopened.value()->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits->size(), 1u);
    EXPECT_EQ(hits->front()->pk(), pk);
  };
  check_phrase("title", "pk_0");
  check_phrase("content", "pk_1");
}

TEST_F(FtsQueryTest, NGramTokenizerEndToEnd) {
  auto schema = CreateNGramFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();

  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "chinese",
                         "\xE4\xB8\xAD\xE6\x96\x87\xE5\x88\x86\xE8\xAF\x8D"));
  docs.push_back(MakeDoc(1, "english", "english tokenizer"));
  auto insert_result = col->insert(docs);
  ASSERT_TRUE(insert_result.has_value()) << insert_result.error().message();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "\xE4\xB8\xAD\xE6\x96\x87";
  query.target_.clause_ = fts;

  auto query_result = col->query(query);
  ASSERT_TRUE(query_result.has_value()) << query_result.error().message();
  ASSERT_EQ(query_result.value().size(), 1u);
}

TEST_F(FtsQueryTest, JiebaMatchStringIgnoresWhitespace) {
  auto schema = CreateFtsSchema();
  schema->get_field("content")->set_index_params(FtsIndexParams("jieba"));
  auto result = Collection::CreateAndOpen(kTestPath, *schema, {});
  ASSERT_TRUE(result.has_value()) << result.error().message();
  auto col = result.value();
  std::vector<Doc> docs{MakeDoc(0, "intro", "hello world")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->front().ok()) << inserted->front();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  FtsClause fts;
  fts.match_string_ = "xyzzy plugh";
  query.target_.clause_ = fts;
  auto hits = col->query(query);
  ASSERT_TRUE(hits.has_value()) << hits.error().message();
  EXPECT_TRUE(hits.value().empty());

  fts.match_string_ = "hello plugh";
  query.target_.clause_ = fts;
  hits = col->query(query);
  ASSERT_TRUE(hits.has_value()) << hits.error().message();
  ASSERT_EQ(hits.value().size(), 1u);
  EXPECT_EQ(hits.value()[0]->pk(), "pk_0");
}

TEST_F(FtsQueryTest, CodeFilterBoundariesMatchString) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = opened.value();
  std::vector<Doc> docs{MakeDoc(0, "", "fooBar:bazQux model's foo fooBar"),
                        MakeDoc(1, "", "unrelated text")};
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().message();

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  auto check = [&](const std::string &text, bool should_match) {
    SCOPED_TRACE(text);
    FtsClause clause;
    clause.match_string_ = text;
    query.target_.clause_ = clause;
    auto hits = col->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits.value().size(), should_match ? 1u : 0u);
    if (should_match) {
      EXPECT_EQ(hits.value().front()->pk(), "pk_0");
    }
  };
  check("foo", true);
  check("baz", true);
  check("model", true);
  check("model's", true);
  check("model’s", true);
  check("s", false);
  check("foobar", true);
  ASSERT_TRUE(col->flush().ok());
  check("foo", true);
}


TEST_F(FtsQueryTest, CodeFilterCompactedOriginalsMatchString) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());
  std::vector<Doc> docs{MakeDoc(0, "", "call getHTTP_response"),
                        MakeDoc(1, "", "call getHttpResponse"),
                        MakeDoc(2, "", "call get HTTP response"),
                        MakeDoc(3, "", "__deepcopy__")};
  ASSERT_TRUE(col->insert(docs).has_value());
  auto check = [&](const std::string &text,
                   const std::set<std::string> &expected) {
    SCOPED_TRACE(text);
    for (bool structured : {false, true}) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      if (structured) {
        clause.query_string_ = text;
      } else {
        clause.match_string_ = text;
      }
      query.target_.clause_ = clause;
      auto qp = std::make_shared<FtsQueryParams>();
      qp->set_default_operator("and");
      query.target_.query_params_ = qp;
      auto hits = col->query(query);
      ASSERT_TRUE(hits.has_value()) << hits.error().message();
      std::set<std::string> actual;
      for (const auto &doc : hits.value()) actual.insert(doc->pk());
      EXPECT_EQ(actual, expected);
    }
  };
  check("gethttpresponse", {"pk_0", "pk_1"});
  check("getHTTP_response", {"pk_0", "pk_1"});
  check("getHttpResponse", {"pk_0", "pk_1"});
  check("get http response", {"pk_0", "pk_1", "pk_2"});
  check("deepcopy", {"pk_3"});
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  check("gethttpresponse", {"pk_0", "pk_1"});
}

TEST_F(FtsQueryTest, CodeFilterPossessivesMatchWithAndOperator) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  // Keep apostrophes so this test exercises the filter's suffix handling.
  params->set_tokenizer_name("whitespace");
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());
  std::vector<Doc> docs{MakeDoc(0, "", "SHA256"), MakeDoc(1, "", "Win32"),
                        MakeDoc(2, "", "packed_data_")};
  ASSERT_TRUE(col->insert(docs).has_value());
  auto check = [&]() {
    for (const auto &test :
         {std::pair<std::string, std::string>{"SHA256’s", "pk_0"},
          {"Win32's", "pk_1"},
          {"packed_data_'s", "pk_2"}}) {
      SCOPED_TRACE(test.first);
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      clause.match_string_ = test.first;
      query.target_.clause_ = clause;
      auto qp = std::make_shared<FtsQueryParams>();
      qp->set_default_operator("and");
      query.target_.query_params_ = qp;
      auto hits = col->query(query);
      ASSERT_TRUE(hits.has_value()) << hits.error().message();
      ASSERT_EQ(hits.value().size(), 1u);
      EXPECT_EQ(hits.value().front()->pk(), test.second);
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_F(FtsQueryTest, CodeFilterRejectsPhraseQueries) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());

  auto check = [&]() {
    // The first query previously matched start@0 after bar@UINT32_MAX wrapped.
    // Reject phrase syntax even when the phrase is a single word, empty after
    // analysis, negated, or removable by a later AST rewrite.
    for (const auto &text :
         {R"("bar start")", R"("start foobar")", R"("bar")", R"("fooBar")",
          R"("")", R"("!!!")", R"(start OR "bar start")",
          R"(start AND "bar start")", R"(start NOT "bar start")",
          R"(-"bar start")", R"(+"bar start")",
          R"(start AND (foobar OR (bar AND "bar start")))",
          R"(start AND -start AND "bar start")"}) {
      SCOPED_TRACE(text);
      SearchQuery query;
      query.target_.field_name_ = "content";
      query.topk_ = 10;
      FtsClause clause;
      clause.query_string_ = text;
      query.target_.clause_ = clause;
      auto expect_error = [](const auto &result) {
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
        EXPECT_EQ(result.error().message(),
                  "Phrase queries are not supported on field 'content' with "
                  "the 'code' token filter.");
      };
      ASSERT_NO_FATAL_FAILURE(expect_error(col->query(query)));

      GroupByVectorQuery grouped;
      grouped.target_ = query.target_;
      grouped.group_by_field_name_ = "title";
      ASSERT_NO_FATAL_FAILURE(expect_error(col->group_by_query(grouped)));

      SubQuery ordinary;
      ordinary.target_.field_name_ = "content";
      FtsClause ordinary_clause;
      ordinary_clause.match_string_ = "start";
      ordinary.target_.clause_ = ordinary_clause;
      SubQuery phrase;
      phrase.target_ = query.target_;
      MultiQuery multi;
      multi.queries = {ordinary, phrase};
      ASSERT_NO_FATAL_FAILURE(expect_error(col->query(multi)));
    }
  };
  ASSERT_NO_FATAL_FAILURE(check());
  std::vector<Doc> docs{MakeDoc(0, "", "start fooBar")};
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE(col->flush().ok());
  col.reset();
  auto reopened = Collection::Open(kTestPath, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  col = std::move(reopened.value());
  ASSERT_NO_FATAL_FAILURE(check());
}

TEST_F(FtsQueryTest, CodeFilterPhraseRestrictionIsFieldAndQuerySpecific) {
  auto schema = CreateFtsSchema();
  auto params = std::dynamic_pointer_cast<FtsIndexParams>(
      schema->get_field("content")->index_params());
  ASSERT_NE(params, nullptr);
  params->set_filters({"code", "lowercase"});
  schema->add_field(std::make_shared<FieldSchema>(
      "plain", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
  CollectionOptions options;
  options.read_only_ = false;
  auto opened = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(opened.value());

  auto check = [&](const std::string &field, const std::string &text,
                   bool structured, size_t expected_count) {
    SCOPED_TRACE(field + ": " + text);
    SearchQuery query;
    query.target_.field_name_ = field;
    query.topk_ = 10;
    FtsClause clause;
    if (structured) {
      clause.query_string_ = text;
    } else {
      clause.match_string_ = text;
    }
    query.target_.clause_ = clause;
    auto hits = col->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits.value().size(), expected_count);
    if (expected_count != 0) {
      EXPECT_EQ(hits.value().front()->pk(), "pk_0");
    }
  };
  ASSERT_NO_FATAL_FAILURE(check("content", "bar AND start", true, 0));
  ASSERT_NO_FATAL_FAILURE(check("content", R"("bar start")", false, 0));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("bar start")", true, 0));
  auto doc = MakeDoc(0, "", "start fooBar");
  doc.set<std::string>("plain", "bar start");
  std::vector<Doc> docs{std::move(doc)};
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_NO_FATAL_FAILURE(check("content", "bar AND start", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", "foobar", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", R"(bar\" AND start)", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("content", R"("bar start")", false, 1));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("bar start")", true, 1));
  ASSERT_NO_FATAL_FAILURE(check("plain", R"("start bar")", true, 0));
}

TEST_F(FtsQueryTest, NGramConfigErrorIsReturnedByCreateCollection) {
  auto schema = CreateNGramFtsSchema();
  auto field = schema->get_field("content");
  auto params =
      std::dynamic_pointer_cast<FtsIndexParams>(field->index_params());
  ASSERT_NE(params, nullptr);
  params->set_extra_params(R"({"ngram_min":1,"ngram_max":3})");

  CollectionOptions options;
  options.read_only_ = false;
  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);

  ASSERT_FALSE(result.has_value());
  EXPECT_NE(result.error().message().find("ngram_max - ngram_min must be <= 1"),
            std::string::npos);
}

TEST_F(FtsQueryTest, FtsQueryEmptyField) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  SearchQuery vq;
  vq.target_.field_name_ = "";  // empty
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "hello";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_FALSE(query_res.has_value());
}

TEST_F(FtsQueryTest, FtsQueryNoMatch) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());

  SearchQuery vq;
  vq.target_.field_name_ = "content";
  vq.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "nonexistent_term_xyz";
  vq.target_.clause_ = fts;

  auto query_res = col->query(vq);
  ASSERT_TRUE(query_res.has_value());
  ASSERT_EQ(query_res.value().size(), 0u);
}

// Verify that FTS fields do NOT support add/alter/drop column operations.
// The schema change validation only allows basic numeric types [INT32..DOUBLE].
TEST_F(FtsQueryTest, FtsFieldUnsupportedAddColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to add a new FTS column — should fail
  auto fts_field = std::make_shared<FieldSchema>(
      "new_fts", DataType::STRING, true, std::make_shared<FtsIndexParams>());
  auto status = col->add_column(fts_field, "", AddColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(FtsQueryTest, FtsFieldUnsupportedDropColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to drop an existing FTS column — should fail
  auto status = col->drop_column("content");
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(FtsQueryTest, FtsFieldUnsupportedAlterColumn) {
  auto schema = CreateFtsSchema();
  CollectionOptions options;
  options.read_only_ = false;

  auto result = Collection::CreateAndOpen(kTestPath, *schema, options);
  ASSERT_TRUE(result.has_value());
  auto col = result.value();

  // Insert a document so the collection is non-empty
  std::vector<Doc> docs;
  docs.push_back(MakeDoc(0, "intro", "hello world"));
  auto insert_res = col->insert(docs);
  ASSERT_TRUE(insert_res.has_value());
  ASSERT_TRUE(col->flush().ok());

  // Attempt to alter (rename) the FTS column — should fail
  auto status = col->alter_column("content", "content_renamed", nullptr,
                                  AlterColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);

  // Attempt to alter the FTS column with a new schema — should also fail
  auto new_fts_field = std::make_shared<FieldSchema>(
      "content", DataType::STRING, true, std::make_shared<FtsIndexParams>());
  status =
      col->alter_column("content", "", new_fts_field, AlterColumnOptions());
  ASSERT_FALSE(status.ok());
  ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
}
