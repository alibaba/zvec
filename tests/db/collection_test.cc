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

#include "zvec/db/collection.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <arrow/compute/initialize.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef RemoveDirectory
#undef RemoveDirectory
#endif
#endif
#include <gtest/gtest.h>
#include <magic_enum/magic_enum.hpp>
#include <rocksdb/db.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include "db/collection_query_internal.h"
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/common/id_map.h"
#include "db/index/common/type_helper.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/local_wal_file.h"
#include "index/utils/utils.h"
#include "zvec/ailego/utility/float_helper.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/options.h"
#include "zvec/db/query.h"
#include "zvec/db/query_params.h"
#include "zvec/db/reranker.h"
#include "zvec/db/schema.h"
#include "zvec/db/status.h"
#include "zvec/db/type.h"
#include "../ailego/buffer/pool_payload_budget.h"

using namespace zvec;
using namespace zvec::test;

std::string col_path = "test_collection";

class CollectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                           1024ll);
    FileHelper::RemoveDirectory(col_path);
  }

  void TearDown() override {
    collection_.reset();
    FileHelper::RemoveDirectory(col_path);
    ailego::FileHelper::RemoveDirectory("demo");
  }

  CollectionSchema make_schema(const std::string &name = "x",
                               const std::string &field = "value") {
    CollectionSchema schema(name);
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        field, DataType::INT32, false))
                    .ok());
    return schema;
  }

  void create(const CollectionSchema &schema) {
    auto result = Collection::CreateAndOpen(col_path, schema, options_);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    collection_ = std::move(result).value();
  }

  void reopen() {
    collection_.reset();
    auto result = Collection::Open(col_path, options_);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    collection_ = std::move(result).value();
  }

  void reopen_preferring_sealed_fts() {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    {
      // A sealed-format collection predating writing runs retains its RocksDB
      // writer even after its manifest starts preferring sealed generations.
      auto versions = VersionManager::Recovery(col_path);
      ASSERT_TRUE(versions) << versions.error().message();
      auto version = (*versions)->get_current_version();
      ASSERT_FALSE(version.use_fts_runs());
      version.set_prefer_sealed_fts(true);
      auto status = (*versions)->commit(version);
      ASSERT_TRUE(status.ok()) << status.message();
    }
    ASSERT_NO_FATAL_FAILURE(reopen());
  }

  std::vector<SegmentMeta::Ptr> persisted_segments() {
    auto manager = VersionManager::Recovery(col_path);
    EXPECT_TRUE(manager.has_value()) << manager.error().message();
    if (!manager) return {};
    return manager.value()->get_current_version().persisted_segment_metas();
  }

  Doc make_doc(const std::string &id, int32_t value,
               const std::string &field = "value") {
    Doc doc;
    doc.set_pk(id);
    EXPECT_TRUE(doc.set<int32_t>(field, value));
    return doc;
  }

  void expect_write(const Result<WriteResults> &result, size_t count) {
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result.value().size(), count);
    for (const auto &status : result.value()) {
      ASSERT_TRUE(status.ok()) << status.message();
    }
  }

  void expect_value(const std::string &id, int32_t expected,
                    const std::string &field = "value") {
    auto result = collection_->fetch({id});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result.value().size(), 1u);
    auto found = result.value().find(id);
    ASSERT_NE(found, result.value().end());
    ASSERT_NE(found->second, nullptr);
    EXPECT_EQ(found->second->pk(), id);
    EXPECT_EQ(found->second->get<int32_t>(field), expected);
  }

  CollectionOptions options_;
  Collection::Ptr collection_;
};

class DirectoryWriteBlockerForTest {
 public:
  explicit DirectoryWriteBlockerForTest(const std::string &dir_path)
      : dir_path_(dir_path) {
    namespace fs = std::filesystem;

    std::error_code ec;
    auto status = fs::status(dir_path_, ec);
    if (ec) {
      skip_reason_ = "Failed to stat directory: " + ec.message();
      return;
    }
    original_perms_ = status.permissions();

    fs::permissions(dir_path_,
                    fs::perms::owner_read | fs::perms::owner_exec |
                        fs::perms::group_read | fs::perms::group_exec |
                        fs::perms::others_read | fs::perms::others_exec,
                    fs::perm_options::replace, ec);
    if (ec) {
      skip_reason_ = "Failed to make directory read-only: " + ec.message();
      return;
    }
    enabled_ = true;

    auto probe_path = (fs::path(dir_path_) / ".zvec_permission_probe").string();
    {
      std::ofstream probe_file(probe_path, std::ios::out | std::ios::trunc);
      if (probe_file.is_open()) {
        probe_file << "probe";
        probe_file.close();
        fs::remove(probe_path, ec);
        restore();
        skip_reason_ = "Directory permissions do not block writes";
        return;
      }
    }
  }

  ~DirectoryWriteBlockerForTest() {
    restore();
  }

  bool enabled() const {
    return enabled_;
  }

  const std::string &skip_reason() const {
    return skip_reason_;
  }

  void restore() {
    if (enabled_) {
      std::error_code ec;
      std::filesystem::permissions(dir_path_, original_perms_,
                                   std::filesystem::perm_options::replace, ec);
      enabled_ = false;
    }
  }

 private:
  std::string dir_path_;
  std::filesystem::perms original_perms_{std::filesystem::perms::unknown};
  bool enabled_{false};
  std::string skip_reason_;
};

TEST_F(CollectionTest, Feature_CreateAndOpen_General) {
  auto func = [&](bool enable_mmap) {
    CollectionOptions options;
    options.read_only_ = false;
    options.enable_mmap_ = enable_mmap;

    std::string path = "./demo";

    ailego::FileHelper::RemoveDirectory(path.c_str());

    auto schema = TestHelper::CreateNormalSchema();
    auto result = Collection::CreateAndOpen(path, *schema, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(ailego::FileHelper::IsExist(path.c_str()));

    auto col = result.value();
    ASSERT_EQ(col->path(), path);
    ASSERT_EQ(col->schema(), *schema);
    ASSERT_EQ(col->options(), options);
    auto stats = col->stats().value();
    ASSERT_TRUE(stats.doc_count == 0);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);

    ASSERT_EQ(col->destroy(), Status::OK());

    // after destroyed, every interface should return error
    std::vector<Doc> empty_docs;
    ASSERT_FALSE(col->insert(empty_docs).has_value());
    ASSERT_FALSE(col->update(empty_docs).has_value());
    ASSERT_FALSE(col->delete_({}).has_value());
    ASSERT_FALSE(col->delete_by_filter("").ok());
    ASSERT_FALSE(col->fetch({}).has_value());
    ASSERT_FALSE(col->query(SearchQuery{}).has_value());
    ASSERT_FALSE(col->query(MultiQuery{}).has_value());
    ASSERT_FALSE(col->group_by_query({}).has_value());
    ASSERT_FALSE(col->create_index("", nullptr).ok());
    ASSERT_FALSE(col->drop_index("").ok());
    ASSERT_FALSE(col->add_column(nullptr, "").ok());
    ASSERT_FALSE(col->alter_column("", "", nullptr).ok());
    ASSERT_FALSE(col->drop_column("").ok());
    ASSERT_FALSE(col->create_index("", nullptr).ok());
    ASSERT_FALSE(col->optimize().ok());
    ASSERT_FALSE(col->flush().ok());
    ASSERT_FALSE(col->destroy().ok());
    ASSERT_FALSE(col->options().has_value());
    ASSERT_FALSE(col->path().has_value());
    ASSERT_FALSE(col->stats().has_value());
    ASSERT_FALSE(col->schema().has_value());

    ASSERT_FALSE(ailego::FileHelper::IsExist(path.c_str()));

    // recreate
    result = Collection::CreateAndOpen(path, *schema, options);
    ASSERT_TRUE(result.has_value());
    ASSERT_TRUE(ailego::FileHelper::IsExist(path.c_str()));

    col = std::move(result.value());
    col.reset();
    col = nullptr;

    ASSERT_TRUE(ailego::FileHelper::IsExist(path.c_str()));

    // reopen
    result = Collection::Open(path, options);
    ASSERT_TRUE(result.has_value());
    col = std::move(result.value());
    col.reset();

    // reopen with read-only
    options.read_only_ = true;
    result = Collection::Open(path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    col = result.value();

    ASSERT_EQ(col->path(), path);
    ASSERT_EQ(col->schema(), *schema);
    ASSERT_EQ(col->options(), options);
    stats = col->stats().value();
    ASSERT_TRUE(stats.doc_count == 0);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);

    // when open with read-only, write operation should fail
    ASSERT_FALSE(col->flush().ok());
    ASSERT_FALSE(col->destroy().ok());
    ASSERT_FALSE(col->insert(empty_docs).has_value());
    ASSERT_FALSE(col->update(empty_docs).has_value());
    ASSERT_FALSE(col->delete_({}).has_value());
    ASSERT_FALSE(col->delete_by_filter("").ok());
    ASSERT_FALSE(col->create_index("", nullptr).ok());
    ASSERT_FALSE(col->drop_index("").ok());
    ASSERT_FALSE(col->add_column(nullptr, "").ok());
    ASSERT_FALSE(col->alter_column("", "", nullptr).ok());
    ASSERT_FALSE(col->drop_column("").ok());
    ASSERT_FALSE(col->create_index("", nullptr).ok());
    ASSERT_FALSE(col->optimize().ok());

    // two threads open with read_only
    result = Collection::Open(path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    col = result.value();

    auto result1 = Collection::Open(path, options);
    if (!result1.has_value()) {
      std::cout << result1.error().message() << std::endl;
    }
    ASSERT_TRUE(result1.has_value());
    auto col1 = result1.value();
  };
  func(true);
  func(false);
}

// Test that read-only collection can be opened when LOCK file is read-only
// This simulates a read-only filesystem scenario (e.g., mount -o ro)
// See: https://github.com/zvec-ai/zvec-rust/issues/6
TEST_F(CollectionTest, Feature_OpenReadOnly_WithReadOnlyLockFile) {
  namespace fs = std::filesystem;

  // Create a collection first
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection =
      TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);
  ASSERT_NE(collection, nullptr);

  // Close the collection
  collection.reset();

  // Make the LOCK file read-only to simulate read-only filesystem
  std::string lock_path = col_path + "/LOCK";
  ASSERT_TRUE(ailego::FileHelper::IsExist(lock_path.c_str()));

  // Use std::filesystem to set read-only permissions (cross-platform)
  std::error_code ec;
  fs::permissions(
      lock_path,
      fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read,
      fs::perm_options::replace, ec);
  ASSERT_FALSE(ec) << "Failed to set read-only permissions: " << ec.message();

  // Open with read_only=true should succeed even with read-only LOCK file
  CollectionOptions ro_options;
  ro_options.read_only_ = true;
  ro_options.enable_mmap_ = true;

  auto result = Collection::Open(col_path, ro_options);
  if (!result.has_value()) {
    std::cout << "Open read-only failed: " << result.error().message()
              << std::endl;
  }
  ASSERT_TRUE(result.has_value())
      << "Failed to open read-only collection with read-only LOCK file";

  auto col = result.value();
  ASSERT_NE(col, nullptr);

  // Close collection before restoring permissions
  col.reset();

  // Restore permissions for cleanup
  fs::permissions(lock_path,
                  fs::perms::owner_read | fs::perms::owner_write |
                      fs::perms::group_read | fs::perms::others_read,
                  fs::perm_options::replace, ec);
}

TEST_F(CollectionTest, Feature_CreateAndOpen_NameBoundaries) {
  for (const auto &name : std::vector<std::string>{
           "x", "xy", u8"集", std::string(253, 'n') + u8"集"}) {
    SCOPED_TRACE(name);
    ASSERT_NO_FATAL_FAILURE(create(make_schema(name)));
    std::vector<Doc> docs{make_doc("id", 1)};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
    auto status = collection_->flush();
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_NO_FATAL_FAILURE(reopen());
    auto schema = collection_->schema();
    ASSERT_TRUE(schema.has_value()) << schema.error().message();
    EXPECT_EQ(schema.value().name(), name);
    ASSERT_NO_FATAL_FAILURE(expect_value("id", 1));
    status = collection_->destroy();
    ASSERT_TRUE(status.ok()) << status.message();
    collection_.reset();
  }
}

TEST_F(CollectionTest, Feature_CreateAndOpen_InvalidSchema) {
  auto result = Collection::CreateAndOpen(
      col_path, make_schema("x", "_zvec_uid_"), options_);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(result.error().message().find("is reserved"), std::string::npos);
  EXPECT_FALSE(ailego::FileHelper::IsExist(col_path.c_str()));

  CollectionSchema duplicate(
      "x", {std::make_shared<FieldSchema>("value", DataType::INT32),
            std::make_shared<FieldSchema>("value", DataType::VECTOR_FP32, 4,
                                          false)});
  result = Collection::CreateAndOpen(col_path, duplicate, options_);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(result.error().message().find("duplicate field name [value]"),
            std::string::npos);
  EXPECT_FALSE(ailego::FileHelper::IsExist(col_path.c_str()));
}

class WideFtsCollectionTest : public CollectionTest {
 protected:
  void verify_wide_fts_schema(size_t width, bool legacy) {
    CollectionSchema schema("wide");
    for (size_t i = 0; i < width; ++i) {
      ASSERT_TRUE(schema
                      .add_field(std::make_shared<FieldSchema>(
                          "body" + std::to_string(i), DataType::STRING, true,
                          std::make_shared<FtsIndexParams>()))
                      .ok());
    }
    auto created =
        legacy ? internal::CreateLegacyFtsCollection(col_path, schema, options_)
               : Collection::CreateAndOpen(col_path, schema, options_);
    ASSERT_TRUE(created) << created.error().message();
    collection_ = std::move(*created);
    const auto last_field = "body" + std::to_string(width - 1);
    Doc doc;
    doc.set_pk("id");
    ASSERT_TRUE(doc.set<std::string>(last_field, "needle"));
    std::vector<Doc> docs{doc};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
    if (legacy) {
      auto status = internal::MigrateFtsWritingCollection(*collection_);
      ASSERT_TRUE(status.ok()) << status.message();
    }
    auto status = collection_->flush();
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_NO_FATAL_FAILURE(reopen());
    SearchQuery query;
    query.target_.field_name_ = last_field;
    FtsClause clause;
    clause.query_string_ = "needle";
    query.target_.clause_ = clause;
    query.topk_ = 1;
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ("id", hits->front()->pk_ref());
  }
};

TEST_F(WideFtsCollectionTest, AllScalarFieldsCanFlushAndReopen) {
  verify_wide_fts_schema(kMaxScalarFieldSize, false);
}

TEST_F(WideFtsCollectionTest, MigratesWideLegacySchemaAndReopens) {
#ifdef __ANDROID__
  // Each legacy field opens five RocksDB hash memtables. Keep this migration
  // within the emulator's memory budget; desktop builds exercise field 257.
  verify_wide_fts_schema(16, true);
#else
  verify_wide_fts_schema(257, true);
#endif
}

TEST_F(CollectionTest, RejectsUnflushableFtsSchemaBeforeCreateOrIndexChange) {
  constexpr size_t padding = (1u << 19) - 512;
  const auto params =
      std::make_shared<FtsIndexParams>("standard", std::vector<std::string>{},
                                       "{" + std::string(padding, ' ') + "}");
  CollectionSchema schema("metadata");
  for (const auto *name : {"first", "second"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, true, params))
                    .ok());
  }
  auto created = Collection::CreateAndOpen(col_path, schema, options_);
  ASSERT_FALSE(created);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, created.error().code());
  EXPECT_FALSE(ailego::FileHelper::IsExist(col_path.c_str()));

  Doc doc;
  doc.set_pk("id");
  ASSERT_TRUE(doc.set<std::string>("first", "valid"));
  std::vector<Doc> docs{doc};
  auto legacy = internal::CreateLegacyFtsCollection(col_path, schema, options_);
  ASSERT_TRUE(legacy) << legacy.error().message();
  ASSERT_NO_FATAL_FAILURE(expect_write((*legacy)->insert(docs), 1));
  auto migration = internal::MigrateFtsWritingCollection(**legacy);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, migration.code());
  ASSERT_TRUE((*legacy)->flush().ok());
  ASSERT_TRUE((*legacy)->destroy().ok());
  legacy->reset();

  ASSERT_TRUE(schema.drop_index("second").ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  auto status = collection_->create_index("second", params);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
  auto published = VersionManager::Recovery(col_path);
  ASSERT_TRUE(published);
  EXPECT_TRUE(
      (*published)->get_current_version().persisted_segment_metas().empty());
  auto current = collection_->schema();
  ASSERT_TRUE(current);
  EXPECT_EQ(1u, current->fts_fields().size());
  status = collection_->flush();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  current = collection_->schema();
  ASSERT_TRUE(current);
  EXPECT_EQ(1u, current->fts_fields().size());
}

TEST_F(CollectionTest, RepeatedAnalyzerConfigurationCanFlushReindexAndClose) {
  CollectionSchema schema("repeated");
  auto params = std::make_shared<FtsIndexParams>(
      "standard", std::vector<std::string>(180, "lowercase"));
  for (size_t i = 0; i < 300; ++i) {
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                "body" + std::to_string(i), DataType::STRING, true, params))
            .ok());
  }
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "title", DataType::STRING, true))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  Doc doc;
  doc.set_pk("id");
  ASSERT_TRUE(doc.set<std::string>("body299", "ALPHA"));
  ASSERT_TRUE(doc.set<std::string>("title", "BETA"));
  std::vector<Doc> docs{doc};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  auto status = collection_->flush();
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection_->create_index("title", params);
  ASSERT_TRUE(status.ok()) << status.message();
  status = collection_->close();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.target_.field_name_ = "title";
  FtsClause clause;
  clause.query_string_ = "beta";
  query.target_.clause_ = clause;
  query.topk_ = 1;
  auto hits = collection_->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(1u, hits->size());
  EXPECT_EQ("id", hits->front()->pk_ref());
}

TEST_F(CollectionTest, DirectWritesAndFirstFtsBackfillUseTheSameFilters) {
  auto filters = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"ascii_folding", "lowercase"});
  std::string word(fts::kMaxTokenBytes - 2, 'X');
  word += "É";
  for (bool backfill : {false, true}) {
    SCOPED_TRACE(backfill);
    CollectionSchema schema("backfill");
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                "body", DataType::STRING, true, backfill ? nullptr : filters))
            .ok());
    ASSERT_NO_FATAL_FAILURE(create(schema));
    std::vector<Doc> docs(1);
    docs[0].set_pk("old");
    ASSERT_TRUE(docs[0].set("body", word));
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
    if (backfill) {
      auto status = collection_->create_index("body", filters);
      ASSERT_TRUE(status.ok()) << status.message();
    }
    SearchQuery query;
    query.target_.field_name_ = "body";
    FtsClause clause;
    clause.query_string_ = std::string(fts::kMaxTokenBytes - 2, 'x') + "e";
    query.target_.clause_ = clause;
    query.topk_ = 1;
    auto expect_hit = [&] {
      auto hits = collection_->query(query);
      ASSERT_TRUE(hits) << hits.error().message();
      ASSERT_EQ(1u, hits->size());
      EXPECT_EQ("old", hits->front()->pk_ref());
    };
    ASSERT_NO_FATAL_FAILURE(expect_hit());
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_NO_FATAL_FAILURE(expect_hit());
    ASSERT_TRUE(collection_->destroy().ok());
    collection_.reset();
  }
}

TEST_F(CollectionTest, LegacyFtsIndexChangePreservesOptimizeAdmission) {
  CollectionSchema schema("migratable");
  constexpr size_t padding = (1u << 19) - 512;
  auto params =
      std::make_shared<FtsIndexParams>("standard", std::vector<std::string>{},
                                       "{" + std::string(padding, ' ') + "}");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "title", DataType::STRING, true, params))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true))
                  .ok());
  auto created =
      internal::CreateLegacyFtsCollection(col_path, schema, options_);
  ASSERT_TRUE(created) << created.error().message();
  collection_ = std::move(*created);
  auto oversized =
      std::make_shared<FtsIndexParams>("standard", std::vector<std::string>{},
                                       "{" + std::string(1u << 20, ' ') + "}");
  auto reject_index = [&] {
    auto status = collection_->create_index("body", oversized);
    ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code())
        << status.message();
    auto visible = collection_->schema();
    ASSERT_TRUE(visible);
    EXPECT_EQ(nullptr, visible->get_field("body")->index_params());
    auto versions = VersionManager::Recovery(col_path);
    ASSERT_TRUE(versions) << versions.error().message();
    const auto version = (*versions)->get_current_version();
    EXPECT_FALSE(version.use_fts_runs());
    EXPECT_TRUE(version.persisted_segment_metas().empty());
  };
  // Each field fits alone, but both identities exceed the run metadata limit.
  auto combined = collection_->create_index("body", params);
  ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, combined.code())
      << combined.message();
  ASSERT_NO_FATAL_FAILURE(reject_index());
  ASSERT_NO_FATAL_FAILURE(reopen_preferring_sealed_fts());
  ASSERT_NO_FATAL_FAILURE(reject_index());
  std::vector<Doc> docs(1);
  docs.front().set_pk("old");
  ASSERT_TRUE(docs.front().set<std::string>("title", "needle"));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  ASSERT_NO_FATAL_FAILURE(reject_index());

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto reopened = collection_->schema();
  ASSERT_TRUE(reopened);
  ASSERT_EQ(nullptr, reopened->get_field("body")->index_params());
  auto optimized = collection_->optimize();
  ASSERT_TRUE(optimized.ok()) << optimized.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto versions = VersionManager::Recovery(col_path);
  ASSERT_TRUE(versions) << versions.error().message();
  EXPECT_TRUE((*versions)->get_current_version().use_fts_runs());
  SearchQuery query;
  query.target_.field_name_ = "title";
  FtsClause clause;
  clause.query_string_ = "needle";
  query.target_.clause_ = clause;
  query.topk_ = 1;
  auto hits = collection_->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(1u, hits->size());
  EXPECT_EQ("old", hits->front()->pk_ref());
}

TEST_F(CollectionTest, LegacyWriterBackfillsSecondFtsFieldBeforeReopen) {
  CollectionSchema schema("backfill");
  // A long chain supported by the shared analyzer can also migrate to runs.
  auto original_filters = std::make_shared<FtsIndexParams>(
      "standard", std::vector<std::string>(17000, "lowercase"));
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "title", DataType::STRING, true, original_filters))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, true))
                  .ok());
  auto created =
      internal::CreateLegacyFtsCollection(col_path, schema, options_);
  ASSERT_TRUE(created) << created.error().message();
  collection_ = std::move(*created);
  std::vector<Doc> docs(1);
  docs[0].set_pk("old");
  ASSERT_TRUE(docs[0].set<std::string>("title", "original"));
  ASSERT_TRUE(docs[0].set<std::string>(
      "body", std::string(fts::kMaxTokenBytes, 'x') + " NEEDLE"));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  ASSERT_NO_FATAL_FAILURE(reopen_preferring_sealed_fts());
  auto oversized =
      std::make_shared<FtsIndexParams>("standard", std::vector<std::string>{},
                                       "{" + std::string(1u << 20, ' ') + "}");
  auto status = collection_->create_index("body", oversized);
  ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code()) << status.message();
  {
    auto versions = VersionManager::Recovery(col_path);
    ASSERT_TRUE(versions) << versions.error().message();
    EXPECT_TRUE(
        (*versions)->get_current_version().persisted_segment_metas().empty());
  }
  auto filters = std::make_shared<FtsIndexParams>(
      "whitespace", std::vector<std::string>{"ascii_folding", "lowercase"});
  status = collection_->create_index("body", filters);
  ASSERT_TRUE(status.ok()) << status.message();
  docs[0].set_pk("new");
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();
  auto versions = VersionManager::Recovery(col_path);
  ASSERT_TRUE(versions) << versions.error().message();
  const auto version = (*versions)->get_current_version();
  EXPECT_FALSE(version.use_fts_runs());
  ASSERT_TRUE(version.writing_segment_meta());
  EXPECT_FALSE(version.writing_segment_meta()->writing_fts_checkpoint());
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.target_.field_name_ = "body";
  FtsClause clause;
  clause.query_string_ = "needle";
  query.target_.clause_ = clause;
  query.topk_ = 2;
  auto hits = collection_->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(2u, hits->size());
  std::vector<std::string> keys{hits->front()->pk_ref(),
                                hits->back()->pk_ref()};
  std::sort(keys.begin(), keys.end());
  EXPECT_EQ((std::vector<std::string>{"new", "old"}), keys);
  status = collection_->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
}

TEST_F(CollectionTest, Feature_CreateAndOpen_Empty) {
  int doc_count = 0;
  int loop_count = 100;

  // create with normal schema
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};

  // Initial creation and insertion of 1000 docs
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_NE(collection, nullptr);

  // Close and reopen, then insert 1 doc - repeat 100 times
  for (int i = 0; i < loop_count; i++) {
    // Close collection
    collection.reset();

    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value())
        << "Failed to reopen collection at iteration " << i;
    collection = std::move(result.value());

    // Verify total doc count
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
  }
}

TEST_F(CollectionTest, Feature_CreateAndOpen_PathValidate) {
  CollectionOptions options;
  options.read_only_ = false;
  options.enable_mmap_ = true;
  auto schema = TestHelper::CreateNormalSchema();

  {
    std::vector<std::string> valid_paths = {"你好",
                                            "data123",
                                            "my_collection",
                                            "v1.2_alpha-beta",
                                            ".hidden",
                                            "file.txt",
                                            "abs_test/nested/path",
                                            "abs test/nested/path",
                                            "nested/a/b/c",
                                            "_",
                                            "-",
                                            "./tmp"};
    for (auto path : valid_paths) {
      ailego::FileHelper::RemoveDirectory(path.c_str());

      auto result = Collection::CreateAndOpen(path, *schema, options);
      if (!result.has_value()) {
        std::cout << result.error().message() << std::endl;
        std::cout << "File error:" << ailego::FileHelper::GetLastErrorString()
                  << std::endl;
      }
      ASSERT_TRUE(result.has_value());

      result.value()->destroy();
    }
  }

  {
    using std::string_literals::operator""s;
    std::vector<std::string> invalid_paths = {
        "",
        "v\0v"s,  // NUL
#if _WIN32
        "v?v"s,
#endif
    };
    for (auto path : invalid_paths) {
      auto result = Collection::CreateAndOpen(path, *schema, options);
      if (!result.has_value()) {
        std::cout << result.error().message() << std::endl;
      }
      ASSERT_FALSE(result.has_value());
    }
  }
}

TEST_F(CollectionTest, Feature_CreateAndOpen_Repeated) {
  int doc_count = 1000;
  int loop_count = 100;

  // create with normal schema
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};

  // Initial creation and insertion of 1000 docs
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_NE(collection, nullptr);

  // Close and reopen, then insert 1 doc - repeat 100 times
  for (int i = 0; i < loop_count; i++) {
    // Close collection
    collection.reset();

    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value())
        << "Failed to reopen collection at iteration " << i;
    collection = std::move(result.value());

    // Insert 1 additional doc
    auto s = TestHelper::CollectionInsertDoc(collection, doc_count + i,
                                             doc_count + i + 1, false);
    ASSERT_TRUE(s.ok()) << "Failed to insert doc at iteration " << i;

    // Verify total doc count
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count + i + 1)
        << "Document count mismatch at iteration " << i;
  }

  // Final verification - check all docs are present
  for (int i = 0; i < doc_count + loop_count; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, *schema);
    auto result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(result.has_value()) << "Failed to fetch doc " << i;
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
    auto doc = result.value()[expect_doc.pk()];
    if (doc == nullptr) {
      std::cout << "fetch failed, doc_id: " << i << std::endl;
    }
    ASSERT_NE(doc, nullptr);
    if (*doc != expect_doc) {
      std::cout << "       doc:" << doc->to_detail_string() << std::endl;
      std::cout << "expect_doc:" << expect_doc.to_detail_string() << std::endl;
    }
    ASSERT_EQ(*doc, expect_doc);
  }

  // Clean up
  ASSERT_TRUE(collection->destroy().ok());
}

TEST_F(CollectionTest, Feature_CreateAndOpen_MultiThread) {
  int doc_count = 0;

  // create with normal schema
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};

  // Initial creation and insertion of 1000 docs
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_NE(collection, nullptr);
  collection.reset();

  options.read_only_ = true;
  std::atomic<bool> has_error{false};
  auto open_readonly = [&]() {
    auto coll = Collection::Open(col_path, options);
    if (!coll.has_value()) {
      LOG_ERROR("Failed to reopen collection: %s", coll.error().c_str());
      has_error.store(true);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  };
  std::vector<std::thread> threads;
  for (int i = 0; i < 10; i++) {
    threads.emplace_back(open_readonly);
  }
  for (auto &t : threads) {
    t.join();
  }
  ASSERT_FALSE(has_error.load());
}

TEST_F(CollectionTest, FailedDeleteSnapshotPublicationCanBeRetried) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("existing", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  ASSERT_TRUE(collection_->flush().ok());
  std::vector<Doc> updates{make_doc("existing", 2)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(updates), 1));

  auto manifest = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manifest.has_value()) << manifest.error().message();
  auto current = manifest.value()->delete_snapshot_path_suffix();
  auto next =
      FileHelper::MakeFilePath(col_path, FileID::DELETE_FILE, current + 1);
  // Block the temporary write without changing permissions or the live file.
  ASSERT_TRUE(FileHelper::CreateDirectory(next + ".pending"));
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_FALSE(FileHelper::FileExists(next));
  auto after_failure = VersionManager::Recovery(col_path);
  ASSERT_TRUE(after_failure.has_value()) << after_failure.error().message();
  EXPECT_EQ(after_failure.value()->delete_snapshot_path_suffix(), current);
  EXPECT_TRUE(FileHelper::FileExists(
      FileHelper::MakeFilePath(col_path, FileID::DELETE_FILE, current)));

  ASSERT_TRUE(FileHelper::RemoveDirectory(next + ".pending"));
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_TRUE(FileHelper::FileExists(next));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("existing", 2));
  EXPECT_EQ(collection_->stats().value().doc_count, 1u);
}

TEST_F(CollectionTest, UpsertsRecoverWhenIdMapIsAheadOfManifest) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("existing", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  ASSERT_TRUE(collection_->flush().ok());

  std::vector<Doc> upserts{make_doc("fresh", 2), make_doc("existing", 3),
                           make_doc("fresh", 4)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(upserts), 3));

  // Fail the delete snapshot after the ID map is flushed, leaving the old
  // manifest and the completed upserts' WAL for the next open.
  auto manifest = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manifest.has_value()) << manifest.error().message();
  auto next_snapshot = FileHelper::MakeFilePath(
      col_path, FileID::DELETE_FILE,
      manifest.value()->delete_snapshot_path_suffix() + 1);
  ASSERT_TRUE(FileHelper::CreateDirectory(next_snapshot));
  auto status = collection_->close();
  ASSERT_FALSE(status.ok());
  ASSERT_NE(status.message().find(next_snapshot), std::string::npos)
      << status.message();
  ASSERT_TRUE(FileHelper::RemoveDirectory(next_snapshot));

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("existing", 3));
  ASSERT_NO_FATAL_FAILURE(expect_value("fresh", 4));
  SearchQuery query;
  query.topk_ = 10;
  query.filter_ = "value < 3";
  auto stale = collection_->query(query);
  ASSERT_TRUE(stale.has_value()) << stale.error().message();
  EXPECT_TRUE(stale.value().empty());
}

TEST_F(CollectionTest, OptimizeKeepsReplayBlockAfterFailedUpsertFlush) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("existing", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  ASSERT_TRUE(collection_->optimize().ok());
  std::vector<Doc> second{make_doc("other", 2)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(second), 1));

  // Pause the second optimize after it has compacted both input segments,
  // while concurrent writes are allowed and before it publishes its version.
  struct CompactBarrier final : ailego::Logger {
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format, va_list) override {
      if (std::string_view(format) == "Compacted scalar and scalar index") {
        compacted.set_value();
        EXPECT_EQ(resume.get_future().wait_for(std::chrono::seconds(30)),
                  std::future_status::ready);
      }
    }
    std::promise<void> compacted;
    std::promise<void> resume;
  };
  auto barrier = std::make_shared<CompactBarrier>();
  auto previous = ailego::LoggerBroker::Register(barrier);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  auto optimizer =
      std::async(std::launch::async, [&] { return collection_->optimize(); });
  uint32_t manifest_id = 0;
  auto manifest_path = [&] {
    return FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE,
                                    manifest_id);
  };
  {
    auto release = ailego::ScopeGuard::Make([&] {
      barrier->resume.set_value();
      auto status = optimizer.get();
      ailego::LoggerBroker::Register(previous);
      ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
      EXPECT_TRUE(status.ok()) << status.message();
    });
    ASSERT_EQ(
        barrier->compacted.get_future().wait_for(std::chrono::seconds(10)),
        std::future_status::ready);
    for (const auto &entry : std::filesystem::directory_iterator(col_path)) {
      if (entry.path().stem() == GetFileName(FileID::MANIFEST_FILE)) {
        // Directory iteration order varies across filesystems.
        const auto suffix = entry.path().extension().string().substr(1);
        if (!suffix.empty() &&
            suffix.find_first_not_of("0123456789") == std::string::npos) {
          manifest_id = std::max(manifest_id,
                                 static_cast<uint32_t>(std::stoul(suffix)) + 1);
        }
      }
    }
    ASSERT_GT(manifest_id, 0u);
    std::vector<Doc> updates{make_doc("existing", 3)};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(updates), 1));
    ASSERT_TRUE(FileHelper::CreateDirectory(manifest_path()));
    auto status = collection_->flush();
    ASSERT_FALSE(status.ok());
    ASSERT_NE(status.message().find(manifest_path()), std::string::npos);
    ASSERT_TRUE(FileHelper::RemoveDirectory(manifest_path()));
  }

  // Block the close-time retry to reopen with exactly the manifest that
  // optimize published and the WAL left by the failed flush.
  ASSERT_TRUE(FileHelper::FileExists(manifest_path()));
  ++manifest_id;
  ASSERT_TRUE(FileHelper::CreateDirectory(manifest_path()));
  ASSERT_FALSE(collection_->close().ok());
  ASSERT_TRUE(FileHelper::RemoveDirectory(manifest_path()));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("existing", 3));
  ASSERT_NO_FATAL_FAILURE(expect_value("other", 2));
  SearchQuery query;
  query.topk_ = 10;
  query.filter_ = "value = 1";
  auto stale = collection_->query(query);
  ASSERT_TRUE(stale.has_value()) << stale.error().message();
  EXPECT_TRUE(stale->empty());
}

TEST_F(CollectionTest, Feature_Write_InvalidIdRejectsWholeBatch) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("existing", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  for (int operation = 0; operation < 3; ++operation) {
    SCOPED_TRACE(operation);
    const std::string first_id = operation == 0 ? "new:id" : "existing";
    std::vector<Doc> batch{make_doc(first_id, 99),
                           make_doc(std::string("bad\0id", 6), 100)};
    auto result = operation == 0   ? collection_->insert(batch)
                  : operation == 1 ? collection_->update(batch)
                                   : collection_->upsert(batch);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(result.error().message().find("Invalid doc:"), 0u);
    EXPECT_NE(result.error().message().find("null character"),
              std::string::npos);
    EXPECT_NE(result.error().message().find("id[bad\\0id]"), std::string::npos);
    EXPECT_EQ(result.error().message().find("offset"), std::string::npos);
    ASSERT_NO_FATAL_FAILURE(expect_value("existing", 1));
    auto missing = collection_->fetch({"new:id"});
    ASSERT_TRUE(missing.has_value()) << missing.error().message();
    ASSERT_EQ(missing.value().size(), 1u);
    EXPECT_EQ(missing.value().at("new:id"), nullptr);
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("existing", 1));
  EXPECT_EQ(collection_->stats().value().doc_count, 1u);
}

TEST_F(CollectionTest, Feature_Write_Batch_Validate) {
  FileHelper::RemoveDirectory(col_path);

  // create with normal schema
  auto schema = TestHelper::CreateNormalSchema(false);
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, 0, false);

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, 0);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);


  // insert batch docs
  auto insert_normal_status =
      TestHelper::CollectionInsertDoc(collection, 0, 1024, false, false, true);
  ASSERT_TRUE(insert_normal_status.ok());

  auto insert_exceed_status =
      TestHelper::CollectionInsertDoc(collection, 0, 1025, false, false, true);
  ASSERT_FALSE(insert_exceed_status.ok());

  // upsert batch docs
  auto upsert_normal_status =
      TestHelper::CollectionUpsertDoc(collection, 0, 1024, false, true);
  ASSERT_TRUE(upsert_normal_status.ok());

  auto upsert_exceed_status =
      TestHelper::CollectionUpsertDoc(collection, 0, 1025, false, true);
  ASSERT_FALSE(upsert_exceed_status.ok());
}

TEST_F(CollectionTest, Feature_Write_Utf8IdsAndReopen) {
  const std::string name = u8"测试 集合/v1";
  ASSERT_NO_FATAL_FAILURE(create(make_schema(name)));
  const std::vector<std::string> ids = {
      "user:123",  "https://example.com/document/42",
      u8"订单-😀", std::string(1021, 'i') + u8"中",
      "doc",       " doc",
      "doc ",      " ",
      u8"café",    u8"cafe\u0301",
      "DOC"};
  std::vector<Doc> docs;
  for (size_t i = 0; i < ids.size(); ++i) {
    docs.push_back(make_doc(ids[i], static_cast<int32_t>(i)));
  }
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), docs.size()));

  std::vector<Doc> updates{make_doc(ids[0], 100)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->update(updates), 1));
  std::vector<Doc> upserts{make_doc(ids[3], 103), make_doc(u8"新增:文档", 200)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(upserts), 2));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->delete_({ids[1]}), 1));

  auto flush_status = collection_->flush();
  ASSERT_TRUE(flush_status.ok()) << flush_status.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto schema = collection_->schema();
  ASSERT_TRUE(schema.has_value()) << schema.error().message();
  EXPECT_EQ(schema.value().name(), name);
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i == 1) {
      continue;
    }
    int32_t expected = static_cast<int32_t>(i);
    if (i == 0) expected = 100;
    if (i == 3) expected = 103;
    ASSERT_NO_FATAL_FAILURE(expect_value(ids[i], expected));
  }
  ASSERT_NO_FATAL_FAILURE(expect_value(u8"新增:文档", 200));
  auto deleted = collection_->fetch({ids[1]});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_EQ(deleted.value().size(), 1u);
  EXPECT_EQ(deleted.value().at(ids[1]), nullptr);
}

TEST_F(CollectionTest, Feature_Insert_General) {
  auto func = [&](bool enable_mmap, bool schema_nullable, bool doc_nullable,
                  int doc_count = 1000) {
    FileHelper::RemoveDirectory(col_path);

    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema(schema_nullable);
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, doc_nullable);


    if (!schema_nullable && doc_nullable) {
      ASSERT_EQ(collection, nullptr);
      return;
    } else {
      ASSERT_NE(collection, nullptr);
    }

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    collection.reset();
    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    // insert another 1000 docs
    auto s = TestHelper::CollectionInsertDoc(collection, doc_count,
                                             doc_count * 2, doc_nullable);
    ASSERT_TRUE(s.ok());

    // validate fetch result
    for (int i = 0; i < doc_count * 2; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, false, false);
    func(enable_mmap, true, true);
    func(enable_mmap, true, false);
    func(enable_mmap, false, true);

    func(enable_mmap, false, false, 0);
    func(enable_mmap, false, false, 1);
    func(enable_mmap, false, false, 2);
  }
}

TEST_F(CollectionTest, Feature_Insert_ScalarIndex) {
  auto func = [&](bool nullable, bool enable_optimize, bool doc_nullable) {
    std::cout << "**** TEST INFO: nullable: " << nullable
              << ", enable_optimize: " << enable_optimize
              << ", doc_nullable: " << doc_nullable << std::endl;

    int doc_count = 1000;
    // create with normal schema
    auto schema =
        TestHelper::CreateSchemaWithScalarIndex(nullable, enable_optimize);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, doc_nullable);

    if (!nullable && doc_nullable) {
      ASSERT_EQ(collection, nullptr);
      return;
    } else {
      ASSERT_NE(collection, nullptr);
    }

    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    // insert another 1000 docs
    auto s = TestHelper::CollectionInsertDoc(collection, doc_count,
                                             doc_count * 2, doc_nullable);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());

    // validate fetch result
    for (int i = 0; i < doc_count * 2; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
  };

  func(false, false, false);
  func(false, true, false);
  func(false, false, true);
  func(true, false, true);
  func(true, false, false);
}

TEST_F(CollectionTest, Feature_Insert_VectorIndex) {
  auto func = [&](MetricType metric_type = MetricType::IP,
                  QuantizeType quantize_type = QuantizeType::UNDEFINED) {
    int doc_count = 1000;
    // create with normal schema
    auto schema = TestHelper::CreateSchemaWithVectorIndex(
        false, "demo",
        std::make_shared<HnswIndexParams>(metric_type, 16, 20, quantize_type));
    std::cout << "init schema: " << schema->to_string_formatted() << std::endl;

    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (metric_type != MetricType::COSINE) {
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    }

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    collection.reset();
    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (metric_type != MetricType::COSINE) {
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    }

    // insert another 1000 docs
    auto s = TestHelper::CollectionInsertDoc(collection, doc_count,
                                             doc_count * 2, false);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());

    // validate fetch result
    for (int i = 0; i < doc_count * 2; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (metric_type != MetricType::COSINE) {
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    }

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);
  };

  func(MetricType::COSINE);
  func(MetricType::L2);
  func(MetricType::IP);
  func(MetricType::COSINE, QuantizeType::FP16);
  func(MetricType::IP, QuantizeType::FP16);
}

TEST_F(CollectionTest, Feature_Insert_SwitchSegment) {
  auto func = [&](uint64_t segment_doc_count, uint64_t doc_count) {
    std::cout << "**** TEST INFO: segment_doc_count: " << segment_doc_count
              << ", insert_doc_count: " << doc_count << std::endl;

    FileHelper::RemoveDirectory(col_path);

    // create with normal schema
    auto schema = TestHelper::CreateSchemaWithMaxDocCount(segment_doc_count);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    collection.reset();
    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    auto check_doc = [&](int total_doc_count) {
      // validate fetch result
      for (int i = 0; i < total_doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc(doc_count);
    std::cout << "check success 1" << std::endl;

    // insert another 1000 docs
    auto s =
        TestHelper::CollectionInsertDoc(collection, doc_count, doc_count * 2);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());

    // validate fetch result
    check_doc(doc_count * 2);
    std::cout << "check success 2" << std::endl;

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    collection.reset();
    // Reopen collection
    result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc(doc_count * 2);
    std::cout << "check success 3" << std::endl;
  };

  func(1000, 499);
  func(1000, 500);
  func(1000, 501);
  func(1000, 999);
  func(1000, 1000);
  func(1000, 1001);
}

TEST_F(CollectionTest, Feature_Insert_Duplicate) {
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  FileHelper::RemoveDirectory(col_path);

  // insert first
  auto collection =
      TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 100);

  // update all docs then
  Result<WriteResults> s;
  for (int i = 0; i < 100; i++) {
    Doc new_doc = TestHelper::CreateDoc(i, *schema);
    std::vector<Doc> docs = {new_doc};
    s = collection->insert(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());
    if (!s.value()[0].ok()) {
      std::cout << "0: " << s.value()[0].message() << std::endl;
    }
    ASSERT_FALSE(s.value()[0].ok());
    ASSERT_EQ(s.value()[0].code(), StatusCode::ALREADY_EXISTS);
  }

  Doc new_doc = TestHelper::CreateDoc(101, *schema);
  std::vector<Doc> docs = {new_doc};
  s = collection->insert(docs);
  ASSERT_TRUE(s.has_value());
  ASSERT_TRUE(s.value()[0].ok());
}

TEST_F(CollectionTest, Feature_Upsert_General) {
  auto func = [&](bool enable_mmap, bool schema_nullable, bool doc_nullable,
                  int doc_count = 1000) {
    FileHelper::RemoveDirectory(col_path);

    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema(schema_nullable);
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, doc_nullable, true);


    if (!schema_nullable && doc_nullable) {
      ASSERT_EQ(collection, nullptr);
      return;
    } else {
      ASSERT_NE(collection, nullptr);
    }

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    collection.reset();
    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    // insert another 1000 docs
    auto s = TestHelper::CollectionInsertDoc(collection, doc_count,
                                             doc_count * 2, doc_nullable);
    ASSERT_TRUE(s.ok());

    // validate fetch result
    for (int i = 0; i < doc_count * 2; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    ASSERT_EQ(stats.index_completeness["dense_fp16"], 1);
    // ASSERT_EQ(stats.index_completeness["dense_fp64"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp32"], 1);
    ASSERT_EQ(stats.index_completeness["sparse_fp16"], 1);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, false, false);
    func(enable_mmap, true, true);
    func(enable_mmap, true, false);
    func(enable_mmap, false, true);

    func(enable_mmap, false, false, 0);
    func(enable_mmap, false, false, 1);
    func(enable_mmap, false, false, 2);
  }
}

TEST_F(CollectionTest, Feature_Upsert_Incremental) {
  auto func = [&](bool schema_nullable, bool doc_nullable,
                  int doc_count = 1000) {
    FileHelper::RemoveDirectory(col_path);

    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema(schema_nullable);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, doc_nullable, true);

    if (!schema_nullable && doc_nullable) {
      ASSERT_EQ(collection, nullptr);
      return;
    } else {
      ASSERT_NE(collection, nullptr);
    }

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    ASSERT_TRUE(collection->flush().ok());

    ASSERT_NE(collection, nullptr);

    collection.reset();
    // Reopen collection
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    // upsert 1000 docs
    auto s = TestHelper::CollectionInsertDoc(collection, 0, doc_count,
                                             doc_nullable, true);
    ASSERT_TRUE(s.ok());

    // validate fetch result
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                     : TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  func(false, false);
  func(true, true);
  func(true, false);
  func(false, true);

  func(false, false, 0);
  func(false, false, 1);
  func(false, false, 2);
}

TEST_F(CollectionTest, Feature_Upsert_Nullable) {
  auto check_doc = [&](const Collection::Ptr &collection, const std::string &pk,
                       const Doc &expected_doc) {
    auto result = collection->fetch({pk});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value().count(pk), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    if (*doc != expected_doc) {
      std::cout << "       doc:" << doc->to_detail_string() << std::endl;
      std::cout << "expect_doc:" << expected_doc.to_detail_string()
                << std::endl;
    }
    ASSERT_EQ(*doc, expected_doc);
  };

  // schema not nulltable
  {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    auto collection =
        TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

    // insert one doc
    auto insert_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    std::vector<Doc> docs = {insert_doc};
    auto s = collection->insert(docs);
    ASSERT_TRUE(s.has_value());

    // update doc
    auto update_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    update_doc.remove("int32");
    docs = {update_doc};
    s = collection->upsert(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_FALSE(s.has_value());


    update_doc.set_null("int32");
    docs = {update_doc};
    s = collection->upsert(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_FALSE(s.has_value());

    // check doc
    check_doc(collection, insert_doc.pk(), insert_doc);
  }

  // schema nulltable
  {
    auto schema = TestHelper::CreateNormalSchema(true);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    auto collection =
        TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

    // insert one doc
    auto insert_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    std::vector<Doc> docs = {insert_doc};
    auto s = collection->insert(docs);
    ASSERT_TRUE(s.has_value());

    // update doc
    auto update_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    update_doc.remove("int32");
    docs = {update_doc};
    s = collection->upsert(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());
    if (!s.value()[0].ok()) {
      std::cout << s.value()[0].message() << std::endl;
    }
    ASSERT_TRUE(s.value()[0].ok());

    // check doc
    check_doc(collection, insert_doc.pk(), update_doc);

    update_doc.set_null("int32");
    docs = {update_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());

    // check doc
    auto pk = insert_doc.pk();
    auto result = collection->fetch({pk});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value().count(pk), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    auto get_result = doc->get_field<int32_t>("int32");
    ASSERT_EQ(get_result.status(), Doc::FieldGetStatus::NOT_FOUND);
  }
}


TEST_F(CollectionTest, UpdateAcrossSegmentsUsesPrimaryKeyForReplacement) {
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "unchanged", DataType::INT32, true))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  std::vector<Doc> initial{make_doc("target", 1), make_doc("other", 2)};
  initial[0].set<int32_t>("unchanged", 17);
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 2));
  // Seal the original rows so the update writes to a different segment.
  ASSERT_TRUE(collection_->optimize().ok());

  auto other = collection_->fetch({"other"});
  ASSERT_TRUE(other.has_value()) << other.error().message();
  ASSERT_NE(other->at("other"), nullptr);
  std::vector<Doc> update{make_doc("target", 3)};
  update.front().set_doc_id(other->at("other")->doc_id());
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->update(update), 1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("target", 3));
  ASSERT_NO_FATAL_FAILURE(expect_value("target", 17, "unchanged"));
  ASSERT_NO_FATAL_FAILURE(expect_value("other", 2));
  SearchQuery query;
  query.filter_ = "value = 1";
  query.topk_ = 1;
  auto previous = collection_->query(query);
  ASSERT_TRUE(previous.has_value()) << previous.error().message();
  EXPECT_TRUE(previous->empty());
}

TEST_F(CollectionTest, Feature_Update_General) {
  auto func = [&](bool enable_mmap, int doc_count) {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    auto check_doc = [&](int updated_doc_count) {
      for (int i = 0; i < updated_doc_count; i++) {
        auto expect_doc =
            TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }

      // validate fetch result
      for (int i = updated_doc_count; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    // update all docs then
    Result<WriteResults> s;
    for (int i = 0; i < doc_count; i++) {
      Doc new_doc =
          TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
      std::vector<Doc> docs = {new_doc};
      s = collection->update(docs);
      if (!s.has_value()) {
        std::cout << s.error().message() << std::endl;
      }
      ASSERT_TRUE(s.has_value());
      if (!s.value()[0].ok()) {
        std::cout << s.value()[0].message() << std::endl;
      }
      ASSERT_TRUE(s.value()[0].ok());

      if (i % 100 == 0 || i == 1) {
        check_doc(i + 1);
        collection.reset();
        auto result = Collection::Open(col_path, options);
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
        }
        collection = std::move(result.value());

        check_doc(i + 1);
      }
    }

    collection.reset();
    auto result = Collection::Open(col_path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    collection = std::move(result.value());

    check_doc(doc_count);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, 99);
    func(enable_mmap, 100);
    func(enable_mmap, 101);
    func(enable_mmap, 1000);
  }
}

TEST_F(CollectionTest, Feature_Update_Incremental) {
  auto func = [&](int doc_count, bool doc_nullable) {
    auto schema = TestHelper::CreateNormalSchema(doc_nullable);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, doc_nullable);

    auto rewrite_doc = [&](Doc &doc) {
      // update int32
      int32_t new_int32 = 9999;
      doc.set("int32", new_int32);

      // update float
      float new_float = 9999.0;
      doc.set("float", new_float);

      // update string
      std::string new_string = "string_value";
      doc.set("string", new_string);
    };

    auto check_doc = [&](int updated_doc_count) {
      for (int i = 0; i < updated_doc_count; i++) {
        auto expect_doc =
            TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
        rewrite_doc(expect_doc);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }

      // validate fetch result
      for (int i = updated_doc_count; i < doc_count; i++) {
        auto expect_doc = doc_nullable ? TestHelper::CreateDocNull(i, *schema)
                                       : TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    // update all docs then
    Result<WriteResults> s;
    for (int i = 0; i < doc_count; i++) {
      Doc new_doc =
          TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
      rewrite_doc(new_doc);
      std::vector<Doc> docs = {new_doc};
      s = collection->update(docs);
      if (!s.has_value()) {
        std::cout << s.error().message() << std::endl;
      }
      ASSERT_TRUE(s.has_value());
      if (!s.value()[0].ok()) {
        std::cout << s.value()[0].message() << std::endl;
      }
      ASSERT_TRUE(s.value()[0].ok());

      if (i % 100 == 0 || i == 1) {
        check_doc(i + 1);
        collection.reset();
        auto result = Collection::Open(col_path, options);
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
        }
        collection = std::move(result.value());

        check_doc(i + 1);
      }
    }

    collection.reset();
    auto result = Collection::Open(col_path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    collection = std::move(result.value());

    check_doc(doc_count);
  };

  func(99, false);
  func(99, true);
  func(100, false);
  func(100, true);
  func(101, false);
  func(101, true);
  func(1000, false);
  func(1000, true);
}

TEST_F(CollectionTest, Feature_Update_Nullable) {
  auto check_doc = [&](const Collection::Ptr &collection, const std::string &pk,
                       const Doc &expected_doc) {
    auto result = collection->fetch({pk});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value().count(pk), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    if (*doc != expected_doc) {
      std::cout << "       doc:" << doc->to_detail_string() << std::endl;
      std::cout << "expect_doc:" << expected_doc.to_detail_string()
                << std::endl;
    }
    ASSERT_EQ(*doc, expected_doc);
  };

  // schema not nulltable
  {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    auto collection =
        TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

    // insert one doc
    auto insert_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    std::vector<Doc> docs = {insert_doc};
    auto s = collection->insert(docs);
    ASSERT_TRUE(s.has_value());

    // update doc
    auto update_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    update_doc.remove("int32");
    docs = {update_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());
    if (!s.value()[0].ok()) {
      std::cout << s.value()[0].message() << std::endl;
    }
    ASSERT_TRUE(s.value()[0].ok());

    update_doc.set_null("int32");
    docs = {update_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_FALSE(s.has_value());

    // check doc
    check_doc(collection, insert_doc.pk(), insert_doc);
  }

  // schema nulltable
  {
    auto schema = TestHelper::CreateNormalSchema(true);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    auto collection =
        TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

    // insert one doc
    auto insert_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    std::vector<Doc> docs = {insert_doc};
    auto s = collection->insert(docs);
    ASSERT_TRUE(s.has_value());

    // update doc
    auto update_doc = TestHelper::CreateDoc(0, *schema, TestHelper::MakePK(0));
    update_doc.remove("int32");
    docs = {update_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());
    if (!s.value()[0].ok()) {
      std::cout << s.value()[0].message() << std::endl;
    }
    ASSERT_TRUE(s.value()[0].ok());

    // check doc
    check_doc(collection, insert_doc.pk(), insert_doc);

    update_doc.set_null("int32");
    docs = {update_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());

    // check doc
    auto pk = insert_doc.pk();
    auto result = collection->fetch({pk});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value().count(pk), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    auto get_result = doc->get_field<int32_t>("int32");
    ASSERT_EQ(get_result.status(), Doc::FieldGetStatus::NOT_FOUND);
  }
}

TEST_F(CollectionTest, Feature_Update_Empty) {
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  FileHelper::RemoveDirectory(col_path);

  // insert first
  auto collection =
      TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

  // update all docs then
  Result<WriteResults> s;
  for (int i = 0; i < 100; i++) {
    Doc new_doc = TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
    std::vector<Doc> docs = {new_doc};
    s = collection->update(docs);
    if (!s.has_value()) {
      std::cout << s.error().message() << std::endl;
    }
    ASSERT_TRUE(s.has_value());
    if (!s.value()[0].ok()) {
      std::cout << "0: " << s.value()[0].message() << std::endl;
    }
    ASSERT_FALSE(s.value()[0].ok());
    ASSERT_EQ(s.value()[0].code(), StatusCode::NOT_FOUND);
  }
}

TEST_F(CollectionTest, ParquetReaderRefusalDuringFlushKeepsPendingRows) {
  options_ = CollectionOptions{false, false, DEFAULT_MAX_BUFFER_SIZE};
  ASSERT_NO_FATAL_FAILURE(create(make_schema("reader_budget")));
  std::vector<Doc> docs{make_doc("first", 42)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  auto &pool = ailego::MemoryLimitPool::get_instance();
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  ASSERT_GT(pool.available(), 4096u);
  const auto pressure = pool.available() - 4096;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto flush = collection_->flush();
  pool.release_external(pressure);
  ASSERT_EQ(flush.code(), StatusCode::RESOURCE_EXHAUSTED) << flush.message();
  ASSERT_NO_FATAL_FAILURE(expect_value("first", 42));
  std::vector<Doc> more{make_doc("next", 7)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(more), 1));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  expect_value("next", 7);
  expect_value("first", 42);
}

TEST_F(CollectionTest, ParquetReaderRefusalDoesNotLookLikeAMissingKey) {
  options_ = CollectionOptions{false, false, DEFAULT_MAX_BUFFER_SIZE};
  ASSERT_NO_FATAL_FAILURE(create(make_schema("reader_budget")));
  std::vector<Doc> docs{make_doc("first", 42), make_doc("second", 7)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 2));
  ASSERT_TRUE(collection_->flush().ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  // Free previous tests' idle cache entries before fixing the headroom.
  for (int i = 0; i < 4; ++i) {
    ailego::BlockEvictionQueue::get_instance().batch_recycle(1 << 20);
  }
  ASSERT_GT(pool.available(), 1024u);
  const auto pressure = pool.available() - 1024;
  ASSERT_TRUE(pool.try_charge_external(pressure));
  auto single = collection_->fetch({"first"});
  auto batch = collection_->fetch({"second", "first"}, std::nullopt, false);
  pool.release_external(pressure);
  ASSERT_FALSE(single.has_value());
  EXPECT_EQ(single.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  ASSERT_FALSE(batch.has_value());
  EXPECT_EQ(batch.error().code(), StatusCode::RESOURCE_EXHAUSTED);
  expect_value("first", 42);
  expect_value("second", 7);
}

TEST_F(CollectionTest, Feature_FetchAndDelete_InvalidIdsRemainMissing) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  // These are invalid for a new document, but lookup must retain its existing
  // missing-key behavior rather than introducing input validation errors.
  const std::vector<std::string> absent_ids{"", std::string("bad\0id", 6),
                                            std::string(1025, 'x'), "\xff"};
  auto fetched = collection_->fetch(absent_ids);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(fetched.value().size(), absent_ids.size());
  for (const auto &id : absent_ids) {
    EXPECT_EQ(fetched.value().at(id), nullptr);
  }
  auto deleted = collection_->delete_(absent_ids);
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_EQ(deleted.value().size(), absent_ids.size());
  for (const auto &status : deleted.value()) {
    EXPECT_EQ(status.code(), StatusCode::NOT_FOUND);
  }
}

TEST_F(CollectionTest, Feature_Delete_General) {
  auto func = [&](bool enable_mmap, int doc_count) {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    auto check_doc = [&](int updated_doc_count) {
      for (int i = 0; i < updated_doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_EQ(doc, nullptr);
      }

      // validate fetch result
      for (int i = updated_doc_count; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    Result<WriteResults> s;
    for (int i = 0; i < doc_count; i++) {
      s = collection->delete_({TestHelper::MakePK(i)});
      if (!s.has_value()) {
        std::cout << s.error().message() << std::endl;
      }
      ASSERT_TRUE(s.has_value());
      if (!s.value()[0].ok()) {
        std::cout << s.value()[0].message() << std::endl;
      }
      ASSERT_TRUE(s.value()[0].ok());

      if (i % 100 == 0 || i == 0) {
        check_doc(i + 1);
        collection.reset();
        auto result = Collection::Open(col_path, options);
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
        }
        collection = std::move(result.value());

        check_doc(i + 1);

        auto stats = collection->stats().value();
        ASSERT_EQ(stats.doc_count, doc_count - i - 1);
      }
    }

    collection.reset();
    auto result = Collection::Open(col_path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    collection = std::move(result.value());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);

    check_doc(doc_count);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, 99);
    func(enable_mmap, 100);
    func(enable_mmap, 101);
    func(enable_mmap, 1000);
  }
}

TEST_F(CollectionTest, Feature_Delete_Repeated) {
  auto func = [&](int doc_count) {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    auto check_doc = [&](bool deleted) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        if (deleted) {
          ASSERT_EQ(doc, nullptr);
        } else {
          ASSERT_EQ(*doc, expect_doc);
        }
      }
    };

    for (int i = 0; i < 10; i++) {
      // delete first
      Result<WriteResults> s;
      for (int i = 0; i < doc_count; i++) {
        s = collection->delete_({TestHelper::MakePK(i)});
        if (!s.has_value()) {
          std::cout << s.error().message() << std::endl;
        }
        ASSERT_TRUE(s.has_value());
        if (!s.value()[0].ok()) {
          std::cout << s.value()[0].message() << std::endl;
        }
        ASSERT_TRUE(s.value()[0].ok());
      }

      check_doc(true);

      // insert then
      auto st = TestHelper::CollectionInsertDoc(collection, 0, doc_count);
      if (!st.ok()) {
        std::cout << st.message() << std::endl;
      }
      ASSERT_TRUE(st.ok());
    }
  };

  func(1);
  func(100);
}

TEST_F(CollectionTest, DeleteByFilterAllowsReinsertingDeletedKey) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("target", 1), make_doc("other", 2)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 2));
  auto status = collection_->delete_by_filter("value = 1");
  ASSERT_TRUE(status.ok()) << status.message();

  std::vector<Doc> batch{make_doc("target", 3), make_doc("other", 4)};
  auto result = collection_->insert(batch);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), 2u);
  EXPECT_TRUE((*result)[0].ok()) << (*result)[0].message();
  EXPECT_EQ((*result)[1].code(), StatusCode::ALREADY_EXISTS);

  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(collection_->stats().value().doc_count, 2u);
  ASSERT_NO_FATAL_FAILURE(expect_value("target", 3));
  ASSERT_NO_FATAL_FAILURE(expect_value("other", 2));
}

TEST_F(CollectionTest, Feature_DeleteByFilter_General) {
  auto func = [&](bool enable_mmap, int doc_count) {
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_TRUE(collection->flush().ok());

    auto check_doc = [&](int updated_doc_count) {
      for (int i = 0; i < updated_doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        if (doc != nullptr) {
          std::cout << "doc: " << doc->to_detail_string() << std::endl;
        }
        ASSERT_EQ(doc, nullptr);
      }

      // validate fetch result
      for (int i = updated_doc_count; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    Status s;
    for (int i = 0; i < doc_count; i++) {
      s = collection->delete_by_filter("int32 = " + std::to_string(i));
      if (!s.ok()) {
        std::cout << s.message() << std::endl;
      }
      ASSERT_TRUE(s.ok());

      if (i % 100 == 0 || i == 0) {
        std::cout << "check begin: " << i << std::endl;

        check_doc(i + 1);
        collection.reset();
        auto result = Collection::Open(col_path, options);
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
        }
        collection = std::move(result.value());

        check_doc(i + 1);

        auto stats = collection->stats().value();
        ASSERT_EQ(stats.doc_count, doc_count - i - 1);
      }
    }

    collection.reset();
    auto result = Collection::Open(col_path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    collection = std::move(result.value());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);

    check_doc(doc_count);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, 99);
    func(enable_mmap, 100);
    func(enable_mmap, 101);
    func(enable_mmap, 1000);
  }
}

TEST_F(CollectionTest, Feature_DeleteByFilter_ScalarIndex) {
  auto func = [&](int doc_count) {
    auto schema = TestHelper::CreateNormalSchema(
        false, "demo", std::make_shared<InvertIndexParams>(false));
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_TRUE(collection->flush().ok());

    auto check_doc = [&](int updated_doc_count) {
      for (int i = 0; i < updated_doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        if (doc != nullptr) {
          std::cout << "doc: " << doc->to_detail_string() << std::endl;
        }
        ASSERT_EQ(doc, nullptr);
      }

      // validate fetch result
      for (int i = updated_doc_count; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    Status s;
    for (int i = 0; i < doc_count; i++) {
      s = collection->delete_by_filter("int32 = " + std::to_string(i));
      if (!s.ok()) {
        std::cout << s.message() << std::endl;
      }
      ASSERT_TRUE(s.ok());

      if (i % 100 == 0 || i == 0) {
        std::cout << "check begin: " << i << std::endl;

        check_doc(i + 1);
        collection.reset();
        auto result = Collection::Open(col_path, options);
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
        }
        collection = std::move(result.value());

        check_doc(i + 1);

        auto stats = collection->stats().value();
        ASSERT_EQ(stats.doc_count, doc_count - i - 1);
      }
    }

    collection.reset();
    auto result = Collection::Open(col_path, options);
    if (!result.has_value()) {
      std::cout << result.error().message() << std::endl;
    }
    collection = std::move(result.value());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);

    check_doc(doc_count);
  };

  func(1);
  func(100);
  func(101);
  func(1000);
}

TEST_F(CollectionTest, Feature_MixedWrite_General) {
  auto func = [&](bool enable_mmap) {
    // case1: insert -> upsert -> update -> delete
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    FileHelper::RemoveDirectory(col_path);

    // insert first
    auto collection =
        TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 0);

    for (int i = 0; i < 100; i++) {
      // std::cout << "insert: " << i << std::endl;

      // insert
      auto new_doc = TestHelper::CreateDoc(i, *schema);
      std::vector<Doc> new_docs = {new_doc};
      auto res = collection->insert(new_docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());

      // fetch
      auto docs = collection->fetch({TestHelper::MakePK(i)});
      ASSERT_TRUE(docs.has_value());
      ASSERT_EQ(docs.value().size(), 1);
      ASSERT_EQ(docs.value().count(TestHelper::MakePK(i)), 1);
      ASSERT_EQ(new_doc, *docs.value()[TestHelper::MakePK(i)]);

      auto stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, i + 1);

      // upsert
      new_doc = TestHelper::CreateDoc(i + 1, *schema, TestHelper::MakePK(i));
      new_docs = {new_doc};
      res = collection->upsert(new_docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());

      // fetch
      docs = collection->fetch({TestHelper::MakePK(i)}).value();
      ASSERT_TRUE(docs.has_value());
      ASSERT_EQ(docs.value().size(), 1);
      ASSERT_EQ(docs.value().count(TestHelper::MakePK(i)), 1);
      ASSERT_EQ(new_doc, *docs.value()[TestHelper::MakePK(i)]);

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, i + 1);

      // update
      new_doc = TestHelper::CreateDoc(i + 2, *schema, TestHelper::MakePK(i));
      new_docs = {new_doc};
      res = collection->update(new_docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());

      // fetch
      docs = collection->fetch({TestHelper::MakePK(i)}).value();
      ASSERT_TRUE(docs.has_value());
      ASSERT_EQ(docs.value().size(), 1);
      ASSERT_EQ(docs.value().count(TestHelper::MakePK(i)), 1);
      ASSERT_EQ(new_doc, *docs.value()[TestHelper::MakePK(i)]);

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, i + 1);

      // delete
      res = collection->delete_({TestHelper::MakePK(i)});
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, i);

      // insert again
      new_doc = TestHelper::CreateDoc(i, *schema);
      new_docs = {new_doc};
      res = collection->insert(new_docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());

      // fetch
      docs = collection->fetch({TestHelper::MakePK(i)});
      ASSERT_TRUE(docs.has_value());
      ASSERT_EQ(docs.value().size(), 1);
      ASSERT_EQ(docs.value().count(TestHelper::MakePK(i)), 1);
      ASSERT_EQ(new_doc, *docs.value()[TestHelper::MakePK(i)]);

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, i + 1);
    }
  };
  func(true);
  func(false);
}

TEST_F(CollectionTest, Feature_CreateIndex_General) {
  auto func = [&](bool enable_mmap) {
    FileHelper::RemoveDirectory(col_path);
    // create empty collection
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                          options, 0, 0, false);

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);

    auto index_params = std::make_shared<HnswIndexParams>(MetricType::IP);
    auto s = collection->create_index("dense_fp32", index_params);
    if (!s.ok()) {
      std::cout << "status: " << s.message() << std::endl;
      ASSERT_TRUE(false);
    }
    auto new_index_params =
        std::make_shared<HnswIndexParams>(MetricType::COSINE);
    s = collection->create_index("dense_fp32", index_params);
    if (!s.ok()) {
      std::cout << "status: " << s.message() << std::endl;
      ASSERT_TRUE(false);
    }

    s = collection->create_index("dense_fp32_invalid", index_params);
    ASSERT_FALSE(s.ok());
  };
  func(true);
  func(false);
}

TEST_F(CollectionTest, Feature_CreateIndex_Vector) {
  auto func = [&](std::string field_name,
                  MetricType metric_type = MetricType::IP,
                  QuantizeType quantize_type = QuantizeType::UNDEFINED) {
    std::cout << "**** Test field: " << field_name
              << ", metric: " << MetricTypeCodeBook::AsString(metric_type)
              << ", quantize: " << QuantizeTypeCodeBook::AsString(quantize_type)
              << std::endl;

    FileHelper::RemoveDirectory(col_path);

    int doc_count = 10;

    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);
    ASSERT_NE(collection, nullptr);

    ASSERT_TRUE(collection->flush().ok());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);

    auto index_params =
        std::make_shared<HnswIndexParams>(metric_type, 16, 200, quantize_type);
    auto s = collection->create_index(field_name, index_params);
    std::cout << "status: " << s.message()
              << ", code: " << GetDefaultMessage(s.code()) << std::endl;
    ASSERT_TRUE(s.ok());

    SearchQuery query;
    query.topk_ = doc_count;
    query.target_.field_name_ = field_name;
    query.include_vector_ = true;
    auto field_scheama = schema->get_vector_field(field_name);
    ASSERT_NE(field_scheama, nullptr);
    ASSERT_TRUE(field_scheama->is_vector_field());

    bool is_dense = field_scheama->is_dense_vector();

    std::vector<float> vector;
    std::vector<ailego::Float16> vector_fp16;
    std::vector<int8_t> vector_int8;
    std::pair<std::vector<uint32_t>, std::vector<float>> sparse_vector;
    std::pair<std::vector<uint32_t>, std::vector<ailego::Float16>>
        sparse_vector_fp16;
    if (is_dense) {
      // std::cout << "vector: " << vector.size() << std::endl;
      if (field_scheama->data_type() == DataType::VECTOR_FP16) {
        vector_fp16 = std::vector<ailego::Float16>(field_scheama->dimension(),
                                                   ailego::Float16(1.0f));
        vector_fp16[0] = 0;
        query.target_.set_vector(
            std::string((char *)vector_fp16.data(),
                        vector_fp16.size() * sizeof(ailego::Float16)));
      } else if (field_scheama->data_type() == DataType::VECTOR_FP32) {
        vector = std::vector<float>(field_scheama->dimension(), 1);
        vector[0] = 0;
        query.target_.set_vector(
            std::string((char *)vector.data(), vector.size() * sizeof(float)));
      } else {
        vector_int8 = std::vector<int8_t>(field_scheama->dimension(), 1);
        vector_int8[0] = 0;
        query.target_.set_vector(std::string(
            (char *)vector_int8.data(), vector_int8.size() * sizeof(int8_t)));
      }
    } else {
      if (field_scheama->data_type() == DataType::SPARSE_VECTOR_FP32) {
        sparse_vector = {{1}, {1}};
        query.target_.set_sparse_vector(
            std::string((char *)sparse_vector.first.data(),
                        sparse_vector.first.size() * sizeof(uint32_t)),
            std::string((char *)sparse_vector.second.data(),
                        sparse_vector.second.size() * sizeof(float)));
      } else {
        sparse_vector_fp16 = {{1}, {ailego::Float16(1.0f)}};
        query.target_.set_sparse_vector(
            std::string((char *)sparse_vector_fp16.first.data(),
                        sparse_vector_fp16.first.size() * sizeof(uint32_t)),
            std::string(
                (char *)sparse_vector_fp16.second.data(),
                sparse_vector_fp16.second.size() * sizeof(ailego::Float16)));
      }
    }
    auto query_result = collection->query(query);
    if (!query_result.has_value()) {
      std::cout << "status: " << query_result.error().message() << std::endl;
      ASSERT_TRUE(false);
    }
    ASSERT_TRUE(query_result.has_value());
    ASSERT_EQ(query_result.value().size(), doc_count);

    float last_score;
    for (size_t i = 0; i < query_result.value().size(); i++) {
      auto pk = query_result.value()[i]->pk();
      auto score = query_result.value()[i]->score();
      std::cout << "top " << i << ": " << pk << ", score: " << score
                << std::endl;

      auto expect_doc =
          TestHelper::CreateDoc(TestHelper::ExtractDocId(pk), *schema);
      float expect_score;
      if (is_dense) {
        if (field_scheama->data_type() == DataType::VECTOR_FP16) {
          auto query_result_vector =
              expect_doc.get<std::vector<ailego::Float16>>(field_name);
          ASSERT_TRUE(query_result_vector.has_value());
          expect_score = distance_dense(
              vector_fp16, query_result_vector.value(), metric_type);
        } else if (field_scheama->data_type() == DataType::VECTOR_FP32) {
          auto query_result_vector =
              expect_doc.get<std::vector<float>>(field_name);
          ASSERT_TRUE(query_result_vector.has_value());
          expect_score =
              distance_dense(vector, query_result_vector.value(), metric_type);
        } else {
          auto query_result_vector =
              expect_doc.get<std::vector<int8_t>>(field_name);
          ASSERT_TRUE(query_result_vector.has_value());
          expect_score = distance_dense(
              vector_int8, query_result_vector.value(), metric_type);
        }
      } else {
        if (field_scheama->data_type() == DataType::SPARSE_VECTOR_FP32) {
          auto query_result_vector =
              expect_doc
                  .get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
                      field_name);
          ASSERT_TRUE(query_result_vector.has_value());
          expect_score =
              distance_sparse(sparse_vector, query_result_vector.value());
        } else {
          auto query_result_vector = expect_doc.get<
              std::pair<std::vector<uint32_t>, std::vector<ailego::Float16>>>(
              field_name);
          ASSERT_TRUE(query_result_vector.has_value());
          expect_score =
              distance_sparse(sparse_vector_fp16, query_result_vector.value());
        }
      }
      std::cout.precision(8);
      std::cout << "score: " << score << ", expect_score: " << expect_score
                << std::endl;
      // ASSERT_FLOAT_EQ(score, expect_score);
      if (i > 0) {
        if (metric_type == MetricType::L2) {
          ASSERT_GE(score, last_score);
        } else if (metric_type == MetricType::IP) {
          ASSERT_LE(score, last_score);
        }
      }
      last_score = score;
    }

    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->add_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());


    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (metric_type != MetricType::COSINE) {
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    }

    collection.reset();

    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());

    collection = result.value();
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);

    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (metric_type != MetricType::COSINE) {
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    }

    // insert another 100 docs
    s = TestHelper::CollectionInsertDoc(collection, doc_count, doc_count + 100,
                                        false);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(collection->stats().value().doc_count, doc_count + 100);
    ASSERT_FLOAT_EQ(collection->stats().value().index_completeness[field_name],
                    doc_count * 1.0 / (doc_count + 100));

    s = collection->flush();
    ASSERT_TRUE(s.ok());

    s = collection->create_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(collection->stats().value().doc_count, doc_count + 100);
    ASSERT_FLOAT_EQ(collection->stats().value().index_completeness[field_name],
                    doc_count * 1.0 / (doc_count + 100));
  };

  func("dense_fp32", MetricType::L2);
  func("dense_fp32", MetricType::COSINE);
  func("dense_fp32", MetricType::IP);
  func("dense_fp32", MetricType::L2, QuantizeType::FP16);
  func("dense_fp32", MetricType::COSINE, QuantizeType::FP16);
  func("dense_fp32", MetricType::IP, QuantizeType::FP16);
  func("dense_fp16");
  func("dense_int8");
  func("sparse_fp32");
  func("sparse_fp16");
}

TEST_F(CollectionTest, Feature_CreateIndex_Scalar) {
  auto func = [&](std::string field_name, bool enable_optimize,
                  IndexParams::Ptr scalar_index_params = nullptr) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    auto schema =
        TestHelper::CreateNormalSchema(false, "demo", scalar_index_params);
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    auto index_params = std::make_shared<InvertIndexParams>(enable_optimize);
    auto s = collection->create_index(field_name, index_params);
    std::cout << "status: " << s.message()
              << ", code: " << GetDefaultMessage(s.code()) << std::endl;
    ASSERT_TRUE(s.ok());

    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->add_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());

    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    collection.reset();

    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());

    collection = result.value();
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }

    // insert another 100 docs
    s = TestHelper::CollectionInsertDoc(collection, doc_count, doc_count + 100,
                                        false);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(collection->stats().value().doc_count, doc_count + 100);
    ASSERT_FLOAT_EQ(
        collection->stats().value().index_completeness["dense_fp32"], 1);

    s = collection->flush();
    ASSERT_TRUE(s.ok());

    s = collection->create_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(collection->stats().value().doc_count, doc_count + 100);
    ASSERT_FLOAT_EQ(
        collection->stats().value().index_completeness["dense_fp32"], 1);

    for (int i = 0; i < doc_count + 100; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  func("int32", true);
  func("int32", false);

  func("int32", false, std::make_shared<InvertIndexParams>(true));
  func("int32", true, std::make_shared<InvertIndexParams>(true));
}

TEST_F(CollectionTest, Feature_DropIndex_General) {
  auto func = [&](bool enable_mmap) {
    FileHelper::RemoveDirectory(col_path);
    // create empty collection
    auto schema = TestHelper::CreateSchemaWithVectorIndex();
    auto options = CollectionOptions{false, enable_mmap, 64 * 1024 * 1204};
    auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                          options, 0, 0, false);

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    ASSERT_EQ(collection->schema(), *schema);


    auto s = collection->drop_index("dense_fp32_invalid");
    ASSERT_FALSE(s.ok());

    s = collection->drop_index("dense_fp32");
    if (!s.ok()) {
      std::cout << "drop index err: " << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    s = collection->drop_index("dense_fp32");
    ASSERT_TRUE(s.ok());

    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->drop_index("dense_fp32");
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    ASSERT_EQ(*collection->schema()
                   .value()
                   .get_vector_field("dense_fp32")
                   ->index_params(),
              DefaultVectorIndexParams);

    s = collection->drop_index("dense_fp32");
    if (!s.ok()) {
      std::cout << "drop index err: " << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    auto schema1 = collection->schema().value();

    collection.reset();

    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());

    collection = std::move(result.value());
    auto schema2 = collection->schema().value();

    if (schema1 != schema2) {
      std::cout << "schema1: " << schema1.to_string_formatted() << std::endl;
      std::cout << "schema2: " << schema2.to_string_formatted() << std::endl;
    }
    ASSERT_EQ(schema1, schema2);

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
  };
  func(true);
  func(false);
}

TEST_F(CollectionTest, Feature_DropIndex_Vector) {
  auto func = [&](const std::string &field_name, bool add_before_drop = true) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    // create empty collection
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 64 * 1024 * 1204};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);
    ASSERT_EQ(collection->schema(), *schema);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    // create index first
    auto index_params = std::make_shared<HnswIndexParams>(MetricType::IP);
    auto s = collection->create_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->add_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);

    check_doc();
    std::cout << "check success 2" << std::endl;

    int new_doc_count = doc_count;
    if (add_before_drop) {
      new_doc_count += doc_count;
      s = TestHelper::CollectionInsertDoc(collection, doc_count, new_doc_count);
      ASSERT_TRUE(s.ok());
    }

    // then drop index field_name
    s = collection->drop_index(field_name);
    ASSERT_TRUE(s.ok());
    check_doc();
    std::cout << "check success 3" << std::endl;
    s = new_schema->drop_index(field_name);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, new_doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc();
    std::cout << "check success 3" << std::endl;
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, new_doc_count);
    ASSERT_EQ(stats.index_completeness[field_name], 1);
  };

  func("dense_fp32", true);
  func("dense_fp32", false);
  func("sparse_fp32");
}

TEST_F(CollectionTest, DroppedQuantizedIndexReopensWithBothVectorColumns) {
  CollectionSchema schema("vectors");
  auto quantized = std::make_shared<HnswIndexParams>(MetricType::IP, 16, 200,
                                                     QuantizeType::FP16);
  for (const auto *name : {"target", "other"}) {
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                name, DataType::VECTOR_FP32, uint32_t{2}, false, quantized))
            .ok());
  }
  ASSERT_NO_FATAL_FAILURE(create(schema));
  const std::vector<float> a{1, 0}, b{0, 1};
  Doc first, second;
  first.set_pk("first");
  first.set("target", a);
  first.set("other", b);
  second.set_pk("second");
  second.set("target", b);
  second.set("other", a);
  std::vector<Doc> docs{first, second};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 2));
  ASSERT_TRUE(collection_->optimize().ok());

  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value());
  const auto version = manager.value()->get_current_version();
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  const auto &blocks =
      version.persisted_segment_metas().front()->persisted_blocks();
  for (auto type :
       {BlockType::VECTOR_INDEX, BlockType::VECTOR_INDEX_QUANTIZE}) {
    ASSERT_TRUE(
        std::any_of(blocks.begin(), blocks.end(), [&](const auto &block) {
          return block.type() == type && block.contain_column("target");
        }));
  }
  ASSERT_TRUE(collection_->drop_index("target").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  SearchQuery query;
  query.topk_ = 1;
  query.target_.set_vector(std::string(reinterpret_cast<const char *>(a.data()),
                                       a.size() * sizeof(float)));
  for (const auto *column : {"target", "other"}) {
    query.target_.field_name_ = column;
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ(query.target_.field_name_ == "target" ? "first" : "second",
              hits->front()->pk());
  }
}

TEST_F(CollectionTest, Feature_DropIndex_Scalar) {
  auto func = [&](std::string field_name, bool enable_optimize) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    auto schema =
        TestHelper::CreateSchemaWithScalarIndex(false, enable_optimize);
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);

    auto s = collection->drop_index(field_name);
    ASSERT_TRUE(s.ok());

    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->drop_index(field_name);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());

    check_doc();
    std::cout << "check success 2" << std::endl;
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc();
    std::cout << "check success 3" << std::endl;
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
  };

  func("int32", true);
  func("int32", false);

  {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 100;
    auto schema = TestHelper::CreateSchemaWithScalarIndex(false, true);
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->optimize().ok());

    collection.reset();
    auto reopen_result = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_result.has_value()) << reopen_result.error().message();
    collection = std::move(reopen_result.value());

    auto s = collection->drop_index("int32");
    ASSERT_TRUE(s.ok()) << s.message();

    auto expected_schema = std::make_shared<CollectionSchema>(*schema);
    s = expected_schema->drop_index("int32");
    ASSERT_TRUE(s.ok()) << s.message();

    auto schema_after_drop = collection->schema();
    ASSERT_TRUE(schema_after_drop.has_value())
        << schema_after_drop.error().message();
    ASSERT_EQ(*expected_schema, schema_after_drop.value());

    collection.reset();
    reopen_result = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_result.has_value()) << reopen_result.error().message();
    collection = std::move(reopen_result.value());

    schema_after_drop = collection->schema();
    ASSERT_TRUE(schema_after_drop.has_value())
        << schema_after_drop.error().message();
    ASSERT_EQ(*expected_schema, schema_after_drop.value());
    ASSERT_EQ(collection->stats().value().doc_count, doc_count);

    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      ASSERT_EQ(*doc, expect_doc);
    }

    collection.reset();
    FileHelper::RemoveDirectory(col_path);
  }
}

TEST_F(CollectionTest,
       Feature_DropIndex_Scalar_FailureKeepsPersistedOldSchema) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 1;
  auto schema = TestHelper::CreateSchemaWithScalarIndex(false, true);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_TRUE(collection->optimize().ok());

  collection.reset();
  auto reopen_result = Collection::Open(col_path, options);
  ASSERT_TRUE(reopen_result.has_value()) << reopen_result.error().message();
  collection = std::move(reopen_result.value());

  auto segment_path = FileHelper::MakeSegmentPath(col_path, 0);
  DirectoryWriteBlockerForTest write_blocker(segment_path);
  if (!write_blocker.enabled()) {
    GTEST_SKIP() << write_blocker.skip_reason();
  }

  auto s = collection->drop_index("int32");
  write_blocker.restore();
  ASSERT_FALSE(s.ok());

  collection.reset();
  reopen_result = Collection::Open(col_path, options);
  ASSERT_TRUE(reopen_result.has_value()) << reopen_result.error().message();
  collection = std::move(reopen_result.value());

  auto schema_after_drop = collection->schema();
  ASSERT_TRUE(schema_after_drop.has_value())
      << schema_after_drop.error().message();
  ASSERT_NE(schema_after_drop.value().get_field("string")->index_params(),
            nullptr);
  ASSERT_NE(schema_after_drop.value().get_field("int32")->index_params(),
            nullptr);
  ASSERT_EQ(collection->stats().value().doc_count, doc_count);

  auto expect_doc = TestHelper::CreateDoc(0, *schema);
  auto result = collection->fetch({expect_doc.pk()});
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(result.value().size(), 1);
  ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
  auto doc = result.value()[expect_doc.pk()];
  ASSERT_NE(doc, nullptr);
  ASSERT_EQ(*doc, expect_doc);

  collection.reset();
  FileHelper::RemoveDirectory(col_path);
}

TEST_F(CollectionTest, Feature_IndexDDL_WritingSegmentReopen) {
  auto run = [&](bool create_index, bool insert_before_ddl) {
    FileHelper::RemoveDirectory(col_path);

    auto index_params = std::make_shared<InvertIndexParams>();
    auto schema = std::make_shared<CollectionSchema>(
        create_index ? "create_index_writing" : "drop_index_writing");
    schema->add_field(
        std::make_shared<FieldSchema>("name", DataType::STRING, false,
                                      create_index ? nullptr : index_params));
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(collection_res.has_value()) << collection_res.error().message();
    auto collection = std::move(collection_res.value());

    if (insert_before_ddl) {
      Doc doc;
      doc.set_pk("pk0");
      doc.set<std::string>("name", "hello world");
      std::vector<Doc> docs{doc};
      ASSERT_TRUE(collection->insert(docs).has_value());
    }

    auto s = create_index ? collection->create_index("name", index_params)
                          : collection->drop_index("name");
    ASSERT_TRUE(s.ok()) << s.message();

    collection.reset();
    auto reopen_result = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_result.has_value()) << reopen_result.error().message();
    collection = std::move(reopen_result.value());

    auto schema_after_ddl = collection->schema();
    ASSERT_TRUE(schema_after_ddl.has_value())
        << schema_after_ddl.error().message();
    bool has_index =
        schema_after_ddl.value().get_field("name")->index_params() != nullptr;
    ASSERT_EQ(has_index, create_index);

    ASSERT_EQ(collection->stats().value().doc_count,
              insert_before_ddl ? 1u : 0u);
    if (insert_before_ddl) {
      auto result = collection->fetch({"pk0"});
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(result.value().size(), 1u);
      ASSERT_EQ(result.value()["pk0"]->get<std::string>("name").value(),
                "hello world");
    }

    collection.reset();
    FileHelper::RemoveDirectory(col_path);
  };

  run(true, false);
  run(false, false);
  run(true, true);
  run(false, true);
}

TEST_F(CollectionTest, Feature_DropIndex_AfterCreate) {
  auto func = [&](std::string field_name, bool enable_optimize) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);

    auto index_params = std::make_shared<InvertIndexParams>(enable_optimize);
    auto s = collection->create_index(field_name, index_params);
    std::cout << "status: " << s.message()
              << ", code: " << GetDefaultMessage(s.code()) << std::endl;
    ASSERT_TRUE(s.ok());

    auto new_schema = std::make_shared<CollectionSchema>(*schema);
    s = new_schema->add_index(field_name, index_params);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());

    check_doc();
    std::cout << "check success 2" << std::endl;

    s = collection->drop_index(field_name);
    ASSERT_TRUE(s.ok());
    check_doc();
    std::cout << "check success 3" << std::endl;
    s = new_schema->drop_index(field_name);
    ASSERT_TRUE(s.ok());
    ASSERT_EQ(*new_schema, collection->schema());
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
  };

  func("int32", true);
  func("int32", false);
}

TEST_F(CollectionTest, Feature_Optimize_General) {
  auto func = [](bool enable_mmap, int concurrency) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    // create empty collection
    auto schema = TestHelper::CreateSchemaWithVectorIndex();
    auto options = CollectionOptions{false, enable_mmap, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    auto s = collection->optimize(OptimizeOptions{concurrency});
    if (!s.ok()) {
      std::cout << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    check_doc();
    std::cout << "check success 2" << std::endl;

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc();
    std::cout << "check success 3" << std::endl;
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, 0);
    func(enable_mmap, 4);
  }
}

namespace {
class InvertedSealTest : public CollectionTest {
 protected:
  void prepare_writer(bool full = false) {
    auto schema = make_schema();
    if (full) {
      schema.set_max_doc_count_per_segment(2000);
    }
    ASSERT_TRUE(
        schema.add_index("value", std::make_shared<InvertIndexParams>()).ok());
    ASSERT_NO_FATAL_FAILURE(create(schema));
    // Two terms per range, so sealing retains the range index.
    for (int start : {0, 1000}) {
      std::vector<Doc> initial;
      for (int i = start; i < start + 1000; ++i) {
        initial.push_back(make_doc(std::to_string(i), i));
      }
      ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1000));
    }
  }

  void check_range(const std::vector<std::string> &expected = {"1998", "1999",
                                                               "new"}) {
    SearchQuery query;
    query.filter_ = "value >= 1998";
    query.topk_ = 10;
    auto result = collection_->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    std::vector<std::string> ids;
    for (const auto &doc : result.value()) {
      ids.push_back(doc->pk());
    }
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, expected);
  }

  struct OptimizeLogger final : ailego::Logger {
    OptimizeLogger(std::string_view message, std::function<void()> callback)
        : trigger(message), on_match(std::move(callback)) {}
    int init(const ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    void log(int, const char *, int, const char *format,
             va_list args) override {
      if (std::string_view(format) != trigger) return;
      if (!path.empty()) {
        char text[512];
        std::vsnprintf(text, sizeof(text), format, args);
        if (std::string_view(text).find(path) == std::string_view::npos) return;
      }
      if (++matches == 1) {
        on_match();
      }
    }
    std::string_view trigger;
    std::string path;
    std::atomic<size_t> matches{0};
    std::function<void()> on_match;
  };

  // Pause the optimizer at a specific log message. The timeout releases it
  // even if a regression blocks the insert or query on the collection lock.
  void during_optimize(std::string_view message,
                       const std::function<void()> &operation,
                       StatusCode expected = StatusCode::OK,
                       size_t expected_matches = 0,
                       std::string_view path = {}) {
    std::promise<void> paused;
    std::promise<void> resume;
    auto barrier = std::make_shared<OptimizeLogger>(message, [&] {
      paused.set_value();
      EXPECT_EQ(resume.get_future().wait_for(std::chrono::seconds(10)),
                std::future_status::ready);
    });
    barrier->path = path;
    auto previous = ailego::LoggerBroker::Register(barrier);
    int level = ailego::Logger::LEVEL_DEBUG;
    while (level <= ailego::Logger::LEVEL_FATAL &&
           !ailego::LoggerBroker::IsLevelEnabled(level)) {
      ++level;
    }
    auto restore = ailego::ScopeGuard::Make([&] {
      ailego::LoggerBroker::SetLevel(level);
      ailego::LoggerBroker::Register(previous);
    });
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
    auto optimizer =
        std::async(std::launch::async, [&] { return collection_->optimize(); });
    {
      auto release = ailego::ScopeGuard::Make([&] { resume.set_value(); });
      ASSERT_EQ(paused.get_future().wait_for(std::chrono::seconds(10)),
                std::future_status::ready);
      operation();
    }
    auto status = optimizer.get();
    ASSERT_EQ(status.code(), expected) << status.message();
    if (expected_matches) {
      EXPECT_EQ(barrier->matches.load(), expected_matches);
    }
  }

  void write_during_optimize(std::string_view message,
                             std::string_view path = {}) {
    during_optimize(
        message,
        [&] {
          std::vector<Doc> added{make_doc("new", 2000)};
          ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
          ASSERT_NO_FATAL_FAILURE(check_range());
        },
        StatusCode::OK, /*expected_matches=*/0, path);
  }

  void fail_writer_switch() {
    ASSERT_NO_FATAL_FAILURE(prepare_writer());
    ASSERT_TRUE(collection_->flush().ok());
    // Creation and the checkpoint installed manifests 0 and 1. Block
    // installation of the writer switch, leaving the checkpoint readable.
    auto path = FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, 2);
    ASSERT_TRUE(FileHelper::CreateDirectory(path));
    auto status = collection_->optimize();
    ASSERT_FALSE(status.ok());
    ASSERT_NE(status.message().find(path), std::string::npos);
    // The pending switch retains the prepared writer, but the checkpoint
    // must still point to the old writer until publication succeeds.
    Version checkpoint;
    auto previous =
        FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, 1);
    ASSERT_TRUE(Version::Load(previous, &checkpoint).ok());
    ASSERT_TRUE(checkpoint.writing_segment_meta());
    EXPECT_EQ(checkpoint.writing_segment_meta()->id(), 0u);
    EXPECT_FALSE(collection_->sync_wal().ok());
    ASSERT_NO_FATAL_FAILURE(expect_value("0", 0));

    std::vector<Doc> updates{make_doc("0", 2000)};
    EXPECT_FALSE(collection_->upsert(updates).has_value());
    EXPECT_FALSE(collection_->delete_({"1"}).has_value());
    EXPECT_FALSE(collection_->delete_by_filter("value = 2").ok());
    ASSERT_TRUE(FileHelper::RemoveDirectory(path));
  }
};
}  // namespace

TEST_F(InvertedSealTest, RollOverDuringWriterPreparation) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer(/*full=*/true));
  // Inserting while the replacement index opens rolls the full writer.
  // The prepared writer must start after the row in the intervening segment.
  ASSERT_NO_FATAL_FAILURE(write_during_optimize("Opened %s"));
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto writer = manager.value()->get_current_version().writing_segment_meta();
  ASSERT_TRUE(writer && writer->has_writing_forward_block());
  EXPECT_EQ(writer->writing_forward_block()->min_doc_id(), 2001u);
  std::vector<Doc> added{make_doc("after", 2001)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  expect_value("1999", 1999);
  expect_value("new", 2000);
  expect_value("after", 2001);
}

TEST_F(InvertedSealTest, FailedPreparationKeepsWriterUsable) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto id = manager.value()->get_current_version().next_segment_id();
  auto path = FileHelper::MakeSegmentPath(col_path, id);
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  EXPECT_FALSE(collection_->optimize().ok());
  EXPECT_TRUE(FileHelper::DirectoryExists(path));
  std::vector<Doc> added{make_doc("new", 2000)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range();
}

TEST_F(InvertedSealTest, CheckpointFailureDiscardsPreparedWriter) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  std::vector<Doc> updates{make_doc("0", 2000)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(updates), 1));

  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto id = manager.value()->get_current_version().next_segment_id();
  auto suffix = manager.value()->delete_snapshot_path_suffix() + 1;
  auto next = FileHelper::MakeFilePath(col_path, FileID::DELETE_FILE, suffix);
  auto pending = next + ".pending";
  // Fail the old writer's checkpoint after the new directory was created.
  ASSERT_TRUE(FileHelper::CreateDirectory(pending));
  EXPECT_FALSE(collection_->optimize().ok());
  auto prepared = FileHelper::MakeSegmentPath(col_path, id);
  EXPECT_FALSE(FileHelper::DirectoryExists(prepared));
  ASSERT_TRUE(FileHelper::RemoveDirectory(pending));
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  expect_value("0", 2000);
}

TEST_F(InvertedSealTest, CancelDuringWriterPreparation) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto id = manager.value()->get_current_version().next_segment_id();
  ASSERT_NO_FATAL_FAILURE(during_optimize(
      "Opened %s", [&] { EXPECT_TRUE(collection_->cancel_optimize()); },
      StatusCode::CANCELLED));
  EXPECT_FALSE(
      FileHelper::DirectoryExists(FileHelper::MakeSegmentPath(col_path, id)));
  std::vector<Doc> added{make_doc("new", 2000)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range();
}

TEST_F(InvertedSealTest, CancelDuringDeferredSeal) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_NO_FATAL_FAILURE(during_optimize(
      "Generated statistical indexes in %s",
      [&] { EXPECT_TRUE(collection_->cancel_optimize()); },
      StatusCode::CANCELLED));

  // The switch already committed. Queries work from terms, and the same
  // writable index can finish sealing in place on the next optimize.
  ASSERT_NO_FATAL_FAILURE(check_range({"1998", "1999"}));
  auto before = VersionManager::Recovery(col_path);
  ASSERT_TRUE(before.has_value()) << before.error().message();
  auto old = (*before)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(old.size(), 1u);
  ASSERT_NO_FATAL_FAILURE(
      during_optimize("Generated statistical indexes in %s",
                      [&] { check_range({"1998", "1999"}); }));
  auto after = VersionManager::Recovery(col_path);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  auto reused = (*after)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(reused.size(), 1u);
  EXPECT_EQ(old.front()->id(), reused.front()->id());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range({"1998", "1999"});
}

TEST_F(InvertedSealTest, RebuildAfterDeferredFlushFailure) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_TRUE(collection_->flush().ok());
  auto checkpoint = VersionManager::Recovery(col_path);
  ASSERT_TRUE(checkpoint.has_value()) << checkpoint.error().message();
  auto writer = (*checkpoint)->get_current_version().writing_segment_meta();
  ASSERT_TRUE(writer);
  const auto &blocks = writer->persisted_blocks();
  auto block = std::find_if(blocks.begin(), blocks.end(), [](const auto &b) {
    return b.type() == BlockType::SCALAR_INDEX;
  });
  ASSERT_NE(block, blocks.end());

  // A real SST creation failure can leave the RocksDB handle unable to
  // accept writes even after the directory becomes writable again.
  auto path =
      FileHelper::MakeInvertIndexPath(col_path, writer->id(), block->id());
  DirectoryWriteBlockerForTest blocker(path);
  if (!blocker.enabled()) {
    GTEST_SKIP() << blocker.skip_reason();
  }
  auto failed = collection_->optimize();
  blocker.restore();
  ASSERT_FALSE(failed.ok());
  ASSERT_NE(failed.message().find("Failed to flush ranges"), std::string::npos)
      << failed.message();

  // The retry must rebuild without reopening the collection. Pause while
  // closing the old handle to verify that publication has released both locks.
  ASSERT_NO_FATAL_FAILURE(write_during_optimize("Closed %s", path));
  auto after = VersionManager::Recovery(col_path);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  auto rebuilt = (*after)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(rebuilt.size(), 1u);
  EXPECT_NE(rebuilt.front()->id(), writer->id());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range();
}

class ReplacedSealTest : public InvertedSealTest,
                         public ::testing::WithParamInterface<bool> {};

TEST_P(ReplacedSealTest, OnlySealCompactionOutputOnRetry) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_NO_FATAL_FAILURE(during_optimize(
      "Generated statistical indexes in %s",
      [&] { EXPECT_TRUE(collection_->cancel_optimize()); },
      StatusCode::CANCELLED));

  std::vector<std::string> expected{"1998", "1999"};
  const bool purge = GetParam();
  if (purge) {
    ASSERT_TRUE(collection_->delete_by_filter("value < 1000").ok());
  } else {
    std::vector<Doc> added{make_doc("new", 2000)};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
    expected.emplace_back("new");
  }

  // Both a purge and a merge rebuild the index from the forward store.
  // Only the output should generate statistics, including on a retry.
  ASSERT_NO_FATAL_FAILURE(during_optimize(
      "Generated statistical indexes in %s", [&] { check_range(expected); },
      StatusCode::OK, /*expected_matches=*/1));
  auto after = VersionManager::Recovery(col_path);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  auto segments = (*after)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(segments.size(), 1u);
  EXPECT_EQ(segments.front()->doc_count(), purge ? 1000u : 2001u);
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range(expected);
}

INSTANTIATE_TEST_SUITE_P(Optimize, ReplacedSealTest, ::testing::Bool());

TEST_F(InvertedSealTest, ReadsAndWritesDuringSeal) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_NO_FATAL_FAILURE(
      write_during_optimize("Generated statistical indexes in %s"));
  // The new row still belongs to the WAL. The optimize commit must preserve
  // the checkpoint rather than counting the row again on WAL replay.
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto writer = manager.value()->get_current_version().writing_segment_meta();
  ASSERT_TRUE(writer && writer->has_writing_forward_block());
  EXPECT_EQ(writer->writing_forward_block()->doc_count(), 0u);

  ASSERT_NO_FATAL_FAILURE(check_range());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range();
}

TEST_F(InvertedSealTest, UpsertsDuringSealKeepCheckpointedRows) {
  options_.wal_sync_interval_ms_ = 0;
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_NO_FATAL_FAILURE(
      during_optimize("Generated statistical indexes in %s", [&] {
        // Replace half the rows to cross the physical purge threshold.
        std::vector<Doc> updates;
        for (int i = 0; i < 1000; ++i) {
          updates.push_back(make_doc(std::to_string(i), i + 2000));
        }
        ASSERT_NO_FATAL_FAILURE(
            expect_write(collection_->upsert(updates), 1000));
      }));

  // The new WAL may be lost on power failure. The persisted segment must
  // still contain every row from the last checkpoint, including old values.
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto version = (*manager)->get_current_version();
  auto segments = version.persisted_segment_metas();
  ASSERT_EQ(segments.size(), 1u);
  EXPECT_EQ(segments.front()->doc_count(), 2000u);
  EXPECT_EQ(version.writing_segment_meta()->doc_count(), 0u);
  ASSERT_NO_FATAL_FAILURE(expect_value("0", 2000));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("0", 2000));
  ASSERT_NO_FATAL_FAILURE(expect_value("1000", 1000));
}

TEST_F(InvertedSealTest, RetryOptimizeAfterFailedWriterSwitch) {
  ASSERT_NO_FATAL_FAILURE(fail_writer_switch());
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_EQ(collection_->stats().value().doc_count, 2000u);
  ASSERT_NO_FATAL_FAILURE(expect_value("0", 0));
  ASSERT_NO_FATAL_FAILURE(check_range({"1998", "1999"}));
}

TEST_F(InvertedSealTest, FailedMergeCommitKeepsBothInputs) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_TRUE(collection_->optimize().ok());
  std::vector<Doc> added{make_doc("new", 2000)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));

  // Only block the final manifest, after both input segments are committed.
  std::string path;
  ASSERT_NO_FATAL_FAILURE(during_optimize(
      "Compacted scalar and scalar index",
      [&] {
        for (const auto &entry :
             std::filesystem::directory_iterator(col_path)) {
          if (entry.path().stem() == GetFileName(FileID::MANIFEST_FILE)) {
            auto id = std::stoul(entry.path().extension().string().substr(1));
            path = FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE,
                                            id + 1);
          }
        }
        ASSERT_FALSE(path.empty());
        ASSERT_TRUE(FileHelper::CreateDirectory(path));
      },
      StatusCode::INTERNAL_ERROR));
  ASSERT_TRUE(FileHelper::RemoveDirectory(path));

  // A later checkpoint must not pick up the failed merge's output.
  std::vector<Doc> after{make_doc("after", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(after), 1));
  ASSERT_TRUE(collection_->flush().ok());
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto segments = (*manager)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(segments.size(), 2u);
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(expect_value("after", 1));
  check_range();
}

TEST_F(InvertedSealTest, ReopenAfterFailedSynchronousSwitch) {
  ASSERT_NO_FATAL_FAILURE(prepare_writer());
  ASSERT_TRUE(collection_->flush().ok());
  auto path = FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, 2);
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  // Iterators seal the inverted index synchronously, before the switch.
  ASSERT_FALSE(collection_->create_iterator().has_value());
  ASSERT_TRUE(FileHelper::RemoveDirectory(path));
  ASSERT_NO_FATAL_FAILURE(reopen());
  std::vector<Doc> added{make_doc("new", 2000)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range();
}

TEST_F(CollectionTest, ReopenAfterFailedFtsWriterSwitch) {
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  auto insert = [&](const std::string &key) {
    std::vector<Doc> batch{make_doc(key, 1)};
    ASSERT_TRUE(batch.front().set<std::string>("content", "hello"));
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(batch), 1));
  };
  ASSERT_NO_FATAL_FAILURE(insert("old"));
  ASSERT_TRUE(collection_->flush().ok());
  auto path = FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, 2);
  ASSERT_TRUE(FileHelper::CreateDirectory(path));
  ASSERT_FALSE(collection_->optimize().ok());
  ASSERT_TRUE(FileHelper::RemoveDirectory(path));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(insert("new"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.target_.field_name_ = "content";
  FtsClause clause;
  clause.query_string_ = "hello";
  query.target_.clause_ = clause;
  query.topk_ = 10;
  auto docs = collection_->query(query);
  ASSERT_TRUE(docs.has_value()) << docs.error().message();
  EXPECT_EQ(docs->size(), 2u);
}

#if GTEST_HAS_DEATH_TEST
TEST_F(InvertedSealTest, SyncedInsertSurvivesFailedWriterSwitch) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        fail_writer_switch();
        if (HasFailure()) std::_Exit(1);
        std::vector<Doc> added{make_doc("new", 2000)};
        expect_write(collection_->insert(added), 1);
        if (HasFailure() || !collection_->sync_wal().ok()) std::_Exit(2);
        // No graceful close or checkpoint can rescue an unpublished writer.
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("new", 2000));
  ASSERT_EQ(collection_->stats().value().doc_count, 2001u);
  check_range();
}

class InterruptedSealTest : public InvertedSealTest,
                            public ::testing::WithParamInterface<bool> {};

TEST_P(InterruptedSealTest, ReopenAfterExitBeforeRangePublication) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        prepare_writer(/*full=*/true);
        if (HasFatalFailure()) std::_Exit(1);
        ailego::LoggerBroker::Register(std::make_shared<OptimizeLogger>(
            "Generated statistical indexes in %s", [] { std::_Exit(0); }));
        ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
        collection_->optimize();
        std::_Exit(2);
      },
      ::testing::ExitedWithCode(0), "");

  // The manifest has switched writers. The old segment must still answer
  // range queries from its terms without a completed range index.
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto version = manager.value()->get_current_version();
  ASSERT_EQ(version.persisted_segment_metas().size(), 1u);
  ASSERT_NO_FATAL_FAILURE(reopen());

  // Exercise both a lone trailing segment and a full segment that cannot
  // merge with its successor. Neither would otherwise need compaction.
  std::vector<std::string> expected{"1998", "1999"};
  if (GetParam()) {
    std::vector<Doc> added{make_doc("new", 2000)};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(added), 1));
    expected.emplace_back("new");
  }
  ASSERT_NO_FATAL_FAILURE(check_range(expected));
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_TRUE(collection_->close().ok());

  // Range queries also work via the fallback. Check publication on disk.
  auto recovered = VersionManager::Recovery(col_path);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  auto segments = (*recovered)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(segments.size(), GetParam() ? 2u : 1u);
  EXPECT_NE(segments.front()->id(),
            version.persisted_segment_metas().front()->id());
  const auto &blocks = segments.front()->persisted_blocks();
  auto block = std::find_if(blocks.begin(), blocks.end(), [](const auto &b) {
    return b.type() == BlockType::SCALAR_INDEX;
  });
  ASSERT_NE(block, blocks.end());
  auto path = FileHelper::MakeInvertIndexPath(col_path, segments.front()->id(),
                                              block->id());
  rocksdb::DB *raw = nullptr;
  auto status = rocksdb::DB::OpenForReadOnly(rocksdb::Options(), path, &raw);
  ASSERT_TRUE(status.ok()) << status.ToString();
  std::unique_ptr<rocksdb::DB> db(raw);
  std::string marker;
  ASSERT_TRUE(
      db->Get(rocksdb::ReadOptions(), "value" + INVERT_KEY_SEALED, &marker)
          .ok());
  EXPECT_EQ(marker, "sealed");
  db.reset();

  ASSERT_NO_FATAL_FAILURE(reopen());
  check_range(expected);
}

INSTANTIATE_TEST_SUITE_P(Optimize, InterruptedSealTest, ::testing::Bool());
#endif

TEST_F(CollectionTest, OptimizeExcludesEmptySegmentsFromPurgeRatio) {
  auto schema = make_schema();
  schema.set_max_doc_count_per_segment(1000);
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::IP, 16, 100,
                                                QuantizeType::INT8);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 16, false, hnsw))
                  .ok());
  for (bool enable_mmap : {true, false}) {
    SCOPED_TRACE(enable_mmap);
    options_.enable_mmap_ = enable_mmap;
    ASSERT_NO_FATAL_FAILURE(create(schema));
    auto append = [&](int first, int end) {
      return TestHelper::CollectionInsertDoc(collection_, first, end, false,
                                             false, true);
    };
    ASSERT_TRUE(append(0, 600).ok());
    ASSERT_TRUE(collection_->optimize().ok());
    auto segments = persisted_segments();
    ASSERT_EQ(segments.size(), 1u);
    const auto first_id = segments.front()->id();

    // Overflow by one physical row so the new batch starts another graph.
    ASSERT_TRUE(append(600, 1001).ok());
    ASSERT_TRUE(collection_->optimize().ok());
    segments = persisted_segments();
    ASSERT_EQ(segments.size(), 2u);
    EXPECT_EQ(segments[0]->id(), first_id);
    EXPECT_EQ(segments[0]->doc_count(), 600u);
    EXPECT_EQ(segments[1]->doc_count(), 401u);
    EXPECT_TRUE(segments[1]->vector_indexed("vec"));

    // Overall 700/1600 rows are deleted, but only 100/1000 remain deleted
    // after retiring the first graph. Keep those rows in the tail merge.
    ASSERT_TRUE(collection_->delete_by_filter("value < 700").ok());
    ASSERT_TRUE(append(1001, 1600).ok());
    ASSERT_TRUE(collection_->optimize().ok());
    EXPECT_FALSE(std::filesystem::exists(
        FileHelper::MakeSegmentPath(col_path, first_id)));
    ASSERT_NO_FATAL_FAILURE(reopen());
    segments = persisted_segments();
    ASSERT_EQ(segments.size(), 1u);
    EXPECT_EQ(segments[0]->doc_count(), 1000u);
    EXPECT_TRUE(segments[0]->vector_indexed("vec"));
    auto stats = collection_->stats();
    ASSERT_TRUE(stats.has_value());
    EXPECT_EQ(stats->doc_count, 900u);
    for (int id : {700, 1000, 1001, 1599}) {
      ASSERT_NO_FATAL_FAILURE(expect_value(TestHelper::MakePK(id), id));
    }

    ASSERT_TRUE(collection_->delete_by_filter("value < 1600").ok());
    ASSERT_TRUE(collection_->optimize().ok());
    ASSERT_TRUE(persisted_segments().empty());
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_TRUE(append(0, 1).ok());
    ASSERT_NO_FATAL_FAILURE(expect_value(TestHelper::MakePK(0), 0));
    ASSERT_TRUE(collection_->destroy().ok());
    collection_.reset();
  }
}

TEST_F(CollectionTest, OptimizeRetainsLiveRowsAcrossGapsInDocumentIds) {
  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  ASSERT_NO_FATAL_FAILURE(create(*schema));
  ASSERT_TRUE(TestHelper::CollectionInsertDoc(collection_, 0, 16).ok());
  // Purging leaves more tombstones inside the ID range than physical rows.
  std::vector<std::string> keys;
  for (int i = 1; i <= 10; ++i) keys.push_back(TestHelper::MakePK(i));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->delete_(keys), 10));
  ASSERT_TRUE(collection_->optimize().ok());
  const auto segments = persisted_segments();
  ASSERT_EQ(segments.size(), 1u);
  ASSERT_EQ(segments.front()->doc_count(), 6u);
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_EQ(persisted_segments().size(), 1u);
  ASSERT_NO_FATAL_FAILURE(expect_value(TestHelper::MakePK(15), 15, "int32"));
}

TEST_F(CollectionTest, OptimizeRetriesFailedRetirement) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("old", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  ASSERT_TRUE(collection_->optimize().ok());
  const auto before = persisted_segments();
  ASSERT_EQ(before.size(), 1u);
  const auto path = FileHelper::MakeSegmentPath(col_path, before[0]->id());

  // Checkpoint the delete so the next save publishes the retirement itself.
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->delete_({"old"}), 1));
  ASSERT_TRUE(collection_->flush().ok());
  Version::before_save_for_test = [] { throw std::bad_alloc(); };
  EXPECT_THROW(collection_->optimize(), std::bad_alloc);
  Version::before_save_for_test = nullptr;
  EXPECT_TRUE(std::filesystem::exists(path));
  ASSERT_EQ(persisted_segments().size(), 1u);

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_TRUE(collection_->optimize().ok());
  EXPECT_TRUE(persisted_segments().empty());
  EXPECT_FALSE(std::filesystem::exists(path));
}

TEST_F(CollectionTest, Feature_Optimize_Cancel) {
  namespace fs = std::filesystem;
  constexpr int kRows = 8192;
  constexpr int kDim = 62;
  CollectionSchema schema("scalar_filter_workload");
  auto inverted = std::make_shared<InvertIndexParams>(true);
  for (const auto *name : {"dataTime", "pid"}) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::INT32, true, inverted))
                    .ok());
  }
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "mail", DataType::STRING, false))
                  .ok());
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::COSINE, 16, 200,
                                                QuantizeType::INT8);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, kDim, false, hnsw))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  EXPECT_FALSE(collection_->cancel_optimize());

  std::mt19937 rng(868);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<Doc> docs(kRows + 1);
  std::vector<std::string> ids;
  for (int i = 0; i <= kRows; ++i) {
    std::vector<float> vec(kDim);
    for (float &v : vec) v = uniform(rng);
    auto norm =
        std::sqrt(std::inner_product(vec.begin(), vec.end(), vec.begin(), 0.0));
    for (float &v : vec) v /= norm;
    ids.push_back(std::to_string(i));
    docs[i].set_pk(ids.back());
    docs[i].set("vec", std::move(vec));
    docs[i].set<int32_t>("pid", i);
    docs[i].set<int32_t>("dataTime", rng() & 0x7fffffff);
    docs[i].set("mail", "user" + ids.back() + "@example.test");
  }

  // Multiple flat blocks force optimize to stage a new raw index before
  // building the quantized HNSW graph, even in the single-segment case.
  constexpr int kBatch = 1024;
  for (int begin = 0; begin < kRows; begin += kBatch) {
    std::vector<Doc> batch(docs.begin() + begin, docs.begin() + begin + kBatch);
    ASSERT_NO_FATAL_FAILURE(
        expect_write(collection_->insert(batch), batch.size()));
    ASSERT_TRUE(collection_->flush().ok());
  }
  SearchQuery query;
  query.topk_ = 21;
  query.filter_ = "dataTime > 536870911";
  query.target_.field_name_ = "vec";
  query.target_.query_params_ = std::make_shared<HnswQueryParams>(300);
  const auto &vec = docs.front().get_ref<std::vector<float>>("vec");
  query.target_.set_vector(std::string(
      reinterpret_cast<const char *>(vec.data()), vec.size() * sizeof(float)));
  auto check_search = [&] {
    auto result = collection_->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 21u);
    for (const auto &hit : *result) {
      ASSERT_GT(hit->get_ref<int32_t>("dataTime"), 536870911);
    }
  };

  for (bool merge : {false, true}) {
    SCOPED_TRACE(merge ? "compact segments" : "rebuild segment index");
    // A short-lived iterator seals the input so that newly created vector
    // files below belong to optimize alone.
    ASSERT_TRUE(collection_->create_iterator().has_value());
    auto version = VersionManager::Recovery(col_path);
    ASSERT_TRUE(version.has_value());
    auto writing_dir = fs::path(FileHelper::MakeSegmentPath(
        col_path,
        version.value()->get_current_version().writing_segment_meta()->id()));
    auto index_files = [&] {
      std::set<fs::path> paths;
      for (const auto &dir : fs::directory_iterator(col_path)) {
        const auto name = dir.path().filename().string();
        if (!std::isdigit(static_cast<unsigned char>(name.front())) ||
            dir.path() == writing_dir || !dir.is_directory())
          continue;
        for (const auto &entry : fs::directory_iterator(dir.path())) {
          if (entry.path().filename().string().rfind("vec.", 0) == 0)
            paths.insert(entry.path());
        }
      }
      return paths;
    };
    auto old_files = index_files();
    auto optimizer = std::async(std::launch::async, [&] {
      return collection_->optimize(OptimizeOptions{1});
    });
    // Synchronize on a staged output instead of sleeping for an estimate
    // of the build duration.
    while (index_files() == old_files) {
      ASSERT_NE(optimizer.wait_for(std::chrono::milliseconds(1)),
                std::future_status::ready)
          << "optimize finished without staging an index";
    }
    // A duplicate must return before we cancel the original build. It must
    // neither queue a replacement build nor disarm cancellation.
    auto duplicate = collection_->optimize();
    ASSERT_EQ(duplicate.code(), StatusCode::FAILED_PRECONDITION);
    EXPECT_NE(duplicate.message().find("already in progress"), std::string::npos);
    ASSERT_NO_FATAL_FAILURE(check_search());
    if (merge) {
      ASSERT_NO_FATAL_FAILURE(
          expect_write(collection_->delete_({ids.front()}), 1));
    } else {
      std::vector<Doc> late{docs.back()};
      ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(late), 1));
    }
    ASSERT_TRUE(collection_->cancel_optimize());
    ASSERT_EQ(optimizer.wait_for(std::chrono::seconds(10)),
              std::future_status::ready);
    ASSERT_EQ(optimizer.get().code(), StatusCode::CANCELLED);
    EXPECT_FALSE(collection_->cancel_optimize());
    EXPECT_EQ(index_files(), old_files);
    for (const auto &dir : fs::directory_iterator(col_path)) {
      EXPECT_NE(dir.path().extension(), ".tmp") << dir.path();
    }
    ASSERT_EQ(collection_->stats().value().index_completeness.at("vec"), 0.0f);
  }

  auto check_data = [&] {
    ASSERT_EQ(collection_->stats().value().doc_count, kRows);
    auto result = collection_->fetch(ids);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    EXPECT_EQ(result->at(ids.front()), nullptr);
    for (int i = 1; i <= kRows; ++i) {
      ASSERT_NE(result->at(ids[i]), nullptr) << i;
      ASSERT_EQ(*result->at(ids[i]), docs[i]) << i;
    }
    ASSERT_NO_FATAL_FAILURE(check_search());
  };
  ASSERT_NO_FATAL_FAILURE(check_data());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_data());
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  ASSERT_EQ(collection_->stats().value().index_completeness.at("vec"), 1.0f);
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_data());
}

TEST_F(CollectionTest, Feature_Optimize_CancelHnswBulkBuild) {
  namespace fs = std::filesystem;
  using Clock = std::chrono::steady_clock;
  constexpr int kRows = 8192;
  constexpr int kDim = 64;
  CollectionSchema schema("bulk_build_cancel");
  // FP32 HNSW on mmap storage packs a new graph with HnswBulkBuilder instead
  // of the streaming merge exercised by Feature_Optimize_Cancel.
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 200);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, kDim, false, hnsw))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  std::mt19937 rng(1009);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<Doc> docs(kRows);
  std::vector<std::string> ids;
  for (int i = 0; i < kRows; ++i) {
    std::vector<float> vec(kDim);
    for (float &v : vec) v = uniform(rng);
    ids.push_back(std::to_string(i));
    docs[i].set_pk(ids.back());
    docs[i].set("vec", std::move(vec));
  }
  for (int begin = 0; begin < kRows; begin += kMaxWriteBatchSize) {
    std::vector<Doc> batch(docs.begin() + begin,
                           docs.begin() + begin + kMaxWriteBatchSize);
    ASSERT_NO_FATAL_FAILURE(
        expect_write(collection_->insert(batch), batch.size()));
  }
  // A short-lived iterator seals the input for a single-segment rebuild.
  ASSERT_TRUE(collection_->create_iterator().has_value());

  // Optimize can remove files while the directory is being listed.
  auto files = [&](auto &&match) {
    std::set<fs::path> paths;
    std::error_code ec;
    for (fs::recursive_directory_iterator it(col_path, ec), end;
         !ec && it != end; it.increment(ec)) {
      std::error_code type_ec;
      if (it->is_regular_file(type_ec) &&
          match(it->path().filename().string())) {
        paths.insert(it->path());
      }
    }
    return paths;
  };
  auto vector_files = [&] {
    return files([](const std::string &name) {
      return name.rfind("vec.", 0) == 0 && name.find(".hnsw-") == name.npos;
    });
  };
  auto build_scratch = [&] {
    return files([](const std::string &name) {
      return name.find(".hnsw-build.") != name.npos ||
             name.find(".hnsw-pack.") != name.npos;
    });
  };
  SearchQuery query;
  query.topk_ = 10;
  query.target_.field_name_ = "vec";
  query.target_.query_params_ = std::make_shared<HnswQueryParams>(300);
  const auto &first = docs.front().get_ref<std::vector<float>>("vec");
  query.target_.set_vector(
      std::string(reinterpret_cast<const char *>(first.data()),
                  first.size() * sizeof(float)));
  auto check_data = [&] {
    ASSERT_EQ(collection_->stats().value().doc_count, kRows);
    auto result = collection_->fetch(ids);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    for (int i = 0; i < kRows; ++i) {
      ASSERT_NE(result->at(ids[i]), nullptr) << i;
      ASSERT_EQ(*result->at(ids[i]), docs[i]) << i;
    }
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits.has_value()) << hits.error().message();
    ASSERT_EQ(hits->size(), 10u);
    EXPECT_EQ(hits->front()->pk(), ids.front());
  };

  const auto old_files = vector_files();
  auto optimizer = std::async(std::launch::async, [&] {
    return collection_->optimize(OptimizeOptions{1});
  });
  // The scratch graph exists only while HnswBulkBuilder inserts vectors and
  // packs the result, so cancellation lands inside the bulk build.
  while (build_scratch().empty()) {
    ASSERT_NE(optimizer.wait_for(std::chrono::milliseconds(1)),
              std::future_status::ready)
        << "optimize finished without a bulk HNSW build";
  }
  const auto requested = Clock::now();
  ASSERT_TRUE(collection_->cancel_optimize());
  ASSERT_EQ(optimizer.wait_for(std::chrono::seconds(30)),
            std::future_status::ready);
  const auto cancel_latency = Clock::now() - requested;
  ASSERT_EQ(optimizer.get().code(), StatusCode::CANCELLED);
  EXPECT_FALSE(collection_->cancel_optimize());
  EXPECT_TRUE(build_scratch().empty());
  EXPECT_EQ(vector_files(), old_files);
  ASSERT_EQ(collection_->stats().value().index_completeness.at("vec"), 0.0f);
  ASSERT_NO_FATAL_FAILURE(check_data());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_data());

  // The same single-worker build, run to completion, sets the time scale.
  // Had the workers ignored the request, cancellation would have waited for
  // nearly all of it.
  const auto started = Clock::now();
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  const auto full_build = Clock::now() - started;
  EXPECT_LT(cancel_latency * 4, full_build)
      << "cancel took "
      << std::chrono::duration_cast<std::chrono::milliseconds>(cancel_latency)
             .count()
      << " ms, a full build "
      << std::chrono::duration_cast<std::chrono::milliseconds>(full_build)
             .count()
      << " ms";
  EXPECT_TRUE(build_scratch().empty());
  ASSERT_EQ(collection_->stats().value().index_completeness.at("vec"), 1.0f);
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check_data());
}

TEST_F(CollectionTest, Feature_Optimize_Concurrent_ReadWrite_NonBlocking) {
  // Regression: optimize() no longer blocks writes/reads for its whole
  // duration. Insert, Fetch and Query must all make progress during the
  // long compact phase; only the seal/commit phases are exclusive.
  int initial_doc_count = 20000;

  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, initial_doc_count, false);
  ASSERT_NE(collection, nullptr);
  ASSERT_TRUE(collection->flush().ok());

  std::atomic<bool> optimize_done{false};
  Status optimize_status;
  std::thread optimizer([&] {
    optimize_status = collection->optimize(OptimizeOptions{0});
    optimize_done.store(true);
  });

  // let the optimizer reach the compact phase
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  // worker failures are collected here and asserted after joins
  struct WorkerResult {
    int ops_during_optimize{0};
    int errors{0};
    std::string first_error;
  };

  auto record_error = [](WorkerResult *r, const std::string &msg) {
    if (r->errors++ == 0) {
      r->first_error = msg;
    }
  };

  // writer: keeps inserting batches while Optimize is running
  WorkerResult writer_result;
  int batch_size = 100;
  int inserted = 0;
  uint64_t next_doc_id = initial_doc_count;
  std::thread writer([&] {
    while (!optimize_done.load() && inserted < 100000) {
      bool started_during_optimize = !optimize_done.load();
      std::vector<Doc> docs;
      for (int i = 0; i < batch_size; i++) {
        docs.push_back(TestHelper::CreateDoc(next_doc_id + i, *schema));
      }
      auto res = collection->insert(docs);
      if (!res.has_value()) {
        record_error(&writer_result, res.error().message());
        break;
      }
      for (auto &st : res.value()) {
        if (!st.ok()) {
          record_error(&writer_result, st.message());
        }
      }
      // advance only on full batch success
      if (writer_result.errors == 0) {
        next_doc_id += batch_size;
        inserted += batch_size;
      } else {
        break;
      }
      if (started_during_optimize) {
        writer_result.ops_during_optimize++;
      }
    }
  });

  // fetcher: point reads must return correct data throughout, including
  // while Optimize commits its result
  WorkerResult fetch_result;
  std::thread fetcher([&] {
    auto expect_doc = TestHelper::CreateDoc(0, *schema);
    while (!optimize_done.load() && fetch_result.ops_during_optimize < 100000) {
      bool started_during_optimize = !optimize_done.load();
      auto fetched = collection->fetch({expect_doc.pk()});
      if (!fetched.has_value()) {
        record_error(&fetch_result, fetched.error().message());
        break;
      }
      auto iter = fetched.value().find(expect_doc.pk());
      if (iter == fetched.value().end() || iter->second == nullptr ||
          *iter->second != expect_doc) {
        record_error(&fetch_result, "fetched doc mismatch");
      } else if (started_during_optimize) {
        fetch_result.ops_during_optimize++;
      }
      std::this_thread::yield();
    }
  });

  // querier: vector searches must keep succeeding while segments are being
  // compacted
  WorkerResult query_result;
  std::thread querier([&] {
    auto query_doc = TestHelper::CreateDoc(1, *schema);
    auto vector = query_doc.get<std::vector<float>>("dense_fp32");
    if (!vector.has_value()) {
      record_error(&query_result, "query vector missing");
      return;
    }
    while (!optimize_done.load() && query_result.ops_during_optimize < 100000) {
      bool started_during_optimize = !optimize_done.load();
      SearchQuery query;
      query.topk_ = 10;
      query.target_.field_name_ = "dense_fp32";
      query.target_.set_vector(
          std::string(reinterpret_cast<const char *>(vector.value().data()),
                      vector.value().size() * sizeof(float)));
      auto result = collection->query(query);
      if (!result.has_value()) {
        record_error(&query_result, result.error().message());
        break;
      }
      if (result.value().empty()) {
        record_error(&query_result, "query returned no results");
      } else if (started_during_optimize) {
        query_result.ops_during_optimize++;
      }
      std::this_thread::yield();
    }
  });

  optimizer.join();
  writer.join();
  fetcher.join();
  querier.join();

  ASSERT_TRUE(optimize_status.ok());
  ASSERT_EQ(writer_result.errors, 0) << writer_result.first_error;
  ASSERT_EQ(fetch_result.errors, 0) << fetch_result.first_error;
  ASSERT_EQ(query_result.errors, 0) << query_result.first_error;

  // if any had been blocked for the whole Optimize, no ops could have
  // completed while Optimize was still running
  ASSERT_GE(writer_result.ops_during_optimize, 2);
  ASSERT_GE(fetch_result.ops_during_optimize, 2);
  ASSERT_GE(query_result.ops_during_optimize, 2);

  auto stats_result = collection->stats();
  ASSERT_TRUE(stats_result.has_value());
  auto stats = stats_result.value();
  ASSERT_EQ(stats.doc_count, (uint64_t)(initial_doc_count + inserted));

  // once quiescent, a vector search must return the full topk
  {
    auto query_doc = TestHelper::CreateDoc(1, *schema);
    auto vector = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vector.has_value());
    SearchQuery query;
    query.topk_ = 10;
    query.target_.field_name_ = "dense_fp32";
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(vector.value().data()),
                    vector.value().size() * sizeof(float)));
    auto result = collection->query(query);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), (size_t)query.topk_);
  }

  // spot-check data written before, during and after the optimize; docs
  // beyond initial_doc_count only exist when the writer actually made
  // progress during Optimize, so guard against a no-insert run
  std::vector<uint64_t> spot_check_ids{0, (uint64_t)initial_doc_count - 1};
  if (inserted > 0) {
    spot_check_ids.push_back((uint64_t)initial_doc_count);
    spot_check_ids.push_back(next_doc_id - 1);
  }
  for (uint64_t doc_id : spot_check_ids) {
    auto expect_doc = TestHelper::CreateDoc(doc_id, *schema);
    auto result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
    auto doc = result.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
    ASSERT_EQ(*doc, expect_doc);
  }
}

TEST_F(CollectionTest, WalSyncDefaultAndCustomOption) {
  CollectionOptions default_opts;
  EXPECT_EQ(default_opts.wal_sync_interval_ms_, DEFAULT_WAL_SYNC_INTERVAL_MS);
  EXPECT_EQ(default_opts.wal_sync_interval_ms_, 1000u);

  auto schema = make_schema("wal_sync_opt");
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 250};
  create(schema);

  auto opts = collection_->options();
  ASSERT_TRUE(opts.has_value());
  EXPECT_EQ(opts.value().wal_sync_interval_ms_, 250u);

  ASSERT_TRUE(collection_->close().ok());
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 0};
  reopen();
  opts = collection_->options();
  ASSERT_TRUE(opts.has_value());
  EXPECT_EQ(opts.value().wal_sync_interval_ms_, 0u);
}

TEST_F(CollectionTest, WalSyncManualAndPeriodicDisabled) {
  auto schema = make_schema("wal_sync_manual");
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 0};
  create(schema);

  const uint64_t sync_before_write = LocalWalFile::TotalSyncCount();
  // Calling sync_wal() with no WAL file yet is a no-op.
  ASSERT_TRUE(collection_->sync_wal().ok());
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_before_write);

  std::vector<Doc> docs{make_doc("k1", 10), make_doc("k2", 20)};
  expect_write(collection_->insert(docs), 2);

  // Periodic sync is disabled (0), so waiting must not trigger fsync.
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_before_write);

  // Manual sync_wal() fsyncs dirty WAL.
  ASSERT_TRUE(collection_->sync_wal().ok());
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_before_write + 1);

  // Repeated sync_wal() with no new writes does not trigger redundant fsync.
  ASSERT_TRUE(collection_->sync_wal().ok());
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_before_write + 1);

  // Another write marks WAL dirty again.
  std::vector<Doc> more{make_doc("k3", 30)};
  expect_write(collection_->insert(more), 1);
  ASSERT_TRUE(collection_->sync_wal().ok());
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_before_write + 2);

  // After flush(), WAL is removed and sync_wal() is a clean no-op.
  ASSERT_TRUE(collection_->flush().ok());
  const uint64_t sync_after_flush = LocalWalFile::TotalSyncCount();
  ASSERT_TRUE(collection_->sync_wal().ok());
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), sync_after_flush);
}

TEST_F(CollectionTest, WalSyncPeriodicEnabled) {
  auto schema = make_schema("wal_sync_periodic");
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 50};
  create(schema);

  auto wait_for_sync_gt = [](uint64_t baseline) -> bool {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
      if (LocalWalFile::TotalSyncCount() > baseline) {
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return LocalWalFile::TotalSyncCount() > baseline;
  };

  // Idle collection with no writes performs zero periodic fsyncs.
  const uint64_t idle_baseline = LocalWalFile::TotalSyncCount();
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), idle_baseline);

  // Insert triggers periodic fsync.
  std::vector<Doc> docs{make_doc("p1", 1)};
  expect_write(collection_->insert(docs), 1);
  ASSERT_TRUE(wait_for_sync_gt(idle_baseline));

  // Once synced and idle, no further periodic fsyncs occur.
  const uint64_t after_insert = LocalWalFile::TotalSyncCount();
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  EXPECT_EQ(LocalWalFile::TotalSyncCount(), after_insert);

  // Update triggers periodic fsync.
  std::vector<Doc> upd{make_doc("p1", 11)};
  expect_write(collection_->update(upd), 1);
  ASSERT_TRUE(wait_for_sync_gt(after_insert));

  // Upsert triggers periodic fsync.
  const uint64_t after_update = LocalWalFile::TotalSyncCount();
  std::vector<Doc> ups{make_doc("p3", 3)};
  expect_write(collection_->upsert(ups), 1);
  ASSERT_TRUE(wait_for_sync_gt(after_update));

  // Delete by pk triggers periodic fsync.
  const uint64_t after_upsert = LocalWalFile::TotalSyncCount();
  expect_write(collection_->delete_({"p1"}), 1);
  ASSERT_TRUE(wait_for_sync_gt(after_upsert));

  // Delete by filter triggers periodic fsync.
  const uint64_t after_delete = LocalWalFile::TotalSyncCount();
  ASSERT_TRUE(collection_->delete_by_filter("value = 3").ok());
  ASSERT_TRUE(wait_for_sync_gt(after_delete));

  // Close stops background sync thread promptly without deadlock.
  ASSERT_TRUE(collection_->close().ok());
}

TEST_F(CollectionTest, WalSyncErrorsOnReadOnlyClosedDestroyed) {
  auto schema = make_schema("wal_sync_errors");
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 0};
  create(schema);
  std::vector<Doc> docs{make_doc("e1", 1)};
  expect_write(collection_->insert(docs), 1);
  ASSERT_TRUE(collection_->close().ok());

  // Closed collection rejects sync_wal().
  auto closed_status = collection_->sync_wal();
  EXPECT_FALSE(closed_status.ok());
  EXPECT_EQ(closed_status.code(), StatusCode::INVALID_ARGUMENT);

  // Read-only collection rejects sync_wal().
  options_ = CollectionOptions{true, true, DEFAULT_MAX_BUFFER_SIZE, 50};
  reopen();
  auto ro_status = collection_->sync_wal();
  EXPECT_FALSE(ro_status.ok());
  EXPECT_EQ(ro_status.code(), StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(collection_->close().ok());

  // Destroyed collection rejects sync_wal().
  options_ = CollectionOptions{false, true, DEFAULT_MAX_BUFFER_SIZE, 0};
  reopen();
  ASSERT_TRUE(collection_->destroy().ok());
  auto destroyed_status = collection_->sync_wal();
  EXPECT_FALSE(destroyed_status.ok());
  EXPECT_EQ(destroyed_status.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(CollectionTest, WalSyncConcurrentWritesSyncFlushQueries) {
  auto schema = make_schema("wal_sync_concurrent");
  options_ = CollectionOptions{false, true, 16 * 1024, 20};
  create(schema);

  constexpr int kDocCount = 200;
  std::atomic<bool> done{false};

  std::thread writer([&]() {
    for (int i = 0; i < kDocCount; ++i) {
      std::vector<Doc> batch{make_doc("doc_" + std::to_string(i), i)};
      auto res = collection_->insert(batch);
      EXPECT_TRUE(res.has_value());
      if (i % 50 == 49) {
        EXPECT_TRUE(collection_->flush().ok());
      }
    }
  });

  std::thread manual_syncer([&]() {
    while (!done.load(std::memory_order_acquire)) {
      EXPECT_TRUE(collection_->sync_wal().ok());
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });

  std::thread reader([&]() {
    while (!done.load(std::memory_order_acquire)) {
      auto stats = collection_->stats();
      EXPECT_TRUE(stats.has_value());
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  });

  writer.join();
  done.store(true, std::memory_order_release);
  manual_syncer.join();
  reader.join();

  ASSERT_TRUE(collection_->sync_wal().ok());
  ASSERT_TRUE(collection_->close().ok());

  reopen();
  auto stats = collection_->stats();
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats.value().doc_count, static_cast<uint64_t>(kDocCount));
}

TEST_F(CollectionTest, Feature_Fetch_BatchScalarsPreserveLookupAndProjection) {
  for (bool mmap : {false, true}) {
    collection_.reset();
    FileHelper::RemoveDirectory(col_path);
    options_ = CollectionOptions{false, mmap, 64 * 1024 * 1024};
    auto schema = make_schema();
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "text", DataType::STRING, true))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "bytes", DataType::BINARY, true))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "items", DataType::ARRAY_INT32, true))
                    .ok());
    create(schema);
    for (int begin : {0, 6}) {
      std::vector<Doc> docs;
      for (int i = begin; i < begin + 6; ++i) {
        auto doc = make_doc("batch_" + std::to_string(i), i);
        if (i % 3) {
          doc.set("text", std::string("x\0y", 3) + std::string(256, 'a' + i));
        }
        if (i % 2) doc.set("bytes", std::string("\0\xff\0", 3));
        if (i % 4) {
          doc.set("items", i == 5 ? std::vector<int32_t>{}
                                  : std::vector<int32_t>{i, -i});
        }
        docs.push_back(std::move(doc));
      }
      expect_write(collection_->insert(docs), docs.size());
      if (begin == 0) {
        ASSERT_TRUE(collection_->flush().ok());
        ASSERT_TRUE(collection_->optimize().ok());
      }
    }
    const std::vector<std::string> keys{"batch_11", "missing", "batch_5",
                                        "batch_9",  "batch_1", "batch_9",
                                        "batch_3",  ""};
    bool deleted = false;
    auto check = [&]() {
      const std::vector<std::optional<std::vector<std::string>>> projections{
          std::nullopt,
          std::vector<std::string>{"items", "bytes", "value", "unknown",
                                   "value"},
          std::vector<std::string>{}};
      for (const auto &projection : projections) {
        auto batch = collection_->fetch(keys, projection, false);
        ASSERT_TRUE(batch.has_value()) << batch.error().message();
        ASSERT_EQ(batch->size(), 7u);
        for (const auto &key : keys) {
          auto single = collection_->fetch({key}, projection, false);
          ASSERT_TRUE(single.has_value());
          auto expected = single->at(key);
          auto actual = batch->at(key);
          EXPECT_EQ(expected == nullptr, key.empty() || key == "missing" ||
                                             (deleted && key == "batch_3"));
          ASSERT_EQ(actual == nullptr, expected == nullptr) << key;
          if (!expected) continue;
          EXPECT_EQ(actual->pk(), expected->pk());
          EXPECT_EQ(actual->doc_id(), expected->doc_id());
          for (const auto &field :
               {"value", "text", "bytes", "items", "extra"}) {
            EXPECT_EQ(actual->has(field), expected->has(field)) << field;
          }
          if (expected->has("value"))
            EXPECT_EQ(actual->get<int32_t>("value"),
                      expected->get<int32_t>("value"));
          if (expected->has("text"))
            EXPECT_EQ(actual->get<std::string>("text"),
                      expected->get<std::string>("text"));
          if (expected->has("bytes"))
            EXPECT_EQ(actual->get<std::string>("bytes"),
                      expected->get<std::string>("bytes"));
          if (expected->has("items"))
            EXPECT_EQ(actual->get<std::vector<int32_t>>("items"),
                      expected->get<std::vector<int32_t>>("items"));
          if (expected->has("extra"))
            EXPECT_EQ(actual->get<int64_t>("extra"),
                      expected->get<int64_t>("extra"));
        }
      }
    };
    check();
    ASSERT_TRUE(collection_->flush().ok());
    check();
    expect_write(collection_->delete_({"batch_3"}), 1);
    deleted = true;
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_TRUE(collection_->optimize().ok());
    check();
    ASSERT_TRUE(collection_
                    ->add_column(std::make_shared<FieldSchema>(
                                     "extra", DataType::INT64, true),
                                 "value + 7", AddColumnOptions())
                    .ok());
    check();
    options_.read_only_ = true;
    reopen();
    check();
  }
}

TEST_F(CollectionTest, Feature_Fetch_BatchAllScalarTypesMatchSingleReads) {
  auto normal = TestHelper::CreateNormalSchema(false);
  CollectionSchema scalar_schema("batch_scalar_types");
  for (const auto &field : normal->forward_fields()) {
    ASSERT_TRUE(scalar_schema.add_field(field).ok());
  }
  for (bool mmap : {false, true}) {
    collection_.reset();
    FileHelper::RemoveDirectory(col_path);
    options_ = CollectionOptions{false, mmap, 64 * 1024 * 1024};
    collection_ = TestHelper::CreateCollectionWithDoc(col_path, scalar_schema,
                                                      options_, 0, 12, false);
    ASSERT_NE(collection_, nullptr);
    std::vector<std::string> keys;
    for (int row : {11, 2, 7, 2, 0}) {
      keys.push_back(TestHelper::CreateDoc(row, scalar_schema).pk());
    }
    auto check = [&]() {
      auto batch = collection_->fetch(keys, std::nullopt, false);
      ASSERT_TRUE(batch.has_value());
      EXPECT_EQ(batch->size(), 4u);
      for (const auto &key : keys) {
        auto single = collection_->fetch({key}, std::nullopt, false);
        ASSERT_TRUE(single.has_value());
        ASSERT_NE(batch->at(key), nullptr);
        ASSERT_NE(single->at(key), nullptr);
        EXPECT_EQ(*batch->at(key), *single->at(key));
        EXPECT_EQ(batch->at(key)->doc_id(), single->at(key)->doc_id());
      }
    };
    check();
    ASSERT_TRUE(collection_->flush().ok());
    check();
    options_.read_only_ = true;
    reopen();
    check();
  }
}

TEST_F(CollectionTest, Feature_Fetch_MultiGetPreservesKeyAndMutationSemantics) {
  for (bool mmap : {false, true}) {
    collection_.reset();
    FileHelper::RemoveDirectory(col_path);
    options_ = CollectionOptions{false, mmap, 64 * 1024 * 1024};
    create(make_schema());
    for (int begin : {0, 20}) {
      std::vector<Doc> docs;
      for (int row = begin; row < begin + 20; ++row) {
        docs.push_back(make_doc("lookup_" + std::to_string(row), row));
      }
      expect_write(collection_->insert(docs), docs.size());
      if (begin == 0) ASSERT_TRUE(collection_->flush().ok());
    }
    std::vector<std::string> mixed;
    for (int row = 39; row >= 0; --row) {
      mixed.push_back("lookup_" + std::to_string(row));
      if (row % 5 == 0) mixed.push_back("lookup_1");
      if (row % 7 == 0) mixed.push_back("missing");
    }
    mixed.push_back("");
    const std::vector<std::vector<std::string>> batches{
        {},
        {"lookup_1", "lookup_1", "lookup_1"},
        {"missing", "missing"},
        {"missing", "missing2", "", "missing"},
        mixed};
    auto check = [&]() {
      for (const auto &keys : batches) {
        // Including vectors retains the point-lookup path and provides an
        // independent reference even for batches with the same projections.
        for (bool include_vector : {false, true}) {
          for (const auto &projection :
               {std::optional<std::vector<std::string>>{},
                std::optional<std::vector<std::string>>(
                    std::vector<std::string>{})}) {
            auto batch = collection_->fetch(keys, projection, include_vector);
            ASSERT_TRUE(batch.has_value()) << batch.error().message();
            std::vector<std::string> distinct = keys;
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()),
                           distinct.end());
            ASSERT_EQ(batch->size(), distinct.size());
            for (const auto &key : distinct) {
              auto single =
                  collection_->fetch({key}, projection, include_vector);
              ASSERT_TRUE(single.has_value());
              auto expected = single->at(key);
              auto actual = batch->at(key);
              ASSERT_EQ(actual == nullptr, expected == nullptr) << key;
              if (!expected) continue;
              EXPECT_EQ(*actual, *expected) << key;
              EXPECT_EQ(actual->doc_id(), expected->doc_id()) << key;
            }
          }
        }
      }
    };
    check();
    expect_write(collection_->delete_({"lookup_4", "lookup_35"}), 2);
    check();
    std::vector<Doc> updates{make_doc("lookup_1", 999),
                             make_doc("lookup_35", 355)};
    expect_write(collection_->upsert(updates), updates.size());
    check();
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_TRUE(collection_->optimize().ok());
    options_.read_only_ = true;
    reopen();
    check();
  }
}

TEST_F(CollectionTest, Feature_Fetch_IDMapBatchLookup) {
  auto id_map = IDMap::CreateAndOpen("lookup", col_path, true, false);
  ASSERT_NE(id_map, nullptr);
  ASSERT_TRUE(id_map->upsert("live", 17).ok());
  ASSERT_TRUE(id_map->upsert("live2", 29).ok());

  std::vector<uint64_t> ids{777};
  ASSERT_TRUE(id_map->multi_get({}, &ids).ok());
  EXPECT_TRUE(ids.empty());

  ASSERT_TRUE(id_map->multi_get({"live"}, &ids).ok());
  EXPECT_EQ(ids, (std::vector<uint64_t>{17}));
  ASSERT_TRUE(id_map->multi_get({"missing"}, &ids).ok());
  EXPECT_EQ(ids, (std::vector<uint64_t>{INVALID_DOC_ID}));

  ASSERT_TRUE(
      id_map->multi_get({"live2", "missing", "live", "live2"}, &ids).ok());
  EXPECT_EQ(ids, (std::vector<uint64_t>{29, INVALID_DOC_ID, 17, 29}));
}

TEST_F(CollectionTest, WritesDistinguishInvalidIDMapValuesFromMissingKeys) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("mapped", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  ASSERT_TRUE(collection_->close().ok());

  // Preserve the actual row ID, but make the stored value the wrong length.
  {
    auto path = FileHelper::MakeFilePath(col_path, FileID::ID_FILE, 0);
    rocksdb::DB *raw_db = nullptr;
    auto opened = rocksdb::DB::Open(rocksdb::Options{}, path, &raw_db);
    ASSERT_TRUE(opened.ok()) << opened.ToString();
    std::unique_ptr<rocksdb::DB> db(raw_db);
    std::string value;
    ASSERT_TRUE(db->Get({}, "mapped", &value).ok());
    ASSERT_EQ(value.size(), sizeof(uint64_t));
    value.push_back('x');
    ASSERT_TRUE(db->Put({}, "mapped", value).ok());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());

  std::vector<Doc> inserted{make_doc("inserted", 2)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(inserted), 1));
  auto manifest = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manifest.has_value()) << manifest.error().message();
  auto segment = manifest.value()->get_current_version().writing_segment_meta();
  auto wal = FileHelper::MakeWalPath(col_path, segment->id(),
                                     segment->writing_forward_block()->id());
  ASSERT_TRUE(std::filesystem::is_regular_file(wal));
  const auto wal_size = std::filesystem::file_size(wal);

  auto read = collection_->fetch({"mapped"});
  ASSERT_FALSE(read.has_value());
  ASSERT_EQ(read.error().code(), StatusCode::INTERNAL_ERROR);
  EXPECT_NE(read.error().message().find("mapped"), std::string::npos);
  auto expect_lookup_error = [&](const Result<WriteResults> &result) {
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front().code(), read.error().code());
    EXPECT_NE(result->front().message().find(read.error().message()),
              std::string::npos)
        << result->front().message();
  };
  std::vector<Doc> replacement{make_doc("mapped", 99)};
  expect_lookup_error(collection_->insert(replacement));
  expect_lookup_error(collection_->update(replacement));
  expect_lookup_error(collection_->upsert(replacement));
  expect_lookup_error(collection_->delete_({"mapped"}));
  EXPECT_EQ(std::filesystem::file_size(wal), wal_size);

  std::vector<Doc> missing{make_doc("missing", 3)};
  for (const auto &result :
       {collection_->update(missing), collection_->delete_({"missing"})}) {
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 1u);
    EXPECT_EQ(result->front().code(), StatusCode::NOT_FOUND);
  }
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->upsert(missing), 1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("inserted", 2));
  ASSERT_NO_FATAL_FAILURE(expect_value("missing", 3));
  SearchQuery query;
  query.filter_ = "value = 1";
  query.topk_ = 1;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(rows->size(), 1u);
  EXPECT_EQ(rows->front()->pk(), "mapped");
}

TEST_F(CollectionTest, Feature_Fetch_PropagatesIDMapReadError) {
  namespace fs = std::filesystem;
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("live", 1), make_doc("unreadable", 2)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), docs.size()));
  ASSERT_TRUE(collection_->flush().ok());
  collection_.reset();

  // Put just one existing ID in a blob file so its read can fail while
  // other keys in the same MultiGet still produce hits and misses.
  auto path = FileHelper::MakeFilePath(col_path, FileID::ID_FILE, 0);
  rocksdb::Options options;
  options.enable_blob_files = true;
  options.min_blob_size = 0;
  rocksdb::DB *raw_db = nullptr;
  auto opened = rocksdb::DB::Open(options, path, &raw_db);
  ASSERT_TRUE(opened.ok()) << opened.ToString();
  std::unique_ptr<rocksdb::DB> db(raw_db);
  std::string id;
  ASSERT_TRUE(db->Get({}, "unreadable", &id).ok());
  ASSERT_TRUE(db->Put({}, "unreadable", id).ok());
  ASSERT_TRUE(db->Flush({}).ok());
  rocksdb::ColumnFamilyMetaData metadata;
  db->GetColumnFamilyMetaData(&metadata);
  ASSERT_EQ(metadata.blob_files.size(), 1u);
  const auto blob_name = fs::path(metadata.blob_files[0].blob_file_name);
  const fs::path blob = fs::path(path) / blob_name.filename();
  db.reset();

  options_.read_only_ = true;
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto saved_blob = blob.string() + ".saved";
  fs::rename(blob, saved_blob);

  const std::vector<std::vector<std::string>> requests{
      {"unreadable"},
      {"unreadable", "unreadable"},
      {"live", "missing", "unreadable"}};
  for (const auto &keys : requests) {
    for (bool include_vector : {false, true}) {
      SCOPED_TRACE(::testing::PrintToString(keys));
      SCOPED_TRACE(include_vector);
      auto result = collection_->fetch(keys, std::nullopt, include_vector);
      EXPECT_FALSE(result.has_value());
      if (!result) {
        EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
        EXPECT_NE(result.error().message().find("IO error"), std::string::npos)
            << result.error().message();
      }
    }
  }

  fs::rename(saved_blob, blob);
  auto recovered = collection_->fetch({"live", "missing", "unreadable"});
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  EXPECT_NE(recovered->at("live"), nullptr);
  EXPECT_EQ(recovered->at("missing"), nullptr);
  EXPECT_NE(recovered->at("unreadable"), nullptr);
}

TEST_F(CollectionTest, Feature_Optimize_Superseded_Index_File_Removed) {
  namespace fs = std::filesystem;
  int doc_count = 1000;

  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_NE(collection, nullptr);
  ASSERT_TRUE(collection->flush().ok());

  ASSERT_TRUE(collection->optimize(OptimizeOptions{0}).ok());

  auto stats_result = collection->stats();
  ASSERT_TRUE(stats_result.has_value());
  auto stats = stats_result.value();
  ASSERT_EQ(stats.doc_count, (uint64_t)doc_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  // Vector index build supersedes the flat vector file from the segment
  // dump. The commit phase eagerly removes the superseded file under the
  // exclusive schema lock, leaving exactly one index file per column.
  // Walk all segment directories (segment ids are an implementation
  // detail) instead of assuming the persisted segment lives in "/0".
  int dense_fp32_index_files = 0;
  for (const auto &entry : fs::recursive_directory_iterator(col_path)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    auto name = entry.path().filename().string();
    if (name.rfind("dense_fp32.index.", 0) == 0) {
      dense_fp32_index_files++;
    }
  }
  ASSERT_EQ(dense_fp32_index_files, 1);

  // the removed file must not be one the collection still needs: a fresh
  // open must read every doc correctly through the new index
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = std::move(result.value());

  for (int i : {0, doc_count / 2, doc_count - 1}) {
    auto expect_doc = TestHelper::CreateDoc(i, *schema);
    auto fetched = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetched.has_value());
    ASSERT_EQ(fetched.value().count(expect_doc.pk()), 1);
    auto doc = fetched.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
    ASSERT_EQ(*doc, expect_doc);
  }
}

TEST_F(CollectionTest, InvalidManifestDocIdsCannotRetireLiveSegments) {
  for (bool enable_mmap : {true, false}) {
    SCOPED_TRACE(enable_mmap);
    options_.enable_mmap_ = enable_mmap;
    ASSERT_NO_FATAL_FAILURE(create(make_schema()));
    for (int i : {0, 2}) {
      std::vector<Doc> docs{make_doc(std::to_string(i), i),
                            make_doc(std::to_string(i + 1), i + 1)};
      ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 2));
      ASSERT_TRUE(collection_->flush().ok());
    }
    ASSERT_TRUE(collection_->optimize().ok());
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();

    const auto segments = persisted_segments();
    ASSERT_EQ(segments.size(), 1u);
    const auto &original = segments.front();
    ASSERT_EQ(original->persisted_blocks().size(), 2u);
    const auto path = FileHelper::MakeSegmentPath(col_path, original->id());
    auto publish = [&](const SegmentMeta::Ptr &meta) {
      auto manager = VersionManager::Recovery(col_path);
      ASSERT_TRUE(manager.has_value());
      auto version = manager.value()->get_current_version();
      ASSERT_TRUE(version.update_persisted_segment_meta(meta).ok());
      ASSERT_TRUE(manager.value()->commit(std::move(version)).ok());
    };

    auto expect_rejected = [&](const SegmentMeta::Ptr &bad) {
      ASSERT_NO_FATAL_FAILURE(publish(bad));
      auto opened = Collection::Open(col_path, options_);
      ASSERT_FALSE(opened.has_value());
      EXPECT_EQ(opened.error().code(), StatusCode::INTERNAL_ERROR);
      EXPECT_NE(opened.error().message().find("global document IDs"),
                std::string::npos);
      const auto retained = persisted_segments();
      ASSERT_EQ(retained.size(), 1u);
      EXPECT_EQ(*retained.front(), *bad);
      for (const auto &block : original->persisted_blocks()) {
        EXPECT_TRUE(std::filesystem::is_regular_file(
            FileHelper::MakeForwardBlockPath(path, block.id(), !enable_mmap)));
      }
    };

    // Remove the ID declaration from one primary block, then simulate a
    // nonempty segment with only auxiliary columns. Keep the data intact.
    for (bool all : {false, true}) {
      SCOPED_TRACE(all);
      auto bad = std::make_shared<SegmentMeta>(*original);
      for (auto &block : bad->persisted_blocks()) {
        block.del_column(GLOBAL_DOC_ID);
        if (!all) break;
        block.del_column(USER_ID);
      }
      ASSERT_NO_FATAL_FAILURE(expect_rejected(bad));
    }

    // The total still matches. Reads can fall back to locked fetch, but
    // optimize must reject an inconsistent count in either block.
    auto bad = std::make_shared<SegmentMeta>(*original);
    bad->persisted_blocks()[0].set_doc_count(3);
    bad->persisted_blocks()[1].set_doc_count(1);
    ASSERT_NO_FATAL_FAILURE(publish(bad));
    ASSERT_NO_FATAL_FAILURE(reopen());
    const auto status = collection_->optimize();
    EXPECT_EQ(status.code(), StatusCode::INTERNAL_ERROR);
    EXPECT_NE(status.message().find("document ID count mismatch"),
              std::string::npos);
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    EXPECT_TRUE(std::filesystem::is_directory(path));

    // Restoring only the metadata must make every original row readable.
    ASSERT_NO_FATAL_FAILURE(publish(original));
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_TRUE(collection_->optimize().ok());
    for (int i = 0; i < 4; ++i) {
      ASSERT_NO_FATAL_FAILURE(expect_value(std::to_string(i), i));
    }

    // Only the first block has live rows. If it were mistaken for an
    // auxiliary column block, optimize would retire the entire segment.
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->delete_({"2", "3"}), 2));
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    bad = std::make_shared<SegmentMeta>(*original);
    auto &first = bad->persisted_blocks().front();
    first.del_column(GLOBAL_DOC_ID);
    first.del_column(USER_ID);
    ASSERT_NO_FATAL_FAILURE(expect_rejected(bad));
    first.set_doc_count(0);
    ASSERT_NO_FATAL_FAILURE(expect_rejected(bad));

    ASSERT_NO_FATAL_FAILURE(publish(original));
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_NO_FATAL_FAILURE(expect_value("0", 0));
    ASSERT_NO_FATAL_FAILURE(expect_value("1", 1));
    EXPECT_EQ(collection_->stats().value().doc_count, 2u);
    ASSERT_TRUE(collection_->destroy().ok());
    collection_.reset();
  }
}

TEST_F(CollectionTest, IncompleteManifestDoesNotRemoveSegments) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("saved", 42)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_->close().ok());

  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value());
  auto version = manager.value()->get_current_version();
  ASSERT_NE(version.writing_segment_meta(), nullptr);
  const auto writing_id = version.writing_segment_meta()->id();
  const auto next_id = version.next_segment_id();
  const auto segment = FileHelper::MakeSegmentPath(col_path, writing_id);
  const auto orphan = FileHelper::MakeTempSegmentPath(col_path, next_id);
  ASSERT_TRUE(std::filesystem::create_directory(orphan));

  // Keep the previous manifest to catch silent rollback.
  const auto path =
      FileHelper::MakeFilePath(col_path, FileID::MANIFEST_FILE, 2);
  ASSERT_FALSE(std::filesystem::exists(path));
  auto expect_rejected = [&] {
    auto opened = Collection::Open(col_path, options_);
    ASSERT_FALSE(opened.has_value());
    EXPECT_EQ(opened.error().code(), StatusCode::INTERNAL_ERROR);
    EXPECT_NE(opened.error().message().find("manifest"), std::string::npos);
    EXPECT_TRUE(std::filesystem::is_directory(segment));
    EXPECT_TRUE(std::filesystem::is_directory(orphan));
  };

  std::ofstream(path, std::ios::binary).close();
  ASSERT_FALSE(VersionManager::Recovery(col_path).has_value());
  ASSERT_NO_FATAL_FAILURE(expect_rejected());

  for (const auto id : {writing_id, next_id, next_id + 1}) {
    SCOPED_TRACE(id);
    auto invalid = version;
    const auto meta = std::make_shared<SegmentMeta>(id);
    ASSERT_TRUE(invalid.add_persisted_segment_meta(meta).ok());
    ASSERT_TRUE(Version::Save(path, invalid).ok());
    ASSERT_NO_FATAL_FAILURE(expect_rejected());
  }

  version.set_next_segment_id(0);
  ASSERT_TRUE(Version::Save(path, version).ok());
  ASSERT_NO_FATAL_FAILURE(expect_rejected());
  version.set_next_segment_id(next_id);
  version.writing_segment_meta()->remove_writing_forward_block();
  ASSERT_TRUE(Version::Save(path, version).ok());
  ASSERT_NO_FATAL_FAILURE(expect_rejected());
  version.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(Version::Save(path, version).ok());
  ASSERT_NO_FATAL_FAILURE(expect_rejected());

  ASSERT_TRUE(FileHelper::RemoveFile(path));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_FALSE(std::filesystem::exists(orphan));
  ASSERT_NO_FATAL_FAILURE(expect_value("saved", 42));
}

TEST_F(CollectionTest, Feature_Recovery_Orphan_Segment_Dirs_Removed) {
  namespace fs = std::filesystem;
  int doc_count = 1000;

  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_NE(collection, nullptr);
  ASSERT_TRUE(collection->flush().ok());

  // The first optimize persists the initial batch, then a second batch refills
  // the writing segment so the next optimize switches it again.
  ASSERT_TRUE(collection->optimize(OptimizeOptions{0}).ok());
  ASSERT_TRUE(
      TestHelper::CollectionInsertDoc(collection, doc_count, 2 * doc_count)
          .ok());
  ASSERT_TRUE(collection->flush().ok());
  collection.reset();

  // Read the manifest to learn the referenced segment ids and the id the
  // recovered allocator will hand out next.
  auto version_manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(version_manager.has_value());
  auto version = version_manager.value()->get_current_version();
  auto next_id = version.next_segment_id();
  std::vector<SegmentID> referenced_ids;
  for (auto &meta : version.persisted_segment_metas()) {
    referenced_ids.push_back(meta->id());
  }
  referenced_ids.push_back(version.writing_segment_meta()->id());

  // Fake the leftovers of an Optimize that crashed after renaming its
  // output directory but before the commit phase flushed the manifest.
  auto orphan_next = FileHelper::MakeSegmentPath(col_path, next_id);
  auto orphan_far = FileHelper::MakeSegmentPath(col_path, next_id + 100);
  auto orphan_tmp = FileHelper::MakeTempSegmentPath(col_path, 123);
  for (const auto &dir : {orphan_next, orphan_far, orphan_tmp}) {
    ASSERT_FALSE(fs::exists(dir));
    ASSERT_TRUE(fs::create_directories(dir));
    std::ofstream((fs::path(dir) / "dummy.data").string()) << "orphan";
  }
  // Not canonical segment directory names; must never be touched.
  auto non_segment_dir = (fs::path(col_path) / "007").string();
  auto dot_tmp_dir = (fs::path(col_path) / ".tmp").string();
  auto bad_suffix_dir = (fs::path(col_path) / "5.tmpx").string();
  for (const auto &dir : {non_segment_dir, dot_tmp_dir, bad_suffix_dir}) {
    ASSERT_TRUE(fs::create_directories(dir));
  }

  // A read-only open holds only a shared file lock and must not delete
  // anything.
  {
    auto ro_options = CollectionOptions{true, true, 64 * 1024 * 1024};
    auto ro_result = Collection::Open(col_path, ro_options);
    ASSERT_TRUE(ro_result.has_value());
    for (const auto &dir : {orphan_next, orphan_far, orphan_tmp}) {
      ASSERT_TRUE(fs::exists(dir));
    }
  }

  // A read-write open holds the exclusive file lock and removes every
  // unreferenced segment directory and tmp residue.
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = std::move(result.value());
  for (const auto &dir : {orphan_next, orphan_far, orphan_tmp}) {
    ASSERT_FALSE(fs::exists(dir));
  }
  for (const auto &dir : {non_segment_dir, dot_tmp_dir, bad_suffix_dir}) {
    ASSERT_TRUE(fs::exists(dir));
  }
  for (auto id : referenced_ids) {
    ASSERT_TRUE(fs::exists(FileHelper::MakeSegmentPath(col_path, id)));
  }

  // Without the cleanup this fails: the writing-segment switch allocates
  // next_id and finds the orphaned directory already on disk.
  ASSERT_TRUE(collection->optimize(OptimizeOptions{0}).ok());

  auto stats_result = collection->stats();
  ASSERT_TRUE(stats_result.has_value());
  ASSERT_EQ(stats_result.value().doc_count, (uint64_t)(2 * doc_count));
  for (int i : {0, doc_count - 1, doc_count, 2 * doc_count - 1}) {
    auto expect_doc = TestHelper::CreateDoc(i, *schema);
    auto fetched = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetched.has_value());
    ASSERT_EQ(fetched.value().count(expect_doc.pk()), 1);
    auto doc = fetched.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
    ASSERT_EQ(*doc, expect_doc);
  }

  // A schema DDL switches the writing segment and allocates ids too;
  // confirm it no longer collides with any leftover directory.
  auto field_schema =
      std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
  ASSERT_TRUE(
      collection->add_column(field_schema, "int32", AddColumnOptions()).ok());
}

TEST_F(CollectionTest, OptimizeRetriesOnlyItsOwnFailedIndexUnlinks) {
  namespace fs = std::filesystem;
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 32, false,
                      std::make_shared<HnswIndexParams>(MetricType::IP, 16, 200,
                                                        QuantizeType::INT8)))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  {
    DirectoryWriteBlockerForTest probe(col_path);
    if (!probe.enabled()) GTEST_SKIP() << probe.skip_reason();
  }
  // Multiple input blocks require both a merged raw block and a quantized
  // graph.
  for (int start = 0; start < 4096; start += 1024) {
    ASSERT_TRUE(TestHelper::CollectionInsertDoc(
                    collection_, start, start + 1024, false, false, true)
                    .ok());
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_TRUE(collection_->create_iterator().has_value());
  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  const auto segments =
      manager.value()->get_current_version().persisted_segment_metas();
  ASSERT_EQ(segments.size(), 1u);
  const fs::path dir = FileHelper::MakeSegmentPath(col_path, segments[0]->id());
  const auto unrelated = dir / "vec.index.999999.proxima";
  ASSERT_TRUE(std::ofstream(unrelated) << "sentinel");
  auto index_files = [&] {
    std::set<fs::path> files;
    for (const auto &entry : fs::directory_iterator(dir)) {
      if (entry.path().extension() == ".proxima") files.insert(entry.path());
    }
    return files;
  };
  const auto original = index_files();
  auto job = std::async(std::launch::async, [&] {
    return collection_->optimize(OptimizeOptions{1});
  });
  // The second new file is the quantized graph, after the raw merge succeeded.
  std::set<fs::path> staged;
  while (staged.size() < 2) {
    for (const auto &path : index_files()) {
      if (!original.count(path)) staged.insert(path);
    }
    if (staged.size() < 2) {
      ASSERT_NE(job.wait_for(std::chrono::milliseconds(1)),
                std::future_status::ready);
    }
  }
  DirectoryWriteBlockerForTest blocker(dir.string());
  ASSERT_TRUE(blocker.enabled()) << blocker.skip_reason();
  ASSERT_TRUE(collection_->cancel_optimize());
  ASSERT_EQ(job.get().code(), StatusCode::CANCELLED);
  ASSERT_EQ(staged.size(), 2u);
  for (const auto &path : staged)
    ASSERT_TRUE(fs::is_regular_file(path)) << path;

  blocker.restore();
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  for (const auto &path : staged) EXPECT_FALSE(fs::exists(path)) << path;
  std::string contents;
  ASSERT_TRUE(std::ifstream(unrelated) >> contents);
  EXPECT_EQ(contents, "sentinel");
  EXPECT_EQ(collection_->stats().value().index_completeness.at("vec"), 1.0f);
}

TEST_F(CollectionTest, WritableRecoveryRemovesUnpublishedVectorIndexes) {
  namespace fs = std::filesystem;
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 8, false,
                      std::make_shared<HnswIndexParams>(MetricType::IP, 8, 50,
                                                        QuantizeType::INT8)))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  constexpr int kRows = 64;
  std::vector<Doc> docs;
  std::vector<std::string> keys;
  for (int i = 0; i < kRows; ++i) {
    docs.push_back(TestHelper::CreateDoc(i, schema));
    keys.push_back(docs.back().pk());
  }
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), kRows));
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();

  auto manager = VersionManager::Recovery(col_path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  const auto version = manager.value()->get_current_version();
  ASSERT_EQ(version.persisted_segment_metas().size(), 1u);
  const fs::path sealed = FileHelper::MakeSegmentPath(
      col_path, version.persisted_segment_metas().front()->id());
  const fs::path writing = FileHelper::MakeSegmentPath(
      col_path, version.writing_segment_meta()->id());
  std::vector<fs::path> published;
  for (const auto &entry : fs::directory_iterator(sealed)) {
    if (entry.path().extension() == ".proxima")
      published.push_back(entry.path());
  }
  ASSERT_EQ(published.size(), 2u);

  // Unlink failed after the build, leaving both outputs beside live blocks.
  const std::vector<fs::path> orphans{sealed / "vec.index.4294967295.proxima",
                                      sealed / "vec.qindex.124.proxima"};
  const std::vector<fs::path> keep{sealed / "vec.index.0123.proxima",
                                   sealed / "vec.index.4294967296.proxima",
                                   sealed / "vec.index.123.proxima.saved",
                                   sealed / "other.index.123.proxima",
                                   writing / "vec.index.123.proxima"};
  for (const auto &path : orphans) {
    ASSERT_FALSE(fs::exists(path));
    ASSERT_TRUE(std::ofstream(path) << "unpublished");
  }
  for (const auto &path : keep) {
    ASSERT_FALSE(fs::exists(path));
    ASSERT_TRUE(std::ofstream(path) << "sentinel");
  }
  const auto similarly_named_dir = sealed / "vec.qindex.125.proxima";
  ASSERT_TRUE(fs::create_directory(similarly_named_dir));
  const auto link = sealed / "vec.index.126.proxima";
  const auto target = sealed / "user-note.txt";
  ASSERT_TRUE(std::ofstream(target) << "sentinel");
  std::error_code link_error;
  fs::create_symlink(target.filename(), link, link_error);
#ifdef _WIN32
  // Creating a symlink can require a privilege unavailable to the test user.
  ASSERT_TRUE(!link_error || link_error.value() == ERROR_PRIVILEGE_NOT_HELD ||
              link_error == std::errc::permission_denied)
      << link_error;
#else
  ASSERT_FALSE(link_error) << link_error;
#endif

  options_.read_only_ = true;
  ASSERT_NO_FATAL_FAILURE(reopen());
  for (const auto &path : orphans) EXPECT_TRUE(fs::exists(path)) << path;
  options_.read_only_ = false;
  ASSERT_NO_FATAL_FAILURE(reopen());
  for (const auto &path : orphans) EXPECT_FALSE(fs::exists(path)) << path;
  for (const auto &path : keep) EXPECT_TRUE(fs::is_regular_file(path)) << path;
  for (const auto &path : published)
    EXPECT_TRUE(fs::is_regular_file(path)) << path;
  EXPECT_TRUE(fs::is_directory(similarly_named_dir));
  if (!link_error) {
    ASSERT_TRUE(fs::is_symlink(fs::symlink_status(link)));
    EXPECT_EQ(fs::read_symlink(link), target.filename());
  }
  std::string contents;
  ASSERT_TRUE(std::ifstream(target) >> contents);
  EXPECT_EQ(contents, "sentinel");
  auto fetched = collection_->fetch(keys);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  for (const auto &doc : docs) {
    ASSERT_NE(fetched->at(doc.pk()), nullptr);
    EXPECT_EQ(*fetched->at(doc.pk()), doc);
  }
  // Reclaim the last block ID for DDL on this open, without a second reopen.
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  auto added = collection_->add_column(extra, "");
  ASSERT_TRUE(added.ok()) << added.message();
  std::vector<Doc> next{TestHelper::CreateDoc(kRows, schema)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(next), 1));
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  EXPECT_EQ(collection_->stats().value().index_completeness.at("vec"), 1.0f);
}

TEST_F(CollectionTest, Feature_Optimize_Compacted_Segment_Directories_Removed) {
  namespace fs = std::filesystem;

  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, 1000, false);
  ASSERT_NE(collection, nullptr);
  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_TRUE(TestHelper::CollectionInsertDoc(collection, 1000, 2000).ok());

  // The second optimize() compacts the first persisted segment together with
  // the new writing segment. Keep their paths rather than assuming segment
  // IDs so the assertion remains valid if allocation details change.
  ASSERT_TRUE(collection->flush().ok());
  std::vector<fs::path> source_segment_dirs;
  for (const auto &entry : fs::directory_iterator(col_path)) {
    if (!entry.is_directory()) {
      continue;
    }
    const auto name = entry.path().filename().string();
    if (!name.empty() &&
        std::all_of(name.begin(), name.end(),
                    [](unsigned char ch) { return std::isdigit(ch); })) {
      source_segment_dirs.push_back(entry.path());
    }
  }
  ASSERT_EQ(source_segment_dirs.size(), 2u);

  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_EQ(collection->stats().value().doc_count, 2000u);

  for (const auto &source_dir : source_segment_dirs) {
    EXPECT_FALSE(fs::exists(source_dir))
        << "compacted segment directory was not removed: "
        << source_dir.string();
  }

  // The cleanup must not remove data needed by the replacement segment.
  collection.reset();
  auto reopened = Collection::Open(col_path, options);
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  ASSERT_EQ(reopened.value()->stats().value().doc_count, 2000u);
}

#ifdef _WIN32
TEST_F(CollectionTest, Feature_Optimize_Cleanup_Failure_Is_Best_Effort) {
  namespace fs = std::filesystem;

  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, 1000, false);
  ASSERT_NE(collection, nullptr);
  ASSERT_TRUE(collection->optimize().ok());
  ASSERT_TRUE(TestHelper::CollectionInsertDoc(collection, 1000, 2000).ok());
  ASSERT_TRUE(collection->flush().ok());

  fs::path blocked_file;
  for (const auto &entry : fs::recursive_directory_iterator(col_path)) {
    const auto parent_name = entry.path().parent_path().filename().string();
    if (entry.is_regular_file() && !parent_name.empty() &&
        std::all_of(parent_name.begin(), parent_name.end(),
                    [](unsigned char ch) { return std::isdigit(ch); })) {
      blocked_file = entry.path();
      break;
    }
  }
  ASSERT_FALSE(blocked_file.empty());

  // Omit FILE_SHARE_DELETE to emulate another Windows process retaining a
  // segment file. Internal zvec handles are closed by destroy(), but this
  // external handle must make the physical directory cleanup fail.
  HANDLE blocker = CreateFileW(blocked_file.wstring().c_str(), GENERIC_READ,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(blocker, INVALID_HANDLE_VALUE);

  auto optimize_status = collection->optimize();
  EXPECT_TRUE(optimize_status.ok()) << optimize_status.message();
  EXPECT_TRUE(fs::exists(blocked_file.parent_path()));

  CloseHandle(blocker);
  EXPECT_TRUE(FileHelper::RemoveDirectory(blocked_file.parent_path().string()));

  // The manifest commit and in-memory retirement are complete even though
  // best-effort physical cleanup was deferred.
  ASSERT_EQ(collection->stats().value().doc_count, 2000u);
}
#endif

TEST_F(CollectionTest, Feature_Optimize_Repeated) {
  auto run_repeated_optimize_test = [&](bool enable_mmap,
                                        IndexParams::Ptr index_params) {
    ASSERT_NE(index_params, nullptr);
    SCOPED_TRACE(testing::Message()
                 << "index_params=" << index_params->to_string());

    FileHelper::RemoveDirectory(col_path);
    int doc_count = 1000;
    auto schema =
        TestHelper::CreateSchemaWithVectorIndex(false, "demo", index_params);
    auto options = CollectionOptions{false, enable_mmap, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    const bool tracks_completeness = (index_params->type() != IndexType::FLAT);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        if (doc == nullptr) {
          std::cout << "doc is null, pk: " << expect_doc.pk() << std::endl;
        }
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    // Phase 1: docs are inserted but no index is built yet.
    check_doc();

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    if (tracks_completeness) {
      ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);
    }

    // Phase 2: first full optimize builds the index from scratch.
    auto s = collection->optimize();
    ASSERT_TRUE(s.ok());
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    if (tracks_completeness) {
      ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    }

    // Phase 3: optimize again with no new data; must be a no-op and remain
    // fully built.
    s = collection->optimize();
    ASSERT_TRUE(s.ok());
    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    if (tracks_completeness) {
      ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    }

    // Phase 4: repeated single-doc incremental optimize. Each iteration
    // appends one doc and re-optimizes; completeness must shrink to a
    // predictable ratio after insert and return to 1 after optimize.
    int single_loop_count = 10;
    uint64_t next_doc_id = doc_count;
    for (int i = 0; i < single_loop_count; i++) {
      s = TestHelper::CollectionInsertDoc(collection, next_doc_id,
                                          next_doc_id + 1);
      ASSERT_TRUE(s.ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, doc_count + i + 1);
      if (tracks_completeness) {
        ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"],
                        1.0 * (doc_count + i) / (doc_count + i + 1));
      }

      s = collection->optimize();
      if (!s.ok()) {
        std::cout << "optimize failed: " << s.message() << std::endl;
      }
      ASSERT_TRUE(s.ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, doc_count + i + 1);
      if (tracks_completeness) {
        ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
      }

      next_doc_id += 1;
    }
    doc_count += single_loop_count;

    // Phase 5: repeated batch incremental optimize. Each iteration appends
    // a batch of docs and re-optimizes.
    int batch_loop_count = 3;
    int batch_size = 100;
    for (int i = 0; i < batch_loop_count; i++) {
      s = TestHelper::CollectionInsertDoc(collection, next_doc_id,
                                          next_doc_id + batch_size);
      ASSERT_TRUE(s.ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, doc_count + batch_size);
      if (tracks_completeness) {
        ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"],
                        1.0 * doc_count / (doc_count + batch_size));
      }

      s = collection->optimize();
      if (!s.ok()) {
        std::cout << "optimize failed: " << s.message() << std::endl;
      }
      ASSERT_TRUE(s.ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, doc_count + batch_size);
      if (tracks_completeness) {
        ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
      }

      next_doc_id += batch_size;
      doc_count += batch_size;
    }

    // Phase 6: verify all documents survived the repeated optimizes.
    check_doc();

    // Phase 7: reopen the collection and verify the persisted state is
    // still fully built and fetchable.
    collection.reset();
    auto reopen_result = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_result.has_value());
    collection = std::move(reopen_result.value());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    if (tracks_completeness) {
      ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
    }

    check_doc();
  };


  for (bool enable_mmap : {true, false}) {
    run_repeated_optimize_test(enable_mmap,
                               std::make_shared<FlatIndexParams>(
                                   MetricType::IP, QuantizeType::UNDEFINED));
    run_repeated_optimize_test(
        enable_mmap,
        std::make_shared<FlatIndexParams>(MetricType::IP, QuantizeType::FP16));
    run_repeated_optimize_test(
        enable_mmap, std::make_shared<HnswIndexParams>(
                         MetricType::IP, 16, 200, QuantizeType::UNDEFINED));
    run_repeated_optimize_test(
        enable_mmap, std::make_shared<HnswIndexParams>(MetricType::IP, 16, 200,
                                                       QuantizeType::FP16));
    run_repeated_optimize_test(enable_mmap, std::make_shared<IVFIndexParams>(
                                                MetricType::IP, 10, 4, false,
                                                QuantizeType::UNDEFINED));
    run_repeated_optimize_test(
        enable_mmap, std::make_shared<IVFIndexParams>(
                         MetricType::IP, 10, 4, false, QuantizeType::FP16));
#if DISKANN_SUPPORTED && DISKANN_STRESS_TESTS
    run_repeated_optimize_test(
        enable_mmap, std::make_shared<DiskAnnIndexParams>(
                         MetricType::IP, 10, 4, 0, QuantizeType::UNDEFINED));
#endif
#if RABITQ_SUPPORTED
    run_repeated_optimize_test(
        enable_mmap, std::make_shared<HnswRabitqIndexParams>(MetricType::IP, 7,
                                                             256, 16, 200, 0));
    run_repeated_optimize_test(
        enable_mmap,
        std::make_shared<IvfRabitqIndexParams>(MetricType::IP, 32, 7, 0));
#endif
  }
}

TEST_F(CollectionTest, Feature_Optimize_MetricType) {
  auto func = [&](MetricType metric_type,
                  QuantizeType quantize_type = QuantizeType::UNDEFINED) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    // create empty collection
    auto schema = TestHelper::CreateSchemaWithVectorIndex(
        false, "demo",
        std::make_shared<HnswIndexParams>(metric_type, 16, 200, quantize_type));
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (metric_type != MetricType::COSINE) {
          if (*doc != expect_doc) {
            std::cout << "       doc:" << doc->to_detail_string() << std::endl;
            std::cout << "expect_doc:" << expect_doc.to_detail_string()
                      << std::endl;
          }
          ASSERT_EQ(*doc, expect_doc);
        }
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    auto s = collection->optimize();
    ASSERT_TRUE(s.ok());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    check_doc();
    std::cout << "check success 2" << std::endl;

    for (int i = 1; i < 2; i++) {
      auto query_doc = TestHelper::CreateDoc(i, *schema);
      // std::cout << query_doc.to_detail_string() << std::endl;

      SearchQuery query;
      query.topk_ = 10;
      query.include_vector_ = true;
      query.target_.field_name_ = "dense_fp32";

      auto vector = query_doc.get<std::vector<float>>("dense_fp32");
      ASSERT_TRUE(vector.has_value());
      query.target_.set_vector(
          std::string((char *)vector.value().data(),
                      vector.value().size() * sizeof(float)));


      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));
    }
  };

  func(MetricType::L2);
  func(MetricType::COSINE);
  func(MetricType::IP);
  func(MetricType::L2, QuantizeType::FP16);
  func(MetricType::COSINE, QuantizeType::FP16);
  func(MetricType::IP, QuantizeType::FP16);
}

// Regression test for https://github.com/alibaba/zvec/issues/886: every
// rotated INT8/INT4 index draws its own random rotation, so optimize must not
// copy insert-time codes into an index that holds a different rotation.
TEST_F(CollectionTest, Feature_Optimize_RotatedIntegerQuantizer) {
  constexpr uint32_t kDim = 128;
  constexpr int kBatch = 200;
  constexpr int kMinHits = kBatch * 95 / 100;
  std::mt19937 gen(886);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<std::vector<float>> vectors(kBatch * 2, std::vector<float>(kDim));
  for (auto &vector : vectors) {
    for (auto &value : vector) value = dist(gen);
  }

  auto func = [&](IndexType index_type, QuantizeType quantize_type,
                  MetricType metric_type) {
    SCOPED_TRACE(std::string(magic_enum::enum_name(index_type)) + "/" +
                 std::string(magic_enum::enum_name(quantize_type)) + "/" +
                 std::string(magic_enum::enum_name(metric_type)));
    FileHelper::RemoveDirectory(col_path);

    IndexParams::Ptr index_params;
    if (index_type == IndexType::HNSW) {
      index_params = std::make_shared<HnswIndexParams>(
          metric_type, 16, 200, quantize_type, false, QuantizerParam(true));
    } else {
      index_params = std::make_shared<FlatIndexParams>(
          metric_type, quantize_type, QuantizerParam(true));
    }
    CollectionSchema schema("rotate");
    ASSERT_TRUE(
        schema
            .add_field(std::make_shared<FieldSchema>(
                "dense", DataType::VECTOR_FP32, kDim, false, index_params))
            .ok());
    auto created = Collection::CreateAndOpen(col_path, schema, options_);
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto collection = std::move(created).value();

    auto insert = [&](int begin, int end) {
      std::vector<Doc> docs;
      for (int i = begin; i < end; ++i) {
        Doc doc;
        doc.set_pk(std::to_string(i));
        doc.set<std::vector<float>>("dense", vectors[i]);
        docs.push_back(std::move(doc));
      }
      auto result = collection->insert(docs);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      for (const auto &status : result.value()) {
        ASSERT_TRUE(status.ok()) << status.message();
      }
    };
    auto self_recall = [&](int begin, int end) {
      int hits = 0;
      for (int i = begin; i < end; ++i) {
        SearchQuery query;
        query.topk_ = 1;
        query.target_.field_name_ = "dense";
        query.target_.set_vector(
            std::string(reinterpret_cast<const char *>(vectors[i].data()),
                        vectors[i].size() * sizeof(float)));
        auto result = collection->query(query);
        EXPECT_TRUE(result.has_value()) << result.error().message();
        if (result.has_value() && !result.value().empty() &&
            result.value()[0]->pk() == std::to_string(i)) {
          ++hits;
        }
      }
      return hits;
    };

    // First optimize builds the index from a single writing segment.
    insert(0, kBatch);
    ASSERT_GE(self_recall(0, kBatch), kMinHits);
    ASSERT_TRUE(collection->optimize().ok());
    EXPECT_GE(self_recall(0, kBatch), kMinHits);

    // Second optimize merges the indexed segment with a new writing segment.
    insert(kBatch, kBatch * 2);
    ASSERT_TRUE(collection->optimize().ok());
    EXPECT_GE(self_recall(0, kBatch), kMinHits);
    EXPECT_GE(self_recall(kBatch, kBatch * 2), kMinHits);

    // The rebuilt index must keep its own rotation after reopen.
    collection.reset();
    auto reopened = Collection::Open(col_path, options_);
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    collection = std::move(reopened).value();
    EXPECT_GE(self_recall(0, kBatch * 2), kMinHits * 2);
  };

  for (auto index_type : {IndexType::HNSW, IndexType::FLAT}) {
    for (auto quantize_type : {QuantizeType::INT8, QuantizeType::INT4}) {
      func(index_type, quantize_type, MetricType::COSINE);
      func(index_type, quantize_type, MetricType::L2);
    }
  }
}

TEST_F(CollectionTest, Feature_Optimize_Delete) {
  int doc_count = 1000;

  // create empty collection
  auto schema = TestHelper::CreateSchemaWithVectorIndex();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  auto check_doc = [&]() {
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  check_doc();
  std::cout << "check success 1" << std::endl;

  ASSERT_TRUE(collection->flush().ok());
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

  auto s = collection->optimize();
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  check_doc();
  std::cout << "check success 2" << std::endl;

  // delete by filter
  s = collection->delete_by_filter("int32 < 10");
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count - 10);

  // delete all docs
  std::vector<std::string> pks;
  for (int i = 10; i < doc_count; ++i) {
    pks.push_back(TestHelper::MakePK(i));
  }
  auto res = collection->delete_(pks);
  ASSERT_TRUE(res.has_value());
  for (auto &r : res.value()) {
    ASSERT_TRUE(r.ok());
  }

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, 0);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  s = collection->optimize();
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());

  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = std::move(result.value());

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, 0);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);
}

TEST_F(CollectionTest, Feature_Optimize_NormalSchema) {
  int doc_count = 1000;

  // create empty collection
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  auto check_doc = [&]() {
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  check_doc();
  std::cout << "check success 1" << std::endl;

  ASSERT_TRUE(collection->flush().ok());
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  auto s = collection->optimize();
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  check_doc();
  std::cout << "check success 2" << std::endl;

  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = std::move(result.value());

  check_doc();
  std::cout << "check success 3" << std::endl;
}

TEST_F(CollectionTest, Feature_Optimize_ExceedMaxDocCount) {
  auto func = [&](std::vector<int> segments_count, bool delete_all = false) {
    FileHelper::RemoveDirectory(col_path);

    int max_doc_per_count = 1000;

    // create empty collection
    auto schema = TestHelper::CreateNormalSchema(
        false, "demo", nullptr,
        std::make_shared<HnswIndexParams>(MetricType::IP), max_doc_per_count);
    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

    auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                          options, 0, 0, false);

    auto check_doc = [&](int doc_count) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    int accu_seg_doc_count = 0;
    for (auto doc_count : segments_count) {
      auto s = TestHelper::CollectionInsertDoc(collection, accu_seg_doc_count,
                                               accu_seg_doc_count + doc_count);

      check_doc(accu_seg_doc_count + doc_count);
      std::cout << "check success 1" << std::endl;

      ASSERT_TRUE(collection->flush().ok());
      auto stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, accu_seg_doc_count + doc_count);
      ASSERT_FLOAT_EQ(
          stats.index_completeness["dense_fp32"],
          accu_seg_doc_count * 1.0 / (accu_seg_doc_count + doc_count));

      s = collection->optimize();
      if (!s.ok()) {
        std::cout << s.message() << std::endl;
      }
      ASSERT_TRUE(s.ok());

      stats = collection->stats().value();
      ASSERT_EQ(stats.doc_count, accu_seg_doc_count + doc_count);
      ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

      check_doc(accu_seg_doc_count + doc_count);
      std::cout << "check success 2" << std::endl;

      collection.reset();
      auto result = Collection::Open(col_path, options);
      ASSERT_TRUE(result.has_value());
      collection = std::move(result.value());

      check_doc(accu_seg_doc_count + doc_count);
      std::cout << "check success 3" << std::endl;

      accu_seg_doc_count += doc_count;
    }

    // delete all docs
    if (delete_all) {
      std::vector<std::string> pks;
      for (int i = 0; i < accu_seg_doc_count; ++i) {
        pks.push_back(TestHelper::MakePK(i));
      }
      auto res = collection->delete_(pks);
      ASSERT_TRUE(res.has_value());
      for (auto &r : res.value()) {
        ASSERT_TRUE(r.ok());
      }
    }

    auto s = collection->optimize();
    if (!s.ok()) {
      std::cout << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    if (delete_all) {
      check_doc(0);
    } else {
      check_doc(accu_seg_doc_count);
    }
    std::cout << "check success 3" << std::endl;

    auto stats = collection->stats().value();
    if (delete_all) {
      ASSERT_EQ(stats.doc_count, 0);
    } else {
      ASSERT_EQ(stats.doc_count, accu_seg_doc_count);
    }
    ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 1.0);

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    stats = collection->stats().value();
    if (delete_all) {
      ASSERT_EQ(stats.doc_count, 0);
    } else {
      ASSERT_EQ(stats.doc_count, accu_seg_doc_count);
    }
    ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 1.0);
  };

  func({600, 600});
  func({600, 400});
  func({600, 401});

  func({600, 600}, true);
  func({600, 400}, true);
  func({600, 401}, true);

  func(std::vector<int>(100, 1));
  func(std::vector<int>(100, 1), true);
}

TEST_F(CollectionTest, Feature_Optimize_Rebuild) {
  FileHelper::RemoveDirectory(col_path);

  int max_doc_per_count = 1000;

  // create empty collection
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      max_doc_per_count);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  // create seg1
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, max_doc_per_count, false);

  auto check_doc = [&](int doc_count, bool delete_half = false) {
    for (int i = 0; i < doc_count; i++) {
      if (delete_half) {
        if (i % 2 == 0) {
          continue;
        }
      }

      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  ASSERT_TRUE(collection->flush().ok());
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

  // create seg2
  auto s = TestHelper::CollectionInsertDoc(
      collection, max_doc_per_count, max_doc_per_count + max_doc_per_count);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count + max_doc_per_count);
  ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 0);

  // create seg3
  s = TestHelper::CollectionInsertDoc(collection, max_doc_per_count * 2,
                                      max_doc_per_count * 3);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3);
  ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 0);

  check_doc(max_doc_per_count * 3);
  std::cout << "check success 1" << std::endl;

  // delete half
  std::vector<std::string> pks;
  for (int j = 0; j < 3 * max_doc_per_count; j++) {
    if (j % 2 == 0) {
      pks.push_back(TestHelper::MakePK(j));
    }
  }
  auto res = collection->delete_(pks);
  ASSERT_TRUE(res.has_value());
  for (auto &r : res.value()) {
    ASSERT_TRUE(r.ok());
  }

  s = collection->optimize();
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());

  check_doc(max_doc_per_count * 3, true);
  std::cout << "check success 2" << std::endl;

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 1.5);
  ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 1);
}

namespace {

constexpr int kRowMappingDocCount = 28;
constexpr int kRowMappingDimension = 32;

Doc MakeRowMappingDoc(int id, int vector_position) {
  Doc doc;
  doc.set_pk(TestHelper::MakePK(id));
  doc.set<int32_t>("marker", vector_position);
  std::vector<float> vector(kRowMappingDimension, 0.0f);
  vector[vector_position] = 1.0f;
  doc.set<std::vector<float>>("embedding", vector);
  return doc;
}

CollectionSchema::Ptr MakeRowMappingSchema(const IndexParams::Ptr &params) {
  auto schema = std::make_shared<CollectionSchema>("row_mapping");
  schema->add_field(
      std::make_shared<FieldSchema>("marker", DataType::INT32, false));
  schema->add_field(std::make_shared<FieldSchema>(
      "embedding", DataType::VECTOR_FP32, uint32_t{kRowMappingDimension}, false,
      params));
  return schema;
}

void InsertRowMappingDocs(const Collection::Ptr &collection,
                          bool flush_between_batches = false) {
  for (int begin : {0, kRowMappingDocCount / 2}) {
    std::vector<Doc> docs;
    for (int id = begin; id < begin + kRowMappingDocCount / 2; ++id) {
      docs.push_back(MakeRowMappingDoc(id, id));
    }
    auto result = collection->insert(docs);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    for (const auto &status : result.value()) {
      ASSERT_TRUE(status.ok()) << status.message();
    }
    if (begin == 0 && flush_between_batches) {
      ASSERT_TRUE(collection->flush().ok());
    }
  }
}

void CheckRowMapping(const Collection::Ptr &collection,
                     const std::vector<int> &vector_positions) {
  size_t live_doc_count = 0;
  for (int id = 0; id < kRowMappingDocCount; ++id) {
    if (vector_positions[id] < 0) {
      continue;
    }
    ++live_doc_count;
    auto expected = MakeRowMappingDoc(id, vector_positions[id]);
    auto vector = expected.get<std::vector<float>>("embedding").value();
    SearchQuery query;
    query.topk_ = 1;
    query.include_vector_ = true;
    query.target_.field_name_ = "embedding";
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(vector.data()),
                    vector.size() * sizeof(float)));
    query.target_.query_params_ =
        std::make_shared<HnswQueryParams>(128, 0.0f, true);
    auto result = collection->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 1u);
    ASSERT_EQ(*result->front(), expected);
  }
  auto stats = collection->stats();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  ASSERT_EQ(stats->doc_count, live_doc_count);
}

}  // namespace

TEST_F(CollectionTest, Feature_Optimize_Delete_RowMapping) {
  auto func = [&](bool enable_mmap, QuantizeType quantize_type) {
    FileHelper::RemoveDirectory(col_path);
    auto index_params = std::make_shared<HnswIndexParams>(
        MetricType::COSINE, 16, 200, quantize_type);
    auto schema = MakeRowMappingSchema(index_params);
    auto result = Collection::CreateAndOpen(
        col_path, *schema, CollectionOptions{false, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = std::move(result.value());

    InsertRowMappingDocs(collection, quantize_type == QuantizeType::FP16);
    std::vector<int> vector_positions(kRowMappingDocCount);
    std::iota(vector_positions.begin(), vector_positions.end(), 0);
    for (int id : {0, 4, 9}) {
      vector_positions[id] = -1;
    }
    auto deleted = collection->delete_(
        {TestHelper::MakePK(0), TestHelper::MakePK(4), TestHelper::MakePK(9)});
    ASSERT_TRUE(deleted.has_value()) << deleted.error().message();

    ASSERT_TRUE(collection->optimize(OptimizeOptions{1}).ok());
    CheckRowMapping(collection, vector_positions);

    collection.reset();
    result = Collection::Open(col_path, CollectionOptions{true, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    CheckRowMapping(result.value(), vector_positions);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, QuantizeType::UNDEFINED);
    func(enable_mmap, QuantizeType::FP16);
  }
}

TEST_F(CollectionTest, Feature_Optimize_Upsert_RowMapping) {
  auto func = [&](bool enable_mmap) {
    FileHelper::RemoveDirectory(col_path);
    auto index_params =
        std::make_shared<HnswIndexParams>(MetricType::COSINE, 16, 200);
    auto schema = MakeRowMappingSchema(index_params);
    auto result = Collection::CreateAndOpen(
        col_path, *schema, CollectionOptions{false, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = std::move(result.value());

    InsertRowMappingDocs(collection);
    std::vector<int> vector_positions(kRowMappingDocCount);
    std::iota(vector_positions.begin(), vector_positions.end(), 0);
    std::vector<Doc> replacements;
    for (int id : {0, 4, 9}) {
      vector_positions[id] =
          kRowMappingDocCount + static_cast<int>(replacements.size());
      replacements.push_back(MakeRowMappingDoc(id, vector_positions[id]));
    }
    auto upserted = collection->upsert(replacements);
    ASSERT_TRUE(upserted.has_value()) << upserted.error().message();

    ASSERT_TRUE(collection->optimize(OptimizeOptions{1}).ok());
    CheckRowMapping(collection, vector_positions);

    collection.reset();
    result = Collection::Open(col_path, CollectionOptions{true, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    CheckRowMapping(result.value(), vector_positions);
  };

  func(true);
  func(false);
}

TEST_F(CollectionTest, Feature_CreateIndex_Delete_RowMapping) {
  auto func = [&](bool enable_mmap, QuantizeType quantize_type) {
    FileHelper::RemoveDirectory(col_path);
    auto flat_params = std::make_shared<FlatIndexParams>(
        quantize_type == QuantizeType::FP16 ? MetricType::IP
                                            : MetricType::COSINE);
    auto schema = MakeRowMappingSchema(flat_params);
    auto result = Collection::CreateAndOpen(
        col_path, *schema, CollectionOptions{false, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = std::move(result.value());

    InsertRowMappingDocs(collection);
    std::vector<int> vector_positions(kRowMappingDocCount);
    std::iota(vector_positions.begin(), vector_positions.end(), 0);
    for (int id : {0, 4, 9}) {
      vector_positions[id] = -1;
    }
    auto deleted = collection->delete_(
        {TestHelper::MakePK(0), TestHelper::MakePK(4), TestHelper::MakePK(9)});
    ASSERT_TRUE(deleted.has_value()) << deleted.error().message();

    auto index_params = std::make_shared<HnswIndexParams>(
        MetricType::COSINE, 16, 200, quantize_type);
    ASSERT_TRUE(
        collection
            ->create_index("embedding", index_params, CreateIndexOptions{1})
            .ok());
    CheckRowMapping(collection, vector_positions);

    collection.reset();
    result = Collection::Open(col_path, CollectionOptions{true, enable_mmap});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    CheckRowMapping(result.value(), vector_positions);
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, QuantizeType::UNDEFINED);
    func(enable_mmap, QuantizeType::FP16);
  }
}

TEST_F(CollectionTest, Feature_Optimize_IndexOperation) {
  FileHelper::RemoveDirectory(col_path);

  int max_doc_per_count = 1000;

  // create empty collection
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      max_doc_per_count);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  // create seg1
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, max_doc_per_count / 2, false);

  auto check_doc = [&](int doc_count) {
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, *schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count / 2);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);
  auto s = collection->drop_index("dense_fp32");
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count / 2);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  // create seg2
  s = TestHelper::CollectionInsertDoc(collection, max_doc_per_count / 2,
                                      max_doc_per_count);
  ASSERT_TRUE(s.ok());
  s = collection->create_index(
      "dense_fp32", std::make_shared<HnswIndexParams>(MetricType::IP));
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  // create seg3
  s = TestHelper::CollectionInsertDoc(collection, max_doc_per_count,
                                      max_doc_per_count * 3 / 2);
  ASSERT_TRUE(s.ok());
  s = collection->drop_index("dense_fp32");
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);
  ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

  check_doc(max_doc_per_count * 3 / 2);
  std::cout << "check success 1" << std::endl;

  s = collection->optimize();
  if (!s.ok()) {
    std::cout << s.message() << std::endl;
  }
  ASSERT_TRUE(s.ok());

  check_doc(max_doc_per_count * 3 / 2);
  std::cout << "check success 2" << std::endl;

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);
  ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 1);

  // reset collection
  collection.reset();
  auto result = Collection::Open(col_path, options);
  collection = std::move(result.value());

  check_doc(max_doc_per_count * 3 / 2);
  std::cout << "check success 2" << std::endl;

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);
  ASSERT_FLOAT_EQ(stats.index_completeness["dense_fp32"], 1);
}

TEST_F(CollectionTest, Feature_Optimize_Temp) {
  auto schema = TestHelper::CreateTempSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection =
      TestHelper::CreateCollectionWithDoc(col_path, *schema, options, 0, 10);

  auto s = collection->optimize(OptimizeOptions{1});
  ASSERT_TRUE(s.ok());
}

TEST_F(CollectionTest, Feature_Query_Validate) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 1100;
  // create with normal schema
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);

  ASSERT_NE(collection, nullptr);
  std::string field_name = "dense_fp32";
  auto query_doc = TestHelper::CreateDoc(1, *schema);

  {
    SearchQuery query;
    query.topk_ = 1024;
    query.target_.field_name_ = field_name;

    auto field_scheama = schema->get_vector_field(field_name);
    ASSERT_NE(field_scheama, nullptr);
    ASSERT_TRUE(field_scheama->is_vector_field());

    if (field_scheama->is_dense_vector()) {
      auto vector = query_doc.get<std::vector<float>>(field_name);
      ASSERT_TRUE(vector.has_value());
      query.target_.set_vector(
          std::string((char *)vector.value().data(),
                      vector.value().size() * sizeof(float)));
    } else {
      auto sparse_vector =
          query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
              field_name);
      query.target_.set_sparse_vector(
          std::string((char *)sparse_vector.value().first.data(),
                      sparse_vector.value().first.size() * sizeof(uint32_t)),
          std::string((char *)sparse_vector.value().second.data(),
                      sparse_vector.value().second.size() * sizeof(float)));
    }
    query.include_vector_ = true;

    auto result = collection->query(query);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), query.topk_);
  }

  {
    SearchQuery query;
    query.topk_ = 100001;
    query.target_.field_name_ = field_name;

    auto field_scheama = schema->get_vector_field(field_name);
    ASSERT_NE(field_scheama, nullptr);
    ASSERT_TRUE(field_scheama->is_vector_field());

    if (field_scheama->is_dense_vector()) {
      auto vector = query_doc.get<std::vector<float>>(field_name);
      ASSERT_TRUE(vector.has_value());
      query.target_.set_vector(
          std::string((char *)vector.value().data(),
                      vector.value().size() * sizeof(float)));
    } else {
      auto sparse_vector =
          query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
              field_name);
      query.target_.set_sparse_vector(
          std::string((char *)sparse_vector.value().first.data(),
                      sparse_vector.value().first.size() * sizeof(uint32_t)),
          std::string((char *)sparse_vector.value().second.data(),
                      sparse_vector.value().second.size() * sizeof(float)));
    }
    query.include_vector_ = true;

    auto result = collection->query(query);
    ASSERT_FALSE(result.has_value());
    std::cout << result.error().message() << std::endl;
  }

  {
    SearchQuery query;
    query.topk_ = 1024;
    query.target_.field_name_ = field_name;
    query.output_fields_ = std::make_optional<std::vector<std::string>>(
        std::vector<std::string>(1025));

    auto field_scheama = schema->get_vector_field(field_name);
    ASSERT_NE(field_scheama, nullptr);
    ASSERT_TRUE(field_scheama->is_vector_field());

    if (field_scheama->is_dense_vector()) {
      auto vector = query_doc.get<std::vector<float>>(field_name);
      ASSERT_TRUE(vector.has_value());
      query.target_.set_vector(
          std::string((char *)vector.value().data(),
                      vector.value().size() * sizeof(float)));
    } else {
      auto sparse_vector =
          query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
              field_name);
      query.target_.set_sparse_vector(
          std::string((char *)sparse_vector.value().first.data(),
                      sparse_vector.value().first.size() * sizeof(uint32_t)),
          std::string((char *)sparse_vector.value().second.data(),
                      sparse_vector.value().second.size() * sizeof(float)));
    }
    query.include_vector_ = true;

    auto result = collection->query(query);
    ASSERT_FALSE(result.has_value());
    std::cout << result.error().message() << std::endl;
  }
}

TEST_F(CollectionTest, Feature_Query_MaximumLengthFieldNames) {
  auto check = [&](bool enable_mmap) {
    SCOPED_TRACE(enable_mmap);
    options_.enable_mmap_ = enable_mmap;
    const std::string scalar = "s" + std::string(63, 'a');
    const std::string second_scalar = scalar.substr(0, 63) + "b";
    const std::string vector = "v" + std::string(63, 'b');
    auto schema = make_schema("x", scalar);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        second_scalar, DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        vector, DataType::VECTOR_FP32, 4, false,
                        std::make_shared<FlatIndexParams>(MetricType::L2)))
                    .ok());
    ASSERT_NO_FATAL_FAILURE(create(schema));
    const std::vector<float> values{1.0f, 2.0f, 3.0f, 4.0f};
    Doc doc = make_doc(u8"文档:1", 42, scalar);
    ASSERT_TRUE(doc.set<int32_t>(second_scalar, 7));
    ASSERT_TRUE(doc.set<std::vector<float>>(vector, values));
    std::vector<Doc> docs{doc};
    ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
    auto status = collection_->flush();
    ASSERT_TRUE(status.ok()) << status.message();
    status = collection_->create_index(scalar,
                                       std::make_shared<InvertIndexParams>());
    ASSERT_TRUE(status.ok()) << status.message();
    status = collection_->create_index(
        vector, std::make_shared<HnswIndexParams>(MetricType::L2));
    ASSERT_TRUE(status.ok()) << status.message();
    status = collection_->create_index(second_scalar,
                                       std::make_shared<InvertIndexParams>());
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_NO_FATAL_FAILURE(reopen());

    // Fetch supplies the query vector, covering lookup by a newly allowed ID.
    auto fetched = collection_->fetch({doc.pk()});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched.value().size(), 1u);
    const auto stored_vector =
        fetched.value().at(doc.pk())->get<std::vector<float>>(vector);
    ASSERT_TRUE(stored_vector.has_value());
    EXPECT_EQ(stored_vector.value(), values);
    SearchQuery query;
    query.topk_ = 1;
    query.target_.field_name_ = vector;
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(stored_vector->data()),
                    stored_vector->size() * sizeof(float)));
    query.filter_ = scalar + " = 42 AND " + second_scalar + " = 7";
    query.output_fields_ = std::vector<std::string>{scalar, second_scalar};
    auto matches = collection_->query(query);
    ASSERT_TRUE(matches.has_value()) << matches.error().message();
    ASSERT_EQ(matches.value().size(), 1u);
    EXPECT_EQ(matches.value()[0]->pk(), doc.pk());
    EXPECT_EQ(matches.value()[0]->get<int32_t>(scalar), 42);
    EXPECT_EQ(matches.value()[0]->get<int32_t>(second_scalar), 7);
    collection_.reset();
    FileHelper::RemoveDirectory(col_path);
  };
  ASSERT_NO_FATAL_FAILURE(check(true));
  ASSERT_NO_FATAL_FAILURE(check(false));
}

TEST_F(CollectionTest, Feature_Query_ReadOnlyDefaultTopk) {
  constexpr int kDocCount = 1024;
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vector", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<HnswIndexParams>(MetricType::L2)))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));

  std::vector<Doc> docs;
  docs.reserve(kDocCount);
  for (int i = 0; i < kDocCount; ++i) {
    Doc doc = make_doc(std::to_string(i), i);
    ASSERT_TRUE(doc.set<std::vector<float>>(
        "vector", {static_cast<float>(i), 0.0f, 0.0f, 0.0f}));
    docs.push_back(std::move(doc));
  }
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), docs.size()));
  auto status = collection_->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  options_.read_only_ = true;
  ASSERT_NO_FATAL_FAILURE(reopen());

  SearchQuery query;
  query.target_.field_name_ = "vector";
  const std::vector<float> vector(4, 0.0f);
  query.target_.set_vector(
      std::string(reinterpret_cast<const char *>(vector.data()),
                  vector.size() * sizeof(float)));
  query.output_fields_ = std::vector<std::string>{"value"};
  auto projected = collection_->query(query);
  ASSERT_TRUE(projected.has_value()) << projected.error().message();
  ASSERT_EQ(projected->size(), 20u);

  query.output_fields_ = std::vector<std::string>{};
  auto unprojected = collection_->query(query);
  ASSERT_TRUE(unprojected.has_value()) << unprojected.error().message();
  ASSERT_EQ(unprojected->size(), projected->size());
  for (size_t i = 0; i < projected->size(); ++i) {
    EXPECT_EQ((*unprojected)[i]->pk(), (*projected)[i]->pk());
    EXPECT_FLOAT_EQ((*unprojected)[i]->score(), (*projected)[i]->score());
  }
}

TEST_F(CollectionTest, Feature_Query_General) {
  auto func = [&](bool enable_mmap, std::string field_name) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;
    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_NE(collection, nullptr);

    auto stats = collection->stats().value();
    std::cout << stats.to_string_formatted() << std::endl;

    // validate query result
    for (int i = 1; i < 2; i++) {
      auto query_doc = TestHelper::CreateDoc(i, *schema);
      // std::cout << query_doc.to_detail_string() << std::endl;

      SearchQuery query;
      query.topk_ = 10;
      query.target_.field_name_ = field_name;

      auto field_scheama = schema->get_vector_field(field_name);
      ASSERT_NE(field_scheama, nullptr);
      ASSERT_TRUE(field_scheama->is_vector_field());

      if (field_scheama->is_dense_vector()) {
        auto vector = query_doc.get<std::vector<float>>(field_name);
        ASSERT_TRUE(vector.has_value());
        query.target_.set_vector(
            std::string((char *)vector.value().data(),
                        vector.value().size() * sizeof(float)));
      } else {
        auto sparse_vector =
            query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
                field_name);
        query.target_.set_sparse_vector(
            std::string((char *)sparse_vector.value().first.data(),
                        sparse_vector.value().first.size() * sizeof(uint32_t)),
            std::string((char *)sparse_vector.value().second.data(),
                        sparse_vector.value().second.size() * sizeof(float)));
      }
      query.include_vector_ = true;

      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), query.topk_);

      for (int j = 0; j < query.topk_; j++) {
        std::cout << "result[" << j
                  << "]:" << result.value()[j]->to_detail_string() << std::endl;
        auto expect_doc = TestHelper::CreateDoc(doc_count - 1 - j, *schema);
        if (*result.value()[j] != expect_doc) {
          std::cout << "       doc:" << result.value()[j]->to_detail_string()
                    << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*result.value()[j], expect_doc);
      }
    }
  };

  for (bool enable_mmap : {true, false}) {
    func(enable_mmap, "dense_fp32");
    func(enable_mmap, "sparse_fp32");
  }
}

TEST_F(CollectionTest, Feature_QueryResultSnapshot_ConsistentWithQuery) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, false, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);
  SearchQuery query;
  query.topk_ = 10;
  query.target_.field_name_ = "dense_fp32";
  auto vector = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector.has_value());
  query.target_.set_vector(std::string((char *)vector.value().data(),
                                       vector.value().size() * sizeof(float)));

  auto plain = collection->query(query);
  ASSERT_TRUE(plain.has_value());

  auto snapshot = internal::query_result_snapshot(*collection, query);
  ASSERT_TRUE(snapshot.has_value());

  // docs must match the plain Query result
  ASSERT_EQ(snapshot->docs.size(), plain->size());
  for (size_t i = 0; i < plain->size(); ++i) {
    ASSERT_EQ(*snapshot->docs[i], *(*plain)[i]);
  }
  // without concurrent DDL, the schema snapshot matches schema()
  auto current_schema = collection->schema();
  ASSERT_TRUE(current_schema.has_value());
  ASSERT_EQ(*snapshot->schema, current_schema.value());
}

TEST_F(CollectionTest, Feature_QueryResultSnapshot_AtomicUnderDropColumn) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 200;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, false, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  const std::string dropped_field = "int32";

  auto query_doc = TestHelper::CreateDoc(1, *schema);
  SearchQuery query;
  query.topk_ = 10;
  query.target_.field_name_ = "dense_fp32";
  auto vector = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector.has_value());
  query.target_.set_vector(std::string((char *)vector.value().data(),
                                       vector.value().size() * sizeof(float)));

  std::atomic<bool> stop{false};
  std::atomic<bool> dropped{false};
  std::atomic<bool> invariant_violated{false};

  // Invariant for every snapshot: the dropped column is present in the
  // returned schema if and only if it is present in the returned docs, i.e.
  // docs and schema come from the same consistent execution.
  auto check_snapshot =
      [&](const Result<internal::QueryResultSnapshot> &result) {
        if (!result.has_value() || result->docs.empty()) {
          return;
        }
        const bool schema_has_field =
            result->schema->get_field(dropped_field) != nullptr;
        for (const auto &doc : result->docs) {
          if (doc && doc->has(dropped_field) != schema_has_field) {
            invariant_violated = true;
          }
        }
      };

  std::thread drop_thread([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    auto s = collection->drop_column(dropped_field);
    ASSERT_TRUE(s.ok());
    dropped = true;
  });

  // Hammer query_result_snapshot from two threads while the DDL runs. A small
  // pause between queries keeps the shared lock from starving the DDL.
  std::thread reader([&]() {
    while (!stop) {
      check_snapshot(internal::query_result_snapshot(*collection, query));
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });

  while (!dropped) {
    check_snapshot(internal::query_result_snapshot(*collection, query));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  // A few extra rounds after the DDL finished.
  for (int i = 0; i < 10; ++i) {
    check_snapshot(internal::query_result_snapshot(*collection, query));
  }

  stop = true;
  reader.join();
  drop_thread.join();

  ASSERT_FALSE(invariant_violated);

  // After the DDL, the field is gone from both schema and results.
  auto final_result = internal::query_result_snapshot(*collection, query);
  ASSERT_TRUE(final_result.has_value());
  ASSERT_EQ(final_result->schema->get_field(dropped_field), nullptr);
  for (const auto &doc : final_result->docs) {
    ASSERT_FALSE(doc->has(dropped_field));
  }
}

TEST_F(CollectionTest, Feature_Query_Empty) {
  auto func = [&](int doc_count, int topk) {
    FileHelper::RemoveDirectory(col_path);
    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_NE(collection, nullptr);

    auto stats = collection->stats().value();
    std::cout << stats.to_string_formatted() << std::endl;

    // validate query result
    for (int i = 1; i < 2; i++) {
      auto query_doc = TestHelper::CreateDoc(i, *schema);
      // std::cout << query_doc.to_detail_string() << std::endl;

      SearchQuery query;
      query.topk_ = topk;
      query.include_vector_ = true;

      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));

      auto fields_name = schema->all_field_names();
      for (int j = 0; j < std::min(query.topk_, doc_count); j++) {
        auto result_doc = result.value()[j];
        auto doc_fields_names = result_doc->field_names();
        ASSERT_TRUE(vectors_equal_when_sorted(fields_name, doc_fields_names));
      }
    }
  };

  func(1, 1);
  func(1, 2);
  func(1000, 1000);
  func(1000, 1001);
}

TEST_F(CollectionTest, Feature_Query_WithoutVector_CreateScalarIndex) {
  auto func = [&](int doc_count, int topk, std::string field,
                  IndexParams::Ptr index_params, std::string filter,
                  int expected_doc_count) {
    FileHelper::RemoveDirectory(col_path);
    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_NE(collection, nullptr);

    auto stats = collection->stats().value();
    std::cout << stats.to_string_formatted() << std::endl;

    // validate query result
    SearchQuery query;
    query.topk_ = topk;
    query.include_vector_ = true;
    query.filter_ = filter;

    auto result = collection->query(query);
    if (!result.has_value()) {
      std::cout << "err: " << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), expected_doc_count);

    // create index
    auto s = collection->create_index(field, index_params);
    ASSERT_TRUE(s.ok());

    auto result2 = collection->query(query);
    if (!result2.has_value()) {
      std::cout << "err: " << result2.error().message() << std::endl;
    }

    ASSERT_TRUE(result2.has_value());
    ASSERT_EQ(result2.value().size(), expected_doc_count);

    for (int j = 0; j < expected_doc_count; j++) {
      auto result1_doc = result2.value()[j];
      auto result2_doc = result2.value()[j];
      ASSERT_EQ(*result1_doc, *result2_doc);
    }
  };

  func(5, 20, "bool", std::make_shared<InvertIndexParams>(false), "bool=true",
       1);
  func(5, 20, "bool", std::make_shared<InvertIndexParams>(true), "bool =true",
       1);
  func(100, 20, "bool", std::make_shared<InvertIndexParams>(true),
       "bool = true", 10);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true), "int32 =1",
       1);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true), "int32 <1",
       1);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true),
       "int32 >= 1", 20);
  func(100, 20, "string", std::make_shared<InvertIndexParams>(true),
       "string = 'value_1'", 1);
  func(5, 20, "array_bool", std::make_shared<InvertIndexParams>(true),
       "array_bool contain_any (true)", 1);

  func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (1)", 1);
  func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (1,2)", 2);
  func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (0,1,2,3,4)", 5);
  func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (0,4)", 2);
  // func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
  //      "array_int32 contain_any ()", 0);

  func(10000, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (0)", 1);
  func(10000, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (9999)", 1);
  func(10000, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (10000)", 0);
  func(10000, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (-1)", 0);
}

TEST_F(CollectionTest, Feature_Query_WithoutVector_WithScalarIndex) {
  auto func = [&](int doc_count, int topk, std::string field,
                  IndexParams::Ptr index_params, std::string filter,
                  int expected_doc_count) {
    FileHelper::RemoveDirectory(col_path);
    // create with normal schema
    auto schema = TestHelper::CreateNormalSchema(false, "demo", index_params);
    auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count);

    ASSERT_NE(collection, nullptr);

    auto stats = collection->stats().value();
    std::cout << stats.to_string_formatted() << std::endl;

    // validate query result
    SearchQuery query;
    query.topk_ = topk;
    query.include_vector_ = true;
    query.filter_ = filter;

    auto result = collection->query(query);
    if (!result.has_value()) {
      std::cout << "err: " << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), expected_doc_count);
  };

  func(5, 20, "bool", std::make_shared<InvertIndexParams>(false), "bool=true",
       1);
  func(5, 20, "bool", std::make_shared<InvertIndexParams>(true), "bool =true",
       1);
  func(100, 20, "bool", std::make_shared<InvertIndexParams>(true),
       "bool = true", 10);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true), "int32 =1",
       1);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true), "int32 <1",
       1);
  func(100, 20, "int32", std::make_shared<InvertIndexParams>(true),
       "int32 >= 1", 20);
  func(5, 20, "array_bool", std::make_shared<InvertIndexParams>(true),
       "array_bool contain_any (true)", 1);
  func(5, 20, "array_int32", std::make_shared<InvertIndexParams>(true),
       "array_int32 contain_any (1)", 1);
}

// =============================================================================
// MultiQuery Tests
// =============================================================================

TEST_F(CollectionTest, Feature_MultiQuery_Validate) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  // Test 1: Empty queries should fail
  {
    MultiQuery mvq;
    mvq.topk = 10;
    mvq.rerank = reranker::RrfParams{60};
    auto result = collection->query(mvq);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
  }

  // Test 2: No reranker with multiple queries should fail
  {
    MultiQuery mvq;
    mvq.topk = 10;
    auto query_doc = TestHelper::CreateDoc(1, *schema);

    SubQuery vq1;
    vq1.num_candidates_ = 10;
    vq1.target_.field_name_ = "dense_fp32";
    auto vector = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vector.has_value());
    std::get<VectorClause>(vq1.target_.clause_)
        .query_vector_.assign((char *)vector.value().data(),
                              vector.value().size() * sizeof(float));
    mvq.queries.push_back(vq1);

    SubQuery vq2;
    vq2.num_candidates_ = 10;
    vq2.target_.field_name_ = "dense_fp16";
    auto vector2 = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vector2.has_value());
    std::get<VectorClause>(vq2.target_.clause_)
        .query_vector_.assign((char *)vector2.value().data(),
                              vector2.value().size() * sizeof(float));
    mvq.queries.push_back(vq2);

    auto result = collection->query(mvq);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
  }

  // Test 3: Invalid field name should fail
  {
    MultiQuery mvq;
    mvq.topk = 10;
    mvq.rerank = reranker::RrfParams{60};

    SubQuery vq1;
    vq1.num_candidates_ = 10;
    vq1.target_.field_name_ = "nonexistent_field";
    std::get<VectorClause>(vq1.target_.clause_)
        .query_vector_.assign(128 * sizeof(float), '\0');
    mvq.queries.push_back(vq1);

    SubQuery vq2;
    vq2.num_candidates_ = 10;
    vq2.target_.field_name_ = "dense_fp32";
    std::get<VectorClause>(vq2.target_.clause_)
        .query_vector_.assign(128 * sizeof(float), '\0');
    mvq.queries.push_back(vq2);

    auto result = collection->query(mvq);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
  }

  // Test 4: Duplicate field names should succeed (same field, different
  // vectors)
  {
    MultiQuery mvq;
    mvq.topk = 10;
    mvq.rerank = reranker::RrfParams{60};

    SubQuery vq1;
    vq1.num_candidates_ = 10;
    vq1.target_.field_name_ = "dense_fp32";
    std::get<VectorClause>(vq1.target_.clause_)
        .query_vector_.assign(128 * sizeof(float), '\0');
    mvq.queries.push_back(vq1);

    SubQuery vq2;
    vq2.num_candidates_ = 10;
    vq2.target_.field_name_ = "dense_fp32";
    std::get<VectorClause>(vq2.target_.clause_)
        .query_vector_.assign(128 * sizeof(float), '\0');
    mvq.queries.push_back(vq2);

    auto result = collection->query(mvq);
    ASSERT_TRUE(result.has_value());
  }
}

TEST_F(CollectionTest, Feature_MultiQuery_SingleFieldWithReranker) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  // Single query with reranker should fail (requires at least 2 sub-queries)
  auto query_doc = TestHelper::CreateDoc(1, *schema);

  MultiQuery mvq;
  mvq.topk = 10;
  mvq.rerank = reranker::RrfParams{60};

  SubQuery vq;
  vq.num_candidates_ = 10;
  vq.target_.field_name_ = "dense_fp32";
  auto vector = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector.has_value());
  std::get<VectorClause>(vq.target_.clause_)
      .query_vector_.assign((char *)vector.value().data(),
                            vector.value().size() * sizeof(float));
  mvq.queries.push_back(vq);

  auto result = collection->query(mvq);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(CollectionTest, Feature_MultiQuery_MultiFieldRRF) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);

  MultiQuery mvq;
  mvq.topk = 10;
  mvq.rerank = reranker::RrfParams{60};

  // Query dense_fp32 and dense_fp16 fields with different vectors
  auto vector1 = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector1.has_value());

  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "dense_fp32";
    std::get<VectorClause>(vq.target_.clause_)
        .query_vector_.assign((char *)vector1.value().data(),
                              vector1.value().size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  // Query sparse_fp32 field
  auto sparse =
      query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
          "sparse_fp32");
  ASSERT_TRUE(sparse.has_value());

  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "sparse_fp32";
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_indices_.assign((char *)sparse.value().first.data(),
                                sparse.value().first.size() * sizeof(uint32_t));
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_values_.assign((char *)sparse.value().second.data(),
                               sparse.value().second.size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  auto result = collection->query(mvq);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_GT(result.value().size(), 0u);
  EXPECT_LE(result.value().size(), 10u);

  // All results should have valid scores (RRF fused)
  for (const auto &doc : result.value()) {
    EXPECT_NE(doc->score(), 0.0f);
  }
}

TEST_F(CollectionTest, Feature_MultiQuery_MultiFieldWeighted) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);

  MultiQuery mvq;
  mvq.topk = 10;
  // Weights are positional, parallel to the sub-query order below
  // (dense_fp32 first, sparse_fp32 second).
  mvq.rerank = reranker::WeightedParams{{0.7, 0.3}};

  // Query dense_fp32 field
  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "dense_fp32";
    auto vector = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vector.has_value());
    std::get<VectorClause>(vq.target_.clause_)
        .query_vector_.assign((char *)vector.value().data(),
                              vector.value().size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  // Query sparse_fp32 field
  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "sparse_fp32";
    auto sparse =
        query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
            "sparse_fp32");
    ASSERT_TRUE(sparse.has_value());
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_indices_.assign((char *)sparse.value().first.data(),
                                sparse.value().first.size() * sizeof(uint32_t));
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_values_.assign((char *)sparse.value().second.data(),
                               sparse.value().second.size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  auto result = collection->query(mvq);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_GT(result.value().size(), 0u);
  EXPECT_LE(result.value().size(), 10u);
}

TEST_F(CollectionTest, Feature_MultiQuery_WithFilter) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);

  MultiQuery mvq;
  mvq.topk = 10;
  mvq.filter = "int32 > 50";
  mvq.rerank = reranker::RrfParams{60};

  SubQuery vq1;
  vq1.num_candidates_ = 10;
  vq1.target_.field_name_ = "dense_fp32";
  auto vector = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector.has_value());
  std::get<VectorClause>(vq1.target_.clause_)
      .query_vector_.assign((char *)vector.value().data(),
                            vector.value().size() * sizeof(float));
  mvq.queries.push_back(vq1);

  auto sparse =
      query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
          "sparse_fp32");
  ASSERT_TRUE(sparse.has_value());
  SubQuery vq2;
  vq2.num_candidates_ = 10;
  vq2.target_.field_name_ = "sparse_fp32";
  std::get<VectorClause>(vq2.target_.clause_)
      .sparse_indices_.assign((char *)sparse.value().first.data(),
                              sparse.value().first.size() * sizeof(uint32_t));
  std::get<VectorClause>(vq2.target_.clause_)
      .sparse_values_.assign((char *)sparse.value().second.data(),
                             sparse.value().second.size() * sizeof(float));
  mvq.queries.push_back(vq2);

  auto result = collection->query(mvq);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_GT(result.value().size(), 0u);
  EXPECT_LE(result.value().size(), 10u);
}

TEST_F(CollectionTest, Feature_MultiQuery_WithOutputFields) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);

  MultiQuery mvq;
  mvq.topk = 5;
  mvq.include_vector = false;
  mvq.output_fields = std::make_optional<std::vector<std::string>>(
      std::vector<std::string>{"int32", "string"});
  mvq.rerank = reranker::RrfParams{60};

  SubQuery vq1;
  vq1.num_candidates_ = 10;
  vq1.target_.field_name_ = "dense_fp32";
  auto vector = query_doc.get<std::vector<float>>("dense_fp32");
  ASSERT_TRUE(vector.has_value());
  std::get<VectorClause>(vq1.target_.clause_)
      .query_vector_.assign((char *)vector.value().data(),
                            vector.value().size() * sizeof(float));
  mvq.queries.push_back(vq1);

  auto sparse =
      query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
          "sparse_fp32");
  ASSERT_TRUE(sparse.has_value());
  SubQuery vq2;
  vq2.num_candidates_ = 10;
  vq2.target_.field_name_ = "sparse_fp32";
  std::get<VectorClause>(vq2.target_.clause_)
      .sparse_indices_.assign((char *)sparse.value().first.data(),
                              sparse.value().first.size() * sizeof(uint32_t));
  std::get<VectorClause>(vq2.target_.clause_)
      .sparse_values_.assign((char *)sparse.value().second.data(),
                             sparse.value().second.size() * sizeof(float));
  mvq.queries.push_back(vq2);

  auto result = collection->query(mvq);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_GT(result.value().size(), 0u);
  EXPECT_LE(result.value().size(), 5u);
}

TEST_F(CollectionTest, Feature_MultiQuery_CallbackReranker) {
  FileHelper::RemoveDirectory(col_path);

  int doc_count = 100;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, doc_count);
  ASSERT_NE(collection, nullptr);

  auto query_doc = TestHelper::CreateDoc(1, *schema);

  // Use a callback rerank strategy with a lambda that merges and sorts by
  // score.
  bool callback_invoked = false;
  auto callback_fn = [&callback_invoked](
                         const std::vector<DocPtrList> &query_results,
                         const std::vector<FieldSchema::Ptr> & /*fields*/,
                         int topn) -> DocPtrList {
    callback_invoked = true;
    DocPtrList all_docs;
    for (const auto &docs : query_results) {
      for (const auto &doc : docs) {
        all_docs.push_back(doc);
      }
    }
    std::sort(all_docs.begin(), all_docs.end(),
              [](const Doc::Ptr &a, const Doc::Ptr &b) {
                return a->score() > b->score();
              });
    if (static_cast<int>(all_docs.size()) > topn) {
      all_docs.resize(topn);
    }
    return all_docs;
  };

  MultiQuery mvq;
  mvq.topk = 10;
  mvq.rerank = reranker::CallbackParams{callback_fn};

  // Query dense_fp32 field
  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "dense_fp32";
    auto vector = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vector.has_value());
    std::get<VectorClause>(vq.target_.clause_)
        .query_vector_.assign((char *)vector.value().data(),
                              vector.value().size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  // Query sparse_fp32 field
  {
    SubQuery vq;
    vq.num_candidates_ = 10;
    vq.target_.field_name_ = "sparse_fp32";
    auto sparse =
        query_doc.get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
            "sparse_fp32");
    ASSERT_TRUE(sparse.has_value());
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_indices_.assign((char *)sparse.value().first.data(),
                                sparse.value().first.size() * sizeof(uint32_t));
    std::get<VectorClause>(vq.target_.clause_)
        .sparse_values_.assign((char *)sparse.value().second.data(),
                               sparse.value().second.size() * sizeof(float));
    mvq.queries.push_back(vq);
  }

  auto result = collection->query(mvq);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_TRUE(callback_invoked);
  EXPECT_GT(result.value().size(), 0u);
  EXPECT_LE(result.value().size(), 10u);

  // Verify results are sorted by score descending
  for (size_t i = 1; i < result.value().size(); ++i) {
    EXPECT_GE(result.value()[i - 1]->score(), result.value()[i]->score());
  }
}

TEST_F(CollectionTest, Feature_GroupByQuery) {}

TEST_F(CollectionTest, Feature_ColumnDDL_DuplicateNamesKeepData) {
  auto schema = make_schema();
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "other", DataType::INT32, true))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "embedding", DataType::VECTOR_FP32, 4, true))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(create(schema));
  std::vector<Doc> docs{make_doc("id", 42)};
  ASSERT_TRUE(docs[0].set<std::vector<float>>("embedding", {1, 2, 3, 4}));
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  const auto before = collection_->schema().value();
  for (const std::string name : {"other", "embedding"}) {
    SCOPED_TRACE(name);
    auto field = std::make_shared<FieldSchema>(name, DataType::INT32, true);
    auto status = collection_->add_column(field, "");
    EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.message().find("already exists"), std::string::npos);
    status = collection_->alter_column("value", name);
    EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.message().find("already exists"), std::string::npos);
    status = collection_->alter_column("value", "", field);
    EXPECT_EQ(status.code(), StatusCode::ALREADY_EXISTS);
    EXPECT_NE(status.message().find("already exists"), std::string::npos);
    EXPECT_EQ(collection_->schema().value(), before);
    ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(collection_->schema().value(), before);
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
}

TEST_F(CollectionTest, Feature_ColumnDDL_ReservedNamesKeepData) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("id", 42)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  const auto before = collection_->schema().value();
  const std::string name = "_zvec_uid_";
  auto status = collection_->add_column(
      std::make_shared<FieldSchema>(name, DataType::INT32, true), "");
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("is reserved"), std::string::npos);
  status = collection_->alter_column("value", name);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("is reserved"), std::string::npos);
  status = collection_->alter_column(
      "value", "", std::make_shared<FieldSchema>(name, DataType::INT32));
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("is reserved"), std::string::npos);
  EXPECT_EQ(collection_->schema().value(), before);
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(collection_->schema().value(), before);
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
}

TEST_F(CollectionTest, Feature_ColumnDDL_FieldCountLimits) {
  CollectionSchema schema("x");
  for (uint32_t i = 0; i < kMaxScalarFieldSize; ++i) {
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "f" + std::to_string(i), DataType::INT32, true))
                    .ok());
  }
  ASSERT_NO_FATAL_FAILURE(create(schema));
  auto status = collection_->add_column(
      std::make_shared<FieldSchema>("excess", DataType::INT32, true), "");
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("1024 scalar fields"), std::string::npos);
  EXPECT_EQ(collection_->schema().value(), schema);
  EXPECT_FALSE(collection_->schema().value().has_field("excess"));
  status = collection_->destroy();
  ASSERT_TRUE(status.ok()) << status.message();
  collection_.reset();

  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("id", 42)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  status = collection_->drop_column("value");
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_NE(status.message().find("last field"), std::string::npos);
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(collection_->schema().value().has_field("value"));
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
}

TEST_F(CollectionTest, Feature_ColumnDDL_CopiesCallerSchema) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> initial{make_doc("original", 1)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(initial), 1));
  auto added = std::make_shared<FieldSchema>("extra", DataType::INT32, true);
  auto status = collection_->add_column(added, "");
  ASSERT_TRUE(status.ok()) << status.message();
  added->set_name("bad name");
  added->set_data_type(DataType::STRING);
  added->set_nullable(false);

  auto current = collection_->schema().value();
  ASSERT_TRUE(current.has_field("extra"));
  EXPECT_EQ(current.get_field("extra")->data_type(), DataType::INT32);
  EXPECT_TRUE(current.get_field("extra")->nullable());
  EXPECT_FALSE(current.has_field("bad name"));
  Doc doc = make_doc("new", 2);
  ASSERT_TRUE(doc.set<int32_t>("extra", 7));
  std::vector<Doc> docs{doc};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));

  auto altered = std::make_shared<FieldSchema>("extra", DataType::INT64, true);
  status = collection_->alter_column("extra", "", altered);
  ASSERT_TRUE(status.ok()) << status.message();
  altered->set_name("another bad name");
  altered->set_data_type(DataType::STRING);
  current = collection_->schema().value();
  ASSERT_TRUE(current.has_field("extra"));
  EXPECT_EQ(current.get_field("extra")->data_type(), DataType::INT64);
  EXPECT_FALSE(current.has_field("another bad name"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("original", 1));
  ASSERT_NO_FATAL_FAILURE(expect_value("new", 2));
  auto fetched = collection_->fetch({"new"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(fetched.value().at("new"), nullptr);
  EXPECT_EQ(fetched.value().at("new")->get<int64_t>("extra"), 7);
}

TEST_F(CollectionTest, Feature_AddColumn_General) {
  auto func = [&](bool enable_mmap) {
    FileHelper::RemoveDirectory(col_path);
    // create collection
    int doc_count = 1000;
    auto schema = TestHelper::CreateNormalSchema();
    auto options = CollectionOptions{false, enable_mmap, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    auto field_schema =
        std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
    auto s = collection->add_column(field_schema, "int32", AddColumnOptions());
    if (!s.ok()) {
      std::cout << "status: " << s.message() << std::endl;
      ASSERT_TRUE(false);
    }
    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32"));

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);

    auto check_doc = [&](int doc_count) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, new_schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc(doc_count);

    // validate query result
    for (int i = 1; i < 2; i++) {
      SearchQuery query;
      query.topk_ = 10;
      query.include_vector_ = true;

      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));

      auto fields_name = new_schema.all_field_names();
      for (int j = 0; j < std::min(query.topk_, doc_count); j++) {
        auto result_doc = result.value()[j];
        auto doc_fields_names = result_doc->field_names();
        ASSERT_TRUE(vectors_equal_when_sorted(fields_name, doc_fields_names));
      }
    }
    check_doc(doc_count);

    // validate query result
    for (int i = 1; i < 2; i++) {
      SearchQuery query;
      query.topk_ = 10;
      query.include_vector_ = true;

      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));

      auto fields_name = new_schema.all_field_names();
      for (int j = 0; j < std::min(query.topk_, doc_count); j++) {
        auto result_doc = result.value()[j];
        auto doc_fields_names = result_doc->field_names();
        ASSERT_TRUE(vectors_equal_when_sorted(fields_name, doc_fields_names));
      }
    }
  };
  func(true);
  func(false);
}

TEST_F(CollectionTest, Feature_AddColumn_CornerCase) {
  int doc_count = 1000;
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  {
    // create collection
    auto schema = TestHelper::CreateNormalSchema();
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
  }

  {
    // open collection and add invalid column
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto s = collection->add_column(nullptr, "int32", AddColumnOptions());
    ASSERT_FALSE(s.ok());

    s = collection->add_column(nullptr, "", AddColumnOptions());
    ASSERT_FALSE(s.ok());

    auto field_schema =
        std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
    s = collection->add_column(field_schema, "non_exist_field",
                               AddColumnOptions());
    ASSERT_FALSE(s.ok());
  }

  {
    // open collection and add one column
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto field_schema =
        std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
    auto s = collection->add_column(field_schema, "int32", AddColumnOptions());
    if (!s.ok()) {
      std::cout << "status: " << s.message() << std::endl;
      ASSERT_TRUE(false);
    }
    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32"));
  }

  {
    // open collection and insert more doc
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();
    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32"));

    for (int i = doc_count; i < doc_count * 2; i++) {
      auto doc = TestHelper::CreateDoc(i, new_schema);
      std::vector<Doc> docs = {doc};
      auto res = collection->insert(docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());
    }
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);

    auto check_doc = [&](int doc_count) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, new_schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc(doc_count * 2);
  }

  {
    // open collection and add one more column
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto field_schema =
        std::make_shared<FieldSchema>("add_int32_dup", DataType::INT32, false);
    auto s =
        collection->add_column(field_schema, "add_int32", AddColumnOptions());
    if (!s.ok()) {
      std::cout << "status: " << s.message() << std::endl;
      ASSERT_TRUE(false);
    }
    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32_dup"));
  }
}

TEST_F(CollectionTest, Feature_DropColumn_General) {
  // create collection
  int doc_count = 1000;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_TRUE(collection->flush().ok());
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);

  auto s = collection->drop_column("int32");
  if (!s.ok()) {
    std::cout << "status: " << s.message() << std::endl;
    ASSERT_TRUE(false);
  }
  auto new_schema = collection->schema().value();
  ASSERT_TRUE(!new_schema.has_field("int32"));
}

TEST_F(CollectionTest, Feature_AlterColumn_InvalidNameKeepsData) {
  ASSERT_NO_FATAL_FAILURE(create(make_schema()));
  std::vector<Doc> docs{make_doc("id", 42)};
  ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(docs), 1));
  const auto before = collection_->schema().value();
  for (const auto &name : std::vector<std::string>{
           "user name", "../value", u8"字段", std::string(65, 'f')}) {
    SCOPED_TRACE(name);
    auto status = collection_->alter_column("value", name);
    ASSERT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.message().find("Invalid schema:"), 0u);
    EXPECT_EQ(status.message().find("offset"), std::string::npos);
    EXPECT_EQ(collection_->schema().value(), before);
    ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(collection_->schema().value(), before);
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42));

  const std::string renamed(64, 'r');
  auto status = collection_->alter_column("value", renamed);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_FALSE(collection_->schema().value().has_field("value"));
  EXPECT_TRUE(collection_->schema().value().has_field(renamed));
  ASSERT_NO_FATAL_FAILURE(expect_value("id", 42, renamed));
}

TEST_F(CollectionTest, Feature_AlterColumn_General) {
  // create collection
  int doc_count = 1000;
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_TRUE(collection->flush().ok());
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);

  auto field_schema =
      std::make_shared<FieldSchema>("int32", DataType::INT64, false);
  auto s = collection->alter_column("int32", "int32", field_schema,
                                    AlterColumnOptions());
  ASSERT_FALSE(s.ok());

  s = collection->alter_column("int32", "", field_schema, AlterColumnOptions());
  ASSERT_TRUE(s.ok());

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("int32"));
  ASSERT_TRUE(new_schema.get_field("int32")->data_type() == DataType::INT64);

  s = collection->alter_column("int32", "rename_in32", nullptr,
                               AlterColumnOptions());
  ASSERT_TRUE(s.ok());
  new_schema = collection->schema().value();
  ASSERT_FALSE(new_schema.has_field("int32"));
  ASSERT_TRUE(new_schema.has_field("rename_in32"));
  ASSERT_TRUE(new_schema.get_field("rename_in32")->data_type() ==
              DataType::INT64);

  // validate query result
  for (int i = 1; i < 2; i++) {
    SearchQuery query;
    query.topk_ = 10;
    query.include_vector_ = true;

    auto result = collection->query(query);
    if (!result.has_value()) {
      std::cout << "err: " << result.error().message() << std::endl;
    }
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));

    auto fields_name = new_schema.all_field_names();
    for (int j = 0; j < std::min(query.topk_, doc_count); j++) {
      auto result_doc = result.value()[j];
      auto doc_fields_names = result_doc->field_names();
      ASSERT_TRUE(vectors_equal_when_sorted(fields_name, doc_fields_names));
    }
  }
}

TEST_F(CollectionTest, Feature_AlterColumn_CornerCase) {
  int doc_count = 1000;
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  {
    // create collection
    auto schema = TestHelper::CreateNormalSchema();
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
  }

  {
    // open collection and alter column
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto field_schema =
        std::make_shared<FieldSchema>("int32_to_int64", DataType::INT64, false);
    auto s = collection->alter_column("int32", "", field_schema,
                                      AlterColumnOptions());
    ASSERT_TRUE(s.ok());

    auto new_schema = collection->schema().value();
    ASSERT_FALSE(new_schema.has_field("int32"));
    ASSERT_TRUE(new_schema.has_field("int32_to_int64"));
    ASSERT_TRUE(new_schema.get_field("int32_to_int64")->data_type() ==
                DataType::INT64);
  }

  {
    // open collection and insert more doc
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto new_schema = collection->schema().value();

    for (int i = doc_count; i < doc_count * 2; i++) {
      auto doc = TestHelper::CreateDoc(i, new_schema);
      std::vector<Doc> docs = {doc};
      auto res = collection->insert(docs);
      ASSERT_TRUE(res.has_value());
      ASSERT_TRUE(res.value()[0].ok());
    }
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count * 2);

    auto check_doc = [&](int doc_count) {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, new_schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc(doc_count * 2);

    // validate query result
    for (int i = 1; i < 2; i++) {
      SearchQuery query;
      query.topk_ = 10;
      query.include_vector_ = true;

      auto result = collection->query(query);
      if (!result.has_value()) {
        std::cout << "err: " << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), std::min(query.topk_, doc_count));

      auto fields_name = new_schema.all_field_names();
      for (int j = 0; j < std::min(query.topk_, doc_count); j++) {
        auto result_doc = result.value()[j];
        auto doc_fields_names = result_doc->field_names();
        ASSERT_TRUE(vectors_equal_when_sorted(fields_name, doc_fields_names));
      }
    }
  }
}

TEST_F(CollectionTest, Feature_AddNullableColumn_MultiSegment) {
  int docs_per_segment = 1000;
  int num_segments = 3;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  for (int seg = 1; seg < num_segments; seg++) {
    auto s = TestHelper::CollectionInsertDoc(collection, seg * docs_per_segment,
                                             (seg + 1) * docs_per_segment);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());
  }

  int total_docs = docs_per_segment * num_segments;
  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Reopen to ensure segments are persisted
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  // Add nullable columns without expression — this used to crash on
  // multi-segment collections
  std::vector<std::pair<std::string, DataType>> nullable_types = {
      {"add_int32_null", DataType::INT32},
      {"add_int64_null", DataType::INT64},
      {"add_float_null", DataType::FLOAT},
      {"add_double_null", DataType::DOUBLE},
  };
  for (auto &[col_name, data_type] : nullable_types) {
    auto field_schema =
        std::make_shared<FieldSchema>(col_name, data_type, true);
    auto s = collection->add_column(field_schema, "", AddColumnOptions());
    ASSERT_TRUE(s.ok()) << "Failed to add nullable column " << col_name << ": "
                        << s.message();
  }

  auto new_schema = collection->schema().value();
  for (auto &[col_name, _] : nullable_types) {
    ASSERT_TRUE(new_schema.has_field(col_name));
  }

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Verify all docs are fetchable and new columns have null values
  for (int i = 0; i < total_docs; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, new_schema);
    auto fetch_result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetch_result.has_value());
    ASSERT_EQ(fetch_result.value().size(), 1);
    ASSERT_EQ(fetch_result.value().count(expect_doc.pk()), 1);
    auto doc = fetch_result.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
  }

  // Insert more docs after adding columns and verify
  auto s = TestHelper::CollectionInsertDoc(collection, total_docs,
                                           total_docs + docs_per_segment);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs + docs_per_segment);
}

TEST_F(CollectionTest, Feature_AddColumn_MultiSegment_MixedOps) {
  int docs_per_segment = 1000;
  int num_segments = 3;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  for (int seg = 1; seg < num_segments; seg++) {
    auto s = TestHelper::CollectionInsertDoc(collection, seg * docs_per_segment,
                                             (seg + 1) * docs_per_segment);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());
  }

  int total_docs = docs_per_segment * num_segments;

  // Reopen
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  // 1) Add column with expression on multi-segment collection
  auto expr_field =
      std::make_shared<FieldSchema>("expr_col", DataType::INT32, false);
  auto s = collection->add_column(expr_field, "int32 + 1", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "AddColumn with expression failed: " << s.message();

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // 2) Add nullable column without expression after expression-based column
  auto null_field =
      std::make_shared<FieldSchema>("null_col", DataType::INT64, true);
  s = collection->add_column(null_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "AddColumn nullable failed: " << s.message();

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // 3) Drop the expression-based column, then add another nullable column
  s = collection->drop_column("expr_col");
  ASSERT_TRUE(s.ok()) << "DropColumn failed: " << s.message();

  auto null_field2 =
      std::make_shared<FieldSchema>("null_col2", DataType::FLOAT, true);
  s = collection->add_column(null_field2, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "AddColumn nullable after drop failed: "
                      << s.message();

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // 4) Verify schema correctness
  auto new_schema = collection->schema().value();
  ASSERT_FALSE(new_schema.has_field("expr_col"));
  ASSERT_TRUE(new_schema.has_field("null_col"));
  ASSERT_TRUE(new_schema.has_field("null_col2"));

  // 5) Verify all docs are still fetchable
  for (int i = 0; i < total_docs; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, new_schema);
    auto fetch_result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetch_result.has_value());
    ASSERT_EQ(fetch_result.value().size(), 1);
  }
}

TEST_F(CollectionTest, Feature_AlterColumn_MultiSegment) {
  int docs_per_segment = 1000;
  int num_segments = 3;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  for (int seg = 1; seg < num_segments; seg++) {
    auto s = TestHelper::CollectionInsertDoc(collection, seg * docs_per_segment,
                                             (seg + 1) * docs_per_segment);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());
  }

  int total_docs = docs_per_segment * num_segments;

  // Reopen
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  // Alter type: int32 -> int64
  auto altered_field =
      std::make_shared<FieldSchema>("int32", DataType::INT64, false);
  auto s = collection->alter_column("int32", "", altered_field,
                                    AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "alter column type failed: " << s.message();

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.get_field("int32")->data_type() == DataType::INT64);

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Rename column
  s = collection->alter_column("uint32", "renamed_uint32", nullptr,
                               AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "alter column rename failed: " << s.message();

  new_schema = collection->schema().value();
  ASSERT_FALSE(new_schema.has_field("uint32"));
  ASSERT_TRUE(new_schema.has_field("renamed_uint32"));

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Verify all docs are fetchable
  for (int i = 0; i < total_docs; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, new_schema);
    auto fetch_result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetch_result.has_value());
    ASSERT_EQ(fetch_result.value().size(), 1);
  }
}

TEST_F(CollectionTest, Feature_DropColumn_MultiSegment) {
  int docs_per_segment = 1000;
  int num_segments = 3;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  for (int seg = 1; seg < num_segments; seg++) {
    auto s = TestHelper::CollectionInsertDoc(collection, seg * docs_per_segment,
                                             (seg + 1) * docs_per_segment);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());
  }

  int total_docs = docs_per_segment * num_segments;

  // Reopen
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  // Drop multiple columns
  std::vector<std::string> to_drop = {"int32", "uint32", "float"};
  for (auto &col_name : to_drop) {
    auto s = collection->drop_column(col_name);
    ASSERT_TRUE(s.ok()) << "drop column " << col_name
                        << " failed: " << s.message();
  }

  auto new_schema = collection->schema().value();
  for (auto &col_name : to_drop) {
    ASSERT_FALSE(new_schema.has_field(col_name));
  }
  ASSERT_TRUE(new_schema.has_field("int64"));
  ASSERT_TRUE(new_schema.has_field("double"));

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Insert more docs after dropping columns
  auto s = TestHelper::CollectionInsertDoc(collection, total_docs,
                                           total_docs + docs_per_segment);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs + docs_per_segment);
}

TEST_F(CollectionTest, Feature_AddNullableColumn_ReopenVerifyNull) {
  int docs_per_segment = 1000;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  // Add another segment
  auto s = TestHelper::CollectionInsertDoc(collection, docs_per_segment,
                                           docs_per_segment * 2);
  ASSERT_TRUE(s.ok());
  ASSERT_TRUE(collection->flush().ok());

  int total_docs = docs_per_segment * 2;

  // Add nullable column
  auto nullable_field =
      std::make_shared<FieldSchema>("null_col", DataType::INT64, true);
  s = collection->add_column(nullable_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "add nullable column failed: " << s.message();

  // Close and reopen
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("null_col"));

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Verify docs are fetchable after reopen
  for (int i = 0; i < total_docs; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, new_schema);
    auto fetch_result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetch_result.has_value());
    ASSERT_EQ(fetch_result.value().size(), 1);
  }

  // Insert new docs with value for the added column and verify
  s = TestHelper::CollectionInsertDoc(collection, total_docs,
                                      total_docs + docs_per_segment);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs + docs_per_segment);
}

TEST_F(CollectionTest, Feature_AddColumn_WithUnflushedData) {
  int doc_count = 1000;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      doc_count);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  // Create collection with flushed data (segment 1)
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_TRUE(collection->flush().ok());

  // Insert more unflushed data (in writing segment)
  auto s =
      TestHelper::CollectionInsertDoc(collection, doc_count, doc_count + 500);
  ASSERT_TRUE(s.ok());

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count + 500);

  // AddColumn while writing segment has unflushed data
  auto field_schema =
      std::make_shared<FieldSchema>("new_col", DataType::INT32, false);
  s = collection->add_column(field_schema, "int32 + 1", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "AddColumn with unflushed data failed: "
                      << s.message();

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("new_col"));

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count + 500);

  // Add nullable column while writing segment has unflushed data
  auto nullable_field =
      std::make_shared<FieldSchema>("null_unflushed", DataType::INT64, true);
  s = collection->add_column(nullable_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "AddColumn nullable with unflushed data failed: "
                      << s.message();

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count + 500);

  // Insert after add column and flush
  s = TestHelper::CollectionInsertDoc(collection, doc_count + 500,
                                      doc_count + 1000);
  ASSERT_TRUE(s.ok());
  ASSERT_TRUE(collection->flush().ok());

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count + 1000);
}

TEST_F(CollectionTest, Feature_AddColumn_WithDeleteOnlyWritingSegment) {
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, 10, false);

  auto setup_field =
      std::make_shared<FieldSchema>("setup_col", DataType::INT32, true);
  auto s = collection->add_column(setup_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << s.message();

  auto deleted_pk = TestHelper::MakePK(0);
  auto delete_result = collection->delete_({deleted_pk});
  ASSERT_TRUE(delete_result.has_value()) << delete_result.error().message();
  ASSERT_TRUE(delete_result.value()[0].ok());
  auto fetch_result = collection->fetch({deleted_pk});
  ASSERT_TRUE(fetch_result.has_value()) << fetch_result.error().message();
  ASSERT_EQ(fetch_result.value()[deleted_pk], nullptr);
  ASSERT_EQ(collection->stats().value().doc_count, 9u);

  auto trigger_field =
      std::make_shared<FieldSchema>("trigger_col", DataType::INT64, true);
  s = collection->add_column(trigger_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << s.message();

  collection.reset();
  auto open_result = Collection::Open(col_path, options);
  ASSERT_TRUE(open_result.has_value()) << open_result.error().message();
  collection = open_result.value();

  fetch_result = collection->fetch({deleted_pk});
  ASSERT_TRUE(fetch_result.has_value()) << fetch_result.error().message();
  ASSERT_EQ(fetch_result.value()[deleted_pk], nullptr);
  ASSERT_EQ(collection->stats().value().doc_count, 9u);
}

TEST_F(CollectionTest, Feature_ColumnDDL_ChainedOps_MultiSegment) {
  int docs_per_segment = 1000;
  int num_segments = 3;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      docs_per_segment);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, docs_per_segment, false);
  ASSERT_TRUE(collection->flush().ok());

  for (int seg = 1; seg < num_segments; seg++) {
    auto s = TestHelper::CollectionInsertDoc(collection, seg * docs_per_segment,
                                             (seg + 1) * docs_per_segment);
    ASSERT_TRUE(s.ok());
    ASSERT_TRUE(collection->flush().ok());
  }

  int total_docs = docs_per_segment * num_segments;

  // Reopen
  collection.reset();
  auto result = Collection::Open(col_path, options);
  ASSERT_TRUE(result.has_value());
  collection = result.value();

  // Chain 1: add nullable -> alter type -> drop -> add again
  auto field_v1 =
      std::make_shared<FieldSchema>("chain_col", DataType::INT32, true);
  auto s = collection->add_column(field_v1, "", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "chain add v1 failed: " << s.message();

  auto field_v2 =
      std::make_shared<FieldSchema>("chain_col", DataType::INT64, true);
  s = collection->alter_column("chain_col", "", field_v2, AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "chain alter failed: " << s.message();

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.get_field("chain_col")->data_type() ==
              DataType::INT64);

  s = collection->drop_column("chain_col");
  ASSERT_TRUE(s.ok()) << "chain drop failed: " << s.message();

  new_schema = collection->schema().value();
  ASSERT_FALSE(new_schema.has_field("chain_col"));

  auto field_v3 =
      std::make_shared<FieldSchema>("chain_col", DataType::FLOAT, false);
  s = collection->add_column(field_v3, "float + 1.0", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "chain re-add failed: " << s.message();

  new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("chain_col"));
  ASSERT_TRUE(new_schema.get_field("chain_col")->data_type() ==
              DataType::FLOAT);

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Chain 2: add with expr -> rename -> drop
  auto expr_field =
      std::make_shared<FieldSchema>("chain2_col", DataType::DOUBLE, false);
  s = collection->add_column(expr_field, "double", AddColumnOptions());
  ASSERT_TRUE(s.ok()) << "chain2 add failed: " << s.message();

  s = collection->alter_column("chain2_col", "chain2_renamed", nullptr,
                               AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "chain2 rename failed: " << s.message();

  new_schema = collection->schema().value();
  ASSERT_FALSE(new_schema.has_field("chain2_col"));
  ASSERT_TRUE(new_schema.has_field("chain2_renamed"));

  s = collection->drop_column("chain2_renamed");
  ASSERT_TRUE(s.ok()) << "chain2 drop failed: " << s.message();

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs);

  // Verify all docs still fetchable after all chained operations
  for (int i = 0; i < total_docs; i++) {
    new_schema = collection->schema().value();
    auto expect_doc = TestHelper::CreateDoc(i, new_schema);
    auto fetch_result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(fetch_result.has_value());
    ASSERT_EQ(fetch_result.value().size(), 1);
  }

  // Insert more docs after all operations
  s = TestHelper::CollectionInsertDoc(collection, total_docs,
                                      total_docs + docs_per_segment);
  ASSERT_TRUE(s.ok());
  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, total_docs + docs_per_segment);
}

TEST_F(CollectionTest, Feature_AlterColumn_NullableValidation) {
  int doc_count = 1000;
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      doc_count);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_TRUE(collection->flush().ok());

  // Add a nullable column
  auto nullable_field =
      std::make_shared<FieldSchema>("nullable_col", DataType::INT32, true);
  auto s = collection->add_column(nullable_field, "", AddColumnOptions());
  ASSERT_TRUE(s.ok());

  // Attempt to alter nullable column to non-nullable — should fail
  auto non_nullable_field =
      std::make_shared<FieldSchema>("nullable_col", DataType::INT32, false);
  s = collection->alter_column("nullable_col", "", non_nullable_field,
                               AlterColumnOptions());
  ASSERT_FALSE(s.ok()) << "should reject nullable->non-nullable alter";

  // Alter non-nullable to nullable — should succeed
  auto to_nullable =
      std::make_shared<FieldSchema>("int32", DataType::INT32, true);
  s = collection->alter_column("int32", "", to_nullable, AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "non-nullable->nullable alter failed: " << s.message();

  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.get_field("int32")->nullable());

  // Alter type and nullable at the same time
  auto type_and_nullable =
      std::make_shared<FieldSchema>("uint32", DataType::INT64, true);
  s = collection->alter_column("uint32", "", type_and_nullable,
                               AlterColumnOptions());
  ASSERT_TRUE(s.ok()) << "alter type+nullable failed: " << s.message();

  new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.get_field("uint32")->data_type() == DataType::INT64);
  ASSERT_TRUE(new_schema.get_field("uint32")->nullable());

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, doc_count);
}

TEST_F(CollectionTest, Feature_Column_MixOperation) {
  int max_doc_per_count = 1000;
  // create empty collection
  auto schema = TestHelper::CreateNormalSchema(
      false, "demo", nullptr, std::make_shared<HnswIndexParams>(MetricType::IP),
      max_doc_per_count);
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};

  // create seg1
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, max_doc_per_count, false);

  // create seg2
  auto s = TestHelper::CollectionInsertDoc(collection, max_doc_per_count,
                                           max_doc_per_count * 3 / 2);

  // add column
  auto field_schema =
      std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
  s = collection->add_column(field_schema, "int32", AddColumnOptions());
  if (!s.ok()) {
    std::cout << "status: " << s.message() << std::endl;
    ASSERT_TRUE(false);
  }
  auto new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("add_int32"));

  auto stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);

  // drop column
  s = collection->drop_column("uint32");
  if (!s.ok()) {
    std::cout << "status: " << s.message() << std::endl;
    ASSERT_TRUE(false);
  }
  new_schema = collection->schema().value();
  ASSERT_TRUE(!new_schema.has_field("uint32"));

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);

  // alter column
  s = collection->alter_column("int32", "rename_int32", nullptr,
                               AlterColumnOptions());
  if (!s.ok()) {
    std::cout << "status: " << s.message() << std::endl;
    ASSERT_TRUE(false);
  }
  new_schema = collection->schema().value();
  ASSERT_TRUE(new_schema.has_field("rename_int32"));

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 3 / 2);

  // create seg3
  s = TestHelper::CollectionInsertDoc(collection, max_doc_per_count * 3 / 2,
                                      max_doc_per_count * 5 / 2);

  stats = collection->stats().value();
  ASSERT_EQ(stats.doc_count, max_doc_per_count * 5 / 2);

  // drop column
  s = collection->drop_column("rename_int32");
  if (!s.ok()) {
    std::cout << "status: " << s.message() << std::endl;
    ASSERT_TRUE(false);
  }
  new_schema = collection->schema().value();
  ASSERT_TRUE(!new_schema.has_field("rename_int32"));


  auto check_doc = [&](int doc_count) {
    for (int i = 0; i < doc_count; i++) {
      auto expect_doc = TestHelper::CreateDoc(i, new_schema);
      auto result = collection->fetch({expect_doc.pk()});
      ASSERT_TRUE(result.has_value());
      ASSERT_EQ(result.value().size(), 1);
      ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
      auto doc = result.value()[expect_doc.pk()];
      ASSERT_NE(doc, nullptr);
      if (*doc != expect_doc) {
        std::cout << "       doc:" << doc->to_detail_string() << std::endl;
        std::cout << "expect_doc:" << expect_doc.to_detail_string()
                  << std::endl;
      }
      ASSERT_EQ(*doc, expect_doc);
    }
  };

  check_doc(max_doc_per_count * 5 / 2);
}

TEST_F(CollectionTest, Feature_Column_MixOperation_Empty) {
  int doc_count = 0;
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  {
    // create empty collection
    auto schema = TestHelper::CreateNormalSchema();
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    ASSERT_TRUE(collection->flush().ok());

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
  }

  {
    // open collection and do mix operation
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    // add column
    auto field_schema =
        std::make_shared<FieldSchema>("add_int32", DataType::INT32, false);
    auto s = collection->add_column(field_schema, "int32", AddColumnOptions());
    ASSERT_TRUE(s.ok());

    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32"));

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
  }

  {
    // open collection and do mix operation
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("add_int32"));

    // alter column
    auto s = collection->alter_column("add_int32", "rename_int32", nullptr,
                                      AlterColumnOptions());
    ASSERT_TRUE(s.ok());

    new_schema = collection->schema().value();
    ASSERT_FALSE(new_schema.has_field("add_int32"));
    ASSERT_TRUE(new_schema.has_field("rename_int32"));

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
  }

  {
    // open collection and do mix operation
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    auto new_schema = collection->schema().value();
    ASSERT_TRUE(new_schema.has_field("rename_int32"));

    // drop column
    auto s = collection->drop_column("rename_int32");
    ASSERT_TRUE(s.ok());
    new_schema = collection->schema().value();
    ASSERT_FALSE(new_schema.has_field("rename_int32"));

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, 0);
  }
}

#if RABITQ_SUPPORTED
TEST_F(CollectionTest, Feature_Optimize_HNSW_RABITQ) {
  auto func = [](MetricType metric_type, int concurrency) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    // create simple schema with only FP32 dense vector for HNSW_RABITQ
    auto schema = std::make_shared<CollectionSchema>("demo");
    schema->set_max_doc_count_per_segment(MAX_DOC_COUNT_PER_SEGMENT);

    auto hnsw_rabitq_params = std::make_shared<HnswRabitqIndexParams>(
        metric_type, 7, 256, 16, 200, 0);
    schema->add_field(std::make_shared<FieldSchema>(
        "dense_fp32", DataType::VECTOR_FP32, 128, false, hnsw_rabitq_params));

    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    auto s = collection->optimize(OptimizeOptions{concurrency});
    if (!s.ok()) {
      std::cout << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    check_doc();
    std::cout << "check success 2" << std::endl;

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc();
    std::cout << "check success 3" << std::endl;
  };

  func(MetricType::L2, 0);
  func(MetricType::L2, 4);
  func(MetricType::IP, 0);
  func(MetricType::IP, 4);
  // TODO: cosine dense not match, may be accuracy issue
  // func(MetricType::COSINE, 0);
  // func(MetricType::COSINE, 4);
}
#endif

#if RABITQ_SUPPORTED
TEST_F(CollectionTest, Feature_Optimize_IVF_RABITQ) {
  auto func = [](MetricType metric_type, int concurrency) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 1000;

    // create simple schema with only FP32 dense vector for IVF_RABITQ
    auto schema = std::make_shared<CollectionSchema>("demo");
    schema->set_max_doc_count_per_segment(MAX_DOC_COUNT_PER_SEGMENT);

    auto ivf_rabitq_params =
        std::make_shared<IvfRabitqIndexParams>(metric_type, 32, 7, 0);
    schema->add_field(std::make_shared<FieldSchema>(
        "dense_fp32", DataType::VECTOR_FP32, 128, false, ivf_rabitq_params));

    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (metric_type != MetricType::COSINE) {
          ASSERT_EQ(*doc, expect_doc)
              << "doc: " << doc->to_detail_string()
              << "\nexpect_doc: " << expect_doc.to_detail_string();
        }
      }
    };

    auto check_query_with_vector = [&]() {
      auto query_doc = TestHelper::CreateDoc(1, *schema);
      auto query_vector = query_doc.get<std::vector<float>>("dense_fp32");
      ASSERT_TRUE(query_vector.has_value());

      SearchQuery query;
      query.topk_ = 10;
      query.include_vector_ = true;
      query.target_.field_name_ = "dense_fp32";
      query.target_.set_vector(
          std::string(reinterpret_cast<const char *>(query_vector->data()),
                      query_vector->size() * sizeof(float)));

      auto result = collection->query(query);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(10, result->size());
      for (const auto &doc : result.value()) {
        ASSERT_TRUE(doc->has("dense_fp32"));
        auto actual_vector = doc->get<std::vector<float>>("dense_fp32");
        ASSERT_TRUE(actual_vector.has_value());
        if (metric_type != MetricType::COSINE) {
          auto expected_doc = TestHelper::CreateDoc(
              TestHelper::ExtractDocId(doc->pk()), *schema);
          auto expected_vector =
              expected_doc.get<std::vector<float>>("dense_fp32");
          ASSERT_TRUE(expected_vector.has_value());
          EXPECT_EQ(expected_vector.value(), actual_vector.value());
        }
      }
    };

    check_doc();

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    auto s = collection->optimize(OptimizeOptions{concurrency});
    ASSERT_TRUE(s.ok()) << s.message();

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    check_doc();
    check_query_with_vector();

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    check_doc();
    check_query_with_vector();
  };

  func(MetricType::L2, 0);
  func(MetricType::L2, 4);
  func(MetricType::IP, 0);
  func(MetricType::IP, 4);
  func(MetricType::COSINE, 0);
  func(MetricType::COSINE, 4);
}
#endif

#if DISKANN_SUPPORTED && DISKANN_STRESS_TESTS
TEST_F(CollectionTest, Feature_Optimize_DiskAnn) {
  auto func = [](MetricType metric_type, int concurrency) {
    FileHelper::RemoveDirectory(col_path);

    int doc_count = 10000;

    auto schema = std::make_shared<CollectionSchema>("diskann_demo");
    schema->set_max_doc_count_per_segment(MAX_DOC_COUNT_PER_SEGMENT);

    auto diskann_params = std::make_shared<DiskAnnIndexParams>(metric_type);
    schema->add_field(std::make_shared<FieldSchema>(
        "dense_fp32", DataType::VECTOR_FP32, 128, false, diskann_params));

    auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
    auto collection = TestHelper::CreateCollectionWithDoc(
        col_path, *schema, options, 0, doc_count, false);

    auto check_doc = [&]() {
      for (int i = 0; i < doc_count; i++) {
        auto expect_doc = TestHelper::CreateDoc(i, *schema);
        auto result = collection->fetch({expect_doc.pk()});
        ASSERT_TRUE(result.has_value());
        ASSERT_EQ(result.value().size(), 1);
        ASSERT_EQ(result.value().count(expect_doc.pk()), 1);
        auto doc = result.value()[expect_doc.pk()];
        ASSERT_NE(doc, nullptr);
        if (*doc != expect_doc) {
          std::cout << "       doc:" << doc->to_detail_string() << std::endl;
          std::cout << "expect_doc:" << expect_doc.to_detail_string()
                    << std::endl;
        }
        ASSERT_EQ(*doc, expect_doc);
      }
    };

    check_doc();
    std::cout << "check success 1" << std::endl;

    ASSERT_TRUE(collection->flush().ok());
    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 0);

    auto s = collection->optimize(OptimizeOptions{concurrency});
    if (!s.ok()) {
      std::cout << s.message() << std::endl;
    }
    ASSERT_TRUE(s.ok());

    stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, doc_count);
    ASSERT_EQ(stats.index_completeness["dense_fp32"], 1);

    // check_doc();
    std::cout << "check success 2" << std::endl;

    collection.reset();
    auto result = Collection::Open(col_path, options);
    ASSERT_TRUE(result.has_value());
    collection = std::move(result.value());

    // check_doc();
    std::cout << "check success 3" << std::endl;
  };

  func(MetricType::L2, 0);
  func(MetricType::L2, 4);
  func(MetricType::IP, 0);
  func(MetricType::IP, 4);
  // func(MetricType::COSINE, 0);
  // func(MetricType::COSINE, 4);
}
#endif

// **** CORNER CASES **** //
TEST_F(CollectionTest, CornerCase_CreateAndOpen) {
  // Collection::CreateAndOpen
  {
    {
      std::cout << "Collection::CreateAndOpen case 1" << std::endl;
      // create collection with non-exist path with read-only mode
      auto schema = TestHelper::CreateNormalSchema();
      auto result = Collection::CreateAndOpen("non-exist-path", *schema,
                                              CollectionOptions{true, false});
      ASSERT_FALSE(result.has_value());
    }

    {
      std::cout << "Collection::CreateAndOpen case 2" << std::endl;
      // create collection with exist path
      auto schema = TestHelper::CreateNormalSchema();
      FileHelper::CreateDirectory("invalid_path");
      auto result = Collection::CreateAndOpen("invalid_path", *schema,
                                              CollectionOptions{true, true});
      ASSERT_FALSE(result.has_value());
      FileHelper::RemoveDirectory("invalid_path");
    }

    {
      std::cout << "Collection::CreateAndOpen case 3" << std::endl;
      FileHelper::RemoveDirectory("invalid_path");
      // create collection with exist path
      auto schema = TestHelper::CreateNormalSchema();

      auto result = Collection::CreateAndOpen("invalid_path", *schema,
                                              CollectionOptions{false, true});
      if (!result.has_value()) {
        std::cout << result.error().message() << std::endl;
      }
      ASSERT_TRUE(result.has_value());

      std::cout << "Collection::Open again" << std::endl;
      auto new_result = Collection::Open("invalid_path", CollectionOptions{});
      ASSERT_FALSE(new_result.has_value());

      result.value().reset();
      // FileHelper::RemoveDirectory("invalid_path");
    }

    {
      std::cout << "Collection::CreateAndOpen case 4" << std::endl;
      FileHelper::RemoveDirectory(col_path);
      // abnormal schema
      auto schema = TestHelper::CreateNormalSchema(
          false, "demo", std::make_shared<FlatIndexParams>(MetricType::IP));
      auto result = Collection::CreateAndOpen(col_path, *schema,
                                              CollectionOptions{false, true});
      ASSERT_FALSE(result.has_value());
      ASSERT_EQ(result.error().code(), StatusCode::INVALID_ARGUMENT);
      std::cout << result.error().message() << std::endl;
    }
  }

  {
    std::cout << "Collection::CreateAndOpen case 6" << std::endl;
    FileHelper::RemoveDirectory(col_path);
    auto schema = TestHelper::CreateNormalSchema();

    // start N threas to create_and_open collection
    std::vector<std::thread> threads;
    std::mutex mtx;
    std::vector<Status> statuses;
    for (int i = 0; i < 10; i++) {
      threads.emplace_back([&]() {
        auto result = Collection::CreateAndOpen(col_path, *schema,
                                                CollectionOptions{false, true});
        if (!result.has_value()) {
          std::cout << result.error().message() << std::endl;
          std::lock_guard<std::mutex> lck(mtx);
          statuses.emplace_back(result.error());
        }
      });
    }

    for (auto &t : threads) {
      t.join();
    }

    ASSERT_EQ(statuses.size(), 9);
  }

  // Collection::Open
  {
    {
      std::cout << "Collection::Open case 1" << std::endl;
      // open collection with non-exist path
      auto result = Collection::Open("non-exist-path", CollectionOptions{});
      ASSERT_FALSE(result.has_value());
    }

    {
      std::cout << "Collection::Open case 2" << std::endl;
      // open collection with invalid path which contains no manifest
      FileHelper::RemoveDirectory("invalid_path");
      FileHelper::CreateDirectory("invalid_path");
      auto result = Collection::Open("invalid_path", CollectionOptions{});
      ASSERT_FALSE(result.has_value());
      FileHelper::RemoveDirectory("invalid_path");
    }
  }
}

TEST_F(CollectionTest, CornerCase_CreateIndex) {
  auto schema = TestHelper::CreateNormalSchema();
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(col_path, *schema,
                                                        options, 0, 0, false);

  // create index on non-exist field
  auto s = collection->create_index(
      "non-exist", std::make_shared<FlatIndexParams>(MetricType::IP));
  ASSERT_FALSE(s.ok());
  ASSERT_EQ(s.code(), StatusCode::NOT_FOUND);

  s = collection->drop_index("non-exist");
  ASSERT_EQ(s.code(), StatusCode::NOT_FOUND);

  // create vector index on scalar field
  s = collection->create_index(
      "uint32", std::make_shared<FlatIndexParams>(MetricType::IP));
  ASSERT_FALSE(s.ok());
  ASSERT_EQ(s.code(), StatusCode::INVALID_ARGUMENT);

  // create scalar index on vector field
  s = collection->create_index("dense_fp32",
                               std::make_shared<InvertIndexParams>(true));
  ASSERT_FALSE(s.ok());
  ASSERT_EQ(s.code(), StatusCode::INVALID_ARGUMENT);

  // create scalar index on sparse vector field
  s = collection->create_index("sparse_fp32",
                               std::make_shared<InvertIndexParams>(true));
  ASSERT_FALSE(s.ok());
  ASSERT_EQ(s.code(), StatusCode::INVALID_ARGUMENT);

  // create Ivf index on vector field
  s = collection->create_index(
      "sparse_fp32", std::make_shared<IVFIndexParams>(MetricType::IP));
  ASSERT_FALSE(s.ok());
  ASSERT_EQ(s.code(), StatusCode::INVALID_ARGUMENT);
}

TEST_F(CollectionTest, Feature_Query_NullableFilter_WithoutIndex) {
  auto run_test = [&](bool with_scalar_index) {
    FileHelper::RemoveDirectory(col_path);
    IndexParams::Ptr scalar_idx =
        with_scalar_index ? std::make_shared<InvertIndexParams>(false)
                          : nullptr;
    auto schema =
        TestHelper::CreateNormalSchema(/*nullable=*/true, "demo", scalar_idx);
    CollectionOptions options{false, true, 100 * 1024 * 1024};
    auto result = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(result.has_value());
    auto collection = result.value();

    int non_null_count = 50;
    int null_count = 50;
    int total = non_null_count + null_count;

    auto s = TestHelper::CollectionInsertDoc(collection, 0, non_null_count,
                                             /*nullable=*/false);
    ASSERT_TRUE(s.ok());
    s = TestHelper::CollectionInsertDoc(collection, non_null_count, total,
                                        /*nullable=*/true);
    ASSERT_TRUE(s.ok());
    collection->flush();

    auto stats = collection->stats().value();
    ASSERT_EQ(stats.doc_count, total);

    auto query_doc = TestHelper::CreateDoc(1, *schema);
    SearchQuery query;
    query.topk_ = total;
    query.target_.field_name_ = "dense_fp32";
    auto vec = query_doc.get<std::vector<float>>("dense_fp32");
    ASSERT_TRUE(vec.has_value());
    query.target_.set_vector(std::string((char *)vec.value().data(),
                                         vec.value().size() * sizeof(float)));
    query.filter_ = "int32 > 0";
    query.output_fields_ = std::vector<std::string>{"int32"};

    auto query_result = collection->query(query);
    ASSERT_TRUE(query_result.has_value());
    for (auto &doc : query_result.value()) {
      auto int32_val = doc->get<int32_t>("int32");
      ASSERT_TRUE(int32_val.has_value())
          << "Null doc leaked through filter: " << doc->pk()
          << " (with_scalar_index=" << with_scalar_index << ")";
      ASSERT_GT(int32_val.value(), 0);
    }
    ASSERT_EQ(query_result.value().size(), non_null_count - 1)
        << "with_scalar_index=" << with_scalar_index;
  };

  run_test(false);
  run_test(true);
}

TEST_F(CollectionTest, Feature_Fetch_OutputFields) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = TestHelper::CreateNormalSchema(false);
  auto options = CollectionOptions{false, true, 100 * 1024 * 1024};
  int doc_count = 10;
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);
  ASSERT_NE(collection, nullptr);

  auto expect_doc = TestHelper::CreateDoc(0, *schema);
  const std::string pk = expect_doc.pk();

  // Case 1: output_fields = nullopt -> all fields returned
  {
    auto result = collection->fetch({pk}, std::nullopt);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_TRUE(doc->has("string"));
    ASSERT_TRUE(doc->has("float"));
  }

  // Case 2: output_fields = {"int32", "string"} -> only those fields returned
  {
    auto result =
        collection->fetch({pk}, std::vector<std::string>{"int32", "string"});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    // requested fields should be present
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_TRUE(doc->has("string"));
    // unrequested scalar fields should be absent
    ASSERT_FALSE(doc->has("float"));
    ASSERT_FALSE(doc->has("double"));
    ASSERT_FALSE(doc->has("uint32"));
  }

  // Case 3: output_fields = {} (empty vector) -> no scalar fields returned
  {
    auto result = collection->fetch({pk}, std::vector<std::string>{});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    // pk should still be set
    ASSERT_EQ(doc->pk(), pk);
    // no scalar fields should be present
    ASSERT_FALSE(doc->has("int32"));
    ASSERT_FALSE(doc->has("string"));
    ASSERT_FALSE(doc->has("float"));
  }

  // Case 4: non-existent pk -> nullptr in map
  {
    auto result = collection->fetch({"nonexistent_pk"},
                                    std::vector<std::string>{"int32"});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    ASSERT_EQ(result.value()["nonexistent_pk"], nullptr);
  }

  // Case 5: output_fields with non-existent field name -> ignored gracefully
  {
    auto result = collection->fetch(
        {pk}, std::vector<std::string>{"int32", "nonexistent_field"});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_FALSE(doc->has("nonexistent_field"));
  }

  // Case 6: include_vector = false (default) -> no vector fields returned
  {
    auto result = collection->fetch({pk}, std::nullopt, false);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_FALSE(doc->has("dense_fp32"));
  }

  // Case 7: include_vector = true -> vector fields returned
  {
    auto result = collection->fetch({pk}, std::nullopt, true);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_TRUE(doc->has("dense_fp32"));
  }

  // Case 8: include_vector = true with output_fields
  {
    auto result =
        collection->fetch({pk}, std::vector<std::string>{"int32"}, true);
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[pk];
    ASSERT_NE(doc, nullptr);
    ASSERT_TRUE(doc->has("int32"));
    ASSERT_FALSE(doc->has("string"));
    ASSERT_TRUE(doc->has("dense_fp32"));
  }

  ASSERT_TRUE(collection->destroy().ok());
}

// FTS-only collection (no vector field).  Covers Create / Insert / FTS Query
// / Delete / Optimize-with-rebuild round trip — the rebuild path exercises
// SegmentHelper::ReduceFts, which is the most invasive consumer of the
// "schema may have zero vector fields" relaxation.
TEST_F(CollectionTest, Feature_NoVectorCollection_FtsLifecycle) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = std::make_shared<CollectionSchema>("fts_only");
  schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
  schema->add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false, std::make_shared<FtsIndexParams>()));

  auto create_res = Collection::CreateAndOpen(col_path, *schema,
                                              CollectionOptions{false, true});
  ASSERT_TRUE(create_res.has_value()) << create_res.error().message();
  auto col = std::move(create_res.value());

  // Insert a corpus where 4 of 5 docs contain "hello".  Doc 4 is the only
  // doc without "hello"; we'll delete it later to verify Optimize correctly
  // rewrites postings + stats.
  auto make_doc = [](uint64_t id, const std::string &title,
                     const std::string &content) {
    Doc d;
    d.set_pk("pk_" + std::to_string(id));
    d.set<std::string>("title", title);
    d.set<std::string>("content", content);
    return d;
  };
  std::vector<Doc> docs;
  docs.push_back(make_doc(0, "intro", "hello world"));
  docs.push_back(make_doc(1, "guide", "hello foo bar"));
  docs.push_back(make_doc(2, "tips", "hello baz"));
  docs.push_back(make_doc(3, "more", "hello hello"));
  docs.push_back(make_doc(4, "other", "nothing relevant"));
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_EQ(col->stats().value().doc_count, 5u);

  auto fts_search = [&](const std::string &term) {
    SearchQuery vq;
    vq.target_.field_name_ = "content";
    vq.topk_ = 10;
    FtsClause fts_q;
    fts_q.query_string_ = term;
    vq.target_.clause_ = fts_q;
    auto r = col->query(vq);
    EXPECT_TRUE(r.has_value()) << r.error().message();
    return r.has_value() ? r.value() : DocPtrList{};
  };

  // Baseline: 4 docs hit "hello".
  ASSERT_EQ(fts_search("hello").size(), 4u);

  // Delete enough to push delete ratio above COMPACT_DELETE_RATIO_THRESHOLD
  // (0.3) so the next Optimize sets rebuild=true and exercises ReduceFts.
  // Drop pk_0 and pk_4: 2/5 = 40% deletes, and pk_0 carries one "hello".
  ASSERT_TRUE(col->delete_({"pk_0", "pk_4"}).has_value());
  ASSERT_EQ(col->stats().value().doc_count, 3u);

  // Tombstone filter applied at query time — "hello" now returns 3 docs.
  ASSERT_EQ(fts_search("hello").size(), 3u);
  // Doc 4 (only "nothing") is deleted ⇒ no hit for its unique term.
  ASSERT_EQ(fts_search("nothing").size(), 0u);

  // Optimize physically removes tombstones and rebuilds FTS postings via
  // FtsRocksdbReducer.  Same recall expected after rebuild.
  ASSERT_TRUE(col->optimize().ok());
  ASSERT_EQ(col->stats().value().doc_count, 3u);
  ASSERT_EQ(fts_search("hello").size(), 3u);
  ASSERT_EQ(fts_search("nothing").size(), 0u);

  // Close and reopen in read-only mode (same as bench query mode).
  col.reset();
  CollectionOptions ro_options;
  ro_options.read_only_ = true;
  auto reopen_res = Collection::Open(col_path, ro_options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  auto fts_search_ro = [&](const std::string &term) {
    SearchQuery vq;
    vq.target_.field_name_ = "content";
    vq.topk_ = 10;
    FtsClause fts_q;
    fts_q.query_string_ = term;
    vq.target_.clause_ = fts_q;
    auto r = col->query(vq);
    EXPECT_TRUE(r.has_value()) << r.error().message();
    return r.has_value() ? r.value() : DocPtrList{};
  };

  ASSERT_EQ(fts_search_ro("hello").size(), 3u);
  ASSERT_EQ(fts_search_ro("nothing").size(), 0u);

  col.reset();
  FileHelper::RemoveDirectory(col_path);
}

TEST_F(CollectionTest, FtsMergeUsesPrimaryRowCountAfterAddColumn) {
  auto check_segment_count = [](uint32_t expected) {
    auto manager = VersionManager::Recovery(col_path);
    ASSERT_TRUE(manager.has_value()) << manager.error().message();
    const auto segments =
        (*manager)->get_current_version().persisted_segment_metas();
    ASSERT_EQ(segments.size(), 1u);
    EXPECT_EQ(segments.front()->doc_count(), expected);
  };
  CollectionSchema schema("fts_add_column");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  auto doc = [](const std::string &pk, const std::string &term) {
    Doc d;
    d.set_pk(pk);
    d.set<std::string>("content", term);
    return d;
  };
  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap);
    for (bool purge : {false, true}) {
      SCOPED_TRACE(purge);
      options_.enable_mmap_ = mmap;
      ASSERT_NO_FATAL_FAILURE(create(schema));
      std::vector<Doc> head{doc("0", "head"), doc("1", "head"),
                            doc("2", "head"), doc("3", "head")};
      ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(head), 4));
      // add_column seals the first segment and writes four more column
      // values for the same four rows.
      auto extra =
          std::make_shared<FieldSchema>("extra", DataType::INT32, true);
      ASSERT_TRUE(collection_->add_column(extra, "", AddColumnOptions()).ok());
      ASSERT_NO_FATAL_FAILURE(check_segment_count(4u));
      std::vector<Doc> tail{doc("4", "tail"), doc("5", "tail")};
      ASSERT_NO_FATAL_FAILURE(expect_write(collection_->insert(tail), 2));
      if (purge) {
        // Two of six rows exceed the 30% purge threshold.
        ASSERT_NO_FATAL_FAILURE(
            expect_write(collection_->delete_({"0", "2"}), 2));
      }

      auto check_hits = [&](const std::string &term,
                            const std::set<std::string> &expected) {
        SearchQuery query;
        query.target_.field_name_ = "content";
        FtsClause fts;
        fts.query_string_ = term;
        query.target_.clause_ = fts;
        query.topk_ = 6;
        auto result = collection_->query(query);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), expected.size());
        std::set<std::string> hits;
        for (const auto &hit : *result) hits.insert(hit->pk());
        EXPECT_EQ(hits, expected);
      };
      auto check_results = [&] {
        if (purge) {
          ASSERT_NO_FATAL_FAILURE(check_hits("head", {"1", "3"}));
        } else {
          ASSERT_NO_FATAL_FAILURE(check_hits("head", {"0", "1", "2", "3"}));
        }
        ASSERT_NO_FATAL_FAILURE(check_hits("tail", {"4", "5"}));
      };
      ASSERT_NO_FATAL_FAILURE(check_results());
      ASSERT_TRUE(collection_->optimize().ok());
      ASSERT_NO_FATAL_FAILURE(check_segment_count(purge ? 4u : 6u));
      ASSERT_NO_FATAL_FAILURE(check_results());
      ASSERT_NO_FATAL_FAILURE(reopen());
      ASSERT_NO_FATAL_FAILURE(check_results());
      ASSERT_TRUE(collection_->destroy().ok());
      collection_.reset();
    }
  }
}

TEST_F(CollectionTest, FtsMergeSkipsAuxiliaryRowsAfterSegmentRetirement) {
  CollectionSchema schema("fts_retirement");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "content", DataType::STRING, false,
                      std::make_shared<FtsIndexParams>()))
                  .ok());
  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap);
    for (int head_deletes : {0, 301}) {
      SCOPED_TRACE(head_deletes);
      options_.enable_mmap_ = mmap;
      ASSERT_NO_FATAL_FAILURE(create(schema));
      auto append = [&](int begin, int end, const std::string &term) {
        std::vector<Doc> docs;
        for (int i = begin; i < end; ++i) {
          Doc doc;
          doc.set_pk(std::to_string(i));
          doc.set<std::string>("content", term);
          docs.emplace_back(std::move(doc));
        }
        ASSERT_NO_FATAL_FAILURE(
            expect_write(collection_->insert(docs), docs.size()));
      };

      // A has 800 primary rows and a separate 800-row DDL column. B does not
      // fit in A. Retiring B lets C merge directly into A.
      ASSERT_NO_FATAL_FAILURE(append(0, 800, "head"));
      auto extra =
          std::make_shared<FieldSchema>("extra", DataType::INT32, true);
      ASSERT_TRUE(collection_->add_column(extra, "", AddColumnOptions()).ok());
      ASSERT_NO_FATAL_FAILURE(append(800, 1100, "middle"));
      ASSERT_TRUE(collection_->optimize().ok());
      ASSERT_EQ(persisted_segments().size(), 2u);
      ASSERT_NO_FATAL_FAILURE(append(1100, 1300, "tail"));
      std::vector<std::string> keys;
      // Exercise both the plain merge and a purge of >30% of A+C.
      for (int i = 800 - head_deletes; i < 1100; ++i) {
        keys.push_back(std::to_string(i));
      }
      ASSERT_NO_FATAL_FAILURE(
          expect_write(collection_->delete_(keys), keys.size()));

      auto check_tail = [&] {
        SearchQuery query;
        query.target_.field_name_ = "content";
        FtsClause fts;
        fts.query_string_ = "tail";
        query.target_.clause_ = fts;
        query.topk_ = 200;
        auto result = collection_->query(query);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), 200u);
        std::set<std::string> hits;
        for (const auto &doc : *result) hits.insert(doc->pk());
        for (int i = 1100; i < 1300; ++i) {
          ASSERT_EQ(hits.count(std::to_string(i)), 1u) << i;
        }
      };
      ASSERT_NO_FATAL_FAILURE(check_tail());
      ASSERT_TRUE(collection_->optimize().ok());
      const auto merged = persisted_segments();
      ASSERT_EQ(merged.size(), 1u);
      EXPECT_EQ(merged.front()->doc_count(), 1000u - head_deletes);
      ASSERT_NO_FATAL_FAILURE(check_tail());
      ASSERT_NO_FATAL_FAILURE(reopen());
      ASSERT_NO_FATAL_FAILURE(check_tail());
      ASSERT_TRUE(collection_->destroy().ok());
      collection_.reset();
    }
  }
}

TEST_F(CollectionTest, Feature_FtsOptimizeAcceptsGlobalDocIdGaps) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = std::make_shared<CollectionSchema>("fts_optimize_gaps");
  schema->set_max_doc_count_per_segment(1000);
  schema->add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false, std::make_shared<FtsIndexParams>()));

  auto create_res = Collection::CreateAndOpen(col_path, *schema,
                                              CollectionOptions{false, true});
  ASSERT_TRUE(create_res.has_value()) << create_res.error().message();
  auto col = std::move(create_res.value());

  for (uint64_t batch = 0; batch < 3; ++batch) {
    std::vector<Doc> docs;
    docs.reserve(1000);
    for (uint64_t i = 0; i < 1000; ++i) {
      uint64_t id = batch * 1000 + i;
      Doc doc;
      doc.set_pk("pk_" + std::to_string(id));
      doc.set<std::string>("content", "hello boundary");
      docs.emplace_back(std::move(doc));
    }
    ASSERT_TRUE(col->insert(docs).has_value());
  }

  auto delete_ranges = [&](uint64_t offset, uint64_t count) {
    std::vector<std::string> pks;
    pks.reserve(count * 3);
    for (uint64_t base : {0, 1000, 2000}) {
      for (uint64_t i = 0; i < count; ++i) {
        pks.emplace_back("pk_" + std::to_string(base + offset + i));
      }
    }
    auto result = col->delete_(pks);
    ASSERT_TRUE(result.has_value()) << result.error().message();
  };

  // The first rebuild removes the head of each source segment, producing
  // persisted global ranges [400, 999], [1400, 1999], [2400, 2999].
  delete_ranges(0, 400);
  ASSERT_TRUE(col->optimize().ok());
  ASSERT_EQ(col->stats().value().doc_count, 1800u);

  // A second round raises the delete ratio above the rebuild threshold and
  // merges segments whose global ranges contain legitimate delete gaps.
  delete_ranges(400, 200);
  ASSERT_TRUE(col->optimize().ok());
  ASSERT_EQ(col->stats().value().doc_count, 1200u);

  SearchQuery query;
  query.target_.field_name_ = "content";
  query.topk_ = 10;
  FtsClause fts;
  fts.query_string_ = "hello";
  query.target_.clause_ = fts;
  auto result = col->query(query);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result.value().size(), 10u);

  ASSERT_TRUE(col->destroy().ok());
}

TEST_F(CollectionTest, FtsFilterKeepsMergeSchemaAcrossSegmentOptimizations) {
  for (bool mmap : {false, true}) {
    auto schema = std::make_shared<CollectionSchema>("fts_filter_merge_schema");
    schema->set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "key", DataType::INT64, false,
                        std::make_shared<InvertIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, false,
                        std::make_shared<FtsIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, uint32_t{2}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    auto created = Collection::CreateAndOpen(col_path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto col = std::move(created.value());
    for (int batch = 0; batch < 3; ++batch) {
      std::vector<Doc> docs;
      for (int i = 0; i < 1000; ++i) {
        int64_t key = batch * 1000 + i;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<int64_t>("key", key);
        doc.set<std::string>("content", "needle shared");
        doc.set<std::vector<float>>(
            "vec", {static_cast<float>(key), static_cast<float>(key) + 0.5f});
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(col->insert(docs).has_value());
      ASSERT_TRUE(col->flush().ok());
    }
    ASSERT_TRUE(col->close().ok());
    col.reset();
    auto opened = Collection::Open(col_path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    col = std::move(opened.value());
    for (const std::string filter : {"key >= 500", "key < 1500"}) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = "needle";
      query.target_.clause_ = fts;
      query.filter_ = filter;
      query.output_fields_ = std::vector<std::string>{"content"};
      query.include_vector_ = false;
      query.topk_ = 4096;
      auto result = col->query(query);
      ASSERT_TRUE(result.has_value()) << result.error().message();
      ASSERT_EQ(result->size(), filter == "key >= 500" ? 2500u : 1500u);
      for (const auto &doc : *result) {
        const int key = std::stoi(doc->pk());
        EXPECT_TRUE(filter == "key >= 500" ? key >= 500 : key < 1500);
        EXPECT_TRUE(doc->has("content"));
        EXPECT_FALSE(doc->has("key"));
        EXPECT_GT(doc->score(), 0);
      }
    }
    SearchQuery scalar;
    scalar.filter_ = "key >= 500";
    scalar.topk_ = 8;
    scalar.include_vector_ = true;
    scalar.output_fields_ = std::vector<std::string>{"vec"};
    auto result = col->query(scalar);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(result->size(), 8u);
    for (const auto &doc : *result) {
      const auto key = static_cast<float>(std::stoi(doc->pk()));
      auto vector = doc->get<std::vector<float>>("vec");
      ASSERT_TRUE(vector.has_value());
      EXPECT_EQ(*vector, (std::vector<float>{key, key + 0.5f}));
      EXPECT_FALSE(doc->has("key"));
    }
    ASSERT_TRUE(col->close().ok());
    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }
}

TEST_F(CollectionTest, Feature_NoVectorCollection_FtsReopenWithoutOptimize) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = std::make_shared<CollectionSchema>("fts_reopen");
  schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
  schema->add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false, std::make_shared<FtsIndexParams>()));

  auto make_doc = [](uint64_t id, const std::string &title,
                     const std::string &content) {
    Doc d;
    d.set_pk("pk_" + std::to_string(id));
    d.set<std::string>("title", title);
    d.set<std::string>("content", content);
    return d;
  };
  auto sorted_pks = [](const DocPtrList &docs) {
    std::vector<std::string> pks;
    for (const auto &doc : docs) {
      pks.push_back(doc->pk());
    }
    std::sort(pks.begin(), pks.end());
    return pks;
  };

  auto create_res = Collection::CreateAndOpen(col_path, *schema,
                                              CollectionOptions{false, true});
  ASSERT_TRUE(create_res.has_value()) << create_res.error().message();
  auto col = std::move(create_res.value());

  std::vector<Doc> docs;
  docs.push_back(make_doc(0, "intro", "hello world"));
  docs.push_back(make_doc(1, "guide", "hello foo bar"));
  docs.push_back(make_doc(2, "tips", "hello baz"));
  docs.push_back(make_doc(3, "more", "hello hello"));
  docs.push_back(make_doc(4, "other", "nothing relevant"));
  ASSERT_TRUE(col->insert(docs).has_value());

  auto fts_search = [&](const std::string &term) {
    SearchQuery vq;
    vq.target_.field_name_ = "content";
    vq.topk_ = 10;
    FtsClause fts_q;
    fts_q.query_string_ = term;
    vq.target_.clause_ = fts_q;
    return col->query(vq);
  };

  auto before = fts_search("hello");
  ASSERT_TRUE(before.has_value()) << before.error().message();
  ASSERT_EQ(sorted_pks(before.value()),
            (std::vector<std::string>{"pk_0", "pk_1", "pk_2", "pk_3"}));

  ASSERT_TRUE(col->flush().ok());
  col.reset();

  CollectionOptions ro_options{true, true};
  auto reopen_res = Collection::Open(col_path, ro_options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  auto after = fts_search("hello");
  ASSERT_TRUE(after.has_value()) << after.error().message();
  ASSERT_EQ(sorted_pks(after.value()),
            (std::vector<std::string>{"pk_0", "pk_1", "pk_2", "pk_3"}));

  col.reset();
  FileHelper::RemoveDirectory(col_path);
}

TEST_F(CollectionTest, Feature_NoVectorCollection_FtsReopenThenInsert) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = std::make_shared<CollectionSchema>("fts_reopen_insert");
  schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
  schema->add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false, std::make_shared<FtsIndexParams>()));

  auto make_doc = [](const std::string &pk, const std::string &title,
                     const std::string &content) {
    Doc d;
    d.set_pk(pk);
    d.set<std::string>("title", title);
    d.set<std::string>("content", content);
    return d;
  };
  auto sorted_pks = [](const DocPtrList &docs) {
    std::vector<std::string> pks;
    for (const auto &doc : docs) {
      pks.push_back(doc->pk());
    }
    std::sort(pks.begin(), pks.end());
    return pks;
  };

  auto create_res = Collection::CreateAndOpen(col_path, *schema,
                                              CollectionOptions{false, true});
  ASSERT_TRUE(create_res.has_value()) << create_res.error().message();
  auto col = std::move(create_res.value());

  std::vector<Doc> docs;
  docs.push_back(make_doc("pk_0", "intro", "hello world"));
  docs.push_back(make_doc("pk_1", "guide", "hello foo bar"));
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_TRUE(col->flush().ok());
  col.reset();

  CollectionOptions rw_options{false, true};
  auto reopen_res = Collection::Open(col_path, rw_options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  std::vector<Doc> new_docs;
  new_docs.push_back(make_doc("pk_new", "new", "hello after reopen"));
  auto insert_result = col->insert(new_docs);
  ASSERT_TRUE(insert_result.has_value()) << insert_result.error().message();
  ASSERT_TRUE(col->flush().ok());
  col.reset();

  CollectionOptions ro_options{true, true};
  reopen_res = Collection::Open(col_path, ro_options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  SearchQuery vq;
  vq.target_.field_name_ = "content";
  vq.topk_ = 10;
  FtsClause fts_q;
  fts_q.query_string_ = "hello";
  vq.target_.clause_ = fts_q;
  auto after = col->query(vq);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  ASSERT_EQ(sorted_pks(after.value()),
            (std::vector<std::string>{"pk_0", "pk_1", "pk_new"}));

  col.reset();
  FileHelper::RemoveDirectory(col_path);
}

// Force the persisted segment FTS snapshot task to fail before schema commit,
// then verify reopen still sees the old schema and data.
TEST_F(CollectionTest, Feature_DropFtsIndex_FailureKeepsPersistedOldSchema) {
  FileHelper::RemoveDirectory(col_path);

  auto schema = std::make_shared<CollectionSchema>("fts_drop_reopen");
  schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
  schema->add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
  schema->add_field(
      std::make_shared<FieldSchema>("other_content", DataType::STRING, false,
                                    std::make_shared<FtsIndexParams>()));
  CollectionOptions options{false, true};
  auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
  ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
  auto col = std::move(col_res.value());

  Doc doc;
  doc.set_pk("pk0");
  doc.set<std::string>("title", "title");
  doc.set<std::string>("content", "hello world");
  doc.set<std::string>("other_content", "hello other");
  std::vector<Doc> docs{doc};
  ASSERT_TRUE(col->insert(docs).has_value());
  ASSERT_TRUE(col->optimize().ok());

  col.reset();
  auto reopen_res = Collection::Open(col_path, options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  auto segment_path = FileHelper::MakeSegmentPath(col_path, 0);
  DirectoryWriteBlockerForTest write_blocker(segment_path);
  if (!write_blocker.enabled()) {
    GTEST_SKIP() << write_blocker.skip_reason();
  }

  auto s = col->drop_index("content");
  write_blocker.restore();
  ASSERT_FALSE(s.ok());

  col.reset();
  reopen_res = Collection::Open(col_path, options);
  ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
  col = std::move(reopen_res.value());

  auto schema_after_drop = col->schema();
  ASSERT_TRUE(schema_after_drop.has_value())
      << schema_after_drop.error().message();
  ASSERT_NE(schema_after_drop.value().get_field("content")->index_params(),
            nullptr);
  ASSERT_NE(
      schema_after_drop.value().get_field("other_content")->index_params(),
      nullptr);
  ASSERT_EQ(col->stats().value().doc_count, 1u);

  auto fetched = col->fetch({"pk0"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(fetched.value().size(), 1u);

  col.reset();
  FileHelper::RemoveDirectory(col_path);
}

TEST_F(CollectionTest, FtsQueryReportsTermBudgetExhaustion) {
  CollectionSchema schema{"fts_budget"};
  schema.add_field(std::make_shared<FieldSchema>(
      "text", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
  auto collection = Collection::CreateAndOpen(col_path, schema, options_);
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs(1);
  docs[0].set_pk("first");
  docs[0].set("text", std::string("word"));
  ASSERT_TRUE((*collection)->insert(docs));
  SearchQuery query;
  query.topk_ = 1;
  query.target_.field_name_ = "text";
  FtsClause phrase;
  phrase.query_string_ = "\"word";
  for (size_t i = 0; i < 1024; ++i) {
    phrase.query_string_ += " word";
  }
  phrase.query_string_ += '"';
  query.target_.clause_ = phrase;
  auto result = (*collection)->query(query);
  ASSERT_FALSE(result);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, result.error().code())
      << result.error().message();
}

TEST_F(CollectionTest, FtsDdlKeepsSealedSegmentSchemasIndependent) {
  CollectionSchema schema{"fts_ddl"};
  schema.set_max_doc_count_per_segment(1000);
  schema.add_field(std::make_shared<FieldSchema>("text", DataType::STRING));
  auto collection = Collection::CreateAndOpen(col_path, schema, options_);
  ASSERT_TRUE(collection) << collection.error().message();
  for (int batch = 0; batch < 2; ++batch) {
    std::vector<Doc> docs(1000);
    for (size_t i = 0; i < docs.size(); ++i) {
      docs[i].set_pk(std::to_string(batch * docs.size() + i));
      docs[i].set("text", std::string("word"));
    }
    ASSERT_TRUE((*collection)->insert(docs));
  }
  ASSERT_TRUE((*collection)
                  ->create_index("text", std::make_shared<FtsIndexParams>())
                  .ok());
  auto status = (*collection)
                    ->add_column(std::make_shared<FieldSchema>(
                                     "extra", DataType::INT32, true),
                                 "", AddColumnOptions{1});
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->drop_index("text").ok());
  status = (*collection)
               ->add_column(std::make_shared<FieldSchema>(
                                "after_drop", DataType::INT32, true),
                            "", AddColumnOptions{1});
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->close().ok());
  auto reopened = Collection::Open(col_path, options_);
  ASSERT_TRUE(reopened) << reopened.error().message();
  auto persisted = (*reopened)->schema();
  ASSERT_TRUE(persisted);
  EXPECT_TRUE(persisted->has_field("extra"));
  EXPECT_TRUE(persisted->has_field("after_drop"));
  auto docs = (*reopened)->fetch({"0", "1999"});
  ASSERT_TRUE(docs) << docs.error().message();
  EXPECT_EQ(2u, docs->size());
}

// Dynamic CreateIndex/DropIndex for FTS: create an FTS index on a STRING column
// that already has data, verify queries hit, then drop the index and verify FTS
// is no longer available. Also covers reopen persistence.
TEST_F(CollectionTest, Feature_CreateOrDropFtsIndex) {
  auto build_schema = [](bool with_fts) {
    auto schema = std::make_shared<CollectionSchema>("fts_dyn");
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    schema->add_field(std::make_shared<FieldSchema>(
        "content", DataType::STRING, false,
        with_fts ? std::make_shared<FtsIndexParams>() : nullptr));
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    return schema;
  };
  auto make_doc = [](uint64_t id, const std::string &title,
                     const std::string &content) {
    Doc d;
    d.set_pk("pk_" + std::to_string(id));
    d.set<std::string>("title", title);
    d.set<std::string>("content", content);
    d.set<std::vector<float>>("vec", std::vector<float>(4, float(id) + 0.1f));
    return d;
  };
  auto fts_search = [](Collection::Ptr &col, const std::string &term) {
    SearchQuery vq;
    vq.target_.field_name_ = "content";
    vq.topk_ = 10;
    FtsClause fts_q;
    fts_q.query_string_ = term;
    vq.target_.clause_ = fts_q;
    return col->query(vq);
  };

  // create_index(nullptr) should fail with INVALID_ARGUMENT.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = build_schema(false);
    auto col_res = Collection::CreateAndOpen(col_path, *schema,
                                             CollectionOptions{false, true});
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    auto s_null = col->create_index("content", nullptr);
    ASSERT_FALSE(s_null.ok());
    ASSERT_EQ(s_null.code(), StatusCode::INVALID_ARGUMENT);

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }

  // Case 1: create_index(FtsIndexParams) on a STRING column without FTS.
  // Insert data first, then create index, verify queries hit, verify reopen.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = build_schema(false);
    CollectionOptions options{false, true};
    auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    std::vector<Doc> docs;
    docs.push_back(make_doc(0, "intro", "hello world"));
    docs.push_back(make_doc(1, "guide", "hello foo"));
    docs.push_back(make_doc(2, "more", "nothing here"));
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    // FTS query before index creation should fail.
    auto q_before = fts_search(col, "hello");
    ASSERT_FALSE(q_before.has_value());

    // Create FTS index.
    auto s = col->create_index("content", std::make_shared<FtsIndexParams>());
    ASSERT_TRUE(s.ok()) << s.message();

    // FTS query should now succeed.
    auto q_after = fts_search(col, "hello");
    ASSERT_TRUE(q_after.has_value()) << q_after.error().message();
    ASSERT_EQ(q_after.value().size(), 2u);

    // "nothing" appears in doc 2 only.
    auto q_nothing = fts_search(col, "nothing");
    ASSERT_TRUE(q_nothing.has_value()) << q_nothing.error().message();
    ASSERT_EQ(q_nothing.value().size(), 1u);

    // Reopen and verify persistence.
    col.reset();
    auto reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    auto q_reopen = fts_search(col, "hello");
    ASSERT_TRUE(q_reopen.has_value()) << q_reopen.error().message();
    ASSERT_EQ(q_reopen.value().size(), 2u);

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }

  // Case 2: DropIndex on an FTS column removes the FTS index.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = build_schema(true);
    CollectionOptions options{false, true};
    auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    std::vector<Doc> docs;
    docs.push_back(make_doc(0, "intro", "hello world"));
    docs.push_back(make_doc(1, "guide", "hello foo"));
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    // Baseline: FTS query works.
    auto baseline = fts_search(col, "hello");
    ASSERT_TRUE(baseline.has_value());
    ASSERT_EQ(baseline.value().size(), 2u);

    // Drop FTS index.
    auto s = col->drop_index("content");
    ASSERT_TRUE(s.ok()) << s.message();

    // FTS query should now fail (field no longer FTS-indexed).
    auto q_after = fts_search(col, "hello");
    ASSERT_FALSE(q_after.has_value());

    // Reopen and verify FTS is still gone.
    col.reset();
    auto reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    auto q_reopen = fts_search(col, "hello");
    ASSERT_FALSE(q_reopen.has_value());

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }

  // Case 3: Drop one FTS index from a reopened optimized collection while
  // another FTS index remains.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = std::make_shared<CollectionSchema>("fts_drop_reopen");
    schema->add_field(std::make_shared<FieldSchema>("title", DataType::STRING));
    schema->add_field(
        std::make_shared<FieldSchema>("content", DataType::STRING, false,
                                      std::make_shared<FtsIndexParams>()));
    schema->add_field(
        std::make_shared<FieldSchema>("other_content", DataType::STRING, false,
                                      std::make_shared<FtsIndexParams>()));
    schema->add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<FlatIndexParams>(MetricType::IP)));
    CollectionOptions options{false, true};
    auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    std::vector<Doc> docs;
    for (uint64_t i = 0; i < 20; i++) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<std::string>("title", "title_" + std::to_string(i));
      d.set<std::string>("content", "hello content " + std::to_string(i));
      d.set<std::string>("other_content", "hello other " + std::to_string(i));
      d.set<std::vector<float>>("vec", std::vector<float>(4, float(i) + 0.1f));
      docs.push_back(d);
    }
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->optimize().ok());

    col.reset();
    auto reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    auto s = col->drop_index("content");
    ASSERT_TRUE(s.ok()) << s.message();

    auto schema_after_drop = col->schema();
    ASSERT_TRUE(schema_after_drop.has_value())
        << schema_after_drop.error().message();
    ASSERT_EQ(schema_after_drop.value().get_field("content")->index_params(),
              nullptr);
    ASSERT_NE(
        schema_after_drop.value().get_field("other_content")->index_params(),
        nullptr);

    col.reset();
    reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    schema_after_drop = col->schema();
    ASSERT_TRUE(schema_after_drop.has_value())
        << schema_after_drop.error().message();
    ASSERT_EQ(schema_after_drop.value().get_field("content")->index_params(),
              nullptr);
    ASSERT_NE(
        schema_after_drop.value().get_field("other_content")->index_params(),
        nullptr);
    ASSERT_EQ(col->stats().value().doc_count, 20u);

    auto fetched = col->fetch({"pk_0", "pk_19"});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_EQ(fetched.value().size(), 2u);

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }

  // Case 4: Create → Drop → Create → Drop cycle on the same column.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = build_schema(false);
    CollectionOptions options{false, true};
    auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    std::vector<Doc> docs;
    docs.push_back(make_doc(0, "intro", "hello world"));
    docs.push_back(make_doc(1, "guide", "hello foo"));
    docs.push_back(make_doc(2, "more", "nothing here"));
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    // Round 1: Create FTS index.
    auto s = col->create_index("content", std::make_shared<FtsIndexParams>());
    ASSERT_TRUE(s.ok()) << s.message();
    auto q = fts_search(col, "hello");
    ASSERT_TRUE(q.has_value()) << q.error().message();
    ASSERT_EQ(q.value().size(), 2u);

    // Round 1: Drop FTS index.
    s = col->drop_index("content");
    ASSERT_TRUE(s.ok()) << s.message();
    q = fts_search(col, "hello");
    ASSERT_FALSE(q.has_value());

    // Round 2: Re-create FTS index.
    s = col->create_index("content", std::make_shared<FtsIndexParams>());
    ASSERT_TRUE(s.ok()) << s.message();
    q = fts_search(col, "hello");
    ASSERT_TRUE(q.has_value()) << q.error().message();
    ASSERT_EQ(q.value().size(), 2u);

    // Round 2: Re-drop FTS index.
    s = col->drop_index("content");
    ASSERT_TRUE(s.ok()) << s.message();
    q = fts_search(col, "hello");
    ASSERT_FALSE(q.has_value());

    // Reopen and verify final state (no FTS).
    col.reset();
    auto reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    q = fts_search(col, "hello");
    ASSERT_FALSE(q.has_value());

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }

  // Case 5: CreateIndex with different FtsIndexParams on a column that already
  // has an FTS index — should remove the old index and rebuild with new params.
  {
    FileHelper::RemoveDirectory(col_path);
    auto schema = build_schema(false);
    CollectionOptions options{false, true};
    auto col_res = Collection::CreateAndOpen(col_path, *schema, options);
    ASSERT_TRUE(col_res.has_value()) << col_res.error().message();
    auto col = std::move(col_res.value());

    std::vector<Doc> docs;
    docs.push_back(make_doc(0, "intro", "hello world"));
    docs.push_back(make_doc(1, "guide", "hello foo"));
    docs.push_back(make_doc(2, "more", "nothing here"));
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->flush().ok());

    // Create FTS index with default params (tokenizer="standard").
    auto params_v1 = std::make_shared<FtsIndexParams>("standard");
    auto s = col->create_index("content", params_v1);
    ASSERT_TRUE(s.ok()) << s.message();
    auto q = fts_search(col, "hello");
    ASSERT_TRUE(q.has_value()) << q.error().message();
    ASSERT_EQ(q.value().size(), 2u);

    // Re-create with different params: no lowercase filter, so indexing
    // preserves original case and case-mismatched queries should miss.
    auto params_v2 = std::make_shared<FtsIndexParams>(
        "standard", std::vector<std::string>{});
    ASSERT_NE(*params_v1, *params_v2);
    s = col->create_index("content", params_v2);
    ASSERT_TRUE(s.ok()) << s.message();

    // Lowercase query should still hit (source text is lowercase).
    q = fts_search(col, "hello");
    ASSERT_TRUE(q.has_value()) << q.error().message();
    ASSERT_EQ(q.value().size(), 2u);

    // Uppercase query should miss — no lowercase filter means case-sensitive.
    q = fts_search(col, "HELLO");
    ASSERT_TRUE(q.has_value());
    ASSERT_EQ(q.value().size(), 0u);

    // Reopen and verify persistence.
    col.reset();
    auto reopen_res = Collection::Open(col_path, options);
    ASSERT_TRUE(reopen_res.has_value()) << reopen_res.error().message();
    col = std::move(reopen_res.value());

    q = fts_search(col, "hello");
    ASSERT_TRUE(q.has_value()) << q.error().message();
    ASSERT_EQ(q.value().size(), 2u);

    q = fts_search(col, "HELLO");
    ASSERT_TRUE(q.has_value());
    ASSERT_EQ(q.value().size(), 0u);

    col.reset();
    FileHelper::RemoveDirectory(col_path);
  }
}

TEST_F(CollectionTest, Feature_DropAndRecreateScalarIndex) {
  int doc_count = 100;

  auto schema = TestHelper::CreateNormalSchema(false, "demo");
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_TRUE(collection->flush().ok());
  ASSERT_EQ(collection->stats().value().doc_count, doc_count);

  auto index_params = std::make_shared<InvertIndexParams>(false);

  // Round 1: create index
  auto s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok()) << "Round 1 create failed: " << s.message();

  // Round 1: drop index
  s = collection->drop_index("int32");
  ASSERT_TRUE(s.ok()) << "Round 1 drop failed: " << s.message();

  // Round 2: recreate index on same field — this was the bug
  s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok()) << "Round 2 create failed: " << s.message();

  // Round 2: drop again
  s = collection->drop_index("int32");
  ASSERT_TRUE(s.ok()) << "Round 2 drop failed: " << s.message();

  // Round 3: one more cycle
  s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok()) << "Round 3 create failed: " << s.message();

  // Verify data integrity after multiple create/drop cycles
  for (int i = 0; i < doc_count; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, *schema);
    auto result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
    ASSERT_EQ(*doc, expect_doc);
  }

  // Final drop
  s = collection->drop_index("int32");
  ASSERT_TRUE(s.ok()) << "Final drop failed: " << s.message();
}

TEST_F(CollectionTest, Feature_DropAndRecreateScalarIndex_MultipleFields) {
  int doc_count = 100;

  auto schema = TestHelper::CreateNormalSchema(false, "demo");
  auto options = CollectionOptions{false, true, 64 * 1024 * 1024};
  auto collection = TestHelper::CreateCollectionWithDoc(
      col_path, *schema, options, 0, doc_count, false);

  ASSERT_TRUE(collection->flush().ok());

  auto index_params = std::make_shared<InvertIndexParams>(false);

  // Create index on two fields
  auto s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok());
  s = collection->create_index("string", index_params);
  ASSERT_TRUE(s.ok());

  // Drop only one field — the other should remain functional
  s = collection->drop_index("int32");
  ASSERT_TRUE(s.ok());

  // Recreate the dropped one
  s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok()) << "Recreate int32 after partial drop failed: "
                      << s.message();

  // Drop both
  s = collection->drop_index("int32");
  ASSERT_TRUE(s.ok());
  s = collection->drop_index("string");
  ASSERT_TRUE(s.ok());

  // Recreate both
  s = collection->create_index("int32", index_params);
  ASSERT_TRUE(s.ok()) << "Recreate int32 after full drop failed: "
                      << s.message();
  s = collection->create_index("string", index_params);
  ASSERT_TRUE(s.ok()) << "Recreate string after full drop failed: "
                      << s.message();

  // Verify data integrity
  for (int i = 0; i < doc_count; i++) {
    auto expect_doc = TestHelper::CreateDoc(i, *schema);
    auto result = collection->fetch({expect_doc.pk()});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result.value().size(), 1);
    auto doc = result.value()[expect_doc.pk()];
    ASSERT_NE(doc, nullptr);
    ASSERT_EQ(*doc, expect_doc);
  }
}
