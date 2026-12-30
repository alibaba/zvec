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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/schema.h>
#include "db/common/constants.h"
#include "db/index/common/id_map.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/wal_file.h"

namespace zvec {
namespace {

std::string ReadFileBytes(const std::string &path) {
  std::ifstream file(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(file), {});
}

std::string FindWal(const std::string &path) {
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (entry.path().extension() == ".wal") return entry.path().string();
  }
  return {};
}

std::map<std::string, std::string> ReadManifests(const std::string &path) {
  std::map<std::string, std::string> result;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (entry.path().filename().string().rfind("manifest", 0) == 0) {
      result.emplace(entry.path().string(),
                     ReadFileBytes(entry.path().string()));
    }
  }
  return result;
}

// Only called in ASSERT_EXIT children. Intentionally skip collection cleanup.
void WriteStringDocsAndExit(const std::string &path,
                            const std::vector<std::string> &ids,
                            const std::vector<std::string> &values,
                            const CollectionOptions &options = {},
                            const IndexParams::Ptr &index = nullptr) {
  CollectionSchema schema("wal_recovery");
  if (!schema
           .add_field(std::make_shared<FieldSchema>("text", DataType::STRING,
                                                    false, index))
           .ok()) {
    std::_Exit(1);
  }
  auto created = Collection::CreateAndOpen(path, schema, options);
  if (!created.has_value()) std::_Exit(2);
  auto collection = std::move(created).value();
  std::vector<Doc> docs;
  for (size_t i = 0; i < ids.size(); ++i) {
    Doc doc;
    doc.set_pk(ids[i]);
    doc.set<std::string>("text", values[i]);
    docs.push_back(std::move(doc));
  }
  auto result = collection->insert(docs);
  if (!result.has_value()) std::_Exit(3);
  for (const auto &status : result.value()) {
    if (!status.ok()) std::_Exit(4);
  }
  std::_Exit(0);
}

std::string FindIdMap(const std::string &path) {
  for (const auto &entry : std::filesystem::directory_iterator(path)) {
    if (entry.is_directory() &&
        entry.path().filename().string().rfind("idmap", 0) == 0) {
      return entry.path().string();
    }
  }
  return {};
}

void WriteUpsertsAndExit(const std::string &path, bool persisted_base,
                         bool append_suffix, bool separate_segment = false) {
  CollectionSchema schema("wal_recovery");
  if (!schema
           .add_field(
               std::make_shared<FieldSchema>("text", DataType::STRING, false))
           .ok()) {
    std::_Exit(1);
  }
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  if (!created.has_value()) std::_Exit(2);
  auto collection = std::move(created).value();
  Doc doc;
  doc.set_pk("target");
  if (persisted_base) {
    doc.set<std::string>("text", "original");
    std::vector<Doc> docs{doc};
    auto inserted = collection->insert(docs);
    if (!inserted.has_value() || !inserted.value().front().ok() ||
        !collection->flush().ok())
      std::_Exit(3);
    if (separate_segment && !collection->optimize().ok()) std::_Exit(6);
  }
  for (const auto &value : {"first", "second"}) {
    doc.set<std::string>("text", value);
    std::vector<Doc> docs{doc};
    auto updated = collection->upsert(docs);
    if (!updated.has_value() || !updated.value().front().ok()) std::_Exit(4);
  }
  if (append_suffix) {
    doc.set_pk("broken");
    std::vector<Doc> docs{doc};
    auto inserted = collection->insert(docs);
    if (!inserted.has_value() || !inserted.value().front().ok()) std::_Exit(5);
  }
  std::_Exit(0);
}

void ReadWalDocuments(const std::string &path, std::vector<Doc::Ptr> *docs) {
  const auto wal_path = FindWal(path);
  ASSERT_FALSE(wal_path.empty());
  auto wal = WalFile::Create(wal_path);
  ASSERT_EQ(wal->open(WalOptions{}), 0);
  ASSERT_EQ(wal->prepare_for_read(), 0);
  while (true) {
    auto record = wal->next();
    ASSERT_TRUE(record.has_value()) << record.error().message();
    if (!record.value().has_value()) break;
    const auto &bytes = record.value().value();
    auto doc = Doc::deserialize(reinterpret_cast<const uint8_t *>(bytes.data()),
                                bytes.size());
    ASSERT_NE(doc, nullptr);
    docs->push_back(std::move(doc));
  }
  ASSERT_EQ(wal->close(), 0);
}

void ExpectOnlyTarget(const Collection::Ptr &collection,
                      const std::string &value) {
  auto fetched = collection->fetch({"target"});
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(fetched.value().at("target"), nullptr);
  EXPECT_EQ(fetched.value().at("target")->get<std::string>("text"), value);

  SearchQuery query;
  query.topk_ = 10;
  query.filter_ = "text != ''";
  auto matches = collection->query(query);
  ASSERT_TRUE(matches.has_value()) << matches.error().message();
  ASSERT_EQ(matches.value().size(), 1u);
  EXPECT_EQ(matches.value().front()->pk_ref(), "target");
  EXPECT_EQ(matches.value().front()->get<std::string>("text"), value);
  auto stats = collection->stats();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  EXPECT_EQ(stats.value().doc_count, 1u);
}

class WalRecoveryDeathTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Re-exec children start with the default style; select threadsafe before
    // InDeathTestChild() interprets their internal death-test flag.
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    // Threadsafe death tests re-exec the fixture. A second crash child must
    // reopen the first child's database instead of deleting it in SetUp.
    if (!::testing::internal::InDeathTestChild()) {
      ailego::FileHelper::RemovePath(path_.c_str());
    }
  }

  void TearDown() override {
    ailego::FileHelper::RemovePath(path_.c_str());
  }

  void check_committed_predecessor(bool separate_segment) {
    ASSERT_EXIT(WriteUpsertsAndExit(path_, true, false, separate_segment),
                ::testing::ExitedWithCode(0), "");
    if (!::testing::internal::InDeathTestChild()) {
      auto recovered_version = VersionManager::Recovery(path_);
      ASSERT_TRUE(recovered_version.has_value());
      const auto version = recovered_version.value()->get_current_version();
      EXPECT_EQ(version.persisted_segment_metas().empty(), !separate_segment);
      if (!separate_segment) {
        EXPECT_FALSE(
            version.writing_segment_meta()->persisted_blocks().empty());
      }
      ASSERT_EQ(
          version.writing_segment_meta()->writing_forward_block()->min_doc_id(),
          1u);

      std::vector<Doc::Ptr> docs;
      ASSERT_NO_FATAL_FAILURE(ReadWalDocuments(path_, &docs));
      ASSERT_EQ(docs.size(), 2u);
      EXPECT_EQ(docs[0]->get_operator(), Operator::UPDATE);
      EXPECT_EQ(docs[0]->doc_id(), 0u);
      EXPECT_EQ(docs[1]->get_operator(), Operator::UPDATE);
      EXPECT_EQ(docs[1]->doc_id(), 1u);

      auto map =
          IDMap::CreateAndOpen("wal_recovery", FindIdMap(path_), false, false);
      ASSERT_NE(map, nullptr);
      // The map can reach disk ahead of the manifest's deletion snapshot.
      // Its latest replay ID no longer identifies committed predecessor ID 0.
      ASSERT_TRUE(map->upsert("target", 2).ok());
      ASSERT_TRUE(map->flush().ok());
    }

    // Both retries must hide ID 0 using the predecessor recorded in the WAL,
    // even if the first recovery exited before flushing the deletion bitmap.
    for (int attempt = 0; attempt < 2; ++attempt) {
      ASSERT_EXIT(
          {
            auto opened = Collection::Open(path_, CollectionOptions{});
            if (!opened.has_value()) {
              std::cerr << opened.error() << std::endl;
              std::_Exit(1);
            }
            ExpectOnlyTarget(opened.value(), "second");
            std::_Exit(::testing::Test::HasFailure() ? 2 : 0);
          },
          ::testing::ExitedWithCode(0), "");
    }

    {
      auto opened = Collection::Open(path_, CollectionOptions{});
      ASSERT_TRUE(opened.has_value()) << opened.error().message();
      ASSERT_NO_FATAL_FAILURE(ExpectOnlyTarget(opened.value(), "second"));
      ASSERT_TRUE(opened.value()->flush().ok());
    }
    CollectionOptions options;
    options.read_only_ = true;
    auto reopened = Collection::Open(path_, options);
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    ASSERT_NO_FATAL_FAILURE(ExpectOnlyTarget(reopened.value(), "second"));
    auto iterator = reopened.value()->create_iterator();
    ASSERT_TRUE(iterator.has_value()) << iterator.error().message();
    auto first = iterator.value()->next();
    ASSERT_TRUE(first.has_value());
    ASSERT_NE(first.value(), nullptr);
    EXPECT_EQ(first.value()->pk_ref(), "target");
    EXPECT_EQ(first.value()->get<std::string>("text"), "second");
    auto end = iterator.value()->next();
    ASSERT_TRUE(end.has_value());
    EXPECT_EQ(end.value(), nullptr);
  }

  const std::string path_{"wal_recovery_regression_db"};
};

TEST_F(WalRecoveryDeathTest, LargeStringAndTrailingDocRecoverFromWal) {
  const std::vector<std::string> ids{"prefix", "large", "suffix"};
  // Exceed the former reader-only limit using an ordinary short ID.
  const std::vector<std::string> values{
      "before", std::string(4 * 1024 * 1024 + 1024, 'v'), "after"};
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(WriteStringDocsAndExit(path_, ids, values),
              ::testing::ExitedWithCode(0), "");
  for (int reopen = 0; reopen < 2; ++reopen) {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto collection = std::move(opened).value();
    auto fetched = collection->fetch(ids);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    for (size_t i = 0; i < ids.size(); ++i) {
      auto found = fetched.value().find(ids[i]);
      ASSERT_NE(found, fetched.value().end());
      ASSERT_NE(found->second, nullptr);
      EXPECT_EQ(found->second->pk_ref(), ids[i]);
      EXPECT_EQ(found->second->get<std::string>("text"), values[i]);
    }
    EXPECT_EQ(collection->stats().value().doc_count, ids.size());
    ASSERT_TRUE(collection->flush().ok());
  }
}

TEST_F(WalRecoveryDeathTest, InvertedBudgetRefusalLeavesWalPrefixUnapplied) {
  CollectionOptions options;
  options.enable_mmap_ = false;
  const std::vector<std::string> ids{"prefix", "large"};
  const std::vector<std::string> values{"small", std::string(1u << 20, 'v')};
  ASSERT_EXIT(WriteStringDocsAndExit(path_, ids, values, options,
                                     std::make_shared<InvertIndexParams>()),
              ::testing::ExitedWithCode(0), "");
  const auto wal_path = FindWal(path_);
  ASSERT_FALSE(wal_path.empty());
  const auto bytes = ReadFileBytes(wal_path);
  const auto idmap_path = FindIdMap(path_);
  ASSERT_FALSE(idmap_path.empty());
  {
    // The crashed writer may have persisted the mappings before exiting.
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, false);
    ASSERT_NE(map, nullptr);
    for (const auto &id : ids) ASSERT_TRUE(map->remove(id).ok());
    ASSERT_TRUE(map->flush().ok());
  }

  {
    // The first row fits, but the second needs over 4 MiB of workspace.
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const auto capacity = pool.capacity();
    ASSERT_EQ(0, pool.init(64u << 20));
    auto restore =
        ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(capacity)); });
    ailego::MemoryReservation pressure;
    ASSERT_GT(pool.available(), 2u << 20);
    pressure.add(pool.available() - (2u << 20));
    auto opened = Collection::Open(path_, options);
    ASSERT_FALSE(opened.has_value());
    EXPECT_EQ(opened.error().code(), StatusCode::RESOURCE_EXHAUSTED);
    const auto &message = opened.error().message();
    EXPECT_NE(message.find("at record 2"), std::string::npos) << message;
    EXPECT_NE(message.find("inverted write budget"), std::string::npos)
        << message;
  }
  EXPECT_EQ(ReadFileBytes(wal_path), bytes);
  {
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, true);
    ASSERT_NE(map, nullptr);
    for (const auto &id : ids) {
      uint64_t mapped_id;
      ASSERT_TRUE(map->get(id, &mapped_id).ok());
      EXPECT_EQ(mapped_id, INVALID_DOC_ID) << id;
    }
  }

  auto opened = Collection::Open(path_, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto fetched = opened.value()->fetch(ids);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(fetched->size(), ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    ASSERT_NE(fetched->at(ids[i]), nullptr);
    EXPECT_EQ(fetched->at(ids[i])->get_ref<std::string>("text"), values[i]);
  }
  ASSERT_TRUE(opened.value()->flush().ok());
}

TEST_F(WalRecoveryDeathTest, IncompleteTailAllowsLaterCrashRecovery) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      WriteStringDocsAndExit(path_, {"prefix", "torn"}, {"before", "tail"}),
      ::testing::ExitedWithCode(0), "");
  if (!::testing::internal::InDeathTestChild()) {
    const auto wal_path = FindWal(path_);
    ASSERT_FALSE(wal_path.empty());
    std::filesystem::resize_file(wal_path,
                                 std::filesystem::file_size(wal_path) - 1);
    const auto tail_bytes = ReadFileBytes(wal_path);
    const auto manifests = ReadManifests(path_);
    ASSERT_FALSE(manifests.empty());
    {
      CollectionOptions options;
      options.read_only_ = true;
      auto opened = Collection::Open(path_, options);
      // Recovery needs writable index stores. A read-only attempt must fail
      // explicitly and leave the WAL and committed manifest untouched.
      ASSERT_FALSE(opened.has_value());
      EXPECT_EQ(opened.error().code(), StatusCode::FAILED_PRECONDITION);
      EXPECT_NE(opened.error().message().find("read_only=false"),
                std::string::npos);
    }
    EXPECT_EQ(ReadFileBytes(wal_path), tail_bytes);
    EXPECT_EQ(ReadManifests(path_), manifests);
  }

  ASSERT_EXIT(
      {
        auto opened = Collection::Open(path_, CollectionOptions{});
        if (!opened.has_value()) {
          std::cerr << opened.error() << std::endl;
          std::_Exit(1);
        }
        Doc doc;
        doc.set_pk("suffix");
        doc.set<std::string>("text", "after");
        std::vector<Doc> docs{doc};
        auto inserted = opened.value()->insert(docs);
        if (!inserted.has_value() || !inserted.value().front().ok())
          std::_Exit(2);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  auto opened = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto fetched = opened.value()->fetch({"prefix", "torn", "suffix"});
  ASSERT_TRUE(fetched.has_value());
  ASSERT_NE(fetched.value().at("prefix"), nullptr);
  ASSERT_NE(fetched.value().at("suffix"), nullptr);
  EXPECT_TRUE(fetched.value().find("torn") == fetched.value().end() ||
              fetched.value().at("torn") == nullptr);
  EXPECT_EQ(opened.value()->stats().value().doc_count, 2);
}

TEST_F(WalRecoveryDeathTest, CorruptWalFailsOpenWithoutReplacingFiles) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      WriteStringDocsAndExit(path_, {"prefix", "broken"}, {"before", "after"}),
      ::testing::ExitedWithCode(0), "");
  const auto wal_path = FindWal(path_);
  ASSERT_FALSE(wal_path.empty());
  {
    std::fstream file(wal_path,
                      std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(file.is_open());
    uint32_t first_length;
    file.seekg(64);
    file.read(reinterpret_cast<char *>(&first_length), sizeof(first_length));
    ASSERT_TRUE(file.good());
    // Damage the second record CRC, keeping its complete framing intact.
    file.seekp(64 + 8 + first_length + 4);
    const uint32_t bad_crc = 0;
    file.write(reinterpret_cast<const char *>(&bad_crc), sizeof(bad_crc));
    ASSERT_TRUE(file.good());
  }
  const auto bytes = ReadFileBytes(wal_path);
  const auto manifests = ReadManifests(path_);
  ASSERT_FALSE(manifests.empty());
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_FALSE(opened.has_value());
    const auto &message = opened.error().message();
    EXPECT_NE(message.find("record 2"), std::string::npos) << message;
    EXPECT_NE(message.find(wal_path), std::string::npos) << message;
    EXPECT_NE(message.find("CRC mismatch"), std::string::npos) << message;
    EXPECT_EQ(ReadFileBytes(wal_path), bytes);
    EXPECT_EQ(ReadManifests(path_), manifests);
  }
}

TEST_F(WalRecoveryDeathTest, CorruptTailDoesNotApplyUpsertPrefix) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(WriteUpsertsAndExit(path_, true, true),
              ::testing::ExitedWithCode(0), "");
  const auto wal_path = FindWal(path_);
  ASSERT_FALSE(wal_path.empty());
  auto bytes = ReadFileBytes(wal_path);
  size_t prefix_end = 64;
  for (int i = 0; i < 2; ++i) {
    uint32_t length;
    ASSERT_GE(bytes.size() - prefix_end, 8u);
    std::memcpy(&length, bytes.data() + prefix_end, sizeof(length));
    prefix_end += 8 + length;
    ASSERT_LE(prefix_end, bytes.size());
  }
  ASSERT_GE(bytes.size() - prefix_end, 8u);
  bytes[prefix_end + 4] ^= 1;  // Corrupt only the trailing record's CRC.
  {
    std::ofstream file(wal_path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), bytes.size());
    ASSERT_TRUE(file.good());
  }
  const auto idmap_path = FindIdMap(path_);
  ASSERT_FALSE(idmap_path.empty());
  {
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, false);
    ASSERT_NE(map, nullptr);
    // The original row is committed as ID 0. Make the pre-recovery mapping
    // deterministic even if RocksDB flushed uncommitted writes before exit.
    ASSERT_TRUE(map->upsert("target", 0).ok());
    map->remove("broken");
    ASSERT_TRUE(map->flush().ok());
  }
  const auto manifests = ReadManifests(path_);
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_FALSE(opened.has_value());
    EXPECT_NE(opened.error().message().find("CRC mismatch"), std::string::npos);
    EXPECT_EQ(ReadFileBytes(wal_path), bytes);
    EXPECT_EQ(ReadManifests(path_), manifests);
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, true);
    ASSERT_NE(map, nullptr);
    uint64_t original_id;
    ASSERT_TRUE(map->get("target", &original_id).ok());
    EXPECT_EQ(original_id, 0u);
    ASSERT_TRUE(map->get("broken", &original_id).ok());
    EXPECT_EQ(original_id, INVALID_DOC_ID);
  }

  // Remove the damaged last record and retry the intact updates.
  std::filesystem::resize_file(wal_path, prefix_end);
  {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto fetched = opened.value()->fetch({"target"});
    ASSERT_TRUE(fetched.has_value());
    ASSERT_NE(fetched.value().at("target"), nullptr);
    EXPECT_EQ(fetched.value().at("target")->get<std::string>("text"), "second");
    EXPECT_EQ(opened.value()->stats().value().doc_count, 1);
    Doc update;
    update.set_pk("target");
    update.set<std::string>("text", "third");
    std::vector<Doc> updates{update};
    auto updated = opened.value()->upsert(updates);
    ASSERT_TRUE(updated.has_value());
    ASSERT_TRUE(updated.value().front().ok());
    ASSERT_TRUE(opened.value()->flush().ok());
  }
  auto reopened = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(reopened.has_value());
  auto fetched = reopened.value()->fetch({"target"});
  ASSERT_TRUE(fetched.has_value());
  ASSERT_NE(fetched.value().at("target"), nullptr);
  EXPECT_EQ(fetched.value().at("target")->get<std::string>("text"), "third");
  EXPECT_EQ(reopened.value()->stats().value().doc_count, 1);
}

TEST_F(WalRecoveryDeathTest, UpsertsReplayEvenWhenIdMapIsAhead) {
  ASSERT_EXIT(WriteUpsertsAndExit(path_, false, false),
              ::testing::ExitedWithCode(0), "");
  if (!::testing::internal::InDeathTestChild()) {
    const auto idmap_path = FindIdMap(path_);
    ASSERT_FALSE(idmap_path.empty());
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, false);
    ASSERT_NE(map, nullptr);
    // Simulate a previous recovery that persisted the second row's ID.
    ASSERT_TRUE(map->upsert("target", 1).ok());
    ASSERT_TRUE(map->flush().ok());
  }
  ASSERT_EXIT(
      {
        auto opened = Collection::Open(path_, CollectionOptions{});
        if (!opened.has_value()) {
          std::cerr << opened.error() << std::endl;
          std::_Exit(1);
        }
        auto fetched = opened.value()->fetch({"target"});
        if (!fetched.has_value() || !fetched.value().at("target") ||
            fetched.value().at("target")->get<std::string>("text") !=
                "second" ||
            opened.value()->stats().value().doc_count != 1)
          std::_Exit(2);
        Doc update;
        update.set_pk("target");
        update.set<std::string>("text", "third");
        std::vector<Doc> updates{update};
        auto updated = opened.value()->upsert(updates);
        if (!updated.has_value() || !updated.value().front().ok())
          std::_Exit(3);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  auto reopened = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto fetched = reopened.value()->fetch({"target"});
  ASSERT_TRUE(fetched.has_value());
  ASSERT_NE(fetched.value().at("target"), nullptr);
  EXPECT_EQ(fetched.value().at("target")->get<std::string>("text"), "third");
  EXPECT_EQ(reopened.value()->stats().value().doc_count, 1);
}

TEST_F(WalRecoveryDeathTest, UpsertsReplacePriorRowInWritingSegment) {
  ASSERT_NO_FATAL_FAILURE(check_committed_predecessor(false));
}

TEST_F(WalRecoveryDeathTest, UpsertsReplacePriorRowInPersistedSegment) {
  ASSERT_NO_FATAL_FAILURE(check_committed_predecessor(true));
}

TEST_F(WalRecoveryDeathTest, UpsertWalRecordsInsertOrUpdatePredecessor) {
  ASSERT_EXIT(WriteUpsertsAndExit(path_, false, false),
              ::testing::ExitedWithCode(0), "");
  std::vector<Doc::Ptr> docs;
  ASSERT_NO_FATAL_FAILURE(ReadWalDocuments(path_, &docs));
  ASSERT_EQ(docs.size(), 2u);
  EXPECT_EQ(docs[0]->get_operator(), Operator::INSERT);
  EXPECT_EQ(docs[0]->pk_ref(), "target");
  EXPECT_EQ(docs[0]->get<std::string>("text"), "first");
  EXPECT_EQ(docs[1]->get_operator(), Operator::UPDATE);
  EXPECT_EQ(docs[1]->doc_id(), 0u);
  EXPECT_EQ(docs[1]->get<std::string>("text"), "second");
}

void FailWalRemoval(const std::string &path, Collection::Ptr *out) {
  CollectionSchema schema("wal_recovery");
  auto field = std::make_shared<FieldSchema>("text", DataType::STRING, false);
  ASSERT_TRUE(schema.add_field(field).ok());
  auto created = Collection::CreateAndOpen(path, schema, CollectionOptions{});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto collection = std::move(created).value();
  std::vector<Doc> docs(1);
  docs.front().set_pk("target");
  docs.front().set<std::string>("text", "first");
  auto inserted = collection->insert(docs);
  ASSERT_TRUE(inserted.has_value());
  ASSERT_EQ(inserted->size(), 1u);
  ASSERT_TRUE(inserted->front().ok());

  // The open file can still be flushed, but removing a directory as a file
  // fails even when the test runs as root.
  const auto wal = FindWal(path);
  ASSERT_FALSE(wal.empty());
  std::filesystem::rename(wal, wal + ".saved");
  ASSERT_TRUE(std::filesystem::create_directory(wal));
  const auto failure = collection->flush();
  ASSERT_EQ(failure.code(), StatusCode::INTERNAL_ERROR);
  ASSERT_NE(failure.message().find("remove WAL"), std::string::npos);
  const auto checkpoint = ReadManifests(path);

  EXPECT_EQ(collection->flush(), failure);
  docs.front().set_pk("blocked");
  auto blocked = collection->insert(docs);
  ASSERT_TRUE(blocked.has_value());
  ASSERT_EQ(blocked->size(), 1u);
  EXPECT_EQ(blocked->front(), failure);
  EXPECT_EQ(ReadManifests(path), checkpoint);

  ASSERT_TRUE(std::filesystem::remove(wal));
  std::filesystem::rename(wal + ".saved", wal);
  *out = std::move(collection);
}

TEST_F(WalRecoveryDeathTest, CheckpointSurvivesFailedWalRemoval) {
  ASSERT_EXIT(
      {
        Collection::Ptr collection;
        FailWalRemoval(path_, &collection);
        // Exit before close() can retry removal of the restored WAL.
        std::_Exit(::testing::Test::HasFailure() ? 1 : 0);
      },
      ::testing::ExitedWithCode(0), "");
  ASSERT_FALSE(FindWal(path_).empty());
  CollectionOptions options;
  options.read_only_ = true;
  auto opened = Collection::Open(path_, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ASSERT_NO_FATAL_FAILURE(ExpectOnlyTarget(opened.value(), "first"));
}

TEST_F(WalRecoveryDeathTest, FlushRetriesFailedWalRemoval) {
  Collection::Ptr collection;
  ASSERT_NO_FATAL_FAILURE(FailWalRemoval(path_, &collection));
  const auto checkpoint = ReadManifests(path_);
  ASSERT_TRUE(collection->flush().ok());
  EXPECT_TRUE(FindWal(path_).empty());
  EXPECT_EQ(ReadManifests(path_), checkpoint);
  auto deleted = collection->delete_({"target"});
  ASSERT_TRUE(deleted.has_value());
  ASSERT_EQ(deleted->size(), 1u);
  EXPECT_TRUE(deleted->front().ok()) << deleted->front().message();
}

TEST_F(WalRecoveryDeathTest, AppendRetriesFailedWalRemoval) {
  Collection::Ptr collection;
  ASSERT_NO_FATAL_FAILURE(FailWalRemoval(path_, &collection));
  const auto wal = FindWal(path_);
  ASSERT_FALSE(wal.empty());
  std::vector<Doc> docs(1);
  docs.front().set_pk("target");
  docs.front().set<std::string>("text", "second");
  auto updated = collection->update(docs);
  ASSERT_TRUE(updated.has_value());
  ASSERT_EQ(updated->size(), 1u);
  ASSERT_TRUE(updated->front().ok()) << updated->front().message();
  EXPECT_FALSE(std::filesystem::exists(wal));
  ASSERT_FALSE(FindWal(path_).empty());
  ASSERT_TRUE(collection->close().ok());
  auto reopened = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  ASSERT_NO_FATAL_FAILURE(ExpectOnlyTarget(reopened.value(), "second"));
}

enum class InvalidPayload {
  Truncated,
  WrongFieldType,
  UnknownOperator,
  UpdateFutureRow,
  DeleteFutureRow,
  UnresolvedUpsert,
};

class InvalidWalPayloadDeathTest
    : public WalRecoveryDeathTest,
      public ::testing::WithParamInterface<InvalidPayload> {};

TEST_P(InvalidWalPayloadDeathTest, FailsBeforeApplyingValidPrefix) {
  ASSERT_EXIT(WriteUpsertsAndExit(path_, true, true),
              ::testing::ExitedWithCode(0), "");
  std::vector<Doc::Ptr> docs;
  ASSERT_NO_FATAL_FAILURE(ReadWalDocuments(path_, &docs));
  ASSERT_EQ(docs.size(), 3u);
  const auto invalid = GetParam();
  auto expected_code = StatusCode::INTERNAL_ERROR;
  std::string expected_message = "Cannot decode the document payload";
  switch (invalid) {
    case InvalidPayload::Truncated:
      expected_message += " (3 bytes)";
      break;
    case InvalidPayload::WrongFieldType:
      docs.back()->set<int32_t>("text", 42);
      expected_message = "type mismatch";
      break;
    case InvalidPayload::UnknownOperator:
      docs.back()->set_operator(static_cast<Operator>(99));
      break;
    case InvalidPayload::UpdateFutureRow:
    case InvalidPayload::DeleteFutureRow:
      docs.back()->set_operator(invalid == InvalidPayload::UpdateFutureRow
                                    ? Operator::UPDATE
                                    : Operator::DELETE);
      docs.back()->set_doc_id(std::numeric_limits<uint64_t>::max());
      expected_message =
          invalid == InvalidPayload::UpdateFutureRow ? "UPDATE" : "DELETE";
      expected_message += " references document ID " +
                          std::to_string(docs.back()->doc_id()) +
                          ". Expected an ID below 3.";
      break;
    case InvalidPayload::UnresolvedUpsert:
      docs.back()->set_operator(Operator::UPSERT);
      expected_code = StatusCode::NOT_SUPPORTED;
      expected_message = "Cannot replay UPSERT";
      break;
  }
  const auto wal_path = FindWal(path_);
  auto wal = WalFile::Create(wal_path);
  ASSERT_EQ(wal->remove(), 0);
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(wal->open(options), 0);
  for (size_t i = 0; i < docs.size(); ++i) {
    auto payload = docs[i]->serialize();
    if (invalid == InvalidPayload::Truncated && i + 1 == docs.size()) {
      payload.resize(3);
    }
    // Recompute the CRC so validation must inspect the document, not just the
    // WAL frame. A valid prefix must remain unapplied even after retrying open.
    ASSERT_EQ(wal->append(std::string(payload.begin(), payload.end())), 0);
  }
  ASSERT_EQ(wal->close(), 0);
  const auto idmap_path = FindIdMap(path_);
  ASSERT_FALSE(idmap_path.empty());
  {
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, false);
    ASSERT_NE(map, nullptr);
    ASSERT_TRUE(map->upsert("target", 0).ok());
    map->remove("broken");
    ASSERT_TRUE(map->flush().ok());
  }
  const auto bytes = ReadFileBytes(wal_path);
  const auto manifests = ReadManifests(path_);
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_FALSE(opened.has_value());
    EXPECT_EQ(opened.error().code(), expected_code);
    const auto &message = opened.error().message();
    EXPECT_NE(message.find("segment 0 at record 3"), std::string::npos)
        << message;
    EXPECT_NE(message.find(wal_path), std::string::npos) << message;
    EXPECT_NE(message.find(expected_message), std::string::npos) << message;
    EXPECT_EQ(ReadFileBytes(wal_path), bytes);
    EXPECT_EQ(ReadManifests(path_), manifests);
    auto map = IDMap::CreateAndOpen("wal_recovery", idmap_path, false, true);
    ASSERT_NE(map, nullptr);
    uint64_t id;
    ASSERT_TRUE(map->get("target", &id).ok());
    EXPECT_EQ(id, 0u);
    ASSERT_TRUE(map->get("broken", &id).ok());
    EXPECT_EQ(id, INVALID_DOC_ID);
  }
}

INSTANTIATE_TEST_SUITE_P(InvalidDocuments, InvalidWalPayloadDeathTest,
                         ::testing::Values(InvalidPayload::Truncated,
                                           InvalidPayload::WrongFieldType,
                                           InvalidPayload::UnknownOperator,
                                           InvalidPayload::UpdateFutureRow,
                                           InvalidPayload::DeleteFutureRow,
                                           InvalidPayload::UnresolvedUpsert));

class WalBlockBoundaryDeathTest
    : public WalRecoveryDeathTest,
      public ::testing::WithParamInterface<Operator> {};

TEST_P(WalBlockBoundaryDeathTest, PendingWriteSurvivesBlockRotation) {
  const auto operation = GetParam();
  ASSERT_EXIT(
      {
        CollectionSchema schema("wal_recovery");
        if (!schema
                 .add_field(std::make_shared<FieldSchema>(
                     "text", DataType::STRING, false))
                 .ok())
          std::_Exit(1);
        CollectionOptions options;
        options.max_buffer_size_ = 1;  // The first row fills the block.
        auto created = Collection::CreateAndOpen(path_, schema, options);
        if (!created.has_value()) std::_Exit(2);
        Doc doc;
        doc.set_pk("target");
        doc.set<std::string>("text", "first");
        std::vector<Doc> first{doc};
        auto inserted = created.value()->insert(first);
        if (!inserted.has_value() || !inserted.value().front().ok())
          std::_Exit(3);
        if (operation == Operator::INSERT) doc.set_pk("suffix");
        doc.set<std::string>("text", "second");
        std::vector<Doc> second{doc};
        auto written =
            operation == Operator::INSERT   ? created.value()->insert(second)
            : operation == Operator::UPDATE ? created.value()->update(second)
                                            : created.value()->upsert(second);
        if (!written.has_value() || !written.value().front().ok())
          std::_Exit(4);
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");
  ASSERT_FALSE(FindWal(path_).empty());
  for (int reopen = 0; reopen < 2; ++reopen) {
    auto opened = Collection::Open(path_, CollectionOptions{});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    if (operation == Operator::INSERT) {
      auto fetched = opened.value()->fetch({"target", "suffix"});
      ASSERT_TRUE(fetched.has_value());
      ASSERT_NE(fetched.value().at("target"), nullptr);
      ASSERT_NE(fetched.value().at("suffix"), nullptr);
      EXPECT_EQ(fetched.value().at("target")->get<std::string>("text"),
                "first");
      EXPECT_EQ(fetched.value().at("suffix")->get<std::string>("text"),
                "second");
      EXPECT_EQ(opened.value()->stats().value().doc_count, 2u);
    } else {
      ASSERT_NO_FATAL_FAILURE(ExpectOnlyTarget(opened.value(), "second"));
    }
    ASSERT_TRUE(opened.value()->flush().ok());
  }
}

INSTANTIATE_TEST_SUITE_P(WriteOperations, WalBlockBoundaryDeathTest,
                         ::testing::Values(Operator::INSERT, Operator::UPDATE,
                                           Operator::UPSERT));

}  // namespace
}  // namespace zvec
