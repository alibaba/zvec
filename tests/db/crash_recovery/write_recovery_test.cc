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


#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc.h>
#include <zvec/db/schema.h>
#include "db/common/file_helper.h"
#include "db/index/common/version_manager.h"
#include "tests/test_util.h"
#include "utility.h"

#ifdef _WIN32
#include <process.h>
#include <windows.h>
typedef HANDLE pid_t;
#define SIGKILL 9
#define WIFEXITED(status) true
#define WEXITSTATUS(status) (status)
#define WIFSIGNALED(status) ((status) != 0)
#endif


namespace zvec {


static std::string data_generator_bin;
const std::string collection_name{"write_recovery_test"};
const std::string dir_path{"write_recovery_test_db"};
const zvec::CollectionOptions options{false, true, 256 * 1024};


static std::string LocateDataGenerator() {
  return LocateBinary("data_generator");
}


/**
 * Internal helper to execute the data generator process.
 * If 'kill_after_seconds' is greater than 0, the process will be forcibly
 * terminated after the specified duration to simulate a crash.
 */
void ExecuteProcess(const std::string &start, const std::string &end,
                    const std::string &op, const std::string &version,
                    int kill_after_seconds = -1) {
  bool should_crash = kill_after_seconds >= 0;

#ifdef _WIN32
  // 1. Build the command line string with quotes to handle paths with spaces
  std::string cmd_str = data_generator_bin + " --path " + dir_path +
                        " --start " + start + " --end " + end + " --op " + op +
                        " --version " + version;

  STARTUPINFOA si = {sizeof(si)};
  PROCESS_INFORMATION pi;

  std::cout << cmd_str << std::endl;

  std::vector<char> cmd_buf(cmd_str.begin(), cmd_str.end());
  cmd_buf.push_back('\0');
  if (!CreateProcessA(NULL, cmd_buf.data(), NULL, NULL, FALSE, 0, NULL, NULL,
                      &si, &pi)) {
    FAIL() << "CreateProcess failed (" << GetLastError() << ")";
  }

  if (should_crash) {
    std::this_thread::sleep_for(std::chrono::seconds(kill_after_seconds));
    // Simulate a crash by killing the process
    TerminateProcess(pi.hProcess, 1);
  }

  WaitForSingleObject(pi.hProcess, INFINITE);

  DWORD exit_code;
  GetExitCodeProcess(pi.hProcess, &exit_code);
  CloseHandle(pi.hProcess);
  CloseHandle(pi.hThread);

  if (should_crash) {
    // In crash tests, we expect the process to have been terminated
    ASSERT_NE(exit_code, 0) << "Process was expected to crash/terminate.";
  } else {
    ASSERT_EQ(exit_code, 0) << "Process failed with exit code: " << exit_code;
  }

#else
  // POSIX Implementation
  pid_t pid = fork();
  ASSERT_GE(pid, 0);

  if (pid == 0) {  // Child process
    // Use a vector to manage arguments cleanly
    std::vector<const char *> args = {data_generator_bin.c_str(),
                                      "--path",
                                      dir_path.c_str(),
                                      "--start",
                                      start.c_str(),
                                      "--end",
                                      end.c_str(),
                                      "--op",
                                      op.c_str(),
                                      "--version",
                                      version.c_str(),
                                      nullptr};
    execvp(args[0], const_cast<char *const *>(args.data()));
    perror("execvp failed");
    _exit(1);
  }

  int status;
  if (should_crash) {
    std::this_thread::sleep_for(std::chrono::seconds(kill_after_seconds));
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFSIGNALED(status)) << "Process did not crash as expected.";
  } else {
    waitpid(pid, &status, 0);
    ASSERT_TRUE(WIFEXITED(status)) << "Process exited abnormally.";
    ASSERT_EQ(WEXITSTATUS(status), 0);
  }
#endif
}

// Public API 1: Normal execution
void RunGenerator(const std::string &start, const std::string &end,
                  const std::string &op, const std::string &version) {
  ExecuteProcess(start, end, op, version);
}

// Public API 2: Execution with simulated crash
void RunGeneratorAndCrash(const std::string &start, const std::string &end,
                          const std::string &op, const std::string &version,
                          int seconds) {
  ExecuteProcess(start, end, op, version, seconds);
}


class CrashRecoveryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ::testing::FLAGS_gtest_death_test_style = "threadsafe";
    zvec::test_util::RemoveTestPath("./write_recovery_test_db");
    ASSERT_NO_THROW(data_generator_bin = LocateDataGenerator());
  }

  void TearDown() override {
    zvec::test_util::RemoveTestPath("./write_recovery_test_db");
  }
};


static CollectionSchema MakeRecoverySchema() {
  return {collection_name,
          {std::make_shared<FieldSchema>("value", DataType::INT32, false)}};
}

static Doc MakeRecoveryDoc(const std::string &key, int32_t value) {
  Doc doc;
  doc.set_pk(key);
  doc.set<int32_t>("value", value);
  return doc;
}

static void UpsertDocs(Collection &collection, std::vector<Doc> docs) {
  auto result = collection.upsert(docs);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), docs.size());
  for (const auto &status : *result) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
}

static void FailWritesBeforeIdMapWrite(Collection &collection,
                                       std::vector<Doc> docs,
                                       Operator op = Operator::UPSERT) {
  auto manifest = VersionManager::Recovery(dir_path);
  ASSERT_TRUE(manifest.has_value()) << manifest.error().message();
  auto segment = (*manifest)->get_current_version().writing_segment_meta();
  auto path = FileHelper::MakeForwardBlockPath(
      dir_path, segment->id(), segment->writing_forward_block()->id());
  ASSERT_TRUE(std::filesystem::create_directory(path));
  auto results = op == Operator::UPDATE ? collection.update(docs)
                                        : collection.upsert(docs);
  ASSERT_TRUE(results.has_value()) << results.error().message();
  ASSERT_EQ(results->size(), docs.size());
  for (const auto &status : *results) {
    ASSERT_FALSE(status.ok());
    ASSERT_NE(status.message().find(path), std::string::npos)
        << status.message();
  }
  ASSERT_TRUE(std::filesystem::remove(path));
}

static void ExpectRecoveredRows(
    Collection &collection, const std::map<std::string, int32_t> &expected) {
  auto stats = collection.stats();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  EXPECT_EQ(stats->doc_count, expected.size());
  for (const auto &[key, value] : expected) {
    auto fetched = collection.fetch({key});
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    auto row = fetched->find(key);
    ASSERT_NE(row, fetched->end()) << key;
    ASSERT_NE(row->second, nullptr) << key;
    EXPECT_EQ(row->second->get<int32_t>("value"), value) << key;
  }

  SearchQuery query;
  query.topk_ = 10;
  query.filter_ = "value >= 0";
  auto rows = collection.query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  std::map<std::string, int32_t> actual;
  for (const auto &row : *rows) {
    auto value = row->get<int32_t>("value");
    ASSERT_TRUE(value.has_value());
    EXPECT_TRUE(actual.emplace(row->pk(), *value).second) << row->pk();
  }
  EXPECT_EQ(actual, expected);
}

TEST_F(CrashRecoveryTest, InsertAtBlockRotationSurvivesClose) {
  const CollectionOptions small_block{false, true, 1};
  auto created =
      Collection::CreateAndOpen(dir_path, MakeRecoverySchema(), small_block);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  // The first row fills the block. Stop as soon as the next insert succeeds.
  std::vector<Doc> docs{MakeRecoveryDoc("first", 1),
                        MakeRecoveryDoc("next", 2)};
  auto result = (*created)->insert(docs);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  ASSERT_EQ(result->size(), 2u);
  ASSERT_TRUE(result->at(0).ok()) << result->at(0).message();
  ASSERT_TRUE(result->at(1).ok()) << result->at(1).message();
  auto status = (*created)->close();
  ASSERT_TRUE(status.ok()) << status.message();

  auto opened = Collection::Open(dir_path, small_block);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ExpectRecoveredRows(**opened, {{"first", 1}, {"next", 2}});
}

class ReplacementAtBlockRotationTest
    : public CrashRecoveryTest,
      public ::testing::WithParamInterface<Operator> {};

TEST_P(ReplacementAtBlockRotationTest, SurvivesProcessExit) {
  const CollectionOptions small_block{false, true, 1};
  ASSERT_EXIT(
      {
        auto created = Collection::CreateAndOpen(dir_path, MakeRecoverySchema(),
                                                 small_block);
        ASSERT_TRUE(created.has_value()) << created.error().message();
        ASSERT_NO_FATAL_FAILURE(
            UpsertDocs(**created, {MakeRecoveryDoc("updated", 1)}));
        std::vector<Doc> docs{MakeRecoveryDoc("updated", 2)};
        auto result = GetParam() == Operator::UPDATE ? (*created)->update(docs)
                                                     : (*created)->upsert(docs);
        ASSERT_TRUE(result.has_value()) << result.error().message();
        ASSERT_EQ(result->size(), 1u);
        ASSERT_TRUE(result->front().ok()) << result->front().message();
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  auto opened = Collection::Open(dir_path, small_block);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ExpectRecoveredRows(**opened, {{"updated", 2}});
}

INSTANTIATE_TEST_SUITE_P(WriteRecovery, ReplacementAtBlockRotationTest,
                         ::testing::Values(Operator::UPDATE, Operator::UPSERT));

TEST_F(CrashRecoveryTest, ReplayedBlockRetainsItsRowIdRangeAfterFlush) {
  ASSERT_EXIT(
      {
        auto created =
            Collection::CreateAndOpen(dir_path, MakeRecoverySchema(), options);
        ASSERT_TRUE(created.has_value()) << created.error().message();
        ASSERT_NO_FATAL_FAILURE(UpsertDocs(
            **created, {MakeRecoveryDoc("a", 0), MakeRecoveryDoc("b", 1),
                        MakeRecoveryDoc("c", 2)}));
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  // A smaller live buffer must not split the source WAL while replaying it.
  auto opened = Collection::Open(dir_path, CollectionOptions{false, true, 1});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto status = (*opened)->flush();
  ASSERT_TRUE(status.ok()) << status.message();
  ExpectRecoveredRows(**opened, {{"a", 0}, {"b", 1}, {"c", 2}});
  auto manifest = VersionManager::Recovery(dir_path);
  ASSERT_TRUE(manifest.has_value()) << manifest.error().message();
  auto segment = (*manifest)->get_current_version().writing_segment_meta();
  ASSERT_NE(segment, nullptr);
  ASSERT_EQ(segment->persisted_blocks().size(), 1u);
  const auto &block = segment->persisted_blocks().front();
  EXPECT_EQ(block.min_doc_id(), 0u);
  EXPECT_EQ(block.max_doc_id(), 2u);
  EXPECT_EQ(block.doc_count(), 3u);
  ASSERT_TRUE(segment->writing_forward_block().has_value());
  EXPECT_EQ(segment->writing_forward_block()->min_doc_id(), 3u);
}

TEST_F(CrashRecoveryTest, FailedReplacementsPreserveOldRowsAcrossClose) {
  auto created =
      Collection::CreateAndOpen(dir_path, MakeRecoverySchema(), options);
  ASSERT_TRUE(created.has_value()) << created.error().message();
  ASSERT_NO_FATAL_FAILURE(UpsertDocs(
      **created,
      {MakeRecoveryDoc("updated", 1), MakeRecoveryDoc("upserted", 2)}));
  ASSERT_TRUE((*created)->flush().ok());

  ASSERT_NO_FATAL_FAILURE(FailWritesBeforeIdMapWrite(
      **created, {MakeRecoveryDoc("updated", 3)}, Operator::UPDATE));
  ASSERT_NO_FATAL_FAILURE(FailWritesBeforeIdMapWrite(
      **created, {MakeRecoveryDoc("upserted", 4)}, Operator::UPSERT));
  const std::map<std::string, int32_t> expected{{"updated", 1},
                                                {"upserted", 2}};
  ExpectRecoveredRows(**created, expected);
  ASSERT_TRUE((*created)->close().ok());

  auto opened = Collection::Open(dir_path, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ExpectRecoveredRows(**opened, expected);
}

TEST_F(CrashRecoveryTest, RetriedUpsertsHideEarlierWalVersions) {
  ASSERT_EXIT(
      {
        auto created =
            Collection::CreateAndOpen(dir_path, MakeRecoverySchema(), options);
        ASSERT_TRUE(created.has_value()) << created.error().message();
        ASSERT_NO_FATAL_FAILURE(
            UpsertDocs(**created, {MakeRecoveryDoc("existing", 0)}));
        ASSERT_TRUE((*created)->flush().ok());

        ASSERT_NO_FATAL_FAILURE(FailWritesBeforeIdMapWrite(
            **created,
            {MakeRecoveryDoc("fresh", 1), MakeRecoveryDoc("existing", 2)}));

        ASSERT_NO_FATAL_FAILURE(UpsertDocs(
            **created,
            {MakeRecoveryDoc("fresh", 3), MakeRecoveryDoc("existing", 4)}));
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  auto opened = Collection::Open(dir_path, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ExpectRecoveredRows(**opened, {{"fresh", 3}, {"existing", 4}});
}

TEST_F(CrashRecoveryTest, FilterDeleteRecoversAfterFlushingAFailedWrite) {
  ASSERT_EXIT(
      {
        auto created =
            Collection::CreateAndOpen(dir_path, MakeRecoverySchema(), options);
        ASSERT_TRUE(created.has_value()) << created.error().message();
        ASSERT_NO_FATAL_FAILURE(FailWritesBeforeIdMapWrite(
            **created, {MakeRecoveryDoc("failed", 0)}));
        auto status = (*created)->flush();
        ASSERT_TRUE(status.ok()) << status.message();

        std::vector<Doc> docs(
            {MakeRecoveryDoc("remove", 1), MakeRecoveryDoc("keep", 2)});
        auto inserted = (*created)->insert(docs);
        ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
        ASSERT_EQ(inserted->size(), 2u);
        ASSERT_TRUE(inserted->at(0).ok());
        ASSERT_TRUE(inserted->at(1).ok());
        // Filter deletion records the live row's numeric ID in the new WAL.
        status = (*created)->delete_by_filter("value = 1");
        ASSERT_TRUE(status.ok()) << status.message();
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  auto opened = Collection::Open(dir_path, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  ExpectRecoveredRows(**opened, {{"keep", 2}});
  auto deleted = (*opened)->fetch({"remove"});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  EXPECT_EQ(deleted->at("remove"), nullptr);
}

TEST_F(CrashRecoveryTest, Utf8AndLongIdsRecoverFromUnflushedWal) {
  const std::vector<std::string> ids{u8"订单:😀",
                                     std::string(1021, 'x') + u8"中", " doc ",
                                     u8"café", u8"cafe\u0301"};
  // Re-exec the child before starting collection threads. Exit without stack
  // unwinding so Collection destruction cannot flush the writing segment.
  ASSERT_EXIT(
      {
        CollectionSchema schema(u8"恢复 集合");
        if (!schema
                 .add_field(std::make_shared<FieldSchema>(
                     "value", DataType::INT32, false))
                 .ok()) {
          std::_Exit(1);
        }
        auto created =
            Collection::CreateAndOpen(dir_path, schema, CollectionOptions{});
        if (!created.has_value()) std::_Exit(2);
        auto collection = std::move(created).value();
        std::vector<Doc> docs;
        for (size_t i = 0; i < ids.size(); ++i) {
          Doc doc;
          doc.set_pk(ids[i]);
          doc.set<int32_t>("value", static_cast<int32_t>(i));
          docs.push_back(std::move(doc));
        }
        auto inserted = collection->insert(docs);
        if (!inserted.has_value()) std::_Exit(3);
        for (const auto &status : inserted.value()) {
          if (!status.ok()) std::_Exit(4);
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  auto opened = Collection::Open(dir_path, CollectionOptions{});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto collection = std::move(opened).value();
  EXPECT_EQ(collection->schema().value().name(), u8"恢复 集合");
  auto fetched = collection->fetch(ids);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(fetched.value().size(), ids.size());
  for (size_t i = 0; i < ids.size(); ++i) {
    const auto found = fetched.value().find(ids[i]);
    ASSERT_NE(found, fetched.value().end());
    ASSERT_NE(found->second, nullptr);
    EXPECT_EQ(found->second->pk_ref(), ids[i]);
    EXPECT_EQ(found->second->get<int32_t>("value"), static_cast<int32_t>(i));
  }
  auto status = collection->flush();
  ASSERT_TRUE(status.ok()) << status.message();
  collection.reset();
  auto reopened = Collection::Open(dir_path, CollectionOptions{});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  EXPECT_EQ(reopened.value()->stats().value().doc_count, ids.size());
}

TEST_F(CrashRecoveryTest, BasicInsertAndReopen) {
  {
    auto schema = CreateTestSchema(collection_name);
    auto result = Collection::CreateAndOpen(dir_path, *schema, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    collection.reset();
  }

  RunGenerator("0", "5000", "insert", "0");
  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value());
  auto collection = result.value();
  ASSERT_EQ(collection->stats().value().doc_count, 5000)
      << "Document count mismatch";
}


TEST_F(CrashRecoveryTest, CrashRecoveryDuringInsertion) {
  {
    auto schema = CreateTestSchema(collection_name);
    auto result = Collection::CreateAndOpen(dir_path, *schema, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    collection.reset();
  }

  RunGeneratorAndCrash("0", "10000", "insert", "0", 5);

  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value()) << "Failed to reopen collection after crash. "
                                     "Recovery mechanism may be broken.";
  auto collection = result.value();
  uint64_t doc_count{collection->stats().value().doc_count};
  ASSERT_GT(doc_count, 800)
      << "Document count is too low after 5s of insertion and recovery";

  for (uint64_t doc_id = 0; doc_id < doc_count; doc_id++) {
    const auto expected_doc = CreateTestDoc(doc_id, 0);
    std::vector<std::string> pks{};
    pks.emplace_back(expected_doc.pk());
    if (auto res = collection->fetch(pks); res) {
      auto map = res.value();
      if (map.find(expected_doc.pk()) == map.end()) {
        FAIL() << "Returned map does not contain doc[" << expected_doc.pk()
               << "]";
      }
      const auto actual_doc = map.at(expected_doc.pk());
      ASSERT_EQ(*actual_doc, expected_doc)
          << "Data mismatch for doc[" << expected_doc.pk() << "]";
    } else {
      FAIL() << "Failed to fetch doc[" << expected_doc.pk() << "]";
    }
  }
}


TEST_F(CrashRecoveryTest, OptimizeAfterCrashRecoveryPersistsReplayedData) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        auto writer_options = options;
        writer_options.wal_sync_interval_ms_ = 0;
        auto created = Collection::CreateAndOpen(
            dir_path, *CreateTestSchema(collection_name), writer_options);
        if (!created) {
          std::_Exit(1);
        }
        // Leave one manually synced record and one pending record in the WAL.
        for (int i = 0; i < 2; ++i) {
          std::vector<Doc> docs{CreateTestDoc(i, 0)};
          auto written = (*created)->insert(docs);
          if (!written || !written->at(0).ok()) {
            std::_Exit(2);
          }
          if (i == 0 && !(*created)->sync_wal().ok()) {
            std::_Exit(3);
          }
        }
        std::_Exit(0);
      },
      ::testing::ExitedWithCode(0), "");

  uint64_t recovered_doc_count = 0;
  {
    auto result = Collection::Open(dir_path, options);
    ASSERT_TRUE(result.has_value())
        << "Failed to reopen collection after crash recovery";
    auto collection = result.value();

    recovered_doc_count = collection->stats().value().doc_count;
    ASSERT_EQ(recovered_doc_count, 2u);

    auto status = collection->optimize();
    ASSERT_TRUE(status.ok()) << status.message();
    ASSERT_EQ(collection->stats().value().doc_count, recovered_doc_count);
  }

  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value())
      << "Failed to reopen collection after optimizing recovered data";
  ASSERT_EQ(result.value()->stats().value().doc_count, recovered_doc_count)
      << "Optimize discarded documents restored from the WAL";
}


TEST_F(CrashRecoveryTest, CrashRecoveryDuringUpsert) {
  {
    auto schema = CreateTestSchema(collection_name);
    auto result = Collection::CreateAndOpen(dir_path, *schema, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    collection.reset();
  }

  RunGenerator("0", "5000", "insert", "0");
  {
    auto result = Collection::Open(dir_path, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    ASSERT_EQ(collection->stats().value().doc_count, 5000)
        << "Document count mismatch";
  }

  RunGeneratorAndCrash("4500", "20000", "upsert", "1", 5);

  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value()) << "Failed to reopen collection after crash. "
                                     "Recovery mechanism may be broken.";
  auto collection = result.value();
  uint64_t doc_count{collection->stats().value().doc_count};
  ASSERT_GT(doc_count, 6000)
      << "Document count is too low after 5s of insertion and recovery";

  for (uint64_t doc_id = 0; doc_id < doc_count; doc_id++) {
    Doc expected_doc;
    if (doc_id < 4500) {
      expected_doc = CreateTestDoc(doc_id, 0);
    } else {
      expected_doc = CreateTestDoc(doc_id, 1);
    }
    std::vector<std::string> pks{};
    pks.emplace_back(expected_doc.pk());
    if (auto res = collection->fetch(pks); res) {
      auto map = res.value();
      if (map.find(expected_doc.pk()) == map.end()) {
        FAIL() << "Returned map does not contain doc[" << expected_doc.pk()
               << "]";
      }
      const auto actual_doc = map.at(expected_doc.pk());
      ASSERT_EQ(*actual_doc, expected_doc)
          << "Data mismatch for doc[" << expected_doc.pk() << "]";
    } else {
      FAIL() << "Failed to fetch doc[" << expected_doc.pk() << "]";
    }
  }
}


TEST_F(CrashRecoveryTest, CrashRecoveryDuringUpdate) {
  {
    auto schema = CreateTestSchema(collection_name);
    auto result = Collection::CreateAndOpen(dir_path, *schema, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    collection.reset();
  }

  RunGenerator("0", "18000", "upsert", "0");
  {
    auto result = Collection::Open(dir_path, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    ASSERT_EQ(collection->stats().value().doc_count, 18000)
        << "Document count mismatch";
  }

  RunGeneratorAndCrash("3000", "15000", "update", "3", 4);

  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value()) << "Failed to reopen collection after crash. "
                                     "Recovery mechanism may be broken.";
  auto collection = result.value();
  uint64_t doc_count{collection->stats().value().doc_count};
  ASSERT_EQ(doc_count, 18000) << "Document count mismatch after crash recovery";

  // Verify docs before the update range are untouched
  for (int doc_id = 0; doc_id < 3000; doc_id++) {
    Doc expected_doc = CreateTestDoc(doc_id, 0);
    std::vector<std::string> pks{expected_doc.pk()};
    auto res = collection->fetch(pks);
    ASSERT_TRUE(res.has_value())
        << "Failed to fetch doc[" << expected_doc.pk() << "]";
    auto map = res.value();
    ASSERT_NE(map.find(expected_doc.pk()), map.end())
        << "Returned map does not contain doc[" << expected_doc.pk() << "]";
    const auto actual_doc = map.at(expected_doc.pk());
    ASSERT_EQ(*actual_doc, expected_doc)
        << "Data mismatch for doc[" << expected_doc.pk() << "]";
  }

  // For docs in the update range [3000, 15000), verify consistency:
  // Updates are sequential, so there must be a boundary where all docs
  // before it are version 3 (updated) and all docs after are version 0.
  bool found_boundary = false;
  int boundary_id = -1;
  for (int doc_id = 3000; doc_id < 15000; doc_id++) {
    std::string pk = "pk_" + std::to_string(doc_id);
    std::vector<std::string> pks{pk};
    auto res = collection->fetch(pks);
    ASSERT_TRUE(res.has_value()) << "Failed to fetch doc[" << pk << "]";
    auto map = res.value();
    ASSERT_NE(map.find(pk), map.end())
        << "Returned map does not contain doc[" << pk << "]";
    const auto actual_doc = map.at(pk);

    Doc version0_doc = CreateTestDoc(doc_id, 0);
    Doc version3_doc = CreateTestDoc(doc_id, 3);

    if (!found_boundary) {
      if (*actual_doc == version0_doc) {
        // Found the boundary: this doc was NOT updated
        found_boundary = true;
        boundary_id = doc_id;
      } else {
        ASSERT_EQ(*actual_doc, version3_doc)
            << "Doc[" << pk << "] is neither version 0 nor version 3";
      }
    } else {
      // After boundary, all docs must be version 0 (not yet updated)
      ASSERT_EQ(*actual_doc, version0_doc)
          << "Doc[" << pk << "] after boundary (" << boundary_id
          << ") should be version 0 but isn't";
    }
  }

  // The crash happened after 4s; at least some docs should have been updated
  if (!found_boundary) {
    // All docs in range were updated (crash happened very late) - that's fine
  } else {
    ASSERT_GT(boundary_id, 3000)
        << "No documents were updated before crash - process may not have "
           "started in time";
  }
}


TEST_F(CrashRecoveryTest, CrashRecoveryDuringDelete) {
  {
    auto schema = CreateTestSchema(collection_name);
    auto result = Collection::CreateAndOpen(dir_path, *schema, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    collection.reset();
  }

  RunGenerator("0", "18000", "insert", "0");
  {
    auto result = Collection::Open(dir_path, options);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    auto collection = result.value();
    ASSERT_EQ(collection->stats().value().doc_count, 18000)
        << "Document count mismatch";
  }

  RunGeneratorAndCrash("3000", "15000", "delete", "0", 4);

  auto result = Collection::Open(dir_path, options);
  ASSERT_TRUE(result.has_value()) << "Failed to reopen collection after crash. "
                                     "Recovery mechanism may be broken.";
  auto collection = result.value();
  uint64_t doc_count{collection->stats().value().doc_count};
  ASSERT_LT(doc_count, 18000)
      << "No deletes appear to have been applied before the crash";
  ASSERT_GT(doc_count, 6000)
      << "Too many documents deleted, recovery likely lost data";

  for (int doc_id = 0; doc_id < 3500; doc_id++) {
    auto expected_doc = CreateTestDoc(doc_id, 0);
    std::vector<std::string> pks{};
    pks.emplace_back(expected_doc.pk());
    if (auto res = collection->fetch(pks); res) {
      auto map = res.value();
      auto it = map.find(expected_doc.pk());
      ASSERT_NE(it, map.end())
          << "Fetch result missing requested pk[" << expected_doc.pk() << "]";
      if (doc_id < 3000) {
        ASSERT_NE(it->second, nullptr)
            << "Existing doc returned as nullptr [" << expected_doc.pk() << "]";
        const auto actual_doc = map.at(expected_doc.pk());
        ASSERT_EQ(*actual_doc, expected_doc)
            << "Data mismatch for doc[" << expected_doc.pk() << "]";
      } else {
        ASSERT_EQ(it->second, nullptr)
            << "Returned doc for deleted pk[" << expected_doc.pk() << "]";
      }
    } else {
      FAIL() << "Failed to fetch doc[" << expected_doc.pk() << "]";
    }
  }
}


}  // namespace zvec
