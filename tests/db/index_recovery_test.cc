// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/storage/wal/wal_file.h"

namespace zvec {
namespace {
namespace fs = std::filesystem;
using segment_detail::cleanup_fault;
using segment_detail::CleanupStep;

std::string Bytes(const fs::path &path) {
  std::ifstream stream(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(stream), {}};
}

class IndexRecoveryTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(256UL << 20));
    path_ = GetParam() ? "index_recovery_ipc" : "index_recovery_parquet";
    fs::remove_all(path_);
  }

  void TearDown() override {
    cleanup_fault = nullptr;
    collection_.reset();
    fs::remove_all(path_);
  }

  void Create(const CollectionSchema &schema) {
    auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void CreateIndexed(bool with_text = false) {
    CollectionSchema schema("recovery");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false, invert_))
                    .ok());
    if (with_text) {
      ASSERT_TRUE(schema
                      .add_field(std::make_shared<FieldSchema>(
                          "body", DataType::STRING, true, fts_))
                      .ok());
    }
    ASSERT_NO_FATAL_FAILURE(Create(schema));
  }

  void Open(bool read_only = false) {
    auto opened = Collection::Open(path_, {read_only, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void Close() {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }

  void ReadOnly() {
    ASSERT_NO_FATAL_FAILURE(Close());
    ASSERT_NO_FATAL_FAILURE(Open(true));
  }

  fs::path File(const std::string &name) const {
    return fs::path(path_) / "0" / name;
  }

  fs::path NextManifest() const {
    uint64_t next = 0;
    for (const auto &file : fs::directory_iterator(path_)) {
      const auto name = file.path().filename().string();
      if (file.is_regular_file() && name.find("manifest.") == 0) {
        next = std::max<uint64_t>(next, std::stoull(name.substr(9)) + 1);
      }
    }
    return fs::path(path_) / ("manifest." + std::to_string(next));
  }

  fs::path Wal() const {
    for (const auto &file : fs::directory_iterator(File(""))) {
      if (file.path().extension() == ".wal") return file.path();
    }
    return {};
  }

  void FailClose() {
    const auto target = NextManifest();
    ASSERT_TRUE(fs::create_directory(target));
    auto status = collection_->close();
    collection_.reset();
    ASSERT_TRUE(fs::remove(target));
    ASSERT_FALSE(status.ok());
    ASSERT_FALSE(Wal().empty());
    ASSERT_EQ(target, NextManifest());
  }

  static Doc Row(const std::string &key, int32_t value,
                 const char *body = nullptr) {
    Doc doc;
    doc.set_pk(key);
    doc.set<int32_t>("value", value);
    if (body) doc.set<std::string>("body", body);
    return doc;
  }

  void Insert(const Doc &doc, bool success = true) {
    std::vector<Doc> docs{doc};
    auto result = collection_->insert(docs);
    ASSERT_TRUE(result) << result.error().message();
    ASSERT_EQ(1u, result->size());
    ASSERT_EQ(success, result->front().ok()) << result->front().message();
  }

  void ExpectKeys(const std::string &filter,
                  const std::set<std::string> &keys) {
    SearchQuery query;
    query.filter_ = filter;
    query.topk_ = 32;
    query.output_fields_ = std::vector<std::string>{};
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    std::set<std::string> actual;
    for (const auto &doc : *hits) actual.insert(doc->pk_ref());
    EXPECT_EQ(keys.size(), hits->size()) << filter;
    EXPECT_EQ(keys, actual) << filter;
  }

  void Score(double *score, const std::string &field = "body") {
    SearchQuery query;
    query.target_.field_name_ = field;
    FtsClause clause;
    clause.query_string_ = "hello";
    query.target_.clause_ = clause;
    query.topk_ = 10;
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    *score = hits->front()->score();
  }

  void Seal() {
    auto iterator = collection_->create_iterator();
    ASSERT_TRUE(iterator) << iterator.error().message();
  }

  void CreateDdlCollection(int segments = 1) {
    CollectionSchema schema("ddl");
    for (std::string name : {"a", "b", "c", "d"}) {
      ASSERT_TRUE(
          schema
              .add_field(std::make_shared<FieldSchema>(
                  name, DataType::INT32, false, name < "d" ? invert_ : nullptr))
              .ok());
    }
    for (std::string name : {"body", "note", "extra"}) {
      ASSERT_TRUE(schema
                      .add_field(std::make_shared<FieldSchema>(
                          name, DataType::STRING, false,
                          name == "extra" ? nullptr : fts_))
                      .ok());
    }
    ASSERT_NO_FATAL_FAILURE(Create(schema));
    for (int i = 0; i < segments; ++i) {
      Doc doc;
      doc.set_pk("key" + std::to_string(i));
      for (auto name : {"a", "b", "c", "d"}) doc.set<int32_t>(name, 7);
      for (auto name : {"body", "note", "extra"})
        doc.set<std::string>(name, "hello");
      ASSERT_NO_FATAL_FAILURE(Insert(doc));
      ASSERT_NO_FATAL_FAILURE(Seal());
    }
  }

  std::set<fs::path> IndexPaths() const {
    std::set<fs::path> paths;
    for (const auto &file : fs::recursive_directory_iterator(path_)) {
      const auto name = file.path().filename().string();
      if (name.find(".rocksdb") != std::string::npos) paths.insert(file.path());
    }
    return paths;
  }

  static void FailRemove() {
    cleanup_fault = [](CleanupStep step) {
      return step == CleanupStep::Remove;
    };
  }

  void AbortColumn() {
    const auto target = NextManifest();
    ASSERT_TRUE(fs::create_directory(target));
    FailRemove();
    auto status = collection_->drop_column("a");
    cleanup_fault = nullptr;
    ASSERT_TRUE(fs::remove(target));
    ASSERT_FALSE(status.ok());
    ASSERT_TRUE(fs::exists(File("scalar.index.4.rocksdb.ddl.tmp")));
  }

  std::string path_;
  Collection::Ptr collection_;
  std::shared_ptr<InvertIndexParams> invert_ =
      std::make_shared<InvertIndexParams>(true);
  std::shared_ptr<FtsIndexParams> fts_ =
      std::make_shared<FtsIndexParams>("whitespace");
};

TEST_P(IndexRecoveryTest, RetryMustNotDeleteNonMatchingKey) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed());
  const auto forward = File(GetParam() ? "scalar.0.ipc" : "scalar.0.parquet");
  ASSERT_TRUE(fs::create_directory(forward));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("keep", 7), false));
  ASSERT_TRUE(fs::remove(forward));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("keep", 7)));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("target", 42)));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 42", {"target"}));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  ASSERT_NO_FATAL_FAILURE(Open());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 42", {"target"}));
  ASSERT_TRUE(collection_->delete_by_filter("value = 42").ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  auto rows = collection_->fetch({"keep", "target"});
  ASSERT_TRUE(rows);
  EXPECT_EQ(nullptr, rows->at("target"));
  ASSERT_NE(nullptr, rows->at("keep"));
  EXPECT_EQ(7, rows->at("keep")->get<int32_t>("value"));
}

TEST_P(IndexRecoveryTest, ReplayMustPreserveBm25Score) {
  CollectionSchema schema("scores");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "body", DataType::STRING, false, fts_))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(Create(schema));
  Doc doc;
  doc.set_pk("first");
  doc.set<std::string>("body", "hello");
  ASSERT_NO_FATAL_FAILURE(Insert(doc));
  double before, after;
  ASSERT_NO_FATAL_FAILURE(Score(&before));
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(FailClose());
    ASSERT_NO_FATAL_FAILURE(Open());
    ASSERT_NO_FATAL_FAILURE(Score(&after));
    EXPECT_NEAR(before, after, 1e-6);
  }
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(Score(&after));
  EXPECT_NEAR(before, after, 1e-6);
}

TEST_P(IndexRecoveryTest, BinaryAndArrayBinarySurviveRecovery) {
  CollectionSchema schema("binary_data");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "bin", DataType::BINARY, true, invert_))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "arr", DataType::ARRAY_BINARY, true, invert_))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(Create(schema));
  Doc doc;
  doc.set_pk("null");
  ASSERT_NO_FATAL_FAILURE(Insert(doc));
  doc.set_pk("empty");
  doc.set<std::string>("bin", "abc");
  doc.set<std::vector<std::string>>("arr", {});
  ASSERT_NO_FATAL_FAILURE(Insert(doc));
  ASSERT_TRUE(collection_->flush().ok());
  doc.set_pk("bytes");
  const std::string bytes("a\0b", 3);
  doc.set<std::string>("bin", bytes);
  doc.set<std::vector<std::string>>("arr", {bytes});
  ASSERT_NO_FATAL_FAILURE(Insert(doc));
  ASSERT_TRUE(collection_->flush().ok());
  doc.set_pk("new");
  doc.set<std::string>("bin", "new");
  ASSERT_NO_FATAL_FAILURE(Insert(doc));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  ASSERT_NO_FATAL_FAILURE(Open());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("bin = 'abc'", {"empty"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("bin is null", {"null"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("arr is null", {"null"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("array_length(arr) = 0", {"empty"}));
  ASSERT_NO_FATAL_FAILURE(
      ExpectKeys("array_length(arr) = 1", {"bytes", "new"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("bin = 'a'", {}));
  auto rows = collection_->fetch({"bytes"});
  ASSERT_TRUE(rows && rows->at("bytes"));
  EXPECT_EQ(bytes, rows->at("bytes")->get<std::string>("bin"));
}

TEST_P(IndexRecoveryTest, FtsNullAndEmptyStringRecovery) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed(true));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("match", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("empty", 2, "")));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("spaces", 3, "  ")));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("null", 4)));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("deleted", 5, "longer text here")));
  auto deleted = collection_->delete_({"deleted"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("tail", 6, "some more tokens")));
  double before, after;
  ASSERT_NO_FATAL_FAILURE(Score(&before));
  for (int i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(FailClose());
    ASSERT_NO_FATAL_FAILURE(Open());
    ASSERT_NO_FATAL_FAILURE(Score(&after));
    EXPECT_NEAR(before, after, 1e-6);
    ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 5", {}));
    ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 6", {"tail"}));
  }
}

TEST_P(IndexRecoveryTest, MixedMutationsKeepPhysicalOrdinals) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("keep", 7)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("other", 1)));
  std::vector<Doc> docs{Row("other", 2)};
  auto updated = collection_->update(docs);
  ASSERT_TRUE(updated && updated->front().ok());
  docs = {Row("other", 3)};
  auto replaced = collection_->upsert(docs);
  ASSERT_TRUE(replaced && replaced->front().ok());
  auto deleted = collection_->delete_({"other"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("other", 4)));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  ASSERT_NO_FATAL_FAILURE(Open());
  SearchQuery scan;
  scan.topk_ = 32;
  scan.output_fields_ = std::vector<std::string>{"value"};
  auto all = collection_->query(scan);
  ASSERT_TRUE(all) << all.error().message();
  ASSERT_EQ(2u, all->size());
  std::map<int32_t, std::set<std::string>> keys;
  for (const auto &row : *all) {
    keys[row->get<int32_t>("value").value()].insert(row->pk_ref());
  }
  EXPECT_EQ(std::set<std::string>{"other"}, keys[4]);
  EXPECT_EQ(std::set<std::string>{"keep"}, keys[7]);
  for (int i = 1; i <= 7; ++i) {
    ASSERT_NO_FATAL_FAILURE(
        ExpectKeys("value = " + std::to_string(i), keys[i]));
  }
  ASSERT_TRUE(collection_->delete_by_filter("value = 4").ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 7", {"keep"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 4", {}));
}


TEST_P(IndexRecoveryTest, ValidateEntireWalBeforeChangingIndexes) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed(true));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("second", 2, "other")));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  const auto live = File("scalar.index.1.rocksdb");
  const auto tmp = File("fts.2.rocksdb.recover.tmp");
  ASSERT_TRUE(fs::create_directory(tmp));
  std::ofstream(live / "keep") << "live";
  std::ofstream(tmp / "keep") << "staged";
  auto bytes = Bytes(Wal());
  ASSERT_FALSE(bytes.empty());
  bytes.back() ^= 1;
  std::ofstream(Wal(), std::ios::binary) << bytes;
  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos, failed.error().message().find("CRC mismatch"));
  EXPECT_EQ("live", Bytes(live / "keep"));
  EXPECT_EQ("staged", Bytes(tmp / "keep"));
  EXPECT_EQ(bytes, Bytes(Wal()));
}

TEST_P(IndexRecoveryTest, WalStatAndTempRemovalMustSucceed) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1)));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  const auto bytes = Bytes(Wal());
  const auto manifest = NextManifest();
  const auto tmp = File("scalar.index.1.rocksdb.recover.tmp");
  ASSERT_TRUE(fs::create_directory(tmp));
  cleanup_fault = [](CleanupStep step) { return step == CleanupStep::Stat; };
  auto failed = Collection::Open(path_, {false, GetParam()});
  cleanup_fault = nullptr;
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos,
            failed.error().message().find("Cannot inspect WAL"));
  FailRemove();
  auto again = Collection::Open(path_, {false, GetParam()});
  cleanup_fault = nullptr;
  ASSERT_FALSE(again);
  EXPECT_NE(std::string::npos,
            again.error().message().find("Cannot clear recovery"));
  EXPECT_TRUE(fs::exists(tmp));
  EXPECT_EQ(bytes, Bytes(Wal()));
  EXPECT_EQ(manifest, NextManifest());
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(tmp));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {"first"}));
}

TEST_P(IndexRecoveryTest, MissingLiveIndexesAndIncompleteTail) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed(true));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1, "hello")));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("second", 2, "other")));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  std::ofstream(Wal(), std::ios::app | std::ios::binary).put('x');
  for (auto name : {"scalar.index.1.rocksdb", "fts.2.rocksdb"}) {
    fs::rename(File(name), File(std::string(name) + ".recover.tmp"));
  }
  auto read_only = Collection::Open(path_, {true, GetParam()});
  ASSERT_FALSE(read_only);
  EXPECT_EQ(StatusCode::FAILED_PRECONDITION, read_only.error().code());
  ASSERT_NO_FATAL_FAILURE(Open());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("third", 3, "more")));
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {"first"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 2", {"second"}));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 3", {"third"}));
  double score;
  ASSERT_NO_FATAL_FAILURE(Score(&score));
}

TEST_P(IndexRecoveryTest, HeaderAndIncompleteRecordDoNotRebuild) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed());
  ASSERT_NO_FATAL_FAILURE(Close());
  const auto live = File("scalar.index.1.rocksdb");
  std::ofstream(live / "keep") << "live";
  WalFilePtr wal;
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(0, WalFile::CreateAndOpen(File("0.wal").string(), options, &wal));
  ASSERT_EQ(0, wal->close());
  ASSERT_NO_FATAL_FAILURE(Open(true));
  ASSERT_NO_FATAL_FAILURE(Close());
  std::ofstream(Wal(), std::ios::app | std::ios::binary).put('x');
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_EQ("live", Bytes(live / "keep"));
}

TEST_P(IndexRecoveryTest, DeleteOnlyWalKeepsLiveIndexes) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed(true));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1, "hello")));
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"first"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(FailClose());
  const auto scalar = File("scalar.index.1.rocksdb") / "keep";
  const auto fts = File("fts.2.rocksdb") / "keep";
  std::ofstream(scalar) << "scalar";
  std::ofstream(fts) << "fts";
  ASSERT_NO_FATAL_FAILURE(Open());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  EXPECT_EQ("scalar", Bytes(scalar));
  EXPECT_EQ("fts", Bytes(fts));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {}));
}

#if GTEST_HAS_DEATH_TEST
TEST_P(IndexRecoveryTest, RestartBetweenIndexReplacements) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        CreateIndexed(true);
        Insert(Row("first", 1, "hello"));
        FailClose();
        cleanup_fault = [](CleanupStep step) {
          static thread_local int removed = 0;
          if (step == CleanupStep::Remove && ++removed == 2) std::_Exit(75);
          return false;
        };
        Open();
        std::_Exit(1);
      },
      testing::ExitedWithCode(75), "");
  EXPECT_TRUE(fs::exists(File("scalar.index.1.rocksdb")));
  EXPECT_FALSE(fs::exists(File("scalar.index.1.rocksdb.recover.tmp")));
  EXPECT_TRUE(fs::exists(File("fts.2.rocksdb.recover.tmp")));
  ASSERT_FALSE(Wal().empty());
  ASSERT_NO_FATAL_FAILURE(Open());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {"first"}));
  double score;
  ASSERT_NO_FATAL_FAILURE(Score(&score));
}
#endif


TEST_P(IndexRecoveryTest, DeferredColumnCleanupDoesNotBlockCreateIndex) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  ASSERT_NO_FATAL_FAILURE(AbortColumn());
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  ASSERT_TRUE(fs::exists(File("scalar.index.5.rocksdb")));
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("a = 7 and d = 7", {"key0"}));
  ASSERT_TRUE(fs::exists(File("scalar.index.4.rocksdb.ddl.tmp")));
  ASSERT_NO_FATAL_FAILURE(Close());
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(File("scalar.index.4.rocksdb")));
  EXPECT_FALSE(fs::exists(File("scalar.index.4.rocksdb.ddl.tmp")));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("d = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, DeferredColumnCleanupDoesNotBlockDropIndex) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  ASSERT_NO_FATAL_FAILURE(AbortColumn());
  ASSERT_TRUE(collection_->drop_index("b").ok());
  ASSERT_TRUE(fs::exists(File("scalar.index.5.rocksdb")));
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("a = 7 and c = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, ReopenedAllocatorSkipsResidueAndReservedPaths) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  ASSERT_NO_FATAL_FAILURE(AbortColumn());
  ASSERT_NO_FATAL_FAILURE(Close());
  FailRemove();
  ASSERT_NO_FATAL_FAILURE(Open());
  cleanup_fault = nullptr;
  ASSERT_TRUE(fs::exists(File("scalar.index.4.rocksdb.ddl.tmp")));
  const auto tmp = File("scalar.index.3.rocksdb.tmp");
  const auto marker = File("scalar.index.5.rocksdb.ddl.tmp");
  const auto occupied = File("scalar.index.6.rocksdb");
  ASSERT_TRUE(fs::create_directory(tmp));
  std::ofstream(marker) << "reserved";
  ASSERT_TRUE(fs::create_directory(occupied));
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  EXPECT_TRUE(fs::exists(File("scalar.index.7.rocksdb")));
  EXPECT_TRUE(fs::exists(tmp));
  EXPECT_TRUE(fs::exists(occupied));
  EXPECT_EQ("reserved", Bytes(marker));
  ASSERT_NO_FATAL_FAILURE(Close());
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(File("scalar.index.4.rocksdb")));
  EXPECT_FALSE(fs::exists(marker));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("d = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, FtsAllocationSkipsCheckpointAndMarker) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  const auto tmp = File("fts.4.rocksdb.tmp");
  const auto marker = File("fts.5.rocksdb.ddl.tmp");
  ASSERT_TRUE(fs::create_directory(tmp));
  std::ofstream(marker) << "reserved";
  ASSERT_TRUE(collection_->create_index("extra", fts_).ok());
  EXPECT_TRUE(fs::exists(File("fts.6.rocksdb")));
  EXPECT_TRUE(fs::exists(tmp));
  EXPECT_EQ("reserved", Bytes(marker));
  ASSERT_TRUE(collection_->drop_index("note").ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  double score;
  ASSERT_NO_FATAL_FAILURE(Score(&score, "extra"));
  ASSERT_NO_FATAL_FAILURE(Score(&score, "body"));
}

TEST_P(IndexRecoveryTest, LaterSegmentStatFailureRollsBackFirstTask) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection(2));
  auto before = IndexPaths();
  static thread_local int checks;
  checks = 0;
  cleanup_fault = [](CleanupStep step) {
    // First task reserved a new path after checking the three names.
    return step == CleanupStep::Stat && ++checks == 4;
  };
  auto failed = collection_->create_index("d", invert_);
  cleanup_fault = nullptr;
  ASSERT_FALSE(failed.ok());
  EXPECT_NE(std::string::npos,
            failed.message().find("Cannot check block path"));
  EXPECT_EQ(before, IndexPaths());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("a = 7", {"key0", "key1"}));
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("d = 7", {"key0", "key1"}));
}

TEST_P(IndexRecoveryTest, ManifestFailureReleasesOnlyNewCheckpoints) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection(2));
  auto before = IndexPaths();
  const auto target = NextManifest();
  ASSERT_TRUE(fs::create_directory(target));
  for (auto name : {"d", "b", "extra", "note"}) {
    SCOPED_TRACE(name);
    const std::string field(name);
    auto status = field == "d"       ? collection_->create_index(field, invert_)
                  : field == "extra" ? collection_->create_index(field, fts_)
                                     : collection_->drop_index(field);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(before, IndexPaths());
    ASSERT_NO_FATAL_FAILURE(ExpectKeys("b = 7", {"key0", "key1"}));
  }
  ASSERT_TRUE(fs::remove(target));
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  ASSERT_TRUE(collection_->drop_index("note").ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("b = 7 and d = 7", {"key0", "key1"}));
}

TEST_P(IndexRecoveryTest, DeferredFtsCleanupHonorsReadOnly) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  const auto target = NextManifest();
  ASSERT_TRUE(fs::create_directory(target));
  FailRemove();
  auto status = collection_->create_index("extra", fts_);
  cleanup_fault = nullptr;
  ASSERT_TRUE(fs::remove(target));
  ASSERT_FALSE(status.ok());
  const auto staged = File("fts.4.rocksdb");
  const auto marker = File("fts.4.rocksdb.ddl.tmp");
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  EXPECT_TRUE(fs::exists(staged));
  EXPECT_TRUE(fs::exists(marker));
  ASSERT_NO_FATAL_FAILURE(Close());
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(staged));
  EXPECT_FALSE(fs::exists(marker));
  double score;
  ASSERT_NO_FATAL_FAILURE(Score(&score, "note"));
  ASSERT_TRUE(collection_->create_index("extra", fts_).ok());
  ASSERT_NO_FATAL_FAILURE(Score(&score, "extra"));
}

#if GTEST_HAS_DEATH_TEST
TEST_P(IndexRecoveryTest, ExitAfterPublishingFtsBeforeMarkerRemoval) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        CreateDdlCollection();
        static thread_local fs::path marker;
        marker = File("fts.4.rocksdb.ddl.tmp");
        cleanup_fault = [](CleanupStep step) {
          if (step == CleanupStep::Stat && fs::exists(marker)) std::_Exit(75);
          return false;
        };
        (void)collection_->create_index("extra", fts_);
        std::_Exit(1);
      },
      testing::ExitedWithCode(75), "");
  EXPECT_TRUE(fs::exists(File("fts.4.rocksdb.ddl.tmp")));
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(File("fts.4.rocksdb.ddl.tmp")));
  EXPECT_TRUE(fs::exists(File("fts.4.rocksdb")));
  double score;
  ASSERT_NO_FATAL_FAILURE(Score(&score, "extra"));
}
#endif

TEST_P(IndexRecoveryTest, SealedBlockIdExhaustionDoesNotWrap) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  ASSERT_NO_FATAL_FAILURE(Close());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  auto meta = version.persisted_segment_metas().front();
  for (auto &block : meta->persisted_blocks()) {
    if (block.type() != BlockType::SCALAR_INDEX) continue;
    fs::rename(File("scalar.index.1.rocksdb"),
               File("scalar.index.4294967295.rocksdb"));
    block.set_id(std::numeric_limits<BlockID>::max());
  }
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(Open());
  auto before = IndexPaths();
  auto failed = collection_->create_index("d", invert_);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code()) << failed.message();
  EXPECT_EQ(before, IndexPaths());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("a = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, FlushChecksNextIdBeforePublishing) {
  // Emulate a WAL left by a writer without admission checks. The publish
  // guard must remain effective independently of the normal write path.
  ASSERT_NO_FATAL_FAILURE(CreateIndexed());
  ASSERT_NO_FATAL_FAILURE(Insert(Row("last", 7)));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  fs::rename(Wal(), File("4294967295.wal"));
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  version.writing_segment_meta()->writing_forward_block()->set_id(
      std::numeric_limits<BlockID>::max());
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(Open());
  const auto target = NextManifest();
  auto failed = collection_->flush();
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code()) << failed.message();
  EXPECT_EQ(target, NextManifest());
  EXPECT_TRUE(fs::exists(File("4294967295.wal")));
  EXPECT_FALSE(collection_->close().ok());
  collection_.reset();
  EXPECT_EQ(target, NextManifest());
}


TEST_P(IndexRecoveryTest, ColumnDdlSkipsReservedForwardPaths) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection());
  ASSERT_NO_FATAL_FAILURE(AbortColumn());
  const auto suffix = GetParam() ? ".ipc" : ".parquet";
  const auto marker = File(std::string("scalar.5") + suffix + ".ddl.tmp");
  const auto tmp = File(std::string("scalar.6") + suffix + ".tmp");
  std::ofstream(marker) << "reserved";
  std::ofstream(tmp) << "staging";
  auto added = std::make_shared<FieldSchema>("copied", DataType::INT32, false);
  auto status = collection_->add_column(added, "a");
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_TRUE(fs::exists(File(std::string("scalar.7") + suffix)));
  EXPECT_EQ("reserved", Bytes(marker));
  EXPECT_EQ("staging", Bytes(tmp));
  ASSERT_TRUE(collection_->alter_column("copied", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("renamed = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, MultiSegmentRollbackDefersOnlyFailedRemoval) {
  ASSERT_NO_FATAL_FAILURE(CreateDdlCollection(2));
  const auto target = NextManifest();
  ASSERT_TRUE(fs::create_directory(target));
  static thread_local int removals;
  removals = 0;
  cleanup_fault = [](CleanupStep step) {
    return step == CleanupStep::Remove && ++removals == 1;
  };
  auto failed = collection_->drop_index("b");
  cleanup_fault = nullptr;
  ASSERT_TRUE(fs::remove(target));
  ASSERT_FALSE(failed.ok());
  std::set<fs::path> markers;
  for (const auto &path : IndexPaths()) {
    if (path.filename() == "scalar.index.4.rocksdb.ddl.tmp") {
      markers.insert(path);
    }
  }
  ASSERT_EQ(1u, markers.size());
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  ASSERT_NO_FATAL_FAILURE(Close());
  ASSERT_NO_FATAL_FAILURE(Open());
  EXPECT_FALSE(fs::exists(*markers.begin()));
  ASSERT_NO_FATAL_FAILURE(ExpectKeys("b = 7 and d = 7", {"key0", "key1"}));
}


TEST_P(IndexRecoveryTest, InvalidPipelineStopsBeforeOpeningLiveIndexes) {
  ASSERT_NO_FATAL_FAILURE(CreateIndexed(true));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  CollectionSchema schema(version.schema());
  schema.get_field("body")->set_index_params(
      std::make_shared<FtsIndexParams>("nonexistent_tokenizer_name"));
  version.set_schema(schema);
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  const auto bytes = Bytes(Wal());
  const auto tmp = File("fts.2.rocksdb.recover.tmp");
  fs::rename(File("fts.2.rocksdb"), tmp);
  std::ofstream(tmp / "keep") << "staged";
  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos, failed.error().message().find("record 1"))
      << failed.error().message();
  EXPECT_EQ(bytes, Bytes(Wal()));
  EXPECT_EQ("staged", Bytes(tmp / "keep"));
}

TEST_P(IndexRecoveryTest, IncompatibleCommittedFieldKeepsOriginalIndex) {
  CollectionSchema original("recovery");
  ASSERT_TRUE(original
                  .add_field(std::make_shared<FieldSchema>(
                      "value", DataType::INT32, true, invert_))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(Create(original));
  ASSERT_NO_FATAL_FAILURE(Insert(Row("first", 1)));
  ASSERT_TRUE(collection_->flush().ok());
  // A null WAL value validates under either schema. Only the committed
  // forward column exposes the incompatible physical type.
  Doc second;
  second.set_pk("second");
  ASSERT_NO_FATAL_FAILURE(Insert(second));
  ASSERT_NO_FATAL_FAILURE(FailClose());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  CollectionSchema schema(version.schema());
  schema.get_field("value")->set_data_type(DataType::STRING);
  version.set_schema(schema);
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  const auto bytes = Bytes(Wal());
  const auto live = File("scalar.index.1.rocksdb");
  std::ofstream(live / "keep") << "original";
  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos, failed.error().message().find("recovery field"))
      << failed.error().message();
  EXPECT_EQ(bytes, Bytes(Wal()));
  EXPECT_EQ("original", Bytes(live / "keep"));
}


TEST_P(IndexRecoveryTest, BlockBudgetCheckedAfterRotationBeforeWalAppend) {
  for (uint32_t writers : {0u, 1u, 2u}) {
    SCOPED_TRACE(writers);
    CollectionSchema schema("budget");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false, invert_))
                    .ok());
    if (writers) {
      auto index = std::make_shared<HnswIndexParams>(
          MetricType::L2, 16, 200,
          writers == 2 ? QuantizeType::INT8 : QuantizeType::UNDEFINED);
      ASSERT_TRUE(schema
                      .add_field(std::make_shared<FieldSchema>(
                          "vec", DataType::VECTOR_FP32, 4, false, index))
                      .ok());
    }
    ASSERT_NO_FATAL_FAILURE(Create(schema));
    ASSERT_NO_FATAL_FAILURE(Close());
    auto manager = VersionManager::Recovery(path_);
    ASSERT_TRUE(manager);
    auto version = (*manager)->get_current_version();
    // Leave exactly enough IDs for one complete row block and rotation.
    version.writing_segment_meta()->writing_forward_block()->set_id(
        std::numeric_limits<BlockID>::max() - writers - 1);
    ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
    auto opened = Collection::Open(path_, {false, GetParam(), 1});
    ASSERT_TRUE(opened);
    collection_ = std::move(*opened);
    auto first = Row("first", 1);
    if (writers) first.set<std::vector<float>>("vec", {1, 2, 3, 4});
    ASSERT_NO_FATAL_FAILURE(Insert(first));
    auto second = first;
    second.set_pk("second");
    std::vector<Doc> docs{second};
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted);
    ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, inserted->at(0).code());
    docs = {first};
    auto updated = collection_->update(docs);
    ASSERT_TRUE(updated);
    ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, updated->at(0).code());
    EXPECT_TRUE(Wal().empty());
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(ReadOnly());
    ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {"first"}));
    ASSERT_NO_FATAL_FAILURE(Close());
    ASSERT_NO_FATAL_FAILURE(Open());
    auto deleted = collection_->delete_({"first"});
    ASSERT_TRUE(deleted && deleted->at(0).ok());
    ASSERT_NO_FATAL_FAILURE(ReadOnly());
    ASSERT_NO_FATAL_FAILURE(ExpectKeys("value = 1", {}));
    ASSERT_NO_FATAL_FAILURE(Close());
    fs::remove_all(path_);
  }
}

TEST_P(IndexRecoveryTest, ReserveRotationEvenWhenRawVectorIdStillFits) {
  CollectionSchema schema("budget");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  ASSERT_NO_FATAL_FAILURE(Create(schema));
  ASSERT_NO_FATAL_FAILURE(Close());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  version.writing_segment_meta()->writing_forward_block()->set_id(
      std::numeric_limits<BlockID>::max() - 1);
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(Open());
  Doc row;
  row.set_pk("first");
  row.set<std::vector<float>>("vec", {1, 2, 3, 4});
  ASSERT_NO_FATAL_FAILURE(Insert(row, false));
  EXPECT_TRUE(Wal().empty());
  ASSERT_NO_FATAL_FAILURE(ReadOnly());
  ASSERT_TRUE(collection_->stats());
  EXPECT_EQ(0u, collection_->stats()->doc_count);
}

INSTANTIATE_TEST_SUITE_P(StorageModes, IndexRecoveryTest, testing::Bool());
}  // namespace
}  // namespace zvec
