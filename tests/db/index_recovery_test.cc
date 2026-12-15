// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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
    collection_.reset();
    fs::remove_all(path_);
  }

  void create(const CollectionSchema &schema) {
    auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void create_indexed(bool with_text = false) {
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
    ASSERT_NO_FATAL_FAILURE(create(schema));
  }

  void open(bool read_only = false) {
    auto opened = Collection::Open(path_, {read_only, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void close() {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
  }

  void read_only() {
    ASSERT_NO_FATAL_FAILURE(close());
    ASSERT_NO_FATAL_FAILURE(open(true));
  }

  fs::path file(const std::string &name) const {
    return fs::path(path_) / "0" / name;
  }

  fs::path next_manifest() const {
    uint64_t next = 0;
    for (const auto &entry : fs::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() && name.find("manifest.") == 0) {
        next = std::max<uint64_t>(next, std::stoull(name.substr(9)) + 1);
      }
    }
    return fs::path(path_) / ("manifest." + std::to_string(next));
  }

  fs::path wal() const {
    for (const auto &entry : fs::directory_iterator(file(""))) {
      if (entry.path().extension() == ".wal") return entry.path();
    }
    return {};
  }

  void fail_close() {
    const auto target = next_manifest();
    ASSERT_TRUE(fs::create_directory(target));
    auto status = collection_->close();
    collection_.reset();
    ASSERT_TRUE(fs::remove(target));
    ASSERT_FALSE(status.ok());
    ASSERT_FALSE(wal().empty());
    ASSERT_EQ(target, next_manifest());
  }

  static Doc Row(const std::string &key, int32_t value,
                 const char *body = nullptr) {
    Doc doc;
    doc.set_pk(key);
    doc.set<int32_t>("value", value);
    if (body) doc.set<std::string>("body", body);
    return doc;
  }

  void insert(const Doc &doc, bool success = true) {
    std::vector<Doc> docs{doc};
    auto result = collection_->insert(docs);
    ASSERT_TRUE(result) << result.error().message();
    ASSERT_EQ(1u, result->size());
    ASSERT_EQ(success, result->front().ok()) << result->front().message();
  }

  void expect_keys(const std::string &filter,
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

  void score(double *out, const std::string &field = "body") {
    SearchQuery query;
    query.target_.field_name_ = field;
    FtsClause clause;
    clause.query_string_ = "hello";
    query.target_.clause_ = clause;
    query.topk_ = 10;
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    *out = hits->front()->score();
  }

  void seal() {
    auto iterator = collection_->create_iterator();
    ASSERT_TRUE(iterator) << iterator.error().message();
  }

  void create_ddl_collection(int segments = 1) {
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
    ASSERT_NO_FATAL_FAILURE(create(schema));
    for (int i = 0; i < segments; ++i) {
      Doc doc;
      doc.set_pk("key" + std::to_string(i));
      for (const auto *name : {"a", "b", "c", "d"}) doc.set<int32_t>(name, 7);
      for (const auto *name : {"body", "note", "extra"})
        doc.set<std::string>(name, "hello");
      ASSERT_NO_FATAL_FAILURE(insert(doc));
      ASSERT_NO_FATAL_FAILURE(seal());
    }
  }

  std::set<fs::path> index_paths() const {
    std::set<fs::path> paths;
    for (const auto &entry : fs::recursive_directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (name.find(".rocksdb") != std::string::npos) {
        paths.insert(entry.path());
      }
    }
    return paths;
  }

  std::string path_;
  Collection::Ptr collection_;
  std::shared_ptr<InvertIndexParams> invert_ =
      std::make_shared<InvertIndexParams>(true);
  std::shared_ptr<FtsIndexParams> fts_ =
      std::make_shared<FtsIndexParams>("whitespace");
};

TEST_P(IndexRecoveryTest, RetryMustNotDeleteNonMatchingKey) {
  ASSERT_NO_FATAL_FAILURE(create_indexed());
  const auto forward = file(GetParam() ? "scalar.0.ipc" : "scalar.0.parquet");
  ASSERT_TRUE(fs::create_directory(forward));
  ASSERT_NO_FATAL_FAILURE(insert(Row("keep", 7), false));
  ASSERT_TRUE(fs::remove(forward));
  ASSERT_NO_FATAL_FAILURE(insert(Row("keep", 7)));
  ASSERT_NO_FATAL_FAILURE(insert(Row("target", 42)));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 42", {"target"}));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  ASSERT_NO_FATAL_FAILURE(open());
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 42", {"target"}));
  ASSERT_TRUE(collection_->delete_by_filter("value = 42").ok());
  ASSERT_NO_FATAL_FAILURE(read_only());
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
  ASSERT_NO_FATAL_FAILURE(create(schema));
  Doc doc;
  doc.set_pk("first");
  doc.set<std::string>("body", "hello");
  ASSERT_NO_FATAL_FAILURE(insert(doc));
  double before, after;
  ASSERT_NO_FATAL_FAILURE(score(&before));
  for (int i = 0; i < 3; ++i) {
    ASSERT_NO_FATAL_FAILURE(fail_close());
    ASSERT_NO_FATAL_FAILURE(open());
    ASSERT_NO_FATAL_FAILURE(score(&after));
    EXPECT_NEAR(before, after, 1e-6);
  }
  ASSERT_NO_FATAL_FAILURE(read_only());
  ASSERT_NO_FATAL_FAILURE(score(&after));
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
  ASSERT_NO_FATAL_FAILURE(create(schema));
  Doc doc;
  doc.set_pk("null");
  ASSERT_NO_FATAL_FAILURE(insert(doc));
  doc.set_pk("empty");
  doc.set<std::string>("bin", "abc");
  doc.set<std::vector<std::string>>("arr", {});
  ASSERT_NO_FATAL_FAILURE(insert(doc));
  ASSERT_TRUE(collection_->flush().ok());
  doc.set_pk("bytes");
  const std::string raw("a\0b", 3);
  doc.set<std::string>("bin", raw);
  doc.set<std::vector<std::string>>("arr", {raw});
  ASSERT_NO_FATAL_FAILURE(insert(doc));
  ASSERT_TRUE(collection_->flush().ok());
  doc.set_pk("new");
  doc.set<std::string>("bin", "new");
  ASSERT_NO_FATAL_FAILURE(insert(doc));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  ASSERT_NO_FATAL_FAILURE(open());
  ASSERT_NO_FATAL_FAILURE(read_only());
  ASSERT_NO_FATAL_FAILURE(expect_keys("bin = 'abc'", {"empty"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("bin is null", {"null"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("arr is null", {"null"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("array_length(arr) = 0", {"empty"}));
  ASSERT_NO_FATAL_FAILURE(
      expect_keys("array_length(arr) = 1", {"bytes", "new"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("bin = 'a'", {}));
  auto rows = collection_->fetch({"bytes"});
  ASSERT_TRUE(rows && rows->at("bytes"));
  EXPECT_EQ(raw, rows->at("bytes")->get<std::string>("bin"));
}

TEST_P(IndexRecoveryTest, FtsNullAndEmptyStringRecovery) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("match", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(insert(Row("empty", 2, "")));
  ASSERT_NO_FATAL_FAILURE(insert(Row("spaces", 3, "  ")));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("null", 4)));
  ASSERT_NO_FATAL_FAILURE(insert(Row("deleted", 5, "longer text here")));
  auto deleted = collection_->delete_({"deleted"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("tail", 6, "some more tokens")));
  double before, after;
  ASSERT_NO_FATAL_FAILURE(score(&before));
  for (int i = 0; i < 2; ++i) {
    ASSERT_NO_FATAL_FAILURE(fail_close());
    ASSERT_NO_FATAL_FAILURE(open());
    ASSERT_NO_FATAL_FAILURE(score(&after));
    EXPECT_NEAR(before, after, 1e-6);
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 5", {}));
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 6", {"tail"}));
  }
}

TEST_P(IndexRecoveryTest, MixedMutationsKeepPhysicalOrdinals) {
  ASSERT_NO_FATAL_FAILURE(create_indexed());
  ASSERT_NO_FATAL_FAILURE(insert(Row("keep", 7)));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("other", 1)));
  std::vector<Doc> docs{Row("other", 2)};
  auto updated = collection_->update(docs);
  ASSERT_TRUE(updated && updated->front().ok());
  docs = {Row("other", 3)};
  auto replaced = collection_->upsert(docs);
  ASSERT_TRUE(replaced && replaced->front().ok());
  auto deleted = collection_->delete_({"other"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("other", 4)));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  ASSERT_NO_FATAL_FAILURE(open());
  SearchQuery scan;
  scan.topk_ = 32;
  scan.output_fields_ = std::vector<std::string>{"value"};
  auto all = collection_->query(scan);
  ASSERT_TRUE(all) << all.error().message();
  ASSERT_EQ(2u, all->size());
  std::map<int32_t, std::set<std::string>> keys;
  for (const auto &item : *all) {
    keys[item->get<int32_t>("value").value()].insert(item->pk_ref());
  }
  EXPECT_EQ(std::set<std::string>{"other"}, keys[4]);
  EXPECT_EQ(std::set<std::string>{"keep"}, keys[7]);
  for (int i = 1; i <= 7; ++i) {
    ASSERT_NO_FATAL_FAILURE(
        expect_keys("value = " + std::to_string(i), keys[i]));
  }
  ASSERT_TRUE(collection_->delete_by_filter("value = 4").ok());
  ASSERT_NO_FATAL_FAILURE(read_only());
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 7", {"keep"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 4", {}));
}

TEST_P(IndexRecoveryTest, ValidateEntireWalBeforeChangingIndexes) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("first", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(insert(Row("second", 2, "other")));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  const auto live = file("scalar.index.1.rocksdb");
  const auto tmp = file("fts.2.rocksdb.recover.tmp");
  ASSERT_TRUE(fs::create_directory(tmp));
  std::ofstream(live / "keep") << "live";
  std::ofstream(tmp / "keep") << "staged";
  auto data = Bytes(wal());
  ASSERT_FALSE(data.empty());
  data.back() ^= 1;
  std::ofstream(wal(), std::ios::binary) << data;
  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos, failed.error().message().find("CRC mismatch"));
  EXPECT_EQ("live", Bytes(live / "keep"));
  EXPECT_EQ("staged", Bytes(tmp / "keep"));
  EXPECT_EQ(data, Bytes(wal()));
}

TEST_P(IndexRecoveryTest, MissingLiveIndexesAndIncompleteTail) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("first", 1, "hello")));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("second", 2, "other")));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  std::ofstream(wal(), std::ios::app | std::ios::binary).put('x');
  for (const auto *name : {"scalar.index.1.rocksdb", "fts.2.rocksdb"}) {
    fs::rename(file(name), file(std::string(name) + ".recover.tmp"));
  }
  auto ro = Collection::Open(path_, {true, GetParam()});
  ASSERT_FALSE(ro);
  EXPECT_EQ(StatusCode::FAILED_PRECONDITION, ro.error().code());
  ASSERT_NO_FATAL_FAILURE(open());
  ASSERT_NO_FATAL_FAILURE(insert(Row("third", 3, "more")));
  ASSERT_NO_FATAL_FAILURE(read_only());
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 1", {"first"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 2", {"second"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 3", {"third"}));
  double s;
  ASSERT_NO_FATAL_FAILURE(score(&s));
}

TEST_P(IndexRecoveryTest, HeaderAndIncompleteRecordDoNotRebuild) {
  ASSERT_NO_FATAL_FAILURE(create_indexed());
  ASSERT_NO_FATAL_FAILURE(close());
  const auto live = file("scalar.index.1.rocksdb");
  std::ofstream(live / "keep") << "live";
  WalFilePtr wal_file;
  WalOptions options;
  options.create_new = true;
  ASSERT_EQ(0,
            WalFile::CreateAndOpen(file("0.wal").string(), options, &wal_file));
  ASSERT_EQ(0, wal_file->close());
  ASSERT_NO_FATAL_FAILURE(open(true));
  ASSERT_NO_FATAL_FAILURE(close());
  std::ofstream(wal(), std::ios::app | std::ios::binary).put('x');
  ASSERT_NO_FATAL_FAILURE(open());
  EXPECT_EQ("live", Bytes(live / "keep"));
}

TEST_P(IndexRecoveryTest, DeleteOnlyWalKeepsLiveIndexes) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("first", 1, "hello")));
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"first"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(fail_close());
  const auto scalar = file("scalar.index.1.rocksdb") / "keep";
  const auto fts = file("fts.2.rocksdb") / "keep";
  std::ofstream(scalar) << "scalar";
  std::ofstream(fts) << "fts";
  ASSERT_NO_FATAL_FAILURE(open());
  ASSERT_NO_FATAL_FAILURE(read_only());
  EXPECT_EQ("scalar", Bytes(scalar));
  EXPECT_EQ("fts", Bytes(fts));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 1", {}));
}

TEST_P(IndexRecoveryTest, CloseVerifiesForwardFileReadability) {
  for (bool flush_before_close : {false, true}) {
    SCOPED_TRACE(flush_before_close);
    fs::remove_all(path_);
    ASSERT_NO_FATAL_FAILURE(create_indexed());
    ASSERT_NO_FATAL_FAILURE(insert(Row("first", 7)));

    const auto target = next_manifest();
    ASSERT_TRUE(fs::create_directory(target));
    ASSERT_FALSE(collection_->flush().ok());
    ASSERT_TRUE(fs::remove(target));

    const auto forward = file(GetParam() ? "scalar.0.ipc" : "scalar.0.parquet");
    ASSERT_TRUE(fs::exists(forward));
    {
      std::ofstream out(forward, std::ios::binary | std::ios::trunc);
      out << "corrupted";
    }

    if (flush_before_close) {
      EXPECT_FALSE(collection_->flush().ok());
      EXPECT_EQ(target, next_manifest());
      EXPECT_FALSE(wal().empty());
    }

    auto closed = collection_->close();
    collection_.reset();
    EXPECT_FALSE(closed.ok());
    EXPECT_EQ(target, next_manifest());
    EXPECT_FALSE(wal().empty());

    ASSERT_NO_FATAL_FAILURE(open());
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 7", {"first"}));
    ASSERT_NO_FATAL_FAILURE(read_only());
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 7", {"first"}));
    ASSERT_NO_FATAL_FAILURE(close());
  }
}

TEST_P(IndexRecoveryTest, FailedRebuildCleansUpTemporaryDirectories) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("first", 1, "hello")));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert(Row("second", 2, "world")));
  ASSERT_NO_FATAL_FAILURE(fail_close());

  const auto forward = file(GetParam() ? "scalar.0.ipc" : "scalar.0.parquet");
  const auto backup = fs::path(path_) / "scalar.0.backup";
  fs::copy_file(forward, backup, fs::copy_options::overwrite_existing);

  // Replace the committed forward file with a valid block whose "body" column
  // is INT32 instead of STRING. RebuildWritingIndexes() will create both
  // .recover.tmp directories, populate the scalar index, and fail while
  // writing the second (FTS) index.
  const std::string scratch = path_ + "_bad_body";
  fs::remove_all(scratch);
  {
    CollectionSchema bad_schema("bad_body");
    ASSERT_TRUE(bad_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(bad_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "body", DataType::INT32, true))
                    .ok());
    auto tmp_col =
        Collection::CreateAndOpen(scratch, bad_schema, {false, GetParam()});
    ASSERT_TRUE(tmp_col) << tmp_col.error().message();
    Doc doc;
    doc.set_pk("first");
    doc.set<int32_t>("value", 1);
    doc.set<int32_t>("body", 99);
    std::vector<Doc> docs{doc};
    auto res = (*tmp_col)->insert(docs);
    ASSERT_TRUE(res && res->front().ok());
    ASSERT_TRUE((*tmp_col)->close().ok());
  }
  fs::copy_file(fs::path(scratch) / "0" / forward.filename(), forward,
                fs::copy_options::overwrite_existing);
  fs::remove_all(scratch);

  const auto wal_bytes = Bytes(wal());
  const auto live_scalar = file("scalar.index.1.rocksdb");
  const auto live_fts = file("fts.2.rocksdb");
  std::ofstream(live_scalar / "keep") << "scalar";
  std::ofstream(live_fts / "keep") << "fts";

  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos,
            failed.error().message().find("Invalid recovery FTS type"))
      << failed.error().message();
  EXPECT_FALSE(fs::exists(file("scalar.index.1.rocksdb.recover.tmp")));
  EXPECT_FALSE(fs::exists(file("fts.2.rocksdb.recover.tmp")));
  EXPECT_EQ("scalar", Bytes(live_scalar / "keep"));
  EXPECT_EQ("fts", Bytes(live_fts / "keep"));
  EXPECT_EQ(wal_bytes, Bytes(wal()));

  fs::copy_file(backup, forward, fs::copy_options::overwrite_existing);
  fs::remove(backup);
  ASSERT_NO_FATAL_FAILURE(open());
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 1", {"first"}));
  ASSERT_NO_FATAL_FAILURE(expect_keys("value = 2", {"second"}));
  double s;
  ASSERT_NO_FATAL_FAILURE(score(&s));
}

TEST_P(IndexRecoveryTest, AllocatorSkipsResidueAndReopenCleansMarkers) {
  ASSERT_NO_FATAL_FAILURE(create_ddl_collection());
  const auto suffix = GetParam() ? ".ipc" : ".parquet";
  const auto scalar_tmp = file("scalar.index.3.rocksdb.tmp");
  const auto scalar_stale = file("scalar.index.4.rocksdb");
  const auto scalar_marker = file("scalar.index.4.rocksdb.ddl.tmp");
  const auto fts_tmp = file("fts.5.rocksdb.tmp");
  const auto fts_marker = file("fts.6.rocksdb.ddl.tmp");
  const auto fwd_marker = file(std::string("scalar.7") + suffix + ".ddl.tmp");
  ASSERT_TRUE(fs::create_directory(scalar_tmp));
  ASSERT_TRUE(fs::create_directory(scalar_stale));
  std::ofstream(scalar_marker) << "reserved";
  ASSERT_TRUE(fs::create_directory(fts_tmp));
  std::ofstream(fts_marker) << "reserved";
  std::ofstream(fwd_marker) << "reserved";

  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  EXPECT_TRUE(fs::exists(file("scalar.index.5.rocksdb")));
  ASSERT_TRUE(collection_->create_index("extra", fts_).ok());
  EXPECT_TRUE(fs::exists(file("fts.7.rocksdb")));
  auto added = std::make_shared<FieldSchema>("copied", DataType::INT32, false);
  ASSERT_TRUE(collection_->add_column(added, "a").ok());
  EXPECT_TRUE(fs::exists(file(std::string("scalar.8") + suffix)));
  EXPECT_EQ("reserved", Bytes(scalar_marker));
  EXPECT_EQ("reserved", Bytes(fts_marker));
  EXPECT_EQ("reserved", Bytes(fwd_marker));

  ASSERT_NO_FATAL_FAILURE(read_only());
  EXPECT_TRUE(fs::exists(scalar_stale));
  EXPECT_TRUE(fs::exists(scalar_marker));
  EXPECT_TRUE(fs::exists(fts_marker));

  ASSERT_NO_FATAL_FAILURE(close());
  ASSERT_NO_FATAL_FAILURE(open());
  EXPECT_FALSE(fs::exists(scalar_stale));
  EXPECT_FALSE(fs::exists(scalar_marker));
  EXPECT_FALSE(fs::exists(fts_marker));
  EXPECT_FALSE(fs::exists(fwd_marker));
  ASSERT_NO_FATAL_FAILURE(expect_keys("d = 7 and copied = 7", {"key0"}));
  double s;
  ASSERT_NO_FATAL_FAILURE(score(&s, "extra"));
}

TEST_P(IndexRecoveryTest, ManifestFailureReleasesOnlyNewCheckpoints) {
  ASSERT_NO_FATAL_FAILURE(create_ddl_collection(2));
  auto before = index_paths();
  const auto target = next_manifest();
  ASSERT_TRUE(fs::create_directory(target));
  for (const auto *name : {"d", "b", "extra", "note"}) {
    SCOPED_TRACE(name);
    const std::string field(name);
    auto status = field == "d"       ? collection_->create_index(field, invert_)
                  : field == "extra" ? collection_->create_index(field, fts_)
                                     : collection_->drop_index(field);
    EXPECT_FALSE(status.ok());
    EXPECT_EQ(before, index_paths());
    ASSERT_NO_FATAL_FAILURE(expect_keys("b = 7", {"key0", "key1"}));
  }
  ASSERT_TRUE(fs::remove(target));
  ASSERT_TRUE(collection_->create_index("d", invert_).ok());
  ASSERT_TRUE(collection_->drop_index("note").ok());
  ASSERT_NO_FATAL_FAILURE(read_only());
  ASSERT_NO_FATAL_FAILURE(expect_keys("b = 7 and d = 7", {"key0", "key1"}));
}

TEST_P(IndexRecoveryTest, SealedBlockIdExhaustionDoesNotWrap) {
  ASSERT_NO_FATAL_FAILURE(create_ddl_collection());
  ASSERT_NO_FATAL_FAILURE(close());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  auto meta = version.persisted_segment_metas().front();
  for (auto &block : meta->persisted_blocks()) {
    if (block.type() != BlockType::SCALAR_INDEX) continue;
    fs::rename(file("scalar.index.1.rocksdb"),
               file("scalar.index.4294967295.rocksdb"));
    block.set_id(std::numeric_limits<BlockID>::max());
  }
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(open());
  auto before = index_paths();
  auto failed = collection_->create_index("d", invert_);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code()) << failed.message();
  EXPECT_EQ(before, index_paths());
  ASSERT_NO_FATAL_FAILURE(expect_keys("a = 7", {"key0"}));
}

TEST_P(IndexRecoveryTest, FlushChecksNextIdBeforePublishing) {
  ASSERT_NO_FATAL_FAILURE(create_indexed());
  ASSERT_NO_FATAL_FAILURE(insert(Row("last", 7)));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  fs::rename(wal(), file("4294967295.wal"));
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  version.writing_segment_meta()->writing_forward_block()->set_id(
      std::numeric_limits<BlockID>::max());
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(open());
  const auto target = next_manifest();
  auto failed = collection_->flush();
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code()) << failed.message();
  EXPECT_EQ(target, next_manifest());
  EXPECT_TRUE(fs::exists(file("4294967295.wal")));
  EXPECT_FALSE(collection_->close().ok());
  collection_.reset();
  EXPECT_EQ(target, next_manifest());
}

TEST_P(IndexRecoveryTest, InvalidPipelineStopsBeforeOpeningLiveIndexes) {
  ASSERT_NO_FATAL_FAILURE(create_indexed(true));
  ASSERT_NO_FATAL_FAILURE(insert(Row("first", 1, "hello")));
  ASSERT_NO_FATAL_FAILURE(fail_close());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  CollectionSchema schema(version.schema());
  schema.get_field("body")->set_index_params(
      std::make_shared<FtsIndexParams>("nonexistent_tokenizer_name"));
  version.set_schema(schema);
  ASSERT_TRUE((*manager)->publish(std::move(version)).ok());
  const auto data = Bytes(wal());
  const auto tmp = file("fts.2.rocksdb.recover.tmp");
  fs::rename(file("fts.2.rocksdb"), tmp);
  std::ofstream(tmp / "keep") << "staged";
  auto failed = Collection::Open(path_, {false, GetParam()});
  ASSERT_FALSE(failed);
  EXPECT_NE(std::string::npos, failed.error().message().find("record 1"))
      << failed.error().message();
  EXPECT_EQ(data, Bytes(wal()));
  EXPECT_EQ("staged", Bytes(tmp / "keep"));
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
    ASSERT_NO_FATAL_FAILURE(create(schema));
    ASSERT_NO_FATAL_FAILURE(close());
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
    ASSERT_NO_FATAL_FAILURE(insert(first));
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
    EXPECT_TRUE(wal().empty());
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(read_only());
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 1", {"first"}));
    ASSERT_NO_FATAL_FAILURE(close());
    ASSERT_NO_FATAL_FAILURE(open());
    auto deleted = collection_->delete_({"first"});
    ASSERT_TRUE(deleted && deleted->at(0).ok());
    ASSERT_NO_FATAL_FAILURE(read_only());
    ASSERT_NO_FATAL_FAILURE(expect_keys("value = 1", {}));
    ASSERT_NO_FATAL_FAILURE(close());
    fs::remove_all(path_);
  }
}

INSTANTIATE_TEST_SUITE_P(StorageModes, IndexRecoveryTest, testing::Bool());
}  // namespace
}  // namespace zvec
