// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include "db/common/file_helper.h"
#include "db/doc_iterator_internal.h"
#include "db/index/common/manifest_codec.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/segment/segment_manager.h"
#include "db/index/storage/chunked_file_writer.h"
#include "db/index/storage/store_helper.h"

namespace zvec {
namespace collection_detail {
extern thread_local void (*before_sql_engine)();
}

struct SegmentPublicationTestPeer {
  static void fail_open(bool after_replay) {
    hits_ = saves_ = 0;
    auto fail = +[] {
      ++hits_;
      throw std::bad_alloc();
    };
    if (after_replay) {
      Segment::after_wal_replay_ = fail;
    } else {
      collection_detail::before_sql_engine = fail;
    }
    VersionManager::before_save_ = [](const Version &) { ++saves_; };
  }

  static void fail_snapshot(bool version) {
    hits_ = 0;
    auto fail = +[] {
      ++hits_;
      throw std::bad_alloc();
    };
    if (version) {
      VersionManager::before_snapshot_copy_ = fail;
    } else {
      Segment::before_meta_copy_ = fail;
    }
  }

  static void fail_footer(int attempts) {
    remaining_ = attempts;
    ChunkedFileWriter::before_close_ = [](arrow::io::FileOutputStream &file) {
      if (remaining_ > 0) {
        --remaining_;
        EXPECT_TRUE(file.Close().ok());
      }
    };
  }

  static void fail_segment_creation() {
    Segment::after_mkdir_ = [] { throw std::bad_alloc(); };
  }

  static void fail_table_allocation() {
    hits_ = 0;
    SegmentManager::before_prepare_ = [] {
      ++hits_;
      throw std::bad_alloc();
    };
  }

  static void fail_manifest_save() {
    hits_ = 0;
    VersionManager::before_save_ = [](const Version &) {
      ++hits_;
      throw std::bad_alloc();
    };
  }

  static void observe_writer_save(const VersionManager &manager) {
    expected_version_ = &manager.current_version_;
    hits_ = 0;
    VersionManager::before_save_ = [](const Version &version) {
      ++hits_;
      EXPECT_EQ(expected_version_, &version);
    };
  }

  static void on_column_reserve(void (*hook)(size_t)) {
    Segment::before_column_reserve_ = hook;
  }

  static void fail_offsets() {
    Segment::before_column_reads_ = [](bool optional) {
      if (!optional) throw std::bad_alloc();
    };
  }

  static void fail_optional_read_state() {
    remaining_ = 1;
    Segment::before_column_reads_ = [](bool optional) {
      if (optional) {
        --remaining_;
        throw std::bad_alloc();
      }
    };
  }

  static void fail_store_growth() {
    Segment::before_store_reserve_ = [](size_t) { throw std::bad_alloc(); };
  }

  static void count_version_snapshots() {
    hits_ = 0;
    VersionManager::before_snapshot_copy_ = [] { ++hits_; };
  }

  static void fail_initial_block(BlockType type) {
    static thread_local BlockType fail_type;
    fail_type = type;
    hits_ = 0;
    SegmentMeta::before_block_growth_ = [](BlockType block) {
      if (block == fail_type) {
        ++hits_;
        throw std::bad_alloc();
      }
    };
  }

  static void count_identity_checks() {
    identity_rows_ = 0;
    Segment::before_identity_check_ = [](size_t rows) { identity_rows_ += rows; };
  }

  static void count_meta_copies() {
    copies_ = 0;
    Segment::before_meta_copy_ = [] { ++copies_; };
  }

  static void fail_second_launch(bool system_error) {
    remaining_ = 2;
    SegmentManager::before_column_launch_ = system_error
        ? +[] {
            if (--remaining_ == 0) {
              throw std::system_error(
                  std::make_error_code(std::errc::resource_unavailable_try_again));
            }
          }
        : +[] { if (--remaining_ == 0) throw std::bad_alloc(); };
  }

  static Status drain(std::vector<std::future<Status>> &futures) {
    return SegmentManager::drain_column_tasks(futures, Status::OK());
  }

  static void clear() {
    collection_detail::before_sql_engine = nullptr;
    Segment::after_wal_replay_ = nullptr;
    segment_detail::cleanup_fault = nullptr;
    SegmentMeta::before_block_growth_ = nullptr;
    VersionManager::before_snapshot_copy_ = nullptr;
    VersionManager::before_save_ = nullptr;
    expected_version_ = nullptr;
    DocIterator::Impl::before_create_ = nullptr;
    Segment::before_meta_copy_ = nullptr;
    Segment::before_identity_check_ = nullptr;
    Segment::before_store_reserve_ = nullptr;
    Segment::before_column_reserve_ = nullptr;
    Segment::before_column_reads_ = nullptr;
    SegmentManager::before_column_launch_ = nullptr;
    Segment::after_mkdir_ = nullptr;
    SegmentManager::before_prepare_ = nullptr;
    ChunkedFileWriter::before_close_ = nullptr;
  }

  inline static thread_local const Version *expected_version_ = nullptr;
  inline static thread_local int hits_ = 0;
  inline static thread_local int saves_ = 0;
  inline static thread_local int remaining_ = 0;
  inline static thread_local size_t copies_ = 0;
  inline static thread_local size_t identity_rows_ = 0;
};

namespace {

// Use a fixed total cache budget. A payload-only budget would reconfigure
// the active pool whenever another async worker grows the eviction queues.
constexpr size_t kPublicationCacheBytes = 256UL << 20;

class SegmentPublicationTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(
                     kPublicationCacheBytes));
    std::filesystem::remove_all(path_);
    CollectionSchema schema("publication");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false))
                    .ok());
    auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = std::move(*opened);
    ASSERT_NO_FATAL_FAILURE(insert("key"));
  }

  void insert(const char *key) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(key);
    ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    ASSERT_TRUE(inserted->front().ok());
  }

  void TearDown() override {
    SegmentPublicationTestPeer::clear();
    collection_.reset();
    std::filesystem::remove_all(path_);
  }

  std::map<std::string, std::string> manifests() {
    std::map<std::string, std::string> files;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (name.find("manifest.") != 0 || !entry.is_regular_file()) continue;
      std::ifstream input(entry.path(), std::ios::binary);
      files[name] = std::string(std::istreambuf_iterator<char>(input), {});
    }
    EXPECT_FALSE(files.empty());
    return files;
  }

  void expect_no_markers() {
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path_)) {
      EXPECT_EQ(std::string::npos, entry.path().string().find(".ddl.tmp"))
          << entry.path();
    }
  }

  void block_next_manifest() {
    constexpr char prefix[] = "manifest.";
    uint64_t version = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() &&
          name.compare(0, sizeof(prefix) - 1, prefix) == 0) {
        version = std::max<uint64_t>(
            version, std::stoull(name.substr(sizeof(prefix) - 1)));
      }
    }
    blocked_ =
        std::filesystem::path(path_) / (prefix + std::to_string(version + 1));
    ASSERT_TRUE(std::filesystem::create_directory(blocked_));
  }

  void unblock() {
    ASSERT_TRUE(std::filesystem::remove(blocked_));
  }

  void reopen() {
    collection_.reset();
    auto opened = Collection::Open(path_, {false, GetParam()});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    collection_ = std::move(*opened);
  }

  void expect_value(const std::string &field, int32_t expected = 7) {
    auto result =
        collection_->fetch({"key"}, std::vector<std::string>{field}, false);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_NE(nullptr, result->at("key"));
    EXPECT_EQ(expected, result->at("key")->get<int32_t>(field));
  }

  void index_two_fields() {
    auto params = std::make_shared<InvertIndexParams>(true);
    ASSERT_TRUE(collection_->create_index("value", params).ok());
    auto column =
        std::make_shared<FieldSchema>("extra", DataType::INT32, false);
    ASSERT_TRUE(collection_->add_column(column, "value").ok());
    ASSERT_TRUE(collection_->create_index("extra", params).ok());
  }

  void expect_indexed_values(size_t count) {
    SearchQuery query;
    query.filter_ = "value = 7";
    query.topk_ = 10;
    auto result = collection_->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(count, result->size());
    auto manifest = VersionManager::Recovery(path_);
    ASSERT_TRUE(manifest.has_value());
    auto segments =
        (*manifest)->get_current_version().persisted_segment_metas();
    ASSERT_EQ(1u, segments.size());
    size_t found = 0;
    for (const auto &block : segments.front()->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        ++found;
        EXPECT_EQ(std::vector<std::string>{"value"}, block.columns());
      }
    }
    EXPECT_EQ(1u, found);
  }

  std::string path_ = GetParam() ? "publication_mmap" : "publication_buffer";
  std::filesystem::path blocked_;
  Collection::Ptr collection_;
};

TEST_P(SegmentPublicationTest, SharedIndexSurvivesDropAndPublishRetry) {
  ASSERT_NO_FATAL_FAILURE(index_two_fields());
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->drop_column("extra").ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_NO_FATAL_FAILURE(expect_value("extra"));
  ASSERT_TRUE(collection_->drop_column("extra").ok());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(1));
}

TEST_P(SegmentPublicationTest, RepairsLegacyIndexMetadataOnDrop) {
  ASSERT_NO_FATAL_FAILURE(index_two_fields());
  ASSERT_TRUE(collection_->close().ok());
  auto manifest = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest);
  auto version = (*manifest)->get_current_version();
  auto segments = version.persisted_segment_metas();
  ASSERT_EQ(1u, segments.size());
  bool found = false;
  for (auto &block : segments.front()->persisted_blocks()) {
    if (block.type() != BlockType::SCALAR_INDEX) continue;
    ASSERT_EQ(2u, block.columns().size());
    block.set_columns({});
    found = true;
  }
  ASSERT_TRUE(found);
  ASSERT_TRUE((*manifest)->publish(std::move(version)).ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_TRUE(collection_->drop_column("extra").ok());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(1));
}

TEST_P(SegmentPublicationTest, CompactedIndexSurvivesAlter) {
  ASSERT_NO_FATAL_FAILURE(index_two_fields());
  std::vector<Doc> docs(1);
  docs.front().set_pk("second");
  ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
  ASSERT_TRUE(docs.front().set<int32_t>("extra", 8));
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted && inserted->front().ok());
  ASSERT_TRUE(collection_->optimize().ok());
  auto column = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
  auto s = collection_->alter_column("extra", "", column);
  ASSERT_TRUE(s.ok()) << s.message();
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(2));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(2));
}

TEST_P(SegmentPublicationTest, DebugQueryDuringAutomaticFlush) {
  ASSERT_TRUE(collection_->close().ok());
  std::filesystem::remove_all(path_);
  CollectionSchema schema("debug_flush");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "value", DataType::INT32, false))
                  .ok());
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  auto opened =
      Collection::CreateAndOpen(path_, schema, {false, GetParam(), 1});
  ASSERT_TRUE(opened);
  collection_ = std::move(*opened);
  const std::vector<float> probe(4, 1.0f);
  auto write = [&](const std::string &key, bool upsert) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(key);
    ASSERT_TRUE(docs.front().set<int32_t>("value", key == "key" ? 7 : 8));
    ASSERT_TRUE(docs.front().set<std::vector<float>>("vec", probe));
    auto result =
        upsert ? collection_->upsert(docs) : collection_->insert(docs);
    ASSERT_TRUE(result && result->front().ok());
  };
  ASSERT_NO_FATAL_FAILURE(write("key", false));
  int old_level = ailego::Logger::LEVEL_DEBUG;
  while (old_level <= ailego::Logger::LEVEL_FATAL &&
         !ailego::LoggerBroker::IsLevelEnabled(old_level))
    ++old_level;
  auto restore = ailego::ScopeGuard::Make(
      [&] { ailego::LoggerBroker::SetLevel(old_level); });
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_DEBUG);
  std::atomic<int> started{0};
  std::atomic<bool> done{false}, valid{true};
  auto read = [&](bool vector_query) {
    SearchQuery query;
    query.filter_ = "value = 7";
    query.topk_ = 1;
    if (vector_query) {
      query.target_.field_name_ = "vec";
      query.target_.query_params_ = std::make_shared<FlatQueryParams>();
      query.target_.set_vector(
          std::string(reinterpret_cast<const char *>(probe.data()),
                      probe.size() * sizeof(float)));
    }
    ++started;
    do {
      auto rows = collection_->query(query);
      if (!rows || rows->size() != 1 || rows->front()->pk() != "key") {
        valid.store(false);
      }
    } while (!done.load());
  };
  std::thread scalar_reader(read, false);
  std::thread vector_reader(read, true);
  while (started.load() != 2) std::this_thread::yield();
  for (int i = 0; i < 6; ++i) {
    const auto key = "auto_" + std::to_string(i);
    write(key, false);
    write(key, true);
  }
  done.store(true);
  scalar_reader.join();
  vector_reader.join();
  EXPECT_TRUE(valid.load());
  auto manifest = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest);
  auto meta = (*manifest)->get_current_version().writing_segment_meta();
  EXPECT_GT(meta->persisted_blocks().size(), 1u);
}

TEST_P(SegmentPublicationTest, StatsDuringFlushDoesNotCopyWriterMetadata) {
  ASSERT_TRUE(collection_->close().ok());
  std::filesystem::remove_all(path_);
  CollectionSchema schema("stats_flush");
  const std::vector<std::string> names{"hnsw", "v1", "v2", "v3", "v4"};
  for (const auto &name : names) {
    IndexParams::Ptr index = std::make_shared<FlatIndexParams>(MetricType::L2);
    if (name == "hnsw")
      index = std::make_shared<HnswIndexParams>(MetricType::L2);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        name, DataType::VECTOR_FP32, 4, false, index))
                    .ok());
  }
  auto opened =
      Collection::CreateAndOpen(path_, schema, {false, GetParam(), 1});
  ASSERT_TRUE(opened) << opened.error().message();
  collection_ = std::move(*opened);
  auto append = [&](int i) {
    std::vector<Doc> docs(1);
    docs[0].set_pk(std::to_string(i));
    for (const auto &name : names) {
      ASSERT_TRUE(docs[0].set<std::vector<float>>(name, {float(i), 1, 2, 3}));
    }
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted && inserted->front().ok());
  };
  ASSERT_NO_FATAL_FAILURE(append(0));
  ASSERT_NO_FATAL_FAILURE(append(1));
  SegmentPublicationTestPeer::count_meta_copies();
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_GT(SegmentPublicationTestPeer::copies_, 0u);
  SegmentPublicationTestPeer::clear();
  ASSERT_TRUE(collection_->optimize().ok());
  auto deleted = collection_->delete_({"0"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(append(2));
  auto check = [&](size_t expected) {
    auto stats = collection_->stats();
    ASSERT_TRUE(stats);
    if (expected) EXPECT_EQ(expected, stats->doc_count);
    ASSERT_GE(stats->doc_count, 1u);
    ASSERT_EQ(names.size(), stats->index_completeness.size());
    for (const auto &name : names) {
      const float completeness =
          name == "hnsw" ? 1.0f / stats->doc_count : 1.0f;
      EXPECT_FLOAT_EQ(completeness, stats->index_completeness.at(name));
    }
  };
  std::atomic<bool> started{false}, done{false};
  std::thread reader([&] {
    SegmentPublicationTestPeer::count_meta_copies();
    do {
      check(0);
      started = true;
      std::this_thread::yield();
    } while (!done.load());
    EXPECT_EQ(0u, SegmentPublicationTestPeer::copies_);
  });
  while (!started.load()) std::this_thread::yield();
  for (int i = 3; i < 8; ++i) append(i);
  done = true;
  reader.join();
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  auto writer = (*recovered)->get_current_version().writing_segment_meta();
  ASSERT_GT(writer->persisted_blocks().size(), 1u);
  deleted = collection_->delete_({"2"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  SegmentPublicationTestPeer::count_meta_copies();
  ASSERT_NO_FATAL_FAILURE(check(6));
  EXPECT_EQ(0u, SegmentPublicationTestPeer::copies_);
  SegmentPublicationTestPeer::clear();
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check(6));
}

TEST_P(SegmentPublicationTest, FailedWriterCloseKeepsItsFirstError) {
  const auto schema = arrow::schema({arrow::field("value", arrow::int32())});
  auto writer = ChunkedFileWriter::Open(
      path_ + "/footer.test", schema,
      GetParam() ? FileFormat::IPC : FileFormat::PARQUET);
  ASSERT_NE(nullptr, writer);
  SegmentPublicationTestPeer::fail_footer(1);
  auto first = writer->close();
  ASSERT_FALSE(first.ok());
  SegmentPublicationTestPeer::clear();
  EXPECT_EQ(first.ToString(), writer->close().ToString());
}

TEST_P(SegmentPublicationTest, FailedOpenNeverPublishesReplayedWal) {
  using Peer = SegmentPublicationTestPeer;
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto writer = (*manager)->get_current_version().writing_segment_meta();
  const auto wal = FileHelper::MakeWalPath(
      path_, writer->id(), writer->writing_forward_block()->id());
  const auto before = manifests();
  Peer::fail_footer(1);
  ASSERT_FALSE(collection_->close().ok());
  collection_.reset();
  Peer::clear();
  auto read_wal = [&] {
    std::ifstream file(wal, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto records = read_wal();
  ASSERT_FALSE(records.empty());
  for (bool after_replay : {true, false}) {
    Peer::fail_open(after_replay);
    auto failed = Collection::Open(path_, {false, GetParam()});
    Peer::clear();
    ASSERT_FALSE(failed);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.error().code());
    EXPECT_EQ(1, Peer::hits_);
    EXPECT_EQ(0, Peer::saves_);
    EXPECT_EQ(before, manifests());
    EXPECT_EQ(records, read_wal());
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->close().ok());
  EXPECT_FALSE(std::filesystem::exists(wal));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, InitialPublicationOwnsTheWriterAfterOpenFailure) {
  using Peer = SegmentPublicationTestPeer;
  CollectionSchema schema("publication");
  ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false)).ok());

  // Use separate new collections under the fixture's private test directory.
  for (bool published : {false, true}) {
    const auto path = path_ + (published ? "/published" : "/unpublished");
    if (published) {
      Peer::fail_open(false);
    } else {
      Peer::fail_snapshot(false);
    }
    auto created = Collection::CreateAndOpen(path, schema, {false, GetParam()});
    Peer::clear();
    ASSERT_FALSE(created);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, created.error().code());
    EXPECT_EQ(1, Peer::hits_);
    EXPECT_EQ(published, std::filesystem::exists(
                             FileHelper::MakeSegmentPath(path, 0)));
    if (!published) {
      EXPECT_FALSE(VersionManager::Recovery(path));
      continue;
    }
    ASSERT_EQ(1, Peer::saves_);
    auto opened = Collection::Open(path, {false, GetParam()});
    ASSERT_TRUE(opened);
    ASSERT_TRUE((*opened)->close().ok());
  }
}

TEST_P(SegmentPublicationTest, SnapshotFailuresStopBeforeSqlOrIndexPublication) {
  using Peer = SegmentPublicationTestPeer;
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();
  const auto before = manifests();
  static thread_local int sql_attempts;
  sql_attempts = 0;
  collection_detail::before_sql_engine = [] { ++sql_attempts; };
  Peer::fail_snapshot(true);
  auto failed = Collection::Open(path_, {false, GetParam()});
  Peer::clear();
  ASSERT_FALSE(failed);
  EXPECT_EQ(1, Peer::hits_);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.error().code());
  EXPECT_EQ(0, sql_attempts);
  EXPECT_EQ(before, manifests());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto params = std::make_shared<InvertIndexParams>(true);
  for (bool drop : {false, true}) {
    auto change = [&] {
      return drop ? collection_->drop_index("value")
                  : collection_->create_index("value", params);
    };
    const auto original = manifests();
    Peer::fail_snapshot(true);
    auto status = change();
    Peer::clear();
    EXPECT_EQ(1, Peer::hits_);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
    EXPECT_EQ(original, manifests());
    ASSERT_NO_FATAL_FAILURE(expect_value("value"));
    Peer::count_meta_copies();
    status = change();
    Peer::clear();
    ASSERT_TRUE(status.ok()) << status.message();
    // Only the new writer needs a snapshot for the next manifest.
    EXPECT_EQ(1, Peer::copies_);
  }
  Peer::count_meta_copies();
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
  auto added = collection_->add_column(extra, "value");
  Peer::clear();
  ASSERT_TRUE(added.ok()) << added.message();
  EXPECT_EQ(1, Peer::copies_);
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("extra"));
}

TEST_P(SegmentPublicationTest, SortReadsKeysOnlyForMultipleSegments) {
  using Peer = SegmentPublicationTestPeer;
  SegmentManager manager;
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  const auto version = (*recovered)->get_current_version();
  auto deletes = std::make_shared<DeleteStore>("publication");
  // Mutable test segments expose each meta() call via the snapshot counter.
  for (size_t n = 0; n <= 8; ++n) {
    if (n) {
      auto added = Segment::CreateAndOpen(
          path_, version.schema(), 100 + n, 1000 - n, nullptr, deletes,
          *recovered, SegmentOptions{false, GetParam()},
          Segment::WriterMode::Standalone);
      ASSERT_TRUE(added);
      ASSERT_TRUE(manager.add_segment(*added).ok());
    }
    Peer::count_meta_copies();
    const auto ordered = manager.get_segments();
    Peer::clear();
    ASSERT_EQ(n, ordered.size());
    EXPECT_EQ(n < 2 ? 0 : n, Peer::copies_);
    for (size_t i = 0; i < n; ++i) {
      EXPECT_EQ(100 + n - i, ordered[i]->id());
    }
  }
}

TEST_P(SegmentPublicationTest, FailedFooterOnClosePreservesWal) {
  auto manifest = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest);
  auto meta = (*manifest)->get_current_version().writing_segment_meta();
  auto id = meta->writing_forward_block()->id();
  const auto wal = FileHelper::MakeWalPath(path_, meta->id(), id);
  SegmentPublicationTestPeer::fail_footer(1);
  EXPECT_FALSE(collection_->close().ok());
  collection_.reset();
  EXPECT_TRUE(std::filesystem::exists(wal));
  auto after = VersionManager::Recovery(path_);
  ASSERT_TRUE(after);
  auto current = (*after)->get_current_version().writing_segment_meta();
  EXPECT_EQ(id, current->writing_forward_block()->id());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->close().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, FailedFooterIsolatesAllWritesUntilRecovery) {
  SegmentPublicationTestPeer::fail_footer(10);
  ASSERT_FALSE(collection_->flush().ok());
  auto manifest = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest);
  auto meta = (*manifest)->get_current_version().writing_segment_meta();
  auto wal = FileHelper::MakeWalPath(path_, meta->id(),
                                     meta->writing_forward_block()->id());
  const auto original_size = std::filesystem::file_size(wal);
  auto rejected = [](const auto &result) {
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(1u, result->size());
    EXPECT_FALSE(result->front().ok());
  };
  std::vector<Doc> docs(1);
  docs.front().set_pk("blocked");
  ASSERT_TRUE(docs.front().set<int32_t>("value", 99));
  rejected(collection_->insert(docs));
  docs.front().set_pk("key");
  rejected(collection_->update(docs));
  rejected(collection_->upsert(docs));
  rejected(collection_->delete_({"key"}));
  EXPECT_FALSE(collection_->delete_by_filter("value = 7").ok());
  EXPECT_EQ(original_size, std::filesystem::file_size(wal));
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  auto blocked = collection_->fetch({"blocked"});
  ASSERT_TRUE(blocked);
  EXPECT_EQ(nullptr, blocked->at("blocked"));
  SegmentPublicationTestPeer::clear();
  ASSERT_NO_FATAL_FAILURE(insert("after"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  auto rows = collection_->fetch({"blocked", "after"});
  ASSERT_TRUE(rows);
  EXPECT_EQ(nullptr, rows->at("blocked"));
  EXPECT_NE(nullptr, rows->at("after"));
}

TEST_P(SegmentPublicationTest, StoreGrowthFailurePrecedesPublication) {
  for (int i = 0; i < 2; ++i) {
    if (i == 1) ASSERT_NO_FATAL_FAILURE(insert("second"));
    const auto before = manifests();
    SegmentPublicationTestPeer::fail_store_growth();
    auto status = collection_->flush();
    SegmentPublicationTestPeer::clear();
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
    EXPECT_EQ(before, manifests());
    ASSERT_NO_FATAL_FAILURE(expect_value("value"));
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_NO_FATAL_FAILURE(insert("third"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"key", "second", "third"});
  ASSERT_TRUE(rows);
  for (const auto &key : {"key", "second", "third"}) {
    ASSERT_NE(nullptr, rows->at(key));
    EXPECT_EQ(7, rows->at(key)->get<int32_t>("value"));
  }
}

TEST_P(SegmentPublicationTest, FailedFlushCanReadAndRetry) {
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, RetryPublishesTheDeletionSnapshotWithTheBlock) {
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"key"});
  ASSERT_TRUE(deleted.has_value());
  ASSERT_TRUE(deleted->front().ok());
  ASSERT_NO_FATAL_FAILURE(insert("kept"));
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 10;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(1u, rows->size());
  EXPECT_EQ("kept", rows->front()->pk_ref());
}

TEST_P(SegmentPublicationTest, InitialIndexGrowthFailureCleansNewSegment) {
  CollectionSchema schema("growth");
  ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
      "value", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true))).ok());
  ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
      "body", DataType::STRING, false, std::make_shared<FtsIndexParams>())).ok());
  auto deletes = std::make_shared<DeleteStore>("growth");
  for (auto type : {BlockType::SCALAR_INDEX, BlockType::FTS_INDEX}) {
    SegmentPublicationTestPeer::fail_initial_block(type);
    auto created = Segment::CreateAndOpen(path_, schema, 827, 0, nullptr,
                                          deletes, nullptr, {false, GetParam()});
    SegmentPublicationTestPeer::clear();
    ASSERT_EQ(1, SegmentPublicationTestPeer::hits_);
    ASSERT_FALSE(created);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, created.error().code());
    EXPECT_FALSE(std::filesystem::exists(FileHelper::MakeSegmentPath(path_, 827)));
  }
}

TEST_P(SegmentPublicationTest, ReopenCopiesWriterOnceForManySegments) {
  for (int i = 0; i < 6; ++i) {
    ASSERT_TRUE(collection_->create_iterator());
    const auto key = "row" + std::to_string(i);
    ASSERT_NO_FATAL_FAILURE(insert(key.c_str()));
  }
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert("last"));
  ASSERT_TRUE(collection_->close().ok());
  SegmentPublicationTestPeer::count_version_snapshots();
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
  SegmentPublicationTestPeer::clear();
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, RejectsStaleDeleteAndSwitchedWriter) {
  ASSERT_NO_FATAL_FAILURE(insert("second"));
  ASSERT_TRUE(collection_->flush().ok());
  auto initial = VersionManager::Recovery(path_);
  ASSERT_TRUE(initial);
  auto base = (*initial)->get_current_version();
  auto writer = base.writing_segment_meta();
  WritingSegmentDelta first(*writer, base.delete_snapshot_path_suffix());
  first.delete_snapshot_suffix = first.base_delete_snapshot_suffix + 1;
  for (const auto &pk : {"key", "second"}) {
    auto result = collection_->delete_({pk});
    ASSERT_TRUE(result && result->front().ok());
    ASSERT_TRUE(collection_->flush().ok());
  }
  ASSERT_TRUE(collection_->close().ok());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto current = (*manager)->get_current_version();
  ASSERT_TRUE(first.matches(*current.writing_segment_meta()));
  auto suffix = current.delete_snapshot_path_suffix();
  ASSERT_EQ(first.base_delete_snapshot_suffix + 2, suffix);
  auto snapshot = FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, suffix);
  auto content = [&] {
    std::ifstream file(snapshot, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  const auto original = content();
  ASSERT_FALSE(original.empty());
  const auto before = manifests();
  int writes = 0;
  auto save = [&] { ++writes; return Status::OK(); };
  EXPECT_FALSE((*manager)->flush_writing_segment(first, save).ok());
  EXPECT_FALSE((*manager)->flush_writing_segment(first, save, true,
                                                 writer.get()).ok());
  EXPECT_EQ(0, writes);
  EXPECT_EQ(before, manifests());
  EXPECT_EQ(original, content());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto rows = collection_->fetch({"key", "second"});
  ASSERT_TRUE(rows);
  EXPECT_EQ(nullptr, rows->at("key"));
  EXPECT_EQ(nullptr, rows->at("second"));

  WritingSegmentDelta old(*writer, suffix);
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_TRUE(collection_->close().ok());
  auto switched = VersionManager::Recovery(path_);
  ASSERT_TRUE(switched);
  auto next = (*switched)->get_current_version().writing_segment_meta();
  ASSERT_NE(next->id(), old.segment_id);
  const auto sealed = manifests();
  EXPECT_FALSE((*switched)->flush_writing_segment(old).ok());
  EXPECT_EQ(sealed, manifests());
  EXPECT_EQ(*next, *(*switched)->get_current_version().writing_segment_meta());
}

TEST_P(SegmentPublicationTest, DeltaIsolatedAcrossFailuresAndSnapshots) {
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_->close().ok());
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  auto base = (*recovered)->get_current_version();
  auto src = base.writing_segment_meta();
  const auto original = *src;
  const auto directory = path_ + "/isolated";
  ASSERT_TRUE(std::filesystem::create_directory(directory));
  auto manager = VersionManager::Create(directory, base);
  ASSERT_TRUE(manager);
  auto &vm = **manager;
  auto check_ownership = [&] {
    auto copy = vm.get_current_version().writing_segment_meta();
    ASSERT_NE(copy.get(), src.get());
    EXPECT_EQ(original, *copy);
    copy->set_id(123);
    src->set_id(124);
    EXPECT_EQ(original, *vm.get_current_version().writing_segment_meta());
    src->set_id(original.id());
  };
  ASSERT_NO_FATAL_FAILURE(check_ownership());
  ASSERT_TRUE(vm.apply(base).ok());
  ASSERT_NO_FATAL_FAILURE(check_ownership());
  ASSERT_TRUE(vm.reset_writing_segment_meta(src).ok());
  ASSERT_NO_FATAL_FAILURE(check_ownership());
  ASSERT_TRUE(vm.publish(base).ok());
  ASSERT_NO_FATAL_FAILURE(check_ownership());

  auto old = vm.get_current_version();
  WritingSegmentDelta delta(original, base.delete_snapshot_path_suffix());
  auto block = *original.writing_forward_block();
  block.set_doc_count(1);
  block.set_max_doc_id(block.min_doc_id());
  delta.appended_blocks.push_back(block);
  delta.next_writing_block.emplace(block.id() + 1, BlockType::SCALAR,
                                   block.min_doc_id() + 1, 0, 0, block.columns());
  auto on_disk = [&] {
    auto v = VersionManager::Recovery(directory);
    EXPECT_TRUE(v);
    return (*v)->get_current_version().writing_segment_meta();
  };
  auto wrong = delta;
  ++wrong.base_persisted_block_count;
  EXPECT_FALSE(vm.flush_writing_segment(wrong, {}, true, src.get()).ok());
  wrong = delta;
  ++wrong.base_writing_min_doc_id;
  EXPECT_FALSE(vm.flush_writing_segment(wrong).ok());
  SegmentPublicationTestPeer::fail_manifest_save();
  auto failed = vm.flush_writing_segment(delta);
  SegmentPublicationTestPeer::clear();
  ASSERT_EQ(1, SegmentPublicationTestPeer::hits_);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code());
  EXPECT_EQ(original, *on_disk());
  EXPECT_EQ(original, *vm.get_current_version().writing_segment_meta());
  ASSERT_TRUE(vm.flush_writing_segment(delta).ok());
  auto committed = vm.get_current_version().writing_segment_meta();
  ASSERT_EQ(original.persisted_blocks().size() + 1,
            committed->persisted_blocks().size());
  EXPECT_EQ(*committed, *on_disk());
  EXPECT_FALSE(vm.flush_writing_segment(delta).ok());
  EXPECT_EQ(*committed, *on_disk());
  EXPECT_EQ(original, *old.writing_segment_meta());
  EXPECT_EQ(original, *src);
}

TEST(WritingSegmentDeltaTest, ReserveBatchChecksOverflowBeforeAdding) {
  std::vector<BlockMeta> items(2);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED,
            segment_detail::ReserveForAppendN(items, items.max_size()).code());
  ASSERT_TRUE(segment_detail::ReserveForAppendN(items, 11).ok());
  EXPECT_GE(items.capacity(), items.size() + 11);
  EXPECT_EQ(2u, items.size());
}

TEST(WritingSegmentDeltaTest, OffsetsRollbackAndAppendByColumn) {
  using segment_detail::BlockIndexAppendPlan;
  using segment_detail::ColumnLists;
  segment_detail::PersistedBlocks<BlockMeta> metas;
  segment_detail::PersistedBlocks<int> offsets;
  segment_detail::InitPersistBlockContainers(metas);
  segment_detail::InitPersistBlockContainers(offsets);
  constexpr auto scalar = static_cast<size_t>(BlockType::SCALAR);
  constexpr auto raw = static_cast<size_t>(BlockType::VECTOR_INDEX);
  constexpr auto quant = static_cast<size_t>(BlockType::VECTOR_INDEX_QUANTIZE);
  std::vector<BlockMeta> blocks{
      {1, BlockType::SCALAR, 100, 102, 3, {"x"}},
      {2, BlockType::VECTOR_INDEX, 100, 102, 3, {"a"}},
      {3, BlockType::VECTOR_INDEX, 100, 102, 3, {"b"}},
      {4, BlockType::VECTOR_INDEX_QUANTIZE, 100, 102, 3, {"b"}}};
  {
    // Fail the last reservation, after both representations acquired slots.
    static thread_local int attempts;
    attempts = 0;
    BlockIndexAppendPlan plan;
    auto status = plan.prepare(metas, offsets, blocks, [](size_t) {
      if (++attempts == 8) throw std::bad_alloc();
    });
    EXPECT_EQ(8, attempts);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
  }
  for (auto type : {raw, quant}) {
    EXPECT_TRUE(std::get<ColumnLists<BlockMeta>>(metas[type]).empty());
    EXPECT_TRUE(std::get<ColumnLists<int>>(offsets[type]).empty());
  }
  EXPECT_TRUE(std::get<std::vector<BlockMeta>>(metas[scalar]).empty());
  EXPECT_TRUE(std::get<std::vector<int>>(offsets[scalar]).empty());

  std::vector<const std::string *> names;
  for (uint32_t n = 0; n < 5000; ++n) {
    for (auto &block : blocks) {
      block.set_id(block.id() + 4);
      block.set_min_doc_id(100 + n * 10);
      block.set_max_doc_id(102 + n * 10);
    }
    BlockIndexAppendPlan plan;
    ASSERT_TRUE(plan.prepare(metas, offsets, blocks).ok());
    plan.commit();
    const auto &history =
        std::get<ColumnLists<BlockMeta>>(metas[quant]).at("b");
    names.push_back(history.back().columns().data());
    if (n != 99 && n != 999 && n != 4999) continue;
    ASSERT_EQ(n + 1, history.size());
    for (size_t i = 0; i < history.size(); ++i) {
      // Moving the outer vector must preserve each column list's storage.
      ASSERT_EQ(names[i], history[i].columns().data());
      ASSERT_EQ(3 * i, std::get<std::vector<int>>(offsets[scalar])[i]);
      ASSERT_EQ(3 * i, std::get<ColumnLists<int>>(offsets[raw]).at("a")[i]);
      ASSERT_EQ(3 * i, std::get<ColumnLists<int>>(offsets[quant]).at("b")[i]);
    }
  }
}

TEST(WritingSegmentDeltaTest, EncodingMatchesMaterializedVersion) {
  auto writer = std::make_shared<SegmentMeta>(7);
  writer->add_persisted_block({1, BlockType::SCALAR, 1, 4, 4, {"x"}});
  writer->set_writing_forward_block({2, BlockType::SCALAR, 5, 0, 0, {"x"}});
  writer->add_indexed_vector_field("vec");
  ManifestData source;
  source.writing_segment_meta = writer;
  source.delete_snapshot_path_suffix = 3;
  source.persisted_segment_metas.push_back(std::make_shared<SegmentMeta>(1));
  for (int kind : {0, 1, 2, 3}) {
    WritingSegmentDelta delta(*writer, 3);
    auto full = source;
    auto next = std::make_shared<SegmentMeta>(*writer);
    full.writing_segment_meta = next;
    if (kind == 0 || kind == 3) {
      delta.delete_snapshot_suffix = 4;
      full.delete_snapshot_path_suffix = 4;
    }
    if (kind > 0) {
      delta.next_writing_block.emplace(6, BlockType::SCALAR, 11, 0, 0,
                                       std::vector<std::string>{"x"});
      next->set_writing_forward_block(*delta.next_writing_block);
    }
    if (kind > 1) {
      delta.appended_blocks = {{2, BlockType::SCALAR, 5, 10, 6, {"x"}},
                               {3, BlockType::VECTOR_INDEX, 5, 10, 6, {"vec"}},
                               {4, BlockType::VECTOR_INDEX_QUANTIZE, 5, 10, 6,
                                {"vec"}}};
      for (const auto &b : delta.appended_blocks) next->add_persisted_block(b);
    }
    std::string encoded, expected;
    ASSERT_TRUE(ManifestCodec::Encode(source, &encoded, &delta).ok());
    ASSERT_TRUE(ManifestCodec::Encode(full, &expected).ok());
    EXPECT_EQ(expected, encoded);
  }
}

TEST_P(SegmentPublicationTest, InsertOnlyFlushKeepsDeletionSnapshot) {
  ASSERT_TRUE(collection_->flush().ok());
  auto deleted = collection_->delete_({"key"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_TRUE(collection_->flush().ok());
  auto before = VersionManager::Recovery(path_);
  ASSERT_TRUE(before);
  const auto suffix = (*before)->delete_snapshot_path_suffix();
  ASSERT_NE(UINT32_MAX, suffix);
  ASSERT_NO_FATAL_FAILURE(insert("new"));
  ASSERT_TRUE(collection_->flush().ok());
  auto after = VersionManager::Recovery(path_);
  ASSERT_TRUE(after);
  EXPECT_EQ(suffix, (*after)->delete_snapshot_path_suffix());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto docs = collection_->fetch({"key", "new"});
  ASSERT_TRUE(docs);
  EXPECT_EQ(nullptr, docs->at("key"));
  EXPECT_NE(nullptr, docs->at("new"));
  ASSERT_TRUE(collection_->close().ok());

  // Populate a persisted segment so copying Version would copy map nodes.
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_TRUE(collection_->close().ok());
  auto manager = VersionManager::Recovery(path_);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  ASSERT_FALSE(version.persisted_segment_metas().empty());
  SegmentPublicationTestPeer::observe_writer_save(**manager);
  WritingSegmentDelta delta(*version.writing_segment_meta(), suffix);
  ASSERT_TRUE((*manager)->flush_writing_segment(delta).ok());
  EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
  EXPECT_EQ(suffix, (*manager)->delete_snapshot_path_suffix());
}

TEST_P(SegmentPublicationTest, RetryFlushAdvancesReplayDocIdAfterFailedWrite) {
  ASSERT_TRUE(collection_->flush().ok());

  auto read_writing_min_doc_id = [&]() -> uint64_t {
    auto manifest = VersionManager::Recovery(path_);
    EXPECT_TRUE(manifest.has_value()) << manifest.error().message();
    if (!manifest.has_value()) return UINT64_MAX;
    auto seg = (*manifest)->get_current_version().writing_segment_meta();
    EXPECT_NE(seg, nullptr);
    if (!seg || !seg->writing_forward_block().has_value()) return UINT64_MAX;
    return seg->writing_forward_block()->min_doc_id();
  };

  auto manifest_before = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest_before.has_value()) << manifest_before.error().message();
  auto writing_seg =
      (*manifest_before)->get_current_version().writing_segment_meta();
  ASSERT_NE(writing_seg, nullptr);
  ASSERT_TRUE(writing_seg->writing_forward_block().has_value());
  const auto block_path = FileHelper::MakeForwardBlockPath(
      path_, writing_seg->id(), writing_seg->writing_forward_block()->id(),
      !GetParam());
  const uint64_t initial_min_doc_id =
      writing_seg->writing_forward_block()->min_doc_id();
  ASSERT_EQ(1u, initial_min_doc_id);

  // Force a write to fail in init_memory_components() after consuming a doc_id
  // and appending to the WAL, leaving memory_store_ null.
  ASSERT_TRUE(std::filesystem::create_directory(block_path));
  {
    std::vector<Doc> failed_docs(1);
    failed_docs.front().set_pk("failed");
    ASSERT_TRUE(failed_docs.front().set<int32_t>("value", 9));
    auto res = collection_->insert(failed_docs);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_EQ(1u, res->size());
    EXPECT_FALSE(res->front().ok());
  }
  ASSERT_TRUE(std::filesystem::remove(block_path));

  // Blocking manifest publication must keep the old replay starting doc_id
  // intact until the retry succeeds.
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_min_doc_id, read_writing_min_doc_id());
  ASSERT_NO_FATAL_FAILURE(unblock());

  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_EQ(initial_min_doc_id + 1, read_writing_min_doc_id());

  // Subsequent writes and numeric filter deletes must stay aligned with the
  // published replay starting doc_id across reopen.
  auto insert_with_value = [&](const char *pk, int32_t val) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(pk);
    ASSERT_TRUE(docs.front().set<int32_t>("value", val));
    auto res = collection_->insert(docs);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_TRUE(res->front().ok()) << res->front().message();
  };
  ASSERT_NO_FATAL_FAILURE(insert_with_value("remove", 11));
  ASSERT_NO_FATAL_FAILURE(insert_with_value("keep", 13));
  ASSERT_TRUE(collection_->delete_by_filter("value = 11").ok());

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto fetched = collection_->fetch({"key", "remove", "keep"},
                                    std::vector<std::string>{"value"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("key"));
  EXPECT_EQ(7, fetched->at("key")->get<int32_t>("value"));
  EXPECT_EQ(nullptr, fetched->at("remove"));
  ASSERT_NE(nullptr, fetched->at("keep"));
  EXPECT_EQ(13, fetched->at("keep")->get<int32_t>("value"));
}

TEST(ColumnTasksTest, DrainsEveryFutureAndKeepsFirstFailure) {
  for (bool throw_first : {false, true}) {
    std::vector<std::future<Status>> tasks;
    for (bool fail : {throw_first, !throw_first, false}) {
      tasks.emplace_back(std::async(std::launch::async, [fail] {
        if (fail) throw std::bad_alloc();
        return Status::InvalidArgument("worker error");
      }));
    }
    auto status = SegmentPublicationTestPeer::drain(tasks);
    EXPECT_EQ(throw_first ? StatusCode::RESOURCE_EXHAUSTED
                          : StatusCode::INVALID_ARGUMENT,
              status.code());
    for (auto &task : tasks) EXPECT_FALSE(task.valid());
  }
}

TEST(ColumnTasksTest, ColumnWritePreservesAllocationAndArrowFailures) {
  auto data = std::make_shared<arrow::ChunkedArray>(
      arrow::MakeArrayOfNull(arrow::int32(), 1).ValueOrDie());
  std::vector<BlockMeta> blocks{{0, BlockType::SCALAR, 0, 0, 1, {"value"}}};
  std::vector<BlockMeta> written;
  for (bool parquet : {false, true}) {
    auto write = [&](auto allocate) {
      return WriteColumnInBlocks("value", data, blocks, "missing_column_parent",
                                 0, allocate, parquet, &written);
    };
    auto error = write([]() -> Result<BlockID> {
      return tl::make_unexpected(Status(StatusCode::RESOURCE_EXHAUSTED, "oom"));
    });
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, error.code());
    EXPECT_EQ("oom", error.message());
    EXPECT_EQ(StatusCode::INTERNAL_ERROR,
              write([]() -> Result<BlockID> { return 1; }).code());
    EXPECT_TRUE(written.empty());
    auto read = ReadBlocksAsTable(blocks, "missing_column_parent", 0, parquet);
    EXPECT_FALSE(read.ok());
  }
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED,
            ColumnArrowError(arrow::Status::OutOfMemory("oom")).code());
}

TEST_P(SegmentPublicationTest, ColumnWorkersDrainBeforeRollback) {
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_NO_FATAL_FAILURE(insert("second"));
  ASSERT_TRUE(collection_->create_iterator());
  const auto before = manifests();
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
  static std::atomic<int> workers;
  static const auto caller = std::this_thread::get_id();
  for (int failure = 0; failure < 3; ++failure) {
    workers = 0;
    if (failure == 0) {
      SegmentPublicationTestPeer::on_column_reserve([](size_t) {
        if (std::this_thread::get_id() != caller && ++workers == 1)
          throw std::bad_alloc();
      });
    } else {
      SegmentPublicationTestPeer::on_column_reserve([](size_t) {
        if (std::this_thread::get_id() != caller) ++workers;
      });
      SegmentPublicationTestPeer::fail_second_launch(failure == 2);
    }
    auto result = collection_->add_column(extra, "value", {2});
    SegmentPublicationTestPeer::clear();
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, result.code());
    EXPECT_EQ(failure == 0 ? 2 : 1, workers.load());
    EXPECT_EQ(before, manifests());
    ASSERT_FALSE(collection_->schema()->has_field("extra"));
    ASSERT_NO_FATAL_FAILURE(expect_no_markers());
    ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  }
  ASSERT_TRUE(collection_->add_column(extra, "value", {2}).ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("extra"));
}

TEST_P(SegmentPublicationTest, ColumnAllocationAfterSealKeepsOldIndex) {
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert("second"));
  ASSERT_TRUE(
      collection_
          ->create_index("value", std::make_shared<InvertIndexParams>(true))
          .ok());
  ASSERT_NO_FATAL_FAILURE(insert("third"));
  const auto before = manifests();
  static std::atomic<int> failed;
  failed = 0;
  SegmentPublicationTestPeer::on_column_reserve([](size_t size) {
    if (size == 1) {
      ++failed;
      throw std::bad_alloc();
    }
  });
  auto status = collection_->alter_column("value", "renamed", nullptr, {2});
  SegmentPublicationTestPeer::clear();
  // The first segment grows for its second forward block. The newly sealed
  // segment grows for the inverted-index checkpoint after its first block.
  ASSERT_EQ(2, failed.load());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
  EXPECT_NE(before, manifests());
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  const auto version = (*recovered)->get_current_version();
  ASSERT_EQ(2u, version.persisted_segment_metas().size());
  for (const auto &meta : version.persisted_segment_metas()) {
    EXPECT_TRUE(std::any_of(meta->persisted_blocks().begin(),
                            meta->persisted_blocks().end(),
                            [](const auto &block) {
                              return block.type() == BlockType::SCALAR_INDEX &&
                                     block.contain_column("value");
                            }));
  }
  EXPECT_TRUE(version.schema().has_field("value"));
  EXPECT_FALSE(version.schema().has_field("renamed"));
  ASSERT_NO_FATAL_FAILURE(expect_no_markers());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 3;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows);
  EXPECT_EQ(3u, rows->size());
  ASSERT_TRUE(collection_->alter_column("value", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("renamed"));
}

TEST_P(SegmentPublicationTest, ColumnOffsetsFailBeforePublication) {
  ASSERT_NO_FATAL_FAILURE(index_two_fields());
  const auto before = manifests();
  SegmentPublicationTestPeer::fail_offsets();
  auto status = collection_->drop_column("extra");
  SegmentPublicationTestPeer::clear();
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
  EXPECT_EQ(before, manifests());
  ASSERT_NO_FATAL_FAILURE(expect_no_markers());
  ASSERT_NO_FATAL_FAILURE(expect_value("extra"));
  SegmentPublicationTestPeer::fail_optional_read_state();
  ASSERT_TRUE(collection_->drop_column("extra").ok());
  EXPECT_EQ(0, SegmentPublicationTestPeer::remaining_);
  SegmentPublicationTestPeer::clear();
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_indexed_values(1));
}

TEST_P(SegmentPublicationTest, VectorQueriesSurviveFailedPublishAndRetry) {
  ASSERT_TRUE(collection_->close().ok());
  std::filesystem::remove_all(path_);
  CollectionSchema schema("vector_retry");
  const std::vector<std::string> fields{"plain", "quant"};
  for (const auto &field : fields) {
    auto quant = field == "quant" ? QuantizeType::FP16 : QuantizeType::UNDEFINED;
    auto index =
        std::make_shared<HnswIndexParams>(MetricType::L2, 16, 20, quant);
    ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
        field, DataType::VECTOR_FP32, 4, false, index)).ok());
  }
  auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
  ASSERT_TRUE(opened);
  collection_ = std::move(*opened);
  const std::vector<float> probe{1, 2, 3, 4};
  auto check = [&](size_t expected) {
    for (const auto &field : fields) {
      SearchQuery query;
      query.topk_ = 2;
      query.target_.field_name_ = field;
      query.target_.set_vector(
          std::string(reinterpret_cast<const char *>(probe.data()),
                      probe.size() * sizeof(float)));
      auto rows = collection_->query(query);
      ASSERT_TRUE(rows) << rows.error().message();
      ASSERT_EQ(expected, rows->size());
      EXPECT_EQ("0", rows->front()->pk_ref());
      if (expected == 2) EXPECT_EQ("1", rows->back()->pk_ref());
    }
  };
  // Exercise both newly inserted reader slots and existing per-field lists.
  for (int i : {0, 1}) {
    std::vector<Doc> docs(1);
    docs[0].set_pk(std::to_string(i));
    for (const auto &field : fields) {
      ASSERT_TRUE(docs[0].set<std::vector<float>>(
          field, i == 0 ? probe : std::vector<float>{4, 3, 2, 1}));
    }
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted && inserted->front().ok());
    const auto before = manifests();
    SegmentPublicationTestPeer::fail_manifest_save();
    auto failure = collection_->flush();
    SegmentPublicationTestPeer::clear();
    ASSERT_EQ(1, SegmentPublicationTestPeer::hits_);
    ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, failure.code());
    EXPECT_EQ(before, manifests());
    ASSERT_NO_FATAL_FAILURE(check(i + 1));
    ASSERT_TRUE(collection_->flush().ok());
    ASSERT_NO_FATAL_FAILURE(check(i + 1));
  }
  ASSERT_TRUE(collection_->close().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(check(2));
}

TEST(VectorAppendPlanTest, RollsBackBothTablesOnPartialPreparation) {
  using Plan = segment_detail::VectorAppendPlan;
  auto index = std::make_shared<VectorColumnIndexer>(
      "unused", FieldSchema("vec", DataType::VECTOR_FP32, 4, false,
                            std::make_shared<FlatIndexParams>(MetricType::L2)));
  Plan::Readers raw{{"old", {index}}}, quant{{"old", {index}}};
  Plan::Writers writers{{"a", index}, {"b", index}, {"c", index}};
  Plan::Writers quant_writers{{"a", index}, {"b", index}};
  const auto references = index.use_count();
  static thread_local int slots, reserves, fail_slot, fail_reserve;

  // Fail insertion of the second field, growth of the last raw field,
  // and growth in the quantized map after raw preparation succeeded.
  for (auto failure : {std::pair{2, 0}, std::pair{0, 3}, std::pair{0, 5}}) {
    slots = reserves = 0;
    fail_slot = failure.first;
    fail_reserve = failure.second;
    {
      Plan plan;
      auto status = plan.prepare(
          raw, writers, quant, quant_writers,
          [] { if (++slots == fail_slot) throw std::bad_alloc(); },
          [](size_t) { if (++reserves == fail_reserve) throw std::bad_alloc(); });
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
      EXPECT_TRUE(fail_slot ? slots == fail_slot : reserves == fail_reserve);
    }
    ASSERT_EQ(1u, raw.size());
    ASSERT_EQ(1u, quant.size());
    EXPECT_EQ(index, raw.at("old").front());
    EXPECT_EQ(index, quant.at("old").front());
    EXPECT_EQ(references, index.use_count());
  }
  {
    Plan plan;
    ASSERT_TRUE(plan.prepare(raw, writers, quant, quant_writers).ok());
    // Simulate an unsuccessful manifest publication.
  }
  EXPECT_EQ(1u, raw.size());
  EXPECT_EQ(1u, quant.size());
  EXPECT_EQ(references, index.use_count());
  Plan retry;
  ASSERT_TRUE(retry.prepare(raw, writers, quant, quant_writers).ok());
  retry.commit();
  EXPECT_EQ(4u, raw.size());
  EXPECT_EQ(3u, quant.size());
  EXPECT_EQ(index, quant.at("b").front());
  EXPECT_EQ(references, index.use_count());
}

TEST(VectorAppendPlanTest, AppendsWithoutCopyingHistory) {
  using Plan = segment_detail::VectorAppendPlan;
  Plan::Readers raw, quant;
  auto index = std::make_shared<VectorColumnIndexer>(
      "unused", FieldSchema("vec", DataType::VECTOR_FP32, 4, false,
                            std::make_shared<FlatIndexParams>(MetricType::L2)));
  for (size_t i = 0; i < 5000; ++i) {
    Plan::Writers writers{{"a", index}, {"b", index}};
    Plan::Writers quant_writers{{"b", index}};
    const auto references = index.use_count();
    Plan plan;
    ASSERT_TRUE(plan.prepare(raw, writers, quant, quant_writers).ok());
    EXPECT_EQ(references, index.use_count());
    const auto *data = raw.at("a").data();
    plan.commit();
    EXPECT_EQ(references, index.use_count());
    EXPECT_EQ(data, raw.at("a").data());
    EXPECT_EQ(i + 1, raw.at("a").size());
    EXPECT_EQ(i + 1, raw.at("b").size());
    EXPECT_EQ(i + 1, quant.at("b").size());
  }
}

TEST(ColumnMarkerTest, StageAndRetireDoNotSyncEachFile) {
  // Count only calls made by the marker helper, independently of WAL and
  // RocksDB syncs. The integration tests use the real file implementation.
  static thread_local size_t closes, syncs;
  struct Marker {
    bool create_exclusive(const char *) { return true; }
    size_t write(const void *data, size_t len) {
      EXPECT_EQ("zvec-ddl-stage\n", std::string(static_cast<const char *>(data),
                                                len));
      return len;
    }
    bool flush() {
      ++syncs;
      return true;
    }
    void close() { ++closes; }
  };
  for (size_t blocks : {100, 1000, 5000}) {
    closes = syncs = 0;
    for (size_t i = 0; i < blocks; ++i) {
      auto created = segment_detail::CreateColumnStageMarker<Marker>("b.ddl.tmp");
      ASSERT_TRUE(created && *created);
    }
    EXPECT_EQ(blocks, closes);
    EXPECT_EQ(0u, syncs);
  }
}

using CleanupStep = segment_detail::CleanupStep;
static thread_local int cleanup_hits;
static thread_local CleanupStep fail_step;

void FailCleanupOnce(CleanupStep step) {
  cleanup_hits = 0;
  fail_step = step;
  segment_detail::cleanup_fault = [](CleanupStep current) {
    if (current != fail_step) return false;
    segment_detail::cleanup_fault = nullptr;
    ++cleanup_hits;
    if (current == CleanupStep::Stat || current == CleanupStep::Remove)
      return true;
    throw std::bad_alloc();
  };
}

TEST_P(SegmentPublicationTest, CleanupFailureIsLocalAndRetryable) {
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_NO_FATAL_FAILURE(insert("second"));
  ASSERT_TRUE(collection_->create_iterator());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  auto metas = (*recovered)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(2u, metas.size());
  auto orphan = FileHelper::MakeSegmentPath(path_, 777);
  ASSERT_TRUE(std::filesystem::create_directory(orphan));
  FailCleanupOnce(CleanupStep::References);
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(1, cleanup_hits);
  EXPECT_TRUE(std::filesystem::exists(orphan));
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  for (auto step : {CleanupStep::Collect, CleanupStep::Classify,
                    CleanupStep::Path, CleanupStep::Stat, CleanupStep::Remove}) {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    std::vector<std::string> files;
    for (const auto &meta : metas) {
      auto file = FileHelper::MakeForwardBlockPath(path_, meta->id(), 777,
                                                    !GetParam());
      ASSERT_TRUE(std::ofstream(file) << "unpublished");
      ASSERT_TRUE(std::ofstream(FileHelper::MakeColumnStageMarkerPath(file))
                  << "stage");
      files.push_back(file);
    }
    FailCleanupOnce(step);
    ASSERT_NO_FATAL_FAILURE(reopen());
    EXPECT_EQ(1, cleanup_hits);
    EXPECT_FALSE(std::filesystem::exists(orphan));
    ASSERT_NO_FATAL_FAILURE(expect_value("value"));
    for (size_t i = 0; i < files.size(); ++i) {
      EXPECT_EQ(i == 0, std::filesystem::exists(files[i]));
      EXPECT_EQ(i == 0, std::filesystem::exists(
                            FileHelper::MakeColumnStageMarkerPath(files[i])));
    }
    ASSERT_NO_FATAL_FAILURE(reopen());
    EXPECT_FALSE(std::filesystem::exists(files.front()));
    ASSERT_NO_FATAL_FAILURE(expect_no_markers());
  }
}

TEST_P(SegmentPublicationTest, ReferencedCheckpointKeepsMarkerOnFailure) {
  const auto path = FileHelper::MakeInvertIndexPath(path_, 0, 861);
  const auto marker = FileHelper::MakeColumnStageMarkerPath(path);
  ASSERT_TRUE(std::filesystem::create_directory(path));
  ASSERT_TRUE(std::filesystem::create_directory(path + ".tmp"));
  ASSERT_TRUE(std::ofstream(marker) << "stage");
  for (auto step : {CleanupStep::Stat, CleanupStep::Remove}) {
    FailCleanupOnce(step);
    EXPECT_FALSE(segment_detail::CleanupColumnArtifact(path, true, true));
    EXPECT_EQ(1, cleanup_hits);
    EXPECT_TRUE(std::filesystem::exists(path));
    EXPECT_TRUE(std::filesystem::exists(path + ".tmp"));
    EXPECT_TRUE(std::filesystem::exists(marker));
  }
  EXPECT_TRUE(segment_detail::CleanupColumnArtifact(path, true, true));
  EXPECT_TRUE(std::filesystem::exists(path));
  EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
  EXPECT_FALSE(std::filesystem::exists(marker));
}

TEST_P(SegmentPublicationTest, FailedRetirePreservesMarkerForReopen) {
  for (auto step : {CleanupStep::Stat, CleanupStep::Remove}) {
    auto field = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
    ASSERT_TRUE(collection_->add_column(field, "value").ok());
    FailCleanupOnce(step);
    ASSERT_TRUE(collection_->drop_column("extra").ok());
    EXPECT_EQ(1, cleanup_hits);
    size_t markers = 0;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path_)) {
      if (entry.path().string().find(".ddl.tmp") != std::string::npos)
        ++markers;
    }
    EXPECT_EQ(1u, markers);
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_NO_FATAL_FAILURE(expect_value("value"));
    ASSERT_NO_FATAL_FAILURE(expect_no_markers());
  }
}

TEST_P(SegmentPublicationTest, ReopenReconcilesMixedColumnMarkers) {
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(insert("second"));
  auto extra = std::make_shared<FieldSchema>("extra", DataType::INT32, false);
  ASSERT_TRUE(collection_->add_column(extra, "value").ok());
  ASSERT_TRUE(collection_->close().ok());
  collection_.reset();
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered);
  const auto version = (*recovered)->get_current_version();
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  const auto meta = version.persisted_segment_metas().front();
  std::vector<std::string> kept, removed;
  for (const auto &block : meta->persisted_blocks()) {
    if (block.type() != BlockType::SCALAR) continue;
    const auto file = FileHelper::MakeForwardBlockPath(path_, meta->id(),
                                                       block.id(), !GetParam());
    kept.push_back(file);
    removed.push_back(FileHelper::MakeForwardBlockPath(path_, meta->id(),
                                                       block.id(), GetParam()));
    removed.push_back(FileHelper::MakeForwardBlockPath(
        path_, meta->id(), block.id() + 100, !GetParam()));
    removed.push_back(
        FileHelper::MakeInvertIndexPath(path_, meta->id(), block.id()));
    ASSERT_TRUE(std::filesystem::create_directory(removed.back()));
    ASSERT_TRUE(std::ofstream(FileHelper::MakeColumnStageMarkerPath(file))
                << "stage");
  }
  ASSERT_GE(kept.size(), 4u);
  for (const auto &file : removed) {
    if (!std::filesystem::is_directory(file)) {
      ASSERT_TRUE(std::ofstream(file) << "unpublished");
    }
    ASSERT_TRUE(std::ofstream(FileHelper::MakeColumnStageMarkerPath(file))
                << "stage");
  }
  {
    auto ro = Collection::Open(path_, {true, GetParam()});
    ASSERT_TRUE(ro);
    for (const auto &file : removed) {
      EXPECT_TRUE(std::filesystem::exists(file));
      EXPECT_TRUE(
          std::filesystem::exists(FileHelper::MakeColumnStageMarkerPath(file)));
    }
  }
  ASSERT_NO_FATAL_FAILURE(reopen());
  for (const auto &file : kept) EXPECT_TRUE(std::filesystem::exists(file));
  for (const auto &file : removed) EXPECT_FALSE(std::filesystem::exists(file));
  ASSERT_NO_FATAL_FAILURE(expect_no_markers());
  ASSERT_NO_FATAL_FAILURE(expect_value("extra"));
}

TEST_P(SegmentPublicationTest, FailedColumnChangePreservesSealedBlocks) {
  ASSERT_TRUE(collection_->optimize().ok());
  auto column =
      std::make_shared<FieldSchema>("original", DataType::INT32, false);
  ASSERT_TRUE(collection_->add_column(column, "value").ok());
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->alter_column("original", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_NO_FATAL_FAILURE(expect_value("original"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("original"));
  ASSERT_TRUE(collection_->alter_column("original", "renamed").ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("renamed"));
}

#if GTEST_HAS_DEATH_TEST

class CrashAfterColumnReaderOpen final : public ailego::Logger {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  void log(int, const char *, int, const char *format, va_list args) override {
    char text[1024];
    vsnprintf(text, sizeof(text), format, args);
    const std::string message(text);
    if (message.find("Opened Parquet with ") != std::string::npos ||
        message.find("Opened IPC with ") != std::string::npos) {
      std::_Exit(99);
    }
  }
};

void SetChildMarkerEnv(bool enable) {
#if defined(_WIN32)
  _putenv_s("ZVEC_TEST_DDL_CRASH_CHILD", enable ? "1" : "");
#else
  if (enable) {
    setenv("ZVEC_TEST_DDL_CRASH_CHILD", "1", 1);
  } else {
    unsetenv("ZVEC_TEST_DDL_CRASH_CHILD");
  }
#endif
}

size_t CountColumnFiles(const std::string &path, bool enable_mmap) {
  const std::string ext = enable_mmap ? ".ipc" : ".parquet";
  size_t count = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (entry.is_regular_file() && entry.path().extension() == ext) ++count;
  }
  return count;
}

size_t CountStageMarkers(const std::string &path) {
  const std::string suffix(FileHelper::kColumnStageMarkerSuffix);
  size_t count = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (!entry.is_regular_file()) continue;
    const auto name = entry.path().filename().string();
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      ++count;
    }
  }
  return count;
}

void RunInterruptedAddColumn(const std::string &path, bool enable_mmap) {
  if (ailego::MemoryLimitPool::get_instance().init(kPublicationCacheBytes) !=
      0) {
    std::_Exit(1);
  }
  auto opened = Collection::Open(path, {false, enable_mmap});
  if (!opened.has_value()) std::_Exit(2);
  auto col = std::move(*opened);
  auto crasher = std::make_shared<CrashAfterColumnReaderOpen>();
  ailego::LoggerBroker::Register(crasher);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  auto added = std::make_shared<FieldSchema>("added", DataType::INT32, false);
  (void)col->add_column(added, "42");
  std::_Exit(3);
}

class SegmentPublicationDeathTest : public testing::TestWithParam<bool> {};

TEST_P(SegmentPublicationDeathTest,
       InterruptedAddColumnReclaimsUnpublishedFiles) {
  const bool enable_mmap = GetParam();
  const char *env_val = std::getenv("ZVEC_TEST_DDL_CRASH_CHILD");
  const bool in_child = env_val != nullptr && env_val[0] != '\0';
  const std::string path =
      enable_mmap ? "publication_interrupt_mmap" : "publication_interrupt_bp";

  auto clean = ailego::ScopeGuard::Make([&] {
    if (!in_child) {
      SetChildMarkerEnv(false);
      std::filesystem::remove_all(path);
    }
  });

  if (!in_child) {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(
                     kPublicationCacheBytes));
    std::filesystem::remove_all(path);
    CollectionSchema schema("publication_interrupt");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false))
                    .ok());
    auto opened = Collection::CreateAndOpen(path, schema, {false, enable_mmap});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = std::move(*opened);
    std::vector<Doc> docs(1);
    docs.front().set_pk("key");
    ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
    auto inserted = col->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    ASSERT_TRUE(inserted->front().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
    col.reset();
    ASSERT_EQ(1u, CountColumnFiles(path, enable_mmap));
    ASSERT_EQ(0u, CountStageMarkers(path));
    SetChildMarkerEnv(true);
  }

  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore_style = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });

  auto verify_post_crash = [&] {
    ASSERT_EQ(2u, CountColumnFiles(path, enable_mmap));
    ASSERT_EQ(1u, CountStageMarkers(path));
    // Read-only open observes the committed state and must not modify disk.
    auto ro_opened = Collection::Open(path, {true, enable_mmap});
    ASSERT_TRUE(ro_opened.has_value()) << ro_opened.error().message();
    auto ro = std::move(*ro_opened);
    ASSERT_TRUE(ro->schema().has_value());
    EXPECT_TRUE(ro->schema().value().has_field("value"));
    EXPECT_FALSE(ro->schema().value().has_field("added"));
    auto fetched =
        ro->fetch({"key"}, std::vector<std::string>{"value"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at("key"));
    EXPECT_EQ(7, fetched->at("key")->get<int32_t>("value"));
    ro.reset();
    ASSERT_EQ(2u, CountColumnFiles(path, enable_mmap));
    ASSERT_EQ(1u, CountStageMarkers(path));
  };

  EXPECT_EXIT({ RunInterruptedAddColumn(path, enable_mmap); },
              ::testing::ExitedWithCode(99), "");
  if (!in_child) ASSERT_NO_FATAL_FAILURE(verify_post_crash());

  EXPECT_EXIT({ RunInterruptedAddColumn(path, enable_mmap); },
              ::testing::ExitedWithCode(99), "");
  if (!in_child) ASSERT_NO_FATAL_FAILURE(verify_post_crash());

  if (in_child) return;

  SetChildMarkerEnv(false);
  auto opened = Collection::Open(path, {false, enable_mmap});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(*opened);
  ASSERT_EQ(1u, CountColumnFiles(path, enable_mmap));
  ASSERT_EQ(0u, CountStageMarkers(path));
  ASSERT_TRUE(col->schema().has_value());
  EXPECT_TRUE(col->schema().value().has_field("value"));
  EXPECT_FALSE(col->schema().value().has_field("added"));

  auto added = std::make_shared<FieldSchema>("added", DataType::INT32, false);
  ASSERT_TRUE(col->add_column(added, "42").ok());
  ASSERT_EQ(2u, CountColumnFiles(path, enable_mmap));
  ASSERT_EQ(0u, CountStageMarkers(path));
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto reopened = Collection::Open(path, {true, enable_mmap});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto ro = std::move(*reopened);
  ASSERT_TRUE(ro->schema().has_value());
  EXPECT_TRUE(ro->schema().value().has_field("value"));
  EXPECT_TRUE(ro->schema().value().has_field("added"));
  auto fetched =
      ro->fetch({"key"}, std::vector<std::string>{"value", "added"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("key"));
  EXPECT_EQ(7, fetched->at("key")->get<int32_t>("value"));
  EXPECT_EQ(42, fetched->at("key")->get<int32_t>("added"));
  EXPECT_EQ(2u, CountColumnFiles(path, enable_mmap));
  EXPECT_EQ(0u, CountStageMarkers(path));
}

class CrashAfterSnapshotCreated final : public ailego::Logger {
 public:
  int init(const ailego::Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  void log(int, const char *, int, const char *format, va_list args) override {
    char text[1024];
    vsnprintf(text, sizeof(text), format, args);
    const std::string message(text);
    if (message.find("Created snapshot[") != std::string::npos) {
      std::_Exit(98);
    }
  }
};

size_t CountDirsWithSuffix(const std::string &path, const std::string &suffix) {
  size_t count = 0;
  for (const auto &entry :
       std::filesystem::recursive_directory_iterator(path)) {
    if (!entry.is_directory()) continue;
    const auto name = entry.path().filename().string();
    if (name.size() > suffix.size() &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      ++count;
    }
  }
  return count;
}

void RunInterruptedIndexedAddColumn(const std::string &path, bool enable_mmap) {
  if (ailego::MemoryLimitPool::get_instance().init(kPublicationCacheBytes) !=
      0) {
    std::_Exit(1);
  }
  auto opened = Collection::Open(path, {false, enable_mmap});
  if (!opened.has_value()) std::_Exit(2);
  auto col = std::move(*opened);
  auto crasher = std::make_shared<CrashAfterSnapshotCreated>();
  ailego::LoggerBroker::Register(crasher);
  ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_INFO);
  auto added = std::make_shared<FieldSchema>(
      "added_idx", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true));
  (void)col->add_column(added, "42");
  std::_Exit(3);
}

TEST_P(SegmentPublicationDeathTest,
       InterruptedIndexedAddColumnReclaimsCheckpointTmp) {
  const bool enable_mmap = GetParam();
  const char *env_val = std::getenv("ZVEC_TEST_DDL_CRASH_CHILD");
  const bool in_child = env_val != nullptr && env_val[0] != '\0';
  const std::string path = enable_mmap ? "publication_idx_interrupt_mmap"
                                       : "publication_idx_interrupt_bp";

  auto clean = ailego::ScopeGuard::Make([&] {
    if (!in_child) {
      SetChildMarkerEnv(false);
      std::filesystem::remove_all(path);
    }
  });

  size_t base_rocksdb_dirs = 0;
  if (!in_child) {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(
                     kPublicationCacheBytes));
    std::filesystem::remove_all(path);
    CollectionSchema schema("publication_idx_interrupt");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false,
                        std::make_shared<InvertIndexParams>(true)))
                    .ok());
    auto opened = Collection::CreateAndOpen(path, schema, {false, enable_mmap});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = std::move(*opened);
    std::vector<Doc> docs(1);
    docs.front().set_pk("key");
    ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
    auto inserted = col->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    ASSERT_TRUE(inserted->front().ok());
    ASSERT_TRUE(col->optimize().ok());
    ASSERT_TRUE(col->close().ok());
    col.reset();
    ASSERT_EQ(1u, CountColumnFiles(path, enable_mmap));
    base_rocksdb_dirs = CountDirsWithSuffix(path, ".rocksdb");
    ASSERT_GE(base_rocksdb_dirs, 1u);
    ASSERT_EQ(0u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
    ASSERT_EQ(0u, CountStageMarkers(path));
    SetChildMarkerEnv(true);
  }

  const auto previous_style = ::testing::FLAGS_gtest_death_test_style;
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto restore_style = ailego::ScopeGuard::Make(
      [&] { ::testing::FLAGS_gtest_death_test_style = previous_style; });

  // Interrupt 1: place disk in the exact pre-rename RocksDB checkpoint window
  // (scalar.index.<id>.rocksdb.tmp + scalar.index.<id>.rocksdb.ddl.tmp).
  EXPECT_EXIT({ RunInterruptedIndexedAddColumn(path, enable_mmap); },
              ::testing::ExitedWithCode(98), "");
  if (!in_child) {
    ASSERT_EQ(2u, CountColumnFiles(path, enable_mmap));
    ASSERT_EQ(base_rocksdb_dirs + 1, CountDirsWithSuffix(path, ".rocksdb"));
    ASSERT_EQ(2u, CountStageMarkers(path));
    const std::string suffix(FileHelper::kColumnStageMarkerSuffix);
    std::filesystem::path staged_index;
    for (const auto &entry :
         std::filesystem::recursive_directory_iterator(path)) {
      if (!entry.is_regular_file()) continue;
      const auto name = entry.path().filename().string();
      if (name.find("scalar.index.") == 0 &&
          name.size() > suffix.size() &&
          name.compare(name.size() - suffix.size(), suffix.size(), suffix) ==
              0) {
        staged_index =
            entry.path().parent_path() /
            name.substr(0, name.size() - suffix.size());
        break;
      }
    }
    ASSERT_FALSE(staged_index.empty());
    ASSERT_TRUE(std::filesystem::is_directory(staged_index));
    const auto checkpoint_tmp =
        std::filesystem::path(staged_index.string() + ".tmp");
    std::filesystem::rename(staged_index, checkpoint_tmp);
    ASSERT_EQ(base_rocksdb_dirs, CountDirsWithSuffix(path, ".rocksdb"));
    ASSERT_EQ(1u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
    ASSERT_FALSE(std::filesystem::is_empty(checkpoint_tmp));

    // Read-only open must keep serving the original indexed column without
    // modifying disk.
    auto ro_opened = Collection::Open(path, {true, enable_mmap});
    ASSERT_TRUE(ro_opened.has_value()) << ro_opened.error().message();
    SearchQuery query;
    query.topk_ = 1;
    query.filter_ = "value = 7";
    auto rows = (*ro_opened)->query(query);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_EQ(1u, rows->size());
    EXPECT_EQ("key", rows->front()->pk_ref());
    ro_opened->reset();
    ASSERT_EQ(1u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
  }

  // Interrupt 2: writable open in child #2 reclaims .rocksdb.tmp from
  // interrupt 1, then crashes again right after creating the new checkpoint.
  EXPECT_EXIT({ RunInterruptedIndexedAddColumn(path, enable_mmap); },
              ::testing::ExitedWithCode(98), "");
  if (!in_child) {
    ASSERT_EQ(2u, CountColumnFiles(path, enable_mmap));
    ASSERT_EQ(base_rocksdb_dirs + 1, CountDirsWithSuffix(path, ".rocksdb"));
    ASSERT_EQ(0u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
    ASSERT_EQ(2u, CountStageMarkers(path));
  }

  if (in_child) return;

  SetChildMarkerEnv(false);
  auto opened = Collection::Open(path, {false, enable_mmap});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(*opened);
  ASSERT_EQ(1u, CountColumnFiles(path, enable_mmap));
  ASSERT_EQ(base_rocksdb_dirs, CountDirsWithSuffix(path, ".rocksdb"));
  ASSERT_EQ(0u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
  ASSERT_EQ(0u, CountStageMarkers(path));

  auto added = std::make_shared<FieldSchema>(
      "added_idx", DataType::INT32, false,
      std::make_shared<InvertIndexParams>(true));
  ASSERT_TRUE(col->add_column(added, "42").ok());
  ASSERT_TRUE(col->close().ok());
  col.reset();

  auto reopened = Collection::Open(path, {true, enable_mmap});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto ro = std::move(*reopened);
  for (const auto *filter : {"value = 7", "added_idx = 42"}) {
    SearchQuery query;
    query.topk_ = 1;
    query.filter_ = filter;
    auto rows = ro->query(query);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_EQ(1u, rows->size());
    EXPECT_EQ("key", rows->front()->pk_ref());
  }
  EXPECT_EQ(2u, CountColumnFiles(path, enable_mmap));
  EXPECT_EQ(base_rocksdb_dirs, CountDirsWithSuffix(path, ".rocksdb"));
  EXPECT_EQ(0u, CountDirsWithSuffix(path, ".rocksdb.tmp"));
  EXPECT_EQ(0u, CountStageMarkers(path));
}

INSTANTIATE_TEST_SUITE_P(StorageModes, SegmentPublicationDeathTest,
                         testing::Bool());

#endif  // GTEST_HAS_DEATH_TEST

TEST_P(SegmentPublicationTest, AlterColumnDoesNotResetMemoryLimitPoolCapacity) {
  ASSERT_TRUE(collection_->optimize().ok());
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t capacity_before = pool.capacity();
  ASSERT_GT(capacity_before, 0u);
  auto status = collection_->alter_column("value", "renamed_value", nullptr);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(capacity_before, pool.capacity());
  ASSERT_NO_FATAL_FAILURE(expect_value("renamed_value"));
}

TEST_P(SegmentPublicationTest,
       FailedOptimizeManifestPreservesPublishedSegments) {
  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(insert("key2"));
  {
    auto iter = collection_->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
  }

  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());

  ASSERT_NO_FATAL_FAILURE(insert("key3"));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());

  auto fetched = collection_->fetch({"key", "key2", "key3"},
                                    std::vector<std::string>{"value"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_EQ(3u, fetched->size());
  for (const auto *k : {"key", "key2", "key3"}) {
    ASSERT_NE(nullptr, fetched->at(k));
    EXPECT_EQ(7, fetched->at(k)->get<int32_t>("value"));
  }
}

TEST_P(SegmentPublicationTest, OnlyReadOnlyOpenChecksIdentityAfterSwitchRetry) {
  ASSERT_TRUE(collection_->close().ok());
  std::filesystem::remove_all(path_);
  CollectionSchema schema("identity");
  constexpr size_t rows = MAX_DOC_COUNT_PER_SEGMENT_MIN_THRESHOLD;
  schema.set_max_doc_count_per_segment(rows);
  ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::L2))).ok());
  auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
  ASSERT_TRUE(opened);
  collection_ = std::move(*opened);
  std::vector<Doc> docs(rows);
  for (size_t i = 0; i < rows; ++i) {
    docs[i].set_pk(std::to_string(i));
    ASSERT_TRUE(docs[i].set<std::vector<float>>("vec", {float(i), 1, 0, 0}));
  }
  auto inserted = collection_->insert(docs);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) ASSERT_TRUE(status.ok());
  ASSERT_TRUE(collection_->flush().ok());

  // Trigger the switch via a full writer. Fail after preparing the sealed
  // segment, then retry through the iterator path without adding another row.
  SegmentPublicationTestPeer::count_identity_checks();
  SegmentPublicationTestPeer::fail_manifest_save();
  std::vector<Doc> extra(1);
  extra[0].set_pk("extra");
  ASSERT_TRUE(extra[0].set<std::vector<float>>("vec", {1, 1, 1, 1}));
  auto failed = collection_->insert(extra);
  ASSERT_FALSE(failed);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.error().code());
  EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
  EXPECT_EQ(0u, SegmentPublicationTestPeer::identity_rows_);
  SegmentPublicationTestPeer::clear();
  SegmentPublicationTestPeer::count_identity_checks();
  ASSERT_TRUE(collection_->create_iterator());
  EXPECT_EQ(0u, SegmentPublicationTestPeer::identity_rows_);
  ASSERT_TRUE(collection_->close().ok());

  auto reader = Collection::Open(path_, {true, GetParam()});
  ASSERT_TRUE(reader);
  EXPECT_EQ(rows, SegmentPublicationTestPeer::identity_rows_);
  const std::vector<float> probe{37, 1, 0, 0};
  SearchQuery query;
  query.topk_ = 1;
  query.target_.field_name_ = "vec";
  query.target_.set_vector(
      std::string(reinterpret_cast<const char *>(probe.data()),
                  probe.size() * sizeof(float)));
  auto direct = (*reader)->query_internal_ids(query);
  ASSERT_TRUE(direct);
  ASSERT_EQ(1u, direct->ids.size());
  EXPECT_EQ(37, direct->ids.front());
  auto normal = (*reader)->query(query);
  ASSERT_TRUE(normal);
  ASSERT_EQ(1u, normal->size());
  EXPECT_EQ("37", normal->front()->pk_ref());
  ASSERT_TRUE((*reader)->close().ok());
}

TEST_P(SegmentPublicationTest, SingleAddTransfersRollbackOnMove) {
  ASSERT_TRUE(collection_->create_iterator());
  auto manifest = VersionManager::Recovery(path_);
  ASSERT_TRUE(manifest);
  auto version = (*manifest)->get_current_version();
  auto metas = version.persisted_segment_metas();
  ASSERT_EQ(1u, metas.size());
  auto deletes = std::make_shared<DeleteStore>("publication");
  SegmentManager manager;
  auto open = [&](SegmentID id) {
    return Segment::CreateAndOpen(path_, version.schema(), id, 0, nullptr,
                                  deletes, *manifest,
                                  SegmentOptions{false, GetParam()});
  };
  auto existing = open(101);
  auto addition = open(102);
  ASSERT_TRUE(existing && addition);
  ASSERT_TRUE(manager.add_segment(*existing).ok());
  const auto references = existing->use_count();
  {
    auto prepared = manager.prepare_add(*addition);
    ASSERT_TRUE(prepared);
    auto moved = std::move(*prepared);
    EXPECT_EQ(references, existing->use_count());
  }
  EXPECT_EQ(1u, manager.segment_count());
  auto prepared = manager.prepare_add(*addition);
  ASSERT_TRUE(prepared);
  EXPECT_EQ(references, existing->use_count());
  manager.commit_add(std::move(*prepared));
  EXPECT_EQ(2u, manager.segment_count());
  EXPECT_FALSE(manager.prepare_add(*addition));
  EXPECT_EQ(2u, manager.segment_count());
}

TEST_P(SegmentPublicationTest, FailedIteratorAllocationAfterSwitchReleasesSlot) {
  ASSERT_TRUE(collection_->flush().ok());
  auto before = manifests();
  static thread_local int hits;
  hits = 0;
  DocIterator::Impl::before_create_ = [] {
    ++hits;
    throw std::bad_alloc();
  };
  auto failed = collection_->create_iterator();
  SegmentPublicationTestPeer::clear();
  ASSERT_EQ(1, hits);
  ASSERT_FALSE(failed);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.error().code());
  EXPECT_TRUE(failed.error().message().empty());
  EXPECT_NE(before, manifests());  // The segment switch already committed.
  auto retry = collection_->create_iterator();
  ASSERT_TRUE(retry);
  auto row = (*retry)->next();
  ASSERT_TRUE(row && *row);
  EXPECT_EQ("key", (*row)->pk_ref());
  (*retry)->close();
  ASSERT_TRUE(collection_->close().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, FailedSegmentCreationDoesNotLeakDirectories) {
  auto directories = [&] {
    std::set<std::filesystem::path> paths;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      if (entry.is_directory()) paths.insert(entry.path());
    }
    return paths;
  };
  const auto initial = directories();
  SegmentPublicationTestPeer::fail_segment_creation();
  for (int i = 0; i < 20; ++i) {
    auto iter = collection_->create_iterator();
    ASSERT_FALSE(iter.has_value());
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, iter.error().code());
    EXPECT_EQ(initial, directories());
  }
  SegmentPublicationTestPeer::clear();
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->create_iterator().has_value());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
}

TEST_P(SegmentPublicationTest, SealedSwitchCanRetryWithoutReopen) {
  // Make dump() a no-op for the manifest. All failures target the switch.
  ASSERT_TRUE(collection_->flush().ok());
  SegmentPublicationTestPeer::fail_table_allocation();
  auto iter = collection_->create_iterator();
  ASSERT_FALSE(iter.has_value());
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, iter.error().code());
  EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
  SegmentPublicationTestPeer::clear();

  // The new map node already exists under the manager lock at this point.
  const auto before_save = manifests();
  SegmentPublicationTestPeer::fail_manifest_save();
  auto failed = collection_->create_iterator();
  ASSERT_FALSE(failed);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.error().code());
  EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
  SegmentPublicationTestPeer::clear();
  EXPECT_EQ(before_save, manifests());
  auto stats = collection_->stats();
  ASSERT_TRUE(stats);
  EXPECT_EQ(1u, stats->doc_count);

  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  ASSERT_FALSE(collection_->create_iterator().has_value());
  ASSERT_NO_FATAL_FAILURE(unblock());
  auto before = VersionManager::Recovery(path_);
  ASSERT_TRUE(before);
  EXPECT_TRUE(
      (*before)->get_current_version().persisted_segment_metas().empty());
  ASSERT_NO_FATAL_FAILURE(expect_value("value"));
  ASSERT_TRUE(collection_->create_iterator().has_value());
  ASSERT_NO_FATAL_FAILURE(insert("after_switch"));
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto result = collection_->fetch({"key", "after_switch"});
  ASSERT_TRUE(result);
  EXPECT_NE(nullptr, result->at("key"));
  EXPECT_NE(nullptr, result->at("after_switch"));
  auto after = VersionManager::Recovery(path_);
  ASSERT_TRUE(after);
  EXPECT_EQ(1u,
            (*after)->get_current_version().persisted_segment_metas().size());
}

TEST_P(SegmentPublicationTest, FailedSwitchToNewSegmentManifestPreservesState) {
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  auto iter = collection_->create_iterator();
  EXPECT_FALSE(iter.has_value());
  ASSERT_NO_FATAL_FAILURE(unblock());

  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 10;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(1u, rows->size());
  EXPECT_EQ("key", rows->front()->pk_ref());

  // Retrying deletes, writes, or segment switches after the manifest error
  // clears must recover cleanly without losing deletes or wedging.
  auto deleted = collection_->delete_({"key"});
  ASSERT_TRUE(deleted.has_value()) << deleted.error().message();
  ASSERT_EQ(1u, deleted->size());
  ASSERT_TRUE(deleted->front().ok()) << deleted->front().message();
  ASSERT_NO_FATAL_FAILURE(insert("key_after"));
  ASSERT_TRUE(collection_->flush().ok());
  {
    auto retry_iter = collection_->create_iterator();
    ASSERT_TRUE(retry_iter.has_value()) << retry_iter.error().message();
  }

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto fetched = collection_->fetch({"key", "key_after"},
                                    std::vector<std::string>{"value"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  EXPECT_EQ(nullptr, fetched->at("key"));
  ASSERT_NE(nullptr, fetched->at("key_after"));
  EXPECT_EQ(7, fetched->at("key_after")->get<int32_t>("value"));
}

TEST_P(SegmentPublicationTest,
       ReopenAfterFailedSwitchWithInvertIndexRecoversCleanly) {
  const std::string idx_path =
      GetParam() ? "publication_switch_idx_mmap" : "publication_switch_idx_bp";
  std::filesystem::remove_all(idx_path);
  auto clean =
      ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(idx_path); });

  CollectionSchema schema("publication_switch_idx");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "value", DataType::INT32, false,
                      std::make_shared<InvertIndexParams>(true)))
                  .ok());
  auto opened =
      Collection::CreateAndOpen(idx_path, schema, {false, GetParam()});
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto col = std::move(*opened);

  auto insert_key = [&](const char *pk, int32_t v) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(pk);
    ASSERT_TRUE(docs.front().set<int32_t>("value", v));
    auto res = col->insert(docs);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_TRUE(res->front().ok()) << res->front().message();
  };

  ASSERT_NO_FATAL_FAILURE(insert_key("k1", 7));
  ASSERT_TRUE(col->flush().ok());

  // Block the next manifest so create_iterator() runs writing_segment_->dump()
  // (sealing the on-disk inverted index) and then fails at publish().
  uint64_t manifest_ver = 0;
  constexpr char kPrefix[] = "manifest.";
  for (const auto &entry : std::filesystem::directory_iterator(idx_path)) {
    const auto name = entry.path().filename().string();
    if (entry.is_regular_file() &&
        name.compare(0, sizeof(kPrefix) - 1, kPrefix) == 0) {
      manifest_ver = std::max<uint64_t>(
          manifest_ver, std::stoull(name.substr(sizeof(kPrefix) - 1)));
    }
  }
  const auto blocked_manifest =
      std::filesystem::path(idx_path) /
      (std::string(kPrefix) + std::to_string(manifest_ver + 1));
  ASSERT_TRUE(std::filesystem::create_directory(blocked_manifest));
  auto iter = col->create_iterator();
  EXPECT_FALSE(iter.has_value());
  ASSERT_TRUE(std::filesystem::remove(blocked_manifest));

  // Reopen with the sealed inverted index still on the writing segment.
  // Subsequent inserts must switch segments cleanly instead of failing with
  // PermissionDenied or bricking WAL recovery on reopen.
  col.reset();
  auto reopened1 = Collection::Open(idx_path, {false, GetParam()});
  ASSERT_TRUE(reopened1.has_value()) << reopened1.error().message();
  col = std::move(*reopened1);

  ASSERT_NO_FATAL_FAILURE(insert_key("k2", 7));
  ASSERT_TRUE(col->flush().ok());

  col.reset();
  auto reopened2 = Collection::Open(idx_path, {false, GetParam()});
  ASSERT_TRUE(reopened2.has_value()) << reopened2.error().message();
  col = std::move(*reopened2);

  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 10;
  auto rows = col->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(2u, rows->size());
}

TEST_P(SegmentPublicationTest,
       UpsertRecoveryAfterIdMapFlushAndManifestFailure) {
  auto count_delete_snapshots = [&]() {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() && name.compare(0, 4, "del.") == 0) {
        ++count;
      }
    }
    return count;
  };
  auto upsert_doc = [&](const char *pk, int32_t value) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(pk);
    ASSERT_TRUE(docs.front().set<int32_t>("value", value));
    auto res = collection_->upsert(docs);
    ASSERT_TRUE(res.has_value()) << res.error().message();
    ASSERT_TRUE(res->front().ok()) << res->front().message();
  };
  auto assert_latest_state = [&]() {
    auto fetched = collection_->fetch({"key", "upserted_new"},
                                      std::vector<std::string>{"value"}, false);
    ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
    ASSERT_NE(nullptr, fetched->at("key"));
    ASSERT_NE(nullptr, fetched->at("upserted_new"));
    EXPECT_EQ(23, fetched->at("key")->get<int32_t>("value"));
    EXPECT_EQ(31, fetched->at("upserted_new")->get<int32_t>("value"));

    SearchQuery query;
    query.filter_ = "value >= 0";
    query.topk_ = 10;
    query.output_fields_ = std::vector<std::string>{"value"};
    auto rows = collection_->query(query);
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_EQ(2u, rows->size());
  };

  // Publish initial value=7 for "key" (doc_id=0).
  ASSERT_TRUE(collection_->flush().ok());
  const size_t initial_del_files = count_delete_snapshots();

  // Upsert "key" twice (7 -> 11 -> 23) and insert a new key via upsert (31).
  ASSERT_NO_FATAL_FAILURE(upsert_doc("key", 11));
  ASSERT_NO_FATAL_FAILURE(upsert_doc("key", 23));
  ASSERT_NO_FATAL_FAILURE(upsert_doc("upserted_new", 31));

  // Block manifest publication so flush() flushes IDMap on disk and then fails
  // at manifest publish. Unpublished delete snapshots must be cleaned up.
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_del_files, count_delete_snapshots());

  // Reopen #1 while manifest is still blocked: WAL replay must restore the
  // latest values without letting the flushed IDMap delete the new doc_id or
  // resurrect value=7 / value=11.
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(assert_latest_state());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_del_files, count_delete_snapshots());

  // Reopen #2: repeated WAL recovery must remain idempotent.
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(assert_latest_state());

  // Unblock manifest and verify retry succeeds cleanly.
  ASSERT_NO_FATAL_FAILURE(unblock());
  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_EQ(1u, count_delete_snapshots());

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(assert_latest_state());
  EXPECT_EQ(1u, count_delete_snapshots());
}

TEST_P(SegmentPublicationTest, FailedCompactionCleansUpTempSegmentDirectories) {
  auto count_tmp_dirs = [&]() {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_directory() && name.size() > 4 &&
          name.compare(name.size() - 4, 4, ".tmp") == 0) {
        ++count;
      }
    }
    return count;
  };
  auto count_numeric_dirs = [&]() {
    size_t count = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_directory() && !name.empty() &&
          std::all_of(name.begin(), name.end(),
                      [](unsigned char c) { return std::isdigit(c); })) {
        ++count;
      }
    }
    return count;
  };

  ASSERT_TRUE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(insert("key2"));
  {
    auto iter = collection_->create_iterator();
    ASSERT_TRUE(iter.has_value()) << iter.error().message();
  }
  const size_t seg_dirs_before = count_numeric_dirs();

  // 1. Mid-compaction failure in ExecuteCompactTask must clean up its *.tmp
  // output directory immediately.
  {
    const std::string scratch = path_ + "_compact_err";
    std::filesystem::remove_all(scratch);
    auto clean_scratch =
        ailego::ScopeGuard::Make([&] { std::filesystem::remove_all(scratch); });
    std::filesystem::create_directories(scratch);

    CollectionSchema seg_schema("compact_err");
    ASSERT_TRUE(seg_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "value", DataType::INT32, false))
                    .ok());
    auto id_map = std::make_shared<IDMap>("compact_err");
    ASSERT_TRUE(id_map->open(scratch + "/idmap.0", true, false).ok());
    auto del_store = std::make_shared<DeleteStore>("compact_err");
    auto seg = Segment::CreateAndOpen(scratch, seg_schema, /*segment_id=*/0,
                                      /*min_doc_id=*/0, id_map, del_store,
                                      nullptr, {false, GetParam()});
    ASSERT_TRUE(seg.has_value()) << seg.error().message();
    Doc doc;
    doc.set_pk("k");
    ASSERT_TRUE(doc.set<int32_t>("value", 1));
    ASSERT_TRUE((*seg)->insert(doc).ok());
    ASSERT_TRUE((*seg)->dump().ok());

    auto bad_schema = std::make_shared<CollectionSchema>("bad_compact");
    ASSERT_TRUE(bad_schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "missing_col", DataType::INT32, false))
                    .ok());
    std::vector<Segment::Ptr> inputs{*seg};
    auto task = SegmentTask::CreateCompactTask(
        CompactTask(path_, bad_schema, inputs, /*output_segment_id=*/999,
                    nullptr, /*forward_use_parquet=*/!GetParam(),
                    /*concurrency=*/1));
    auto failed = SegmentHelper::Execute(task);
    EXPECT_FALSE(failed.ok());
    EXPECT_EQ(0u, count_tmp_dirs());
  }

  // 2. Manifest failure in optimize() Phase 3 must leave zero temp or orphan
  // moved segment directories behind.
  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->optimize().ok());
  ASSERT_NO_FATAL_FAILURE(unblock());
  EXPECT_EQ(0u, count_tmp_dirs());
  EXPECT_EQ(seg_dirs_before, count_numeric_dirs());

  // 3. Retry optimize() succeeds cleanly and preserves all rows.
  ASSERT_TRUE(collection_->optimize().ok());
  EXPECT_EQ(0u, count_tmp_dirs());

  ASSERT_NO_FATAL_FAILURE(reopen());
  auto fetched = collection_->fetch({"key", "key2"},
                                    std::vector<std::string>{"value"}, false);
  ASSERT_TRUE(fetched.has_value()) << fetched.error().message();
  ASSERT_NE(nullptr, fetched->at("key"));
  ASSERT_NE(nullptr, fetched->at("key2"));
  EXPECT_EQ(7, fetched->at("key")->get<int32_t>("value"));
  EXPECT_EQ(7, fetched->at("key2")->get<int32_t>("value"));

  // 4. Single-segment vector index rebuild inside optimize() must also clean up
  // unpublished .proxima files if manifest publication fails.
  {
    const std::string vec_path = path_ + "_vec_opt";
    std::filesystem::remove_all(vec_path);
    auto clean_vec = ailego::ScopeGuard::Make(
        [&] { std::filesystem::remove_all(vec_path); });

    CollectionSchema vec_schema("vec_opt");
    ASSERT_TRUE(vec_schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false,
                        std::make_shared<HnswIndexParams>(MetricType::L2)))
                    .ok());
    auto opened =
        Collection::CreateAndOpen(vec_path, vec_schema, {false, GetParam()});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto vec_col = std::move(*opened);

    std::vector<Doc> docs(1);
    docs.front().set_pk("v1");
    ASSERT_TRUE(
        docs.front().set<std::vector<float>>("vec", {1.0f, 0.0f, 0.0f, 0.0f}));
    auto ins = vec_col->insert(docs);
    ASSERT_TRUE(ins.has_value()) << ins.error().message();
    ASSERT_TRUE(ins->front().ok());
    // Roll writing segment into a single persisted unindexed segment.
    {
      auto iter = vec_col->create_iterator();
      ASSERT_TRUE(iter.has_value()) << iter.error().message();
    }

    auto count_proxima_files = [&]() {
      size_t count = 0;
      for (const auto &entry :
           std::filesystem::recursive_directory_iterator(vec_path)) {
        if (entry.is_regular_file() &&
            entry.path().extension().string() == ".proxima") {
          ++count;
        }
      }
      return count;
    };
    const size_t proxima_before = count_proxima_files();
    ASSERT_GT(proxima_before, 0u);
    SegmentPublicationTestPeer::fail_table_allocation();
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, vec_col->optimize().code());
    EXPECT_EQ(1, SegmentPublicationTestPeer::hits_);
    SegmentPublicationTestPeer::clear();
    EXPECT_EQ(proxima_before, count_proxima_files());
    auto before = vec_col->fetch({"v1"});
    ASSERT_TRUE(before);
    EXPECT_NE(nullptr, before->at("v1"));

    constexpr char kManifestPrefix[] = "manifest.";
    uint64_t version = 0;
    for (const auto &entry : std::filesystem::directory_iterator(vec_path)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() &&
          name.compare(0, sizeof(kManifestPrefix) - 1, kManifestPrefix) == 0) {
        version = std::max<uint64_t>(
            version, std::stoull(name.substr(sizeof(kManifestPrefix) - 1)));
      }
    }
    const auto blocked_manifest =
        std::filesystem::path(vec_path) /
        (kManifestPrefix + std::to_string(version + 1));
    ASSERT_TRUE(std::filesystem::create_directory(blocked_manifest));
    EXPECT_FALSE(vec_col->optimize().ok());
    ASSERT_TRUE(std::filesystem::remove(blocked_manifest));

    EXPECT_EQ(proxima_before, count_proxima_files());
    ASSERT_TRUE(vec_col->optimize().ok());
    EXPECT_EQ(proxima_before, count_proxima_files());
    vec_col.reset();
    auto reopened = Collection::Open(vec_path, {false, GetParam()});
    ASSERT_TRUE(reopened);
    auto after = (*reopened)->fetch({"v1"});
    ASSERT_TRUE(after);
    ASSERT_NE(nullptr, after->at("v1"));
    EXPECT_EQ(after->at("v1")->get<std::vector<float>>("vec"),
              docs.front().get<std::vector<float>>("vec"));
  }
}

INSTANTIATE_TEST_SUITE_P(StorageModes, SegmentPublicationTest, testing::Bool());

}  // namespace
}  // namespace zvec
