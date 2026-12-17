// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/db/collection.h>
#include "db/common/file_helper.h"
#include "db/common/reserve_for_append.h"
#include "db/index/common/delete_store.h"
#include "db/index/common/id_map.h"
#include "db/index/common/manifest_codec.h"
#include "db/index/common/version_manager.h"
#include "db/index/segment/segment.h"
#include "db/index/segment/segment_helper.h"

namespace zvec {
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

  void TearDown() override {
    collection_.reset();
    std::filesystem::remove_all(path_);
  }

  void insert(const char *key) {
    std::vector<Doc> docs(1);
    docs.front().set_pk(key);
    ASSERT_TRUE(docs.front().set<int32_t>("value", 7));
    auto inserted = collection_->insert(docs);
    ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
    ASSERT_TRUE(inserted->front().ok());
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
    constexpr char kPrefix[] = "manifest.";
    uint64_t version = 0;
    for (const auto &entry : std::filesystem::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() &&
          name.compare(0, sizeof(kPrefix) - 1, kPrefix) == 0) {
        version = std::max<uint64_t>(
            version, std::stoull(name.substr(sizeof(kPrefix) - 1)));
      }
    }
    blocked_ =
        std::filesystem::path(path_) / (kPrefix + std::to_string(version + 1));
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
         !ailego::LoggerBroker::IsLevelEnabled(old_level)) {
    ++old_level;
  }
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
  // A subsequent insert-only flush must preserve the deletion snapshot suffix.
  ASSERT_NO_FATAL_FAILURE(insert("extra_row"));
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  SearchQuery query;
  query.filter_ = "value = 7";
  query.topk_ = 10;
  auto rows = collection_->query(query);
  ASSERT_TRUE(rows.has_value()) << rows.error().message();
  ASSERT_EQ(2u, rows->size());
  auto fetched = collection_->fetch({"key", "kept", "extra_row"});
  ASSERT_TRUE(fetched);
  EXPECT_EQ(nullptr, fetched->at("key"));
  EXPECT_NE(nullptr, fetched->at("kept"));
  EXPECT_NE(nullptr, fetched->at("extra_row"));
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
  for (const auto *pk : {"key", "second"}) {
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
  auto save = [&] {
    ++writes;
    return Status::OK();
  };
  EXPECT_FALSE((*manager)->flush_writing_segment(first, save).ok());
  EXPECT_FALSE(
      (*manager)->flush_writing_segment(first, save, true, writer.get()).ok());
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

TEST(WritingSegmentDeltaTest, ReserveBatchChecksOverflowBeforeAdding) {
  std::vector<BlockMeta> items(2);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED,
            segment_detail::ReserveForAppendN(items, items.max_size()).code());
  ASSERT_TRUE(segment_detail::ReserveForAppendN(items, 11).ok());
  EXPECT_GE(items.capacity(), items.size() + 11);
  EXPECT_EQ(2u, items.size());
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

  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_min_doc_id, read_writing_min_doc_id());
  ASSERT_NO_FATAL_FAILURE(unblock());

  ASSERT_TRUE(collection_->flush().ok());
  EXPECT_EQ(initial_min_doc_id + 1, read_writing_min_doc_id());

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

TEST(VectorAppendPlanTest, AppendsWithoutCopyingHistoryAndRollsBack) {
  using Plan = segment_detail::VectorAppendPlan;
  Plan::Readers raw, quant;
  auto index = std::make_shared<VectorColumnIndexer>(
      "unused", FieldSchema("vec", DataType::VECTOR_FP32, 4, false,
                            std::make_shared<FlatIndexParams>(MetricType::L2)));
  {
    Plan::Writers writers{{"a", index}, {"b", index}};
    Plan::Writers quant_writers{{"b", index}};
    const auto refs = index.use_count();
    {
      Plan uncommitted;
      ASSERT_TRUE(uncommitted.prepare(raw, writers, quant, quant_writers).ok());
    }
    EXPECT_TRUE(raw.empty());
    EXPECT_TRUE(quant.empty());
    EXPECT_EQ(refs, index.use_count());
  }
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
  static thread_local size_t closes, syncs;
  struct Marker {
    bool create_exclusive(const char *) {
      return true;
    }
    size_t write(const void *data, size_t len) {
      EXPECT_EQ("zvec-ddl-stage\n",
                std::string(static_cast<const char *>(data), len));
      return len;
    }
    bool flush() {
      ++syncs;
      return true;
    }
    void close() {
      ++closes;
    }
  };
  for (size_t blocks : {100, 1000, 5000}) {
    closes = syncs = 0;
    for (size_t i = 0; i < blocks; ++i) {
      auto created =
          segment_detail::CreateColumnStageMarker<Marker>("b.ddl.tmp");
      ASSERT_TRUE(created && *created);
    }
    EXPECT_EQ(blocks, closes);
    EXPECT_EQ(0u, syncs);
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

  ASSERT_TRUE(collection_->flush().ok());
  const size_t initial_del_files = count_delete_snapshots();

  ASSERT_NO_FATAL_FAILURE(upsert_doc("key", 11));
  ASSERT_NO_FATAL_FAILURE(upsert_doc("key", 23));
  ASSERT_NO_FATAL_FAILURE(upsert_doc("upserted_new", 31));

  ASSERT_NO_FATAL_FAILURE(block_next_manifest());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_del_files, count_delete_snapshots());

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(assert_latest_state());
  EXPECT_FALSE(collection_->flush().ok());
  EXPECT_EQ(initial_del_files, count_delete_snapshots());

  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(assert_latest_state());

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
