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
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>
#include <zvec/db/collection.h>
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "db/common/global_resource.h"
#include "db/common/writer_preferring_shared_mutex.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_types.h"
#include "db/index/common/scalar_index_directory.h"
#include "db/index/segment/segment.h"
#include "db/index/segment/segment_helper.h"
#include "db/index/segment/segment_manager.h"
#include "db/index/storage/memory_forward_store.h"
#include "db/index/storage/wal/wal_file.h"
#include "../column/fts_column/fts_workspace_test.h"

namespace zvec {
namespace {

class FtsSegmentPublicationTest : public fts::FtsWorkspaceTest,
                                  public testing::WithParamInterface<bool> {
 protected:
  void SetUp() override {
    ASSERT_NO_FATAL_FAILURE(FtsWorkspaceTest::SetUp());
    ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_WARN);
    ASSERT_EQ(0,
              ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024));
    FileHelper::RemoveDirectory(path_);
    ASSERT_TRUE(FileHelper::CreateDirectory(path_));
    schema_.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, true,
        std::make_shared<FtsIndexParams>("whitespace")));
    Version version;
    version.set_schema(schema_);
    version.set_enable_mmap(GetParam());
    auto manager = VersionManager::Create(path_, version);
    ASSERT_TRUE(manager.has_value());
    versions_ = *manager;
    ids_ = IDMap::CreateAndOpen(
        "fts", FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0), true,
        false);
    ASSERT_NE(nullptr, ids_);
    deletes_ = std::make_shared<DeleteStore>("fts");
    auto segment = Segment::CreateAndOpen(
        path_, schema_, 0, 100, ids_, deletes_, versions_,
        SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
    ASSERT_TRUE(segment.has_value()) << segment.error().message();
    segment_ = *segment;
    insert("a", "alpha beta");
    insert("b", "beta");
  }
  void TearDown() override {
    segment_.reset();
    ids_.reset();
    versions_.reset();
    FileHelper::RemoveDirectory(path_);
  }
  void insert(const std::string &pk, const std::string &text) {
    Doc doc;
    doc.set_pk(pk);
    doc.set("text", text);
    ASSERT_TRUE(segment_->insert(doc).ok());
  }
  std::string path_{"fts_segment_publication.fixture"};
  CollectionSchema schema_{"fts"};
  VersionManager::Ptr versions_;
  IDMap::Ptr ids_;
  DeleteStore::Ptr deletes_;
  Segment::Ptr segment_;
};

TEST_P(FtsSegmentPublicationTest, StableFilterOnlyChecksLocalDeletions) {
  deletes_->mark_deleted(99);
  deletes_->mark_deleted(102);
  EXPECT_EQ(nullptr, segment_->get_filter(true));
  EXPECT_NE(nullptr, segment_->get_filter());
  ASSERT_TRUE(segment_->Delete("b").ok());
  auto filter = segment_->get_filter(true);
  ASSERT_TRUE(filter);
  EXPECT_FALSE(filter->is_filtered(0));
  EXPECT_TRUE(filter->is_filtered(1));
}

TEST_P(FtsSegmentPublicationTest, DeleteCheckpointSkipsAnOccupiedSuffix) {
  const auto previous = versions_->delete_snapshot_path_suffix();
  const auto occupied =
      FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, previous + 1);
  ASSERT_TRUE(DurableFile::Replace(occupied, "old snapshot").status.ok());
  ASSERT_TRUE(segment_->Delete("a").ok());
  ASSERT_TRUE(segment_->flush().ok());
  EXPECT_EQ(previous + 2, versions_->delete_snapshot_path_suffix());
  EXPECT_EQ(12u, std::filesystem::file_size(occupied));
}

TEST_P(FtsSegmentPublicationTest,
       InsertCheckpointDiscardsSuccessorAndRetriesWithOriginalEpoch) {
  ASSERT_TRUE(segment_->migrate_fts_writer().ok());
  auto version = versions_->get_current_version();
  const auto metadata = version.writing_segment_meta();
  ASSERT_TRUE(metadata && metadata->writing_fts_checkpoint());
  const auto original = *metadata->writing_fts_checkpoint();
  const auto dir = FileHelper::MakeSegmentPath(path_, metadata->id());
  segment_.reset();
  auto opened =
      Segment::Open(path_, schema_, *metadata, ids_, deletes_, versions_,
                    SegmentOptions{false, GetParam(), 1024});
  ASSERT_TRUE(opened) << opened.error().message();
  segment_ = std::move(*opened);
  insert("full", std::string(2048, ' ') + "large");
  ASSERT_TRUE(segment_->Delete("a").ok());

  // Exhaust snapshot names after the encoder has succeeded, but before
  // finishing the full forward block. Insert has no outer retirement pass.
  auto exhausted = version.clone();
  exhausted.set_delete_snapshot_path_suffix(UINT32_MAX - 1);
  ASSERT_TRUE(versions_->apply(exhausted).ok());
  Doc doc;
  doc.set_pk("next");
  doc.set("text", std::string("next"));
  auto failed = segment_->insert(doc);
  ASSERT_EQ(StatusCode::RESOURCE_EXHAUSTED, failed.code()) << failed.message();
  EXPECT_FALSE(versions_->requires_recovery());
  EXPECT_EQ(original, *segment_->meta()->writing_fts_checkpoint());
  EXPECT_TRUE(std::filesystem::exists(
      FileHelper::MakeWalEpochPath(dir, original.wal_epoch)));
  EXPECT_FALSE(std::filesystem::exists(
      FileHelper::MakeWalEpochPath(dir, original.wal_epoch + 1)));
  uint64_t missing;
  ASSERT_TRUE(ids_->get("next", &missing).ok());
  EXPECT_EQ(INVALID_DOC_ID, missing);
  auto row = segment_->fetch(102);
  ASSERT_TRUE(row);
  EXPECT_EQ("full", row->pk_ref());

  ASSERT_TRUE(versions_->apply(version).ok());
  auto retried = segment_->insert(doc);
  ASSERT_TRUE(retried.ok()) << retried.message();
  ASSERT_TRUE(segment_->flush().ok());
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered) << recovered.error().message();
  auto persisted = (*recovered)->get_current_version().writing_segment_meta();
  ASSERT_TRUE(persisted && persisted->writing_fts_checkpoint());
  EXPECT_EQ(original.row_frontier + 2,
            persisted->writing_fts_checkpoint()->row_frontier);
  EXPECT_EQ(*segment_->meta()->writing_fts_checkpoint(),
            *persisted->writing_fts_checkpoint());
  row = segment_->fetch(103);
  ASSERT_TRUE(row);
  EXPECT_EQ("next", row->pk_ref());
}

TEST_P(FtsSegmentPublicationTest, DeleteOnlyEpochRetriesFailedPublication) {
  ASSERT_TRUE(segment_->migrate_fts_writer().ok());
  ASSERT_NE(nullptr, segment_->meta()->writing_fts_checkpoint());
  const auto original = *segment_->meta()->writing_fts_checkpoint();
  ASSERT_TRUE(segment_->Delete("a").ok());
  const auto obstacle = path_ + "/manifest.current.pending";
  ASSERT_TRUE(std::filesystem::create_directory(obstacle));
  EXPECT_FALSE(segment_->flush().ok());
  EXPECT_FALSE(versions_->requires_recovery());
  EXPECT_EQ(original, *segment_->meta()->writing_fts_checkpoint());
  EXPECT_TRUE(deletes_->is_deleted(100));
  const auto dir = FileHelper::MakeSegmentPath(path_, segment_->id());
  EXPECT_FALSE(std::filesystem::exists(
      FileHelper::MakeWalEpochPath(dir, original.wal_epoch + 1)));
  ASSERT_TRUE(std::filesystem::remove(obstacle));
  ASSERT_TRUE(segment_->Delete("b").ok());
  auto retried = segment_->flush();
  ASSERT_TRUE(retried.ok()) << retried.message();
  EXPECT_EQ(original.wal_epoch + 1,
            segment_->meta()->writing_fts_checkpoint()->wal_epoch);
  auto snapshot = DeleteStore::CreateAndLoad(
      "fts",
      FileHelper::MakeFilePath(path_, FileID::DELETE_FILE,
                               versions_->delete_snapshot_path_suffix()));
  ASSERT_TRUE(snapshot);
  EXPECT_TRUE(snapshot->is_deleted(100));
  EXPECT_TRUE(snapshot->is_deleted(101));

  // The same publication failure after finishing a forward block must fence
  // further writes. The descriptor and the WAL still name the last commit.
  const auto committed = *segment_->meta()->writing_fts_checkpoint();
  insert("new", "gamma");
  ASSERT_TRUE(std::filesystem::create_directory(obstacle));
  EXPECT_FALSE(segment_->flush().ok());
  EXPECT_TRUE(versions_->requires_recovery());
  EXPECT_EQ(committed, *segment_->meta()->writing_fts_checkpoint());
  EXPECT_TRUE(std::filesystem::exists(
      FileHelper::MakeWalEpochPath(dir, committed.wal_epoch)));
  ASSERT_TRUE(std::filesystem::remove(obstacle));
}

TEST_P(FtsSegmentPublicationTest, RecoveryFencePrecedesAllWritePreparation) {
  versions_->mark_requires_recovery();
  Doc doc;
  doc.set_pk("a");
  doc.set("text", std::string("replacement"));
  EXPECT_EQ(segment_->insert(doc).code(), StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ(segment_->upsert(doc).code(), StatusCode::FAILED_PRECONDITION);
  doc.set_pk("missing");
  EXPECT_EQ(segment_->update(doc).code(), StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ(segment_->Delete("missing").code(),
            StatusCode::FAILED_PRECONDITION);
  EXPECT_EQ(segment_->Delete(42).code(), StatusCode::FAILED_PRECONDITION);
}

TEST_P(FtsSegmentPublicationTest, FailedCreateRemovesOnlyOwnedDirectory) {
  auto invalid = schema_;
  invalid.get_field("text")->set_index_params(
      std::make_shared<FtsIndexParams>("missing-fts-tokenizer"));
  const auto candidate = FileHelper::MakeSegmentPath(path_, 77);
  auto failed = Segment::CreateAndOpen(
      path_, invalid, 77, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  EXPECT_FALSE(failed.has_value());
  EXPECT_FALSE(std::filesystem::exists(candidate));
  ASSERT_TRUE(std::filesystem::create_directory(candidate));
  ASSERT_TRUE(std::filesystem::create_directory(candidate + "/keep"));
  auto existing = Segment::CreateAndOpen(
      path_, schema_, 77, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  EXPECT_FALSE(existing.has_value());
  EXPECT_TRUE(std::filesystem::exists(candidate + "/keep"));
}

TEST_P(FtsSegmentPublicationTest,
       PrepareCommitPublishAndReopenPreserveReaders) {
  auto old_reader = segment_->get_fts_indexer("text");
  const auto old_path = old_reader->ctx()->db_->GetName();
  auto prepared = segment_->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
  EXPECT_TRUE(segment_->meta()->writing_forward_block().has_value());
  EXPECT_EQ(old_reader, segment_->get_fts_indexer("text"));
  auto candidate = versions_->get_current_version();
  ASSERT_TRUE(candidate.add_persisted_segment_meta(prepared->metadata).ok());
  candidate.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(versions_->commit(candidate).ok());
  auto committed_meta = prepared->metadata;
  segment_->publish_fts_seal(std::move(*prepared));
  EXPECT_FALSE(segment_->meta()->writing_forward_block().has_value());
  auto forward = segment_->prepare_forward_read({"text"}, false);
  ASSERT_TRUE(forward.ok()) << forward.status().ToString();
  EXPECT_EQ(forward->num_rows, 2u);
  EXPECT_EQ(static_cast<bool>(forward->view), GetParam());
  EXPECT_NE(old_reader, segment_->get_fts_indexer("text"));
  EXPECT_TRUE(std::filesystem::exists(old_path));
  auto old_result = old_reader->search(fts::TermNode("beta"), {});
  auto result = segment_->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(old_result.has_value());
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(2, result->size());
  for (size_t i = 0; i < result->size(); ++i) {
    EXPECT_EQ((*old_result)[i].doc_id, (*result)[i].doc_id);
    EXPECT_EQ((*old_result)[i].score, (*result)[i].score);
  }
  old_reader.reset();
  versions_->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(old_path));
  segment_.reset();
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  auto reopened =
      Segment::Open(path_, schema_, *committed_meta, ids_, deletes_, *recovered,
                    SegmentOptions{true, !GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto after = (*reopened)->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(after.has_value());
  EXPECT_EQ(result->size(), after->size());
}

TEST_P(FtsSegmentPublicationTest,
       FailedCandidateAllowsFurtherWritesAndFreshRetry) {
  auto failed = segment_->prepare_fts_seal([](auto stage, const auto &) {
    return stage == DurableFile::Stage::kRename
               ? Status::InternalError("injected")
               : Status::OK();
  });
  ASSERT_FALSE(failed.has_value());
  insert("c", "beta");
  auto retry = segment_->prepare_fts_seal();
  ASSERT_TRUE(retry.has_value()) << retry.error().message();
  EXPECT_EQ(3, retry->metadata->doc_count());
  auto result = retry->indexer->get("text")->search(fts::TermNode("beta"), {});
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(3, result->size());
  EXPECT_EQ(3, retry->indexer->get("text")->total_docs());
}

TEST_P(FtsSegmentPublicationTest, ColumnChangeCopiesLegacyFtsFieldNames) {
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  auto version = versions_->get_current_version();
  ASSERT_TRUE(version.add_persisted_segment_meta(segment_->meta()).ok());
  version.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(versions_->commit(version).ok());
  auto copy = segment_->prepare_column_change(71, [](Segment *candidate) {
    auto field = std::make_shared<FieldSchema>("count", DataType::INT32, true);
    return candidate->add_column(field, "7", {});
  });
  ASSERT_TRUE(copy) << copy.error().message();
  auto hits = copy->segment->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(hits) << hits.error().message();
  EXPECT_EQ(hits->size(), 2u);

  const auto failed_path = FileHelper::MakeSegmentPath(path_, 72);
  auto retirement = versions_->fts_retirement();
  const auto before = retirement->retired_bytes();
  auto failed = segment_->prepare_column_change(72, [](Segment *) {
    return Status::InternalError("injected column-change failure");
  });
  ASSERT_FALSE(failed);
  ASSERT_EQ("injected column-change failure", failed.error().message());
  std::error_code error;
  const auto bytes = fts::FtsFileOwner::DirectoryBytes(failed_path, error);
  ASSERT_FALSE(error) << error.message();
  ASSERT_GT(bytes, 0u);
  EXPECT_EQ(before + bytes, retirement->retired_bytes());
  retirement->retry();
  EXPECT_EQ(before, retirement->retired_bytes());
  EXPECT_FALSE(std::filesystem::exists(failed_path));
}

TEST_P(FtsSegmentPublicationTest,
       SingleLegacyRewriteKeepsRowsAndDeletionState) {
  ASSERT_TRUE(segment_->Delete("a").ok());
  ASSERT_TRUE(segment_->dump().ok());
  segment_->remove_writing_forward_block();
  auto legacy_version = versions_->get_current_version();
  ASSERT_TRUE(legacy_version.add_persisted_segment_meta(segment_->meta()).ok());
  legacy_version.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(versions_->checkpoint(legacy_version).ok());
  auto old_reader = segment_->get_fts_indexer("text");
  auto expected = old_reader->search(fts::TermNode("beta"), {});
  ASSERT_TRUE(expected.has_value());
  auto task = SegmentTask::CreateRewriteFtsTask({segment_, {}});
  auto status = SegmentHelper::Execute(task);
  ASSERT_TRUE(status.ok()) << status.message();
  auto &rewrite = std::get<RewriteFtsTask>(task->task_info());
  ASSERT_TRUE(rewrite.prepared_.has_value());
  EXPECT_EQ(old_reader, segment_->get_fts_indexer("text"));
  auto candidate = versions_->get_current_version();
  ASSERT_TRUE(
      candidate.update_persisted_segment_meta(rewrite.prepared_->metadata)
          .ok());
  ASSERT_TRUE(versions_->commit(candidate).ok());
  segment_->publish_fts_seal(std::move(*rewrite.prepared_));
  EXPECT_EQ(2, segment_->doc_count_snapshot());
  EXPECT_TRUE(segment_->get_filter()->is_filtered(0));
  EXPECT_FALSE(segment_->get_filter()->is_filtered(1));
  auto actual = segment_->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(actual.has_value());
  ASSERT_EQ(expected->size(), actual->size());
  for (size_t i = 0; i < actual->size(); ++i) {
    EXPECT_EQ((*expected)[i].doc_id, (*actual)[i].doc_id);
    EXPECT_EQ((*expected)[i].score, (*actual)[i].score);
  }
  auto reopened = Segment::Open(
      path_, schema_, *segment_->meta(), ids_, deletes_, versions_,
      SegmentOptions{true, !GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto source = (*reopened)->open_fts_source("text", workspace_);
  ASSERT_TRUE(source.has_value()) << source.error().message();
  EXPECT_EQ(2, (*source)->statistics().scoring_documents);
  EXPECT_EQ(3, (*source)->statistics().total_tokens);
}

TEST_P(FtsSegmentPublicationTest, MixedCompactionMatchesForwardWithGlobalGaps) {
  auto prepared = segment_->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value());
  auto version = versions_->get_current_version();
  ASSERT_TRUE(version.add_persisted_segment_meta(prepared->metadata).ok());
  version.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(versions_->commit(version).ok());
  segment_->publish_fts_seal(std::move(*prepared));
  auto second = Segment::CreateAndOpen(
      path_, schema_, 1, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(second.has_value());
  for (const auto &record :
       {std::make_pair("c", "gamma"), std::make_pair("d", "alpha beta")}) {
    Doc doc;
    doc.set_pk(record.first);
    doc.set("text", std::string(record.second));
    ASSERT_TRUE((*second)->insert(doc).ok());
  }
  ASSERT_TRUE((*second)->dump().ok());
  (*second)->remove_writing_forward_block();
  auto filter =
      EasyIndexFilter::Create([](uint64_t doc) { return doc == 100; });
  auto task = SegmentTask::CreateCompactTask(
      {path_,
       std::make_shared<CollectionSchema>(schema_),
       {segment_, *second},
       77,
       filter,
       !GetParam(),
       1});
  std::get<CompactTask>(task->task_info()).published_segment_id_ = 88;
  auto status = SegmentHelper::Execute(task);
  ASSERT_TRUE(status.ok()) << status.message();
  auto &compacted = std::get<CompactTask>(task->task_info());
  ASSERT_NE(nullptr, compacted.output_segment_meta_);
  EXPECT_TRUE(task->requires_commit_record());
  ASSERT_TRUE(
      FileHelper::MoveDirectory(FileHelper::MakeTempSegmentPath(path_, 77),
                                FileHelper::MakeSegmentPath(path_, 88)));
  auto merged = Segment::Open(
      path_, schema_, *compacted.output_segment_meta_, ids_, deletes_,
      versions_, SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(merged.has_value()) << merged.error().message();
  EXPECT_EQ(3, (*merged)->doc_count_snapshot());
  auto result = (*merged)->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(result.has_value());
  ASSERT_EQ(2, result->size());
  EXPECT_EQ(0, (*result)[0].doc_id);
  EXPECT_EQ(2, (*result)[1].doc_id);
  auto a = (*merged)->fetch(101);
  auto c = (*merged)->fetch(200);
  auto d = (*merged)->fetch(201);
  ASSERT_NE(nullptr, a);
  ASSERT_NE(nullptr, c);
  ASSERT_NE(nullptr, d);
  EXPECT_EQ("b", a->pk());
  EXPECT_EQ("c", c->pk());
  EXPECT_EQ("d", d->pk());
  auto field = (*merged)->get_fts_indexer("text");
  EXPECT_EQ(3, field->total_docs());
  EXPECT_EQ(4, field->total_tokens());
}

TEST_P(FtsSegmentPublicationTest, CollectionOptimizeCommitsCustomReplacement) {
  // Build a committed custom collection through the internal publication
  // seam, without enabling the production writer merely for a test.
  ailego::File lock;
  ASSERT_TRUE(lock.create((path_ + "/LOCK").c_str(), 0));
  lock.close();
  ASSERT_TRUE(
      deletes_->flush(FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0))
          .ok());
  auto manager = std::make_shared<SegmentManager>();
  uint32_t next_id = 1;
  auto switch_writer = [&]() {
    return manager->switch_fts_writer(
        &segment_, versions_,
        [&](uint64_t minimum) -> Result<SegmentManager::FtsSuccessor> {
          auto successor = Segment::CreateAndOpen(
              path_, schema_, next_id++, minimum, ids_, deletes_, versions_,
              SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
          if (!successor) {
            return tl::make_unexpected(successor.error());
          }
          return SegmentManager::FtsSuccessor{*successor, next_id};
        });
  };
  ASSERT_TRUE(switch_writer().ok());
  insert("c", "gamma");
  insert("d", "alpha beta");
  ASSERT_TRUE(switch_writer().ok());
  // Each immutable source has a bounded head reservation. The planner must
  // split this group before the reducer's aggregate workspace is exceeded.
  for (int i = 0; i < 127; ++i) {
    insert("extra-" + std::to_string(i), "beta");
    ASSERT_TRUE(switch_writer().ok());
  }
  auto pinned = manager->get_segments().front()->get_fts_indexer("text");
  ASSERT_TRUE(pinned);
  auto retirement = versions_->fts_retirement();
  segment_.reset();
  manager.reset();
  ids_.reset();
  versions_.reset();
  deletes_.reset();
  auto collection = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(collection.has_value()) << collection.error().message();
  SearchQuery query;
  query.topk_ = 200;
  query.target_.field_name_ = "text";
  FtsClause clause;
  clause.query_string_ = "beta";
  query.target_.clause_ = clause;
  auto before = (*collection)->query(query);
  ASSERT_TRUE(before.has_value()) << before.error().message();
  ASSERT_EQ(130, before->size());
  auto status = (*collection)->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  retirement->retry();
  EXPECT_GT(retirement->retired_bytes(), 0u);
  auto pinned_hits = pinned->search(fts::TermNode("beta"), {});
  ASSERT_TRUE(pinned_hits);
  EXPECT_EQ(2u, pinned_hits->size());
  pinned.reset();
  retirement->retry();
  EXPECT_EQ(0u, retirement->retired_bytes());
  auto after = (*collection)->query(query);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  ASSERT_EQ(130, after->size());
  std::set<std::string> pks;
  for (const auto &doc : *after) {
    pks.insert(doc->pk());
  }
  std::set<std::string> expected{"a", "b", "d"};
  for (int i = 0; i < 127; ++i) {
    expected.insert("extra-" + std::to_string(i));
  }
  EXPECT_EQ(expected, pks);
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  auto reopened = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto again = (*reopened)->query(query);
  ASSERT_TRUE(again.has_value());
  ASSERT_EQ(after->size(), again->size());
  for (size_t i = 0; i < after->size(); ++i) {
    EXPECT_EQ((*after)[i]->pk(), (*again)[i]->pk());
    EXPECT_EQ((*after)[i]->score(), (*again)[i]->score());
  }
  ASSERT_TRUE((*reopened)->close().ok());
}

TEST_P(FtsSegmentPublicationTest,
       LegacyLongTermSurvivesReplayAndRefusedUpgrade) {
  // Initialize collection defaults before the first query pins cache pages.
  GlobalResource::Instance().initialize();
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64u << 20));
  const auto dir = path_ + "/long";
  auto schema = schema_;
  schema.set_max_doc_count_per_segment(1000);
  const CollectionOptions options{false, GetParam()};
  auto collection = internal::CreateLegacyFtsCollection(dir, schema, options);
  ASSERT_TRUE(collection);
  const std::string term(fts::kMaxTokenBytes + 1, 'z');
  Doc doc;
  doc.set_pk("archived");
  doc.set("text", term);
  std::vector<Doc> rejected{doc};
  auto result = (*collection)->insert(rejected);
  ASSERT_TRUE(result && !result->front().ok());
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();

  // Simulate a historical writer that acknowledged this row before crashing.
  {
    auto manifest = VersionManager::Recovery(dir);
    ASSERT_TRUE(manifest);
    auto writing = (*manifest)->get_current_version().writing_segment_meta();
    ASSERT_EQ(0u, writing->doc_count());
    auto wal_path = FileHelper::MakeWalPath(
        dir, writing->id(), writing->writing_forward_block()->id());
    WalFilePtr wal;
    ASSERT_EQ(0, WalFile::CreateAndOpen(wal_path, WalOptions{0, true}, &wal));
    doc.set_operator(Operator::INSERT);
    auto bytes = doc.serialize();
    ASSERT_EQ(0, wal->append(std::string(bytes.begin(), bytes.end())));
    ASSERT_EQ(0, wal->close());
  }
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  SearchQuery query;
  query.target_.field_name_ = "text";
  query.target_.clause_ = FtsClause{"", term};
  query.topk_ = 1;
  auto check = [&] {
    auto hits = (*collection)->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ("archived", hits->front()->pk());
    auto status = (*collection)->optimize();
    EXPECT_EQ(StatusCode::NOT_SUPPORTED, status.code()) << status.message();
  };
  ASSERT_NO_FATAL_FAILURE(check());
  // Roll over the old writer so the incompatible key is in a sealed segment.
  std::vector<Doc> rows(1000);
  for (size_t i = 0; i < rows.size(); ++i) {
    rows[i].set_pk(std::to_string(i));
    rows[i].set("text", std::string("short"));
  }
  auto inserted = (*collection)->insert(rows);
  ASSERT_TRUE(inserted);
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  {
    auto manifest = VersionManager::Recovery(dir);
    ASSERT_TRUE(manifest);
    const auto version = (*manifest)->get_current_version();
    EXPECT_FALSE(version.use_fts_runs());
    EXPECT_EQ(1u, version.persisted_segment_metas().size());
    EXPECT_EQ(1u, version.writing_segment_meta()->doc_count());
  }
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection);
  ASSERT_NO_FATAL_FAILURE(check());
  ASSERT_TRUE((*collection)->close().ok());
}

TEST_P(FtsSegmentPublicationTest,
       OptimizeMigratesLongTermsFromBothLegacyLayouts) {
  const auto dir = path_ + "/legacy";
  auto schema = schema_;
  schema.set_max_doc_count_per_segment(1000);
  const CollectionOptions options{false, GetParam()};
  auto collection = internal::CreateLegacyFtsCollection(dir, schema, options);
  ASSERT_TRUE(collection) << collection.error().message();
  const std::string term(fts::kMaxTokenBytes, 'z');
  std::vector<Doc> docs;
  for (size_t n = 0; n <= 1000; ++n) {
    Doc doc;
    doc.set_pk(std::to_string(n));
    doc.set("text", n % 1000 == 0 ? term : "short");
    docs.push_back(std::move(doc));
  }
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted) << inserted.error().message();
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.message();
  }
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  {
    auto manifest = VersionManager::Recovery(dir);
    ASSERT_TRUE(manifest) << manifest.error().message();
    const auto version = (*manifest)->get_current_version();
    ASSERT_FALSE(version.use_fts_runs());
    ASSERT_EQ(1u, version.persisted_segment_metas().size());
    ASSERT_EQ(1u, version.writing_segment_meta()->doc_count());
  }
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  SearchQuery query;
  query.target_.field_name_ = "text";
  FtsClause clause;
  clause.match_string_ = term;
  query.target_.clause_ = std::move(clause);
  query.topk_ = 2;
  auto before = (*collection)->query(query);
  ASSERT_TRUE(before) << before.error().message();
  ASSERT_EQ(2u, before->size());
  auto status = (*collection)->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  {
    auto manifest = VersionManager::Recovery(dir);
    ASSERT_TRUE(manifest) << manifest.error().message();
    const auto version = (*manifest)->get_current_version();
    ASSERT_TRUE(version.use_fts_runs());
    ASSERT_EQ(2u, version.persisted_segment_metas().size());
    for (const auto &segment : version.persisted_segment_metas()) {
      const auto &blocks = segment->persisted_blocks();
      EXPECT_TRUE(std::any_of(
          blocks.begin(), blocks.end(),
          [](const auto &block) { return block.fts_base_.has_value(); }));
    }
  }
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  auto after = (*collection)->query(query);
  ASSERT_TRUE(after) << after.error().message();
  ASSERT_EQ(before->size(), after->size());
  for (size_t i = 0; i < before->size(); ++i) {
    EXPECT_EQ(before->at(i)->pk_ref(), after->at(i)->pk_ref());
    EXPECT_EQ(before->at(i)->score(), after->at(i)->score());
  }
  ASSERT_TRUE((*collection)->close().ok());
}

TEST_P(FtsSegmentPublicationTest, UpgradeRetiresFullyDeletedLegacySegment) {
  const auto dir = path_ + "/legacy";
  const CollectionOptions options{false, GetParam()};
  auto collection = internal::CreateLegacyFtsCollection(dir, schema_, options);
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs(1);
  docs.front().set_pk("old");
  ASSERT_TRUE(docs.front().set<std::string>("text", "needle"));
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted && inserted->size() == 1 && inserted->front().ok());
  auto deleted = (*collection)->delete_({"old"});
  ASSERT_TRUE(deleted && deleted->size() == 1 && deleted->front().ok());

  // No merge task produces an output. The commit must still remove the
  // expired input and keep the run writer at the next document ID.
  auto status = (*collection)->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  auto manifest = VersionManager::Recovery(dir);
  ASSERT_TRUE(manifest) << manifest.error().message();
  const auto version = (*manifest)->get_current_version();
  EXPECT_TRUE(version.persisted_segment_metas().empty());
  ASSERT_TRUE(version.use_fts_runs());
  ASSERT_TRUE(version.writing_segment_meta()->has_writing_forward_block());
  EXPECT_EQ(
      1u,
      version.writing_segment_meta()->writing_forward_block()->min_doc_id());

  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  docs.front().set_pk("new");
  inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted && inserted->size() == 1 && inserted->front().ok());
  SearchQuery query;
  query.target_.field_name_ = "text";
  FtsClause clause;
  clause.match_string_ = "needle";
  query.target_.clause_ = clause;
  query.topk_ = 10;
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(1u, hits->size());
  EXPECT_EQ("new", hits->front()->pk_ref());
}

TEST_P(FtsSegmentPublicationTest, FirstOptimizeMergesLargeLegacyPostingTables) {
  const auto dir = path_ + "/legacy";
  auto schema = schema_;
  schema.set_max_doc_count_per_segment(1000);
  const CollectionOptions options{false, GetParam()};
  auto collection = internal::CreateLegacyFtsCollection(dir, schema, options);
  ASSERT_TRUE(collection) << collection.error().message();
  std::vector<Doc> docs;
  std::vector<std::string> removed;
  for (size_t n = 0; n <= 1000; ++n) {
    Doc doc;
    doc.set_pk(std::to_string(n));
    doc.set("text", n >= 999 ? std::string("rare") : std::string("common"));
    if (n < 400) {
      removed.push_back(doc.pk());
    }
    docs.push_back(std::move(doc));
  }
  auto inserted = (*collection)->insert(docs);
  ASSERT_TRUE(inserted) << inserted.error().message();
  for (const auto &row : *inserted) {
    ASSERT_TRUE(row.ok()) << row.message();
  }
  auto deleted = (*collection)->delete_(removed);
  ASSERT_TRUE(deleted) << deleted.error().message();
  for (const auto &row : *deleted) {
    ASSERT_TRUE(row.ok()) << row.message();
  }
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  {
    auto manifest = VersionManager::Recovery(dir);
    ASSERT_TRUE(manifest) << manifest.error().message();
    const auto version = (*manifest)->get_current_version();
    ASSERT_EQ(1u, version.persisted_segment_metas().size());
    const auto segment = version.persisted_segment_metas().front();
    const auto &blocks = segment->persisted_blocks();
    const auto fts_block = std::find_if(
        blocks.begin(), blocks.end(),
        [](const auto &b) { return b.type() == BlockType::FTS_INDEX; });
    ASSERT_NE(blocks.end(), fts_block);
    ASSERT_FALSE(fts_block->fts_base_);
    const auto path =
        FileHelper::MakeFtsIndexPath(dir, segment->id(), fts_block->id());
    auto index = FtsIndexer::CreateAndOpen(path, schema.fts_fields(), false);
    ASSERT_TRUE(index);
    auto field = index->get("text");
    auto *ctx = field->ctx();
    auto *cf = field->postings_cf();
    ASSERT_TRUE(
        ctx->db_->SetOptions(cf, {{"disable_auto_compactions", "true"}}).ok());
    // SST raw key totals include obsolete entries. Repeated prefixes keep the
    // files small while forcing the same worst-case estimate as a large table.
    std::string key(64 * 1024, '~');
    for (int i = 0; i < 1024; ++i) {
      key.replace(1, 4, std::to_string(1000 + i));
      ASSERT_TRUE(ctx->db_->Put(ctx->write_opts_, cf, key, "obsolete").ok());
    }
    ASSERT_TRUE(ctx->db_->Flush(ctx->flush_opts_, cf).ok());
    ASSERT_TRUE(ctx->db_->DeleteRange(ctx->write_opts_, cf, "~", "~~").ok());
    ASSERT_TRUE(ctx->db_->Flush(ctx->flush_opts_, cf).ok());
    ASSERT_EQ(fts::FtsSourceWorkspaceBound(false),
              fts::LegacyFtsWorkspaceBound(field));
  }
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  const auto status = (*collection)->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  auto manifest = VersionManager::Recovery(dir);
  ASSERT_TRUE(manifest) << manifest.error().message();
  const auto version = (*manifest)->get_current_version();
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  EXPECT_EQ(601u, version.persisted_segment_metas().front()->doc_count());
  collection = Collection::Open(dir, options);
  ASSERT_TRUE(collection) << collection.error().message();
  SearchQuery query;
  query.target_.field_name_ = "text";
  FtsClause clause;
  clause.match_string_ = "rare";
  query.target_.clause_ = std::move(clause);
  query.topk_ = 2;
  auto hits = (*collection)->query(query);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(2u, hits->size());
  EXPECT_EQ(
      (std::set<std::string>{"999", "1000"}),
      (std::set<std::string>{hits->at(0)->pk_ref(), hits->at(1)->pk_ref()}));
}

using FtsLegacyFieldMergeTest = fts::FtsWorkspaceTest;

TEST_F(FtsLegacyFieldMergeTest, FirstOptimizeMergesPeaksInDifferentFields) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64u << 20));
  const auto path = workspace_->directory() + "/legacy";
  const std::array<std::string, 2> fields{"title", "body"};
  auto schema = std::make_shared<CollectionSchema>("field_peaks");
  for (const auto &name : fields) {
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        name, DataType::STRING, true,
                        std::make_shared<FtsIndexParams>("whitespace")))
                    .ok());
  }
  const CollectionOptions options{false, true};
  auto collection = internal::CreateLegacyFtsCollection(path, *schema, options);
  ASSERT_TRUE(collection) << collection.error().message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  constexpr size_t term_bytes = fts::kMaxTokenBytes;
  {
    auto versions = VersionManager::Recovery(path);
    ASSERT_TRUE(versions) << versions.error().message();
    const auto initial = (*versions)->get_current_version();
    auto ids = IDMap::CreateAndOpen(
        schema->name(),
        FileHelper::MakeFilePath(path, FileID::ID_FILE,
                                 initial.id_map_path_suffix()),
        false, false);
    ASSERT_TRUE(ids);
    auto deletions = std::make_shared<DeleteStore>(schema->name());
    const SegmentOptions segment_options{false, true, 64u << 20};
    auto opened = Segment::Open(path, *schema, *initial.writing_segment_meta(),
                                ids, deletions, *versions, segment_options);
    ASSERT_TRUE(opened) << opened.error().message();
    auto writing = std::move(*opened);
    for (const auto &name : fields) {
      // Prepare a real one-row packed posting and its exact positions with
      // the legacy writer. The archived term is larger than today's WAL limit.
      Doc row;
      row.set_pk(name);
      row.set(name, std::string("seed"));
      ASSERT_TRUE(writing->insert(row).ok());
      ASSERT_TRUE(writing->dump().ok());
      auto column = writing->get_fts_indexer(name);
      ASSERT_TRUE(column);
      auto *ctx = column->ctx();
      std::string old_key = "seed", long_key;
      long_key.reserve(term_bytes + 5);
      long_key.assign(term_bytes, 'x');
      for (auto *cf : {column->postings_cf(), column->positions_cf()}) {
        std::string value;
        ASSERT_TRUE(ctx->db_->Get(ctx->read_opts_, cf, old_key, &value).ok());
        ASSERT_TRUE(ctx->db_->Put(ctx->write_opts_, cf, long_key, value).ok());
        ASSERT_TRUE(ctx->db_->Delete(ctx->write_opts_, cf, old_key).ok());
        if (cf == column->postings_cf()) {
          // The positions key adds a NUL delimiter and local row zero.
          old_key.append(5, '\0');
          long_key.append(5, '\0');
        }
      }
      ASSERT_TRUE(ctx->flush().ok());
      column.reset();
      writing->remove_writing_forward_block();
      auto meta = writing->meta();
      const auto &blocks = meta->persisted_blocks();
      auto scalar = std::find_if(
          blocks.begin(), blocks.end(),
          [](const auto &block) { return block.type() == BlockType::SCALAR; });
      ASSERT_NE(scalar, blocks.end());
      const auto forward =
          FileHelper::MakeForwardBlockPath(path, meta->id(), scalar->id());
      auto next = Segment::CreateAndOpen(path, *schema, meta->id() + 1,
                                         meta->max_doc_id() + 1, ids, deletions,
                                         *versions, segment_options);
      ASSERT_TRUE(next) << next.error().message();
      writing = std::move(*next);
      long_key.resize(term_bytes);
      row.set(name, std::move(long_key));
      // Store exactly the text indexed above, with the original PK and DocID.
      MemForwardStore rows(schema, forward, FileFormat::IPC);
      ASSERT_TRUE(rows.open().ok());
      ASSERT_TRUE(rows.insert(row).ok());
      ASSERT_TRUE(rows.close().ok());
      auto version = (*versions)->get_current_version();
      ASSERT_TRUE(version.add_persisted_segment_meta(meta).ok());
      version.reset_writing_segment_meta(writing->meta());
      version.set_next_segment_id(writing->id() + 1);
      ASSERT_TRUE((*versions)->apply(version).ok());
      ASSERT_TRUE((*versions)->flush().ok());
    }
    ASSERT_TRUE(ids->flush().ok());
  }
  collection = Collection::Open(path, options);
  ASSERT_TRUE(collection) << collection.error().message();
  auto check_fields = [&] {
    SearchQuery query;
    query.topk_ = 2;
    query.output_fields_ = std::vector<std::string>{};
    FtsClause clause;
    clause.match_string_ = std::string(term_bytes, 'x');
    query.target_.clause_ = std::move(clause);
    for (const auto &name : fields) {
      query.target_.field_name_ = name;
      auto hits = (*collection)->query(query);
      ASSERT_TRUE(hits) << hits.error().message();
      ASSERT_EQ(1u, hits->size());
      EXPECT_EQ(name, hits->front()->pk_ref());
    }
  };
  ASSERT_NO_FATAL_FAILURE(check_fields());
  auto status = (*collection)->optimize();
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  auto recovered = VersionManager::Recovery(path);
  ASSERT_TRUE(recovered) << recovered.error().message();
  const auto version = (*recovered)->get_current_version();
  ASSERT_EQ(1u, version.persisted_segment_metas().size());
  EXPECT_EQ(2u, version.persisted_segment_metas().front()->doc_count());
  const auto &blocks =
      version.persisted_segment_metas().front()->persisted_blocks();
  EXPECT_TRUE(std::any_of(blocks.begin(), blocks.end(), [](const auto &block) {
    return block.fts_base_.has_value();
  }));
  collection = Collection::Open(path, options);
  ASSERT_TRUE(collection) << collection.error().message();
  ASSERT_NO_FATAL_FAILURE(check_fields());
  ASSERT_TRUE((*collection)->destroy().ok());
}

TEST_P(FtsSegmentPublicationTest, VectorReplacementWaitsForOldSegment) {
  CollectionSchema schema = schema_;
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, 4, false,
      std::make_shared<HnswIndexParams>(MetricType::L2)));
  schema.add_field(std::make_shared<FieldSchema>(
      "unchanged", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  auto created = Segment::CreateAndOpen(
      path_, schema, 2, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto old = std::move(*created);
  Doc doc;
  doc.set_pk("vector-row");
  doc.set("text", std::string("beta"));
  doc.set<std::vector<float>>("vector", std::vector<float>(4, 1.0f));
  doc.set<std::vector<float>>("unchanged", std::vector<float>(4, 2.0f));
  ASSERT_TRUE(old->insert(doc).ok());
  auto sealed = old->prepare_fts_seal();
  ASSERT_TRUE(sealed.has_value()) << sealed.error().message();
  auto version = versions_->get_current_version();
  version.set_schema(schema);
  ASSERT_TRUE(version.add_persisted_segment_meta(sealed->metadata).ok());
  ASSERT_TRUE(versions_->commit(version).ok());
  old->publish_fts_seal(std::move(*sealed));
  auto reader =
      Segment::Open(path_, schema, *old->meta(), ids_, deletes_, versions_,
                    SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reader.has_value()) << reader.error().message();
  SegmentManager manager;
  ASSERT_TRUE(manager.add_segment(old).ok());
  const auto old_path =
      old->get_vector_indexer("vector").front()->index_file_path();
  const auto unchanged_path =
      old->get_vector_indexer("unchanged").front()->index_file_path();
  auto task = SegmentTask::CreateCreateVectorIndexTask({old, "", nullptr, 1});
  ASSERT_TRUE(SegmentHelper::Execute(task).ok());
  auto &built = std::get<CreateVectorIndexTask>(task->task_info());
  auto replacement = Segment::Open(
      path_, schema, *built.output_segment_meta_, ids_, deletes_, versions_,
      SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(replacement.has_value()) << replacement.error().message();
  const auto new_path =
      (*replacement)->get_vector_indexer("vector").front()->index_file_path();
  ASSERT_NE(old_path, new_path);
  {
    auto abandoned = manager.prepare_update({*replacement}, {});
    ASSERT_TRUE(abandoned.has_value());
  }
  EXPECT_TRUE(std::filesystem::exists(old_path));
  auto publication = manager.prepare_update({*replacement}, {});
  ASSERT_TRUE(publication.has_value());
  version = versions_->get_current_version();
  ASSERT_TRUE(
      version.update_persisted_segment_meta(built.output_segment_meta_).ok());
  ASSERT_TRUE(versions_->checkpoint(version).ok());
  task->disarm_unpublished_artifacts();
  manager.publish_update(std::move(*publication));
  task.reset();
  EXPECT_TRUE(std::filesystem::exists(old_path));
  ASSERT_NE(nullptr, old->fetch(200));
  old.reset();
  EXPECT_TRUE(std::filesystem::exists(old_path));
  ASSERT_NE(nullptr, (*reader)->fetch(200));
  reader->reset();
  versions_->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(old_path));
  EXPECT_TRUE(std::filesystem::exists(new_path));
  EXPECT_TRUE(std::filesystem::exists(unchanged_path));
  auto found = (*replacement)->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(1, found->size());
}

TEST_P(FtsSegmentPublicationTest,
       VectorDdlSkipsOccupiedNamesAndReclaimsPartialBuildAtIdLimit) {
  CollectionSchema schema = schema_;
  Doc doc;
  doc.set_pk("two-vectors");
  doc.set("text", std::string("beta"));
  for (const auto *field : {"left", "right"}) {
    schema.add_field(std::make_shared<FieldSchema>(
        field, DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2)));
    doc.set<std::vector<float>>(field, std::vector<float>(4, 1.0f));
  }
  auto writer = Segment::CreateAndOpen(
      path_, schema, 2, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(writer);
  ASSERT_TRUE((*writer)->insert(doc).ok());
  auto sealed = (*writer)->prepare_fts_seal();
  ASSERT_TRUE(sealed);
  auto version = versions_->get_current_version();
  version.set_schema(schema);
  ASSERT_TRUE(version.add_persisted_segment_meta(sealed->metadata).ok());
  ASSERT_TRUE(versions_->commit(version).ok());
  (*writer)->publish_fts_seal(std::move(*sealed));
  auto source = Segment::Open(path_, schema, *(*writer)->meta(), ids_, deletes_,
                              versions_, SegmentOptions{true, GetParam()});
  ASSERT_TRUE(source);
  // Move one metadata reference near the BlockID limit. The first field
  // skips an orphan, succeeds, then the second field exhausts the namespace.
  const BlockID last = std::numeric_limits<BlockID>::max();
  SegmentMeta near_limit = *(*source)->meta();
  bool moved = false;
  for (auto &block : near_limit.persisted_blocks()) {
    if (block.type() == BlockType::VECTOR_INDEX &&
        block.columns().front() == "left") {
      const auto original =
          FileHelper::MakeVectorIndexPath(path_, "left", 2, block.id());
      const auto high =
          FileHelper::MakeVectorIndexPath(path_, "left", 2, last - 3);
      ASSERT_TRUE(std::filesystem::copy_file(original, high));
      block.set_id(last - 3);
      moved = true;
      break;
    }
  }
  ASSERT_TRUE(moved);
  auto reopened = Segment::Open(path_, schema, near_limit, ids_, deletes_,
                                versions_, SegmentOptions{true, GetParam()});
  ASSERT_TRUE(reopened) << reopened.error().message();
  const std::vector<std::string> occupied{
      FileHelper::MakeVectorIndexPath(path_, "left", 2, last - 2),
      FileHelper::MakeVectorIndexPath(path_, "right", 2, last)};
  for (const auto &path : occupied) {
    ASSERT_TRUE(DurableFile::Replace(path, "keep").status.ok());
  }
  auto failed = SegmentTask::CreateCreateVectorIndexTask(
      {*reopened, "", nullptr, 1, versions_->fts_retirement()});
  auto status = SegmentHelper::Execute(failed);
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code()) << status.message();
  auto &partial = std::get<CreateVectorIndexTask>(failed->task_info());
  EXPECT_TRUE(partial.output_vector_indexers_.empty());
  const auto first =
      FileHelper::MakeVectorIndexPath(path_, "left", 2, last - 1);
  // create_all_vector_indexes() reclaims earlier completed columns via its
  // local artifact guard before returning the error.
  EXPECT_FALSE(std::filesystem::exists(first));
  failed.reset();
  versions_->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(first));
  for (const auto &path : occupied) {
    std::string contents;
    std::ifstream(path) >> contents;
    EXPECT_EQ("keep", contents);
  }

  auto drop = SegmentTask::CreateDropVectorIndexTask({*source, "left", true});
  ASSERT_TRUE(SegmentHelper::Execute(drop).ok());
  const auto &dropped = std::get<DropVectorIndexTask>(drop->task_info());
  EXPECT_NE(nullptr, dropped.candidate_);
  EXPECT_TRUE(dropped.output_vector_indexers_.empty());
  ASSERT_TRUE(schema.drop_index("left").ok());
  auto reader =
      Segment::Open(path_, schema, *dropped.output_segment_meta_, ids_,
                    deletes_, versions_, SegmentOptions{true, GetParam()});
  ASSERT_TRUE(reader) << reader.error().message();
}

TEST_P(FtsSegmentPublicationTest,
       FailedVectorCommitDiscardsCandidateAndUncertainCommitPreservesIt) {
  CollectionSchema schema = schema_;
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, 4, false,
      std::make_shared<HnswIndexParams>(MetricType::L2)));
  auto created = Segment::CreateAndOpen(
      path_, schema, 2, 200, ids_, deletes_, versions_,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(created);
  auto source = *created;
  Doc doc;
  doc.set_pk("vector-candidate");
  doc.set("text", std::string("beta"));
  doc.set<std::vector<float>>("vector", std::vector<float>(4, 1.0f));
  ASSERT_TRUE(source->insert(doc).ok());
  auto sealed = source->prepare_fts_seal();
  ASSERT_TRUE(sealed);
  auto version = versions_->get_current_version();
  version.set_schema(schema);
  ASSERT_TRUE(version.add_persisted_segment_meta(sealed->metadata).ok());
  ASSERT_TRUE(versions_->commit(version).ok());
  source->publish_fts_seal(std::move(*sealed));
  const auto old_path =
      source->get_vector_indexer("vector").front()->index_file_path();
  for (bool uncertain : {false, true}) {
    auto task = SegmentTask::CreateCreateVectorIndexTask(
        {source, "", nullptr, 1, versions_->fts_retirement()});
    ASSERT_TRUE(SegmentHelper::Execute(task).ok());
    auto &built = std::get<CreateVectorIndexTask>(task->task_info());
    ASSERT_FALSE(built.output_file_owners_.empty());
    EXPECT_TRUE(built.output_vector_indexers_.empty());
    EXPECT_TRUE(built.output_quant_vector_indexers_.empty());
    auto candidate = Segment::Open(
        path_, schema, *built.output_segment_meta_, ids_, deletes_, versions_,
        SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
    ASSERT_TRUE(candidate);
    const auto new_path =
        (*candidate)->get_vector_indexer("vector").front()->index_file_path();
    ASSERT_NE(old_path, new_path);
    version = versions_->get_current_version();
    ASSERT_TRUE(
        version.update_persisted_segment_meta(built.output_segment_meta_).ok());
    auto status = versions_->checkpoint(
        version, [&](auto stage, const std::string &path) {
          if (path == ailego::FileHelper::PathJoin(path_, "manifest.current") &&
              stage == (uncertain ? DurableFile::Stage::kDirectorySync
                                  : DurableFile::Stage::kWrite)) {
            return Status::InternalError("injected vector commit failure");
          }
          return Status::OK();
        });
    ASSERT_FALSE(status.ok());
    ASSERT_EQ(uncertain, versions_->requires_recovery());
    if (uncertain) {
      built.preserve_files();
    }
    task.reset();
    // Preopened candidate readers must pin the file until they are discarded.
    EXPECT_TRUE(std::filesystem::exists(new_path));
    candidate->reset();
    versions_->fts_retirement()->retry();
    EXPECT_EQ(uncertain, std::filesystem::exists(new_path));
    EXPECT_TRUE(std::filesystem::exists(old_path));
    ASSERT_NE(nullptr, source->fetch(200));
    if (uncertain) {
      auto recovered = VersionManager::Recovery(path_);
      ASSERT_TRUE(recovered);
      auto reopened = Segment::Open(
          path_, schema, *version.persisted_segment_metas().back(), ids_,
          deletes_, *recovered,
          SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
      ASSERT_TRUE(reopened) << reopened.error().message();
      EXPECT_NE(nullptr, (*reopened)->fetch(200));
    }
  }
}

TEST_P(FtsSegmentPublicationTest, MultiFieldDdlKeepsOtherFieldAndOldReader) {
  const auto root = path_ + "/multi";
  ASSERT_TRUE(FileHelper::CreateDirectory(root));
  CollectionSchema schema{"multi"};
  auto params = std::make_shared<FtsIndexParams>("whitespace");
  schema.add_field(
      std::make_shared<FieldSchema>("text", DataType::STRING, true, params));
  schema.add_field(
      std::make_shared<FieldSchema>("title", DataType::STRING, true, params));
  schema.add_field(
      std::make_shared<FieldSchema>("extra", DataType::STRING, true));
  Version initial;
  initial.set_schema(schema);
  initial.set_enable_mmap(GetParam());
  auto versions = VersionManager::Create(root, initial);
  ASSERT_TRUE(versions.has_value());
  auto ids = IDMap::CreateAndOpen(
      "multi", FileHelper::MakeFilePath(root, FileID::ID_FILE, 0), true, false);
  ASSERT_NE(nullptr, ids);
  auto deletes = std::make_shared<DeleteStore>("multi");
  auto segment = Segment::CreateAndOpen(
      root, schema, 0, 100, ids, deletes, *versions,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(segment.has_value());
  for (int i = 0; i < 2; ++i) {
    Doc doc;
    doc.set_pk(std::to_string(i));
    doc.set("text", std::string(i == 0 ? "alpha beta" : ""));
    if (i == 0) {
      doc.set("title", std::string("title"));
    }
    doc.set("extra", std::string("New-Token"));
    ASSERT_TRUE((*segment)->insert(doc).ok());
  }
  auto prepared = (*segment)->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value());
  const auto old_path = prepared->indexer->working_dir();
  auto candidate = (*versions)->get_current_version();
  ASSERT_TRUE(candidate.add_persisted_segment_meta(prepared->metadata).ok());
  candidate.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE((*versions)->commit(candidate).ok());
  (*segment)->publish_fts_seal(std::move(*prepared));
  auto old_reader = (*segment)->get_fts_indexer("text");
  fts::format::Identity title_identity;
  {
    auto title = (*segment)->open_fts_source("title", workspace_);
    ASSERT_TRUE(title.has_value());
    title_identity = (*title)->metadata().incarnation;
  }
  SegmentMeta::Ptr changed;
  FtsIndexer::Ptr indexer;
  auto status = (*segment)->drop_fts_index("text", &changed, &indexer);
  ASSERT_TRUE(status.ok()) << status.message();
  schema.get_field("text")->set_index_params(nullptr);
  candidate = (*versions)->get_current_version();
  candidate.set_schema(schema);
  ASSERT_TRUE(candidate.update_persisted_segment_meta(changed).ok());
  ASSERT_TRUE((*versions)->commit(candidate).ok());
  const auto retirement = (*versions)->fts_retirement();
  const auto before = retirement->retired_bytes();
  ASSERT_TRUE((*segment)->reload_fts_index(schema, changed, indexer).ok());
  EXPECT_EQ(before + std::filesystem::file_size(old_path),
            retirement->retired_bytes());
  indexer.reset();
  auto title = (*segment)->open_fts_source("title", workspace_);
  ASSERT_TRUE(title.has_value());
  EXPECT_EQ(title_identity, (*title)->metadata().incarnation);
  EXPECT_EQ(1, (*title)->statistics().scoring_documents);
  EXPECT_EQ(nullptr, (*segment)->get_fts_indexer("text"));
  EXPECT_TRUE(std::filesystem::exists(old_path));
  auto old = old_reader->search(fts::TermNode("beta"), {});
  ASSERT_TRUE(old.has_value());
  EXPECT_EQ(1, old->size());
  old_reader.reset();
  (*versions)->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(old_path));
  fts::format::Identity extra_identity{};
  for (const auto &tokenizer : {"whitespace", "standard"}) {
    auto new_params = std::make_shared<FtsIndexParams>(tokenizer);
    status = (*segment)->create_fts_index(
        "extra", new_params, (*versions)->use_fts_runs(), &changed, &indexer);
    ASSERT_TRUE(status.ok()) << status.message();
    schema.get_field("extra")->set_index_params(new_params);
    candidate = (*versions)->get_current_version();
    candidate.set_schema(schema);
    ASSERT_TRUE(candidate.update_persisted_segment_meta(changed).ok());
    ASSERT_TRUE((*versions)->commit(candidate).ok());
    ASSERT_TRUE((*segment)->reload_fts_index(schema, changed, indexer).ok());
    indexer.reset();
    auto extra = (*segment)->open_fts_source("extra", workspace_);
    ASSERT_TRUE(extra.has_value());
    EXPECT_NE(extra_identity, (*extra)->metadata().incarnation);
    extra_identity = (*extra)->metadata().incarnation;
    auto unchanged = (*segment)->open_fts_source("title", workspace_);
    ASSERT_TRUE(unchanged.has_value());
    EXPECT_EQ(title_identity, (*unchanged)->metadata().incarnation);
    EXPECT_EQ(1, (*unchanged)->statistics().scoring_documents);
    auto found = (*segment)->fts_search("extra", fts::TermNode("new"), {});
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(std::string(tokenizer) == "standard" ? 2 : 0, found->size());
  }
}

TEST_P(FtsSegmentPublicationTest, CollectionDdlAndClosedBackupReopen) {
  ailego::File lock;
  ASSERT_TRUE(lock.create((path_ + "/LOCK").c_str(), 0));
  lock.close();
  ASSERT_TRUE(
      deletes_->flush(FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0))
          .ok());
  auto manager = std::make_shared<SegmentManager>();
  auto status = manager->switch_fts_writer(
      &segment_, versions_,
      [&](uint64_t minimum) -> Result<SegmentManager::FtsSuccessor> {
        auto next = Segment::CreateAndOpen(
            path_, schema_, 1, minimum, ids_, deletes_, versions_,
            SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
        if (!next) {
          return tl::make_unexpected(next.error());
        }
        return SegmentManager::FtsSuccessor{*next, 2};
      });
  ASSERT_TRUE(status.ok()) << status.message();
  segment_.reset();
  manager.reset();
  ids_.reset();
  versions_.reset();
  deletes_.reset();
  auto collection = Collection::Open(path_, CollectionOptions{});
  ASSERT_TRUE(collection.has_value()) << collection.error().message();
  SearchQuery query;
  query.topk_ = 10;
  query.target_.field_name_ = "text";
  FtsClause clause;
  clause.query_string_ = "beta";
  query.target_.clause_ = clause;
  auto before = (*collection)->query(query);
  ASSERT_TRUE(before.has_value());
  ASSERT_EQ(2, before->size());
  // Force the authority write to fail after candidates have been built and
  // preopened. The visible schema and old result must remain usable for retry.
  ASSERT_TRUE(
      std::filesystem::create_directory(path_ + "/manifest.current.pending"));
  status =
      (*collection)
          ->create_index("text", std::make_shared<FtsIndexParams>("standard"));
  EXPECT_FALSE(status.ok());
  auto unchanged = (*collection)->schema();
  ASSERT_TRUE(unchanged.has_value());
  EXPECT_EQ("whitespace", std::dynamic_pointer_cast<FtsIndexParams>(
                              unchanged->get_field("text")->index_params())
                              ->tokenizer_name());
  auto still_old = (*collection)->query(query);
  ASSERT_TRUE(still_old.has_value());
  ASSERT_EQ(before->size(), still_old->size());
  for (size_t i = 0; i < before->size(); ++i) {
    EXPECT_EQ((*before)[i]->pk(), (*still_old)[i]->pk());
    EXPECT_EQ((*before)[i]->score(), (*still_old)[i]->score());
  }
  ASSERT_TRUE(std::filesystem::remove(path_ + "/manifest.current.pending"));
  status =
      (*collection)
          ->create_index("text", std::make_shared<FtsIndexParams>("standard"));
  ASSERT_TRUE(status.ok()) << status.message();
  auto after = (*collection)->query(query);
  ASSERT_TRUE(after.has_value()) << after.error().message();
  ASSERT_EQ(before->size(), after->size());
  for (size_t i = 0; i < before->size(); ++i) {
    EXPECT_EQ((*before)[i]->pk(), (*after)[i]->pk());
    EXPECT_EQ((*before)[i]->score(), (*after)[i]->score());
  }
  status = (*collection)
               ->add_column(std::make_shared<FieldSchema>(
                                "number", DataType::INT32, false,
                                std::make_shared<InvertIndexParams>()),
                            "7");
  ASSERT_TRUE(status.ok()) << status.message();
  query.filter_ = "number = 7";
  for (bool drop : {true, false}) {
    ASSERT_TRUE(
        std::filesystem::create_directory(path_ + "/manifest.current.pending"));
    status =
        drop ? (*collection)->drop_column("number")
             : (*collection)
                   ->alter_column("number", "",
                                  std::make_shared<FieldSchema>(
                                      "number", DataType::INT64, false,
                                      std::make_shared<InvertIndexParams>()));
    EXPECT_FALSE(status.ok());
    auto unchanged_schema = (*collection)->schema();
    ASSERT_TRUE(unchanged_schema.has_value());
    ASSERT_NE(nullptr, unchanged_schema->get_field("number"));
    EXPECT_EQ(DataType::INT32,
              unchanged_schema->get_field("number")->data_type());
    ASSERT_TRUE((*collection)->close().ok());
    collection->reset();
    collection = Collection::Open(path_, CollectionOptions{});
    ASSERT_TRUE(collection.has_value()) << collection.error().message();
    auto preserved = (*collection)->query(query);
    ASSERT_TRUE(preserved.has_value()) << preserved.error().message();
    EXPECT_EQ(2, preserved->size());
    ASSERT_TRUE(std::filesystem::remove(path_ + "/manifest.current.pending"));
  }
  status = (*collection)
               ->alter_column("number", "",
                              std::make_shared<FieldSchema>(
                                  "number", DataType::INT64, false,
                                  std::make_shared<InvertIndexParams>()));
  ASSERT_TRUE(status.ok()) << status.message();
  auto altered = (*collection)->query(query);
  ASSERT_TRUE(altered.has_value()) << altered.error().message();
  EXPECT_EQ(2, altered->size());
  ASSERT_TRUE((*collection)->drop_column("number").ok());
  query.filter_.clear();
  ASSERT_TRUE((*collection)->drop_index("text").ok());
  auto missing = (*collection)->query(query);
  EXPECT_FALSE(missing.has_value());
  status = (*collection)
               ->create_index("text",
                              std::make_shared<FtsIndexParams>("whitespace"));
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();

  // A closed backup includes the fixed authority and its complete file set.
  // It must remain readable after the original collection is removed.
  const auto backup = path_ + ".backup";
  FileHelper::RemoveDirectory(backup);
  std::error_code error;
  std::filesystem::copy(path_, backup, std::filesystem::copy_options::recursive,
                        error);
  ASSERT_FALSE(error) << error.message();
  ASSERT_TRUE(FileHelper::RemoveDirectory(path_));
  auto reopened =
      Collection::Open(backup, CollectionOptions{true, !GetParam()});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto restored = (*reopened)->query(query);
  ASSERT_TRUE(restored.has_value()) << restored.error().message();
  ASSERT_EQ(before->size(), restored->size());
  for (size_t i = 0; i < before->size(); ++i) {
    EXPECT_EQ((*before)[i]->pk(), (*restored)[i]->pk());
    EXPECT_EQ((*before)[i]->score(), (*restored)[i]->score());
  }
  auto recovered = VersionManager::Recovery(backup);
  ASSERT_TRUE(recovered.has_value());
  for (const auto &meta :
       (*recovered)->get_current_version().persisted_segment_metas()) {
    bool custom = false;
    for (const auto &block : meta->persisted_blocks()) {
      custom = custom || block.fts_base_.has_value();
    }
    EXPECT_TRUE(custom);
  }
  ASSERT_TRUE((*reopened)->close().ok());
  reopened->reset();
  FileHelper::RemoveDirectory(backup);
}

TEST_P(FtsSegmentPublicationTest, SourceCheckpointKeepsPinnedDeleteSnapshot) {
  ASSERT_TRUE(
      deletes_->flush(FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 0))
          .ok());
  ASSERT_TRUE(segment_->checkpoint_for_fts().ok());
  auto snapshot = versions_->get_current_version();
  ASSERT_FALSE(versions_->uses_commit_record());
  const auto old_delete = FileHelper::MakeFilePath(
      path_, FileID::DELETE_FILE, snapshot.delete_snapshot_path_suffix());
  ASSERT_TRUE(segment_->Delete("a").ok());
  auto prepared = segment_->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
  EXPECT_TRUE(std::filesystem::exists(old_delete));
  snapshot = Version{};
  versions_->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(old_delete));
}

TEST_P(FtsSegmentPublicationTest,
       CustomCheckpointIncludesScalarVectorAndDeletes) {
  const auto root = path_ + "/mixed";
  ASSERT_TRUE(FileHelper::CreateDirectory(root));
  CollectionSchema schema{"mixed"};
  schema.add_field(std::make_shared<FieldSchema>(
      "text", DataType::STRING, false,
      std::make_shared<FtsIndexParams>("whitespace")));
  schema.add_field(std::make_shared<FieldSchema>(
      "number", DataType::INT32, false, std::make_shared<InvertIndexParams>()));
  schema.add_field(std::make_shared<FieldSchema>(
      "vector", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  Version initial;
  initial.set_schema(schema);
  initial.set_enable_mmap(GetParam());
  auto versions = VersionManager::Create(root, initial);
  ASSERT_TRUE(versions.has_value());
  auto ids = IDMap::CreateAndOpen(
      "mixed", FileHelper::MakeFilePath(root, FileID::ID_FILE, 0), true, false);
  ASSERT_NE(nullptr, ids);
  auto deletes = std::make_shared<DeleteStore>("mixed");
  ASSERT_TRUE(
      deletes->flush(FileHelper::MakeFilePath(root, FileID::DELETE_FILE, 0))
          .ok());
  ailego::File lock;
  ASSERT_TRUE(lock.create(root + "/LOCK", 0));
  lock.close();
  auto created = Segment::CreateAndOpen(
      root, schema, 0, 100, ids, deletes, *versions,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(created.has_value()) << created.error().message();
  auto writing = std::move(*created);
  for (int i = 0; i < 3; ++i) {
    Doc doc;
    doc.set_pk(std::to_string(i));
    doc.set("text", std::string(i == 0 ? "alpha beta" : "beta"));
    doc.set<int32_t>("number", i);
    doc.set<std::vector<float>>("vector",
                                std::vector<float>(4, static_cast<float>(i)));
    ASSERT_TRUE(writing->insert(doc).ok());
  }
  ASSERT_TRUE(writing->Delete("0").ok());
  auto manager = std::make_shared<SegmentManager>();
  auto old_column = writing->get_scalar_indexer("number");
  ASSERT_TRUE(old_column);
  std::string source_directory;
  for (const auto &block : writing->meta()->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR_INDEX) {
      source_directory = FileHelper::MakeInvertIndexPath(root, 0, block.id());
    }
  }
  ASSERT_FALSE(source_directory.empty());
  // Lose the prepared objects before the first commit record. Reopening the
  // old authority must remove a real RocksDB checkpoint while retaining the
  // mutable DB and all of its rows.
  std::string abandoned;
  {
    auto prepared = writing->prepare_fts_seal();
    ASSERT_TRUE(prepared) << prepared.error().message();
    ASSERT_TRUE(prepared->scalar);
    for (const auto &block : prepared->metadata->persisted_blocks()) {
      if (block.type() == BlockType::SCALAR_INDEX) {
        ASSERT_TRUE(block.managed_scalar_directory_);
        const auto directory = ScalarIndexDirectory::ForBlock(
            FileHelper::MakeSegmentPath(root, 0), block);
        abandoned = directory.root;
        ASSERT_TRUE(
            std::filesystem::is_regular_file(directory.db + "/CURRENT"));
      }
    }
    prepared->preserve_files();
  }
  ASSERT_FALSE(abandoned.empty());
  auto recovered = VersionManager::Recovery(root);
  ASSERT_TRUE(recovered) << recovered.error().message();
  ASSERT_FALSE((*recovered)->uses_commit_record());
  ASSERT_TRUE((*recovered)->reclaim_unreferenced_files().ok());
  EXPECT_FALSE(std::filesystem::exists(abandoned));
  EXPECT_TRUE(std::filesystem::is_directory(source_directory));
  auto refused = manager->switch_fts_writer(
      &writing, *versions,
      [](uint64_t) -> Result<SegmentManager::FtsSuccessor> {
        return tl::make_unexpected(
            Status::InternalError("injected switch failure"));
      });
  ASSERT_FALSE(refused.ok());
  EXPECT_FALSE(old_column->is_sealed());
  // Both FTS and scalar candidates were ready; the original still accepts rows.
  Doc extra;
  extra.set_pk("after-failure");
  extra.set("text", std::string("after"));
  extra.set<int32_t>("number", -1);
  extra.set<std::vector<float>>("vector", std::vector<float>(4, -1.0f));
  ASSERT_TRUE(writing->insert(extra).ok());
  auto status = manager->switch_fts_writer(
      &writing, *versions,
      [&](uint64_t minimum) -> Result<SegmentManager::FtsSuccessor> {
        auto next = Segment::CreateAndOpen(
            root, schema, 1, minimum, ids, deletes, *versions,
            SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
        if (!next) {
          return tl::make_unexpected(next.error());
        }
        return SegmentManager::FtsSuccessor{*next, 2};
      });
  ASSERT_TRUE(status.ok()) << status.message();
  auto column = manager->get_segments().front()->get_scalar_indexer("number");
  ASSERT_TRUE(column && column->is_sealed());
  int32_t value = 2;
  uint64_t total = 0, matching = 0;
  ASSERT_TRUE(
      column
          ->evaluate_ratio(std::string(reinterpret_cast<const char *>(&value),
                                       sizeof(value)),
                           CompareOp::LT, &total, &matching)
          .ok());
  EXPECT_EQ(4u, total);
  EXPECT_GT(matching, 0u);
  EXPECT_TRUE(std::filesystem::is_directory(source_directory));
  const auto charged = (*versions)->fts_retirement()->retired_bytes();
  EXPECT_GT(charged, 0u);
  old_column.reset();
  (*versions)->fts_retirement()->retry();
  EXPECT_LT((*versions)->fts_retirement()->retired_bytes(), charged);
  EXPECT_FALSE(std::filesystem::exists(source_directory));
  column.reset();
  writing.reset();
  manager.reset();
  ids.reset();
  versions->reset();
  deletes.reset();
  for (bool read_only : {false, true}) {
    auto collection =
        Collection::Open(root, CollectionOptions{read_only, !GetParam()});
    ASSERT_TRUE(collection.has_value()) << collection.error().message();
    SearchQuery text;
    text.topk_ = 10;
    text.target_.field_name_ = "text";
    FtsClause clause;
    clause.query_string_ = "beta";
    text.target_.clause_ = clause;
    text.filter_ = "number >= 0";
    auto result = (*collection)->query(text);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(2, result->size());
    for (const auto &doc : *result) {
      EXPECT_NE("0", doc->pk());
    }
    SearchQuery vector;
    vector.topk_ = 1;
    vector.target_.field_name_ = "vector";
    const std::vector<float> values(4, 1.0f);
    vector.target_.set_vector(
        std::string(reinterpret_cast<const char *>(values.data()),
                    values.size() * sizeof(float)));
    vector.filter_ = "number = 1";
    auto nearest = (*collection)->query(vector);
    ASSERT_TRUE(nearest.has_value()) << nearest.error().message();
    ASSERT_EQ(1, nearest->size());
    EXPECT_EQ("1", (*nearest)[0]->pk());
    if (!read_only) {
      EXPECT_EQ(0, (*nearest)[0]->score());
      auto added = (*collection)
                       ->add_column(std::make_shared<FieldSchema>(
                                        "plain", DataType::INT32, true),
                                    "", AddColumnOptions{});
      ASSERT_TRUE(added.ok()) << added.message();
      auto changed =
          (*collection)
              ->create_index("vector",
                             std::make_shared<HnswIndexParams>(
                                 MetricType::L2, 16, 20, QuantizeType::FP16));
      ASSERT_TRUE(changed.ok()) << changed.message();
      changed = (*collection)->drop_index("vector");
      ASSERT_TRUE(changed.ok()) << changed.message();
    }
    ASSERT_TRUE((*collection)->close().ok());
  }
}

TEST_P(FtsSegmentPublicationTest,
       UncertainCommitFreezesWritesAndKeepsBothFiles) {
  auto prepared = segment_->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value());
  auto candidate = versions_->get_current_version();
  ASSERT_TRUE(candidate.add_persisted_segment_meta(prepared->metadata).ok());
  candidate.reset_writing_segment_meta(nullptr);
  unsigned authority_syncs = 0;
  auto status =
      versions_->commit(candidate, [&](auto stage, const std::string &path) {
        if (stage == DurableFile::Stage::kDirectorySync &&
            path == ailego::FileHelper::PathJoin(path_, "manifest.current") &&
            ++authority_syncs == 2) {
          return Status::InternalError("injected uncertain authority");
        }
        return Status::OK();
      });
  ASSERT_FALSE(status.ok());
  ASSERT_TRUE(versions_->requires_recovery());
  prepared->indexer->preserve_files();
  const auto candidate_path = prepared->indexer->working_dir();
  const auto source_path =
      segment_->get_fts_indexer("text")->ctx()->db_->GetName();
  Doc doc;
  doc.set_pk("c");
  doc.set("text", std::string("beta"));
  EXPECT_FALSE(segment_->insert(doc).ok());
  EXPECT_FALSE(segment_->upsert(doc).ok());
  doc.set_pk("a");
  EXPECT_FALSE(segment_->update(doc).ok());
  EXPECT_FALSE(segment_->Delete("a").ok());
  EXPECT_FALSE(segment_->Delete(100).ok());
  EXPECT_FALSE(segment_->flush().ok());
  segment_.reset();
  prepared->indexer.reset();
  EXPECT_TRUE(std::filesystem::exists(candidate_path));
  EXPECT_TRUE(std::filesystem::exists(source_path));
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(
      1, (*recovered)->get_current_version().persisted_segment_metas().size());
}

TEST_P(FtsSegmentPublicationTest,
       CheckpointSyncFailureRetainsPendingDeletesForRetry) {
  ASSERT_TRUE(segment_->flush().ok());
  std::string forward;
  for (const auto &block : segment_->meta()->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      forward =
          FileHelper::MakeForwardBlockPath(path_, 0, block.id(), !GetParam());
      break;
    }
  }
  ASSERT_FALSE(forward.empty());
  ASSERT_TRUE(segment_->Delete("a").ok());
  // Keep the native reader open, but make the checkpoint's required file sync
  // fail after the new deletion snapshot has been written.
  auto failed = segment_->prepare_fts_seal([&](auto stage, const auto &path) {
    return stage == DurableFile::Stage::kFileSync && path == forward
               ? Status::InternalError("injected forward sync failure")
               : Status::OK();
  });
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ("injected forward sync failure", failed.error().message());
  EXPECT_FALSE(std::filesystem::exists(
      FileHelper::MakeFilePath(path_, FileID::DELETE_FILE, 1)));
  auto retry = segment_->prepare_fts_seal();
  ASSERT_TRUE(retry.has_value()) << retry.error().message();
  auto version = versions_->get_current_version();
  EXPECT_EQ(1, version.delete_snapshot_path_suffix());
  auto recovered_deletes = DeleteStore::CreateAndLoad(
      "fts", FileHelper::MakeFilePath(path_, FileID::DELETE_FILE,
                                      version.delete_snapshot_path_suffix()));
  ASSERT_NE(nullptr, recovered_deletes);
  EXPECT_TRUE(recovered_deletes->is_deleted(100));
}

TEST_P(FtsSegmentPublicationTest, ReopenedWriterConfirmsDurableBlocksOnce) {
  ASSERT_TRUE(segment_->migrate_fts_writer().ok());
  auto meta = versions_->get_current_version().writing_segment_meta();
  segment_.reset();
  auto opened =
      Segment::Open(path_, schema_, *meta, ids_, deletes_, versions_,
                    SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(opened) << opened.error().message();
  segment_ = std::move(*opened);
#ifndef _WIN32
  std::string forward;
  for (const auto &block : meta->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      forward = FileHelper::MakeForwardBlockPath(path_, meta->id(), block.id(),
                                                 !GetParam());
      break;
    }
  }
  ASSERT_FALSE(forward.empty());
  // POSIX allows renaming the open forward file. These empty checkpoints do
  // not publish a manifest; the original inode remains available throughout.
  const auto held = forward + ".held";
  for (bool confirmed : {false, true}) {
    std::error_code error;
    std::filesystem::rename(forward, held, error);
    ASSERT_FALSE(error) << error.message();
    auto status = segment_->checkpoint_for_fts();
    std::filesystem::rename(held, forward, error);
    ASSERT_FALSE(error) << error.message();
    EXPECT_EQ(confirmed, status.ok()) << status.message();
    ASSERT_TRUE(segment_->checkpoint_for_fts().ok());
  }
#endif
  ASSERT_TRUE(segment_->checkpoint_for_fts().ok());
  insert("after", "after");
  ASSERT_TRUE(segment_->flush().ok());
  EXPECT_EQ(3u, segment_->meta()->writing_fts_checkpoint()->row_frontier);
}

TEST_P(FtsSegmentPublicationTest,
       ForwardReopenFailureCanRetryWithoutOverwritingSourceRows) {
  const auto block = *segment_->meta()->writing_forward_block();
  const auto forward =
      FileHelper::MakeForwardBlockPath(path_, 0, block.id(), !GetParam());
  // Let the writer finish its file, then fail opening the immutable reader.
  // Retry against the same completed file.
  auto failed = segment_->prepare_fts_seal([&](auto stage, const auto &path) {
    return stage == DurableFile::Stage::kOpenReader && path == forward
               ? Status::InternalError("injected forward reopen failure")
               : Status::OK();
  });
  ASSERT_FALSE(failed.has_value());
  EXPECT_EQ("injected forward reopen failure", failed.error().message());
  auto retry = segment_->prepare_fts_seal();
  ASSERT_TRUE(retry.has_value()) << retry.error().message();
  insert("c", "beta");
  retry = segment_->prepare_fts_seal();
  ASSERT_TRUE(retry.has_value()) << retry.error().message();
  auto candidate = versions_->get_current_version();
  ASSERT_TRUE(candidate.add_persisted_segment_meta(retry->metadata).ok());
  candidate.reset_writing_segment_meta(nullptr);
  ASSERT_TRUE(versions_->commit(candidate).ok());
  auto metadata = retry->metadata;
  segment_->publish_fts_seal(std::move(*retry));
  segment_.reset();
  auto reopened =
      Segment::Open(path_, schema_, *metadata, ids_, deletes_, versions_,
                    SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  std::vector<int64_t> ids{0, 1, 2};
  ASSERT_TRUE((*reopened)->get_global_doc_ids(ids).ok());
  EXPECT_EQ((std::vector<int64_t>{100, 101, 102}), ids);
}

TEST_P(FtsSegmentPublicationTest,
       WriterSwitchPublishesPreparedManagerAndSuccessor) {
  SegmentManager segments;
  const auto original = segment_;
  auto old_query = original->get_fts_indexer("text");
  const auto old_path = old_query->ctx()->db_->GetName();
  auto create =
      [&](uint64_t min_doc_id) -> Result<SegmentManager::FtsSuccessor> {
    EXPECT_EQ(original, segment_);
    EXPECT_EQ(0, segments.segment_count());
    EXPECT_TRUE(original->meta()->has_writing_forward_block());
    auto next = Segment::CreateAndOpen(
        path_, schema_, 1, min_doc_id, ids_, deletes_, versions_,
        SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
    if (!next) {
      return tl::make_unexpected(next.error());
    }
    return SegmentManager::FtsSuccessor{*next, 2};
  };
  auto status = segments.switch_fts_writer(&segment_, versions_, create);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(1, segment_->id());
  EXPECT_EQ(1, segments.segment_count());
  EXPECT_EQ(original, segments.get_segments()[0]);
  EXPECT_FALSE(original->meta()->has_writing_forward_block());
  EXPECT_TRUE(std::filesystem::exists(old_path));
  old_query.reset();
  versions_->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(old_path));
  insert("c", "beta");
  auto result = segment_->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(1, result->size());
  EXPECT_EQ(1, versions_->get_current_version().writing_segment_meta()->id());
  EXPECT_EQ(2, versions_->get_current_version().next_segment_id());
}

TEST_P(FtsSegmentPublicationTest, FailedSwitchDiscardsSuccessorAndCanRetry) {
  SegmentManager segments;
  const auto original = segment_;
  unsigned next_id = 1;
  auto create =
      [&](uint64_t min_doc_id) -> Result<SegmentManager::FtsSuccessor> {
    auto next = Segment::CreateAndOpen(
        path_, schema_, next_id++, min_doc_id, ids_, deletes_, versions_,
        SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
    if (!next) {
      return tl::make_unexpected(next.error());
    }
    return SegmentManager::FtsSuccessor{*next, next_id};
  };
  auto failed = segments.switch_fts_writer(
      &segment_, versions_, create, [&](auto stage, const std::string &path) {
        return stage == DurableFile::Stage::kRename &&
                       path == ailego::FileHelper::PathJoin(path_,
                                                            "manifest.current")
                   ? Status::InternalError("injected authority failure")
                   : Status::OK();
      });
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(original, segment_);
  EXPECT_EQ(0, segments.segment_count());
  EXPECT_FALSE(std::filesystem::exists(path_ + "/1"));
  EXPECT_FALSE(versions_->requires_recovery());
  insert("c", "beta");
  auto retry = segments.switch_fts_writer(&segment_, versions_, create);
  ASSERT_TRUE(retry.ok()) << retry.message();
  EXPECT_EQ(2, segment_->id());
  EXPECT_EQ(3, segments.get_segments()[0]->doc_count_snapshot());
}

TEST_P(FtsSegmentPublicationTest,
       UncertainSwitchRetainsSuccessorAndRecoversCommittedVersion) {
  SegmentManager segments;
  auto original = segment_;
  std::string custom_path;
  unsigned authority_syncs = 0;
  auto status = segments.switch_fts_writer(
      &segment_, versions_,
      [&](uint64_t min_doc_id) -> Result<SegmentManager::FtsSuccessor> {
        auto next = Segment::CreateAndOpen(
            path_, schema_, 1, min_doc_id, ids_, deletes_, versions_,
            SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
        if (!next) {
          return tl::make_unexpected(next.error());
        }
        return SegmentManager::FtsSuccessor{*next, 2};
      },
      [&](auto stage, const std::string &path) {
        if (stage == DurableFile::Stage::kRename &&
            path.find(".zfts") != std::string::npos) {
          custom_path = path;
        }
        if (stage == DurableFile::Stage::kDirectorySync &&
            path == ailego::FileHelper::PathJoin(path_, "manifest.current") &&
            ++authority_syncs == 2) {
          return Status::InternalError("injected uncertain switch");
        }
        return Status::OK();
      });
  ASSERT_FALSE(status.ok());
  ASSERT_TRUE(versions_->requires_recovery());
  EXPECT_EQ(original, segment_);
  EXPECT_EQ(0, segments.segment_count());
  EXPECT_TRUE(std::filesystem::exists(path_ + "/1"));
  ASSERT_FALSE(custom_path.empty());
  EXPECT_TRUE(std::filesystem::exists(custom_path));
  Doc doc;
  doc.set_pk("c");
  doc.set("text", std::string("beta"));
  EXPECT_FALSE(segment_->insert(doc).ok());
  original.reset();
  segment_.reset();
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  auto version = (*recovered)->get_current_version();
  ASSERT_EQ(1, version.persisted_segment_metas().size());
  ASSERT_NE(nullptr, version.writing_segment_meta());
  EXPECT_EQ(1, version.writing_segment_meta()->id());
  auto reopened = Segment::Open(
      path_, schema_, *version.persisted_segment_metas()[0], ids_, deletes_,
      *recovered, SegmentOptions{true, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  auto found = (*reopened)->fts_search("text", fts::TermNode("beta"), {});
  ASSERT_TRUE(found.has_value());
  EXPECT_EQ(2, found->size());
  auto next = Segment::Open(
      path_, schema_, *version.writing_segment_meta(), ids_, deletes_,
      *recovered, SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(next.has_value()) << next.error().message();
  EXPECT_TRUE((*next)->insert(doc).ok());
}

TEST_P(FtsSegmentPublicationTest,
       AuthoritySwitchWithoutFtsKeepsSourceOnFailure) {
  const auto root = path_ + "/without-fts";
  ASSERT_TRUE(FileHelper::CreateDirectory(root));
  CollectionSchema schema{"without_fts"};
  schema.add_field(std::make_shared<FieldSchema>(
      "number", DataType::INT32, false, std::make_shared<InvertIndexParams>()));
  Version initial;
  initial.set_schema(schema);
  initial.set_enable_mmap(GetParam());
  auto versions = VersionManager::Create(root, initial);
  ASSERT_TRUE(versions.has_value());
  auto ids = IDMap::CreateAndOpen(
      "without_fts", FileHelper::MakeFilePath(root, FileID::ID_FILE, 0), true,
      false);
  ASSERT_NE(nullptr, ids);
  auto deletes = std::make_shared<DeleteStore>("without_fts");
  auto created = Segment::CreateAndOpen(
      root, schema, 0, 0, ids, deletes, *versions,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(created.has_value());
  auto writing = *created;
  Doc doc;
  doc.set_pk("one");
  doc.set<int32_t>("number", 7);
  ASSERT_TRUE(writing->insert(doc).ok());
  ASSERT_TRUE(writing->checkpoint_for_fts().ok());
  ASSERT_TRUE((*versions)->commit((*versions)->get_current_version()).ok());
  SegmentManager manager;
  SegmentID next_id = 1;
  auto successor =
      [&](uint64_t minimum) -> Result<SegmentManager::FtsSuccessor> {
    auto next = Segment::CreateAndOpen(
        root, schema, next_id++, minimum, ids, deletes, *versions,
        SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
    if (!next) {
      return tl::make_unexpected(next.error());
    }
    return SegmentManager::FtsSuccessor{*next, next_id};
  };
  auto status = manager.switch_fts_writer(
      &writing, *versions, successor, [&](auto stage, const std::string &path) {
        return stage == DurableFile::Stage::kRename &&
                       path == ailego::FileHelper::PathJoin(root,
                                                            "manifest.current")
                   ? Status::InternalError("injected authority failure")
                   : Status::OK();
      });
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(0, writing->id());
  EXPECT_EQ(0, manager.segment_count());
  EXPECT_FALSE(std::filesystem::exists(root + "/1"));
  status = manager.switch_fts_writer(&writing, *versions, successor);
  ASSERT_TRUE(status.ok()) << status.message();
  ASSERT_EQ(1, manager.segment_count());
  auto recovered = VersionManager::Recovery(root);
  ASSERT_TRUE(recovered.has_value()) << recovered.error().message();
  EXPECT_EQ(writing->id(),
            (*recovered)->get_current_version().writing_segment_meta()->id());
  auto original = (*recovered)->get_current_version().persisted_segment_metas();
  ASSERT_EQ(1, original.size());
  EXPECT_EQ(1, original[0]->doc_count());

  // A post-rename sync failure leaves the new sealed scalar DB recoverable,
  // even when explicit authority survives the last FTS field being dropped.
  doc.set_pk("two");
  ASSERT_TRUE(writing->insert(doc).ok());
  const auto previous_writer = writing->id();
  status = manager.switch_fts_writer(
      &writing, *versions, successor, [&](auto stage, const std::string &path) {
        return stage == DurableFile::Stage::kDirectorySync &&
                       path == ailego::FileHelper::PathJoin(root,
                                                            "manifest.current")
                   ? Status::InternalError("injected uncertain authority")
                   : Status::OK();
      });
  ASSERT_FALSE(status.ok());
  ASSERT_TRUE((*versions)->requires_recovery());
  recovered = VersionManager::Recovery(root);
  ASSERT_TRUE(recovered) << recovered.error().message();
  const auto persisted =
      (*recovered)->get_current_version().persisted_segment_metas();
  auto sealed = std::find_if(
      persisted.begin(), persisted.end(),
      [&](const auto &meta) { return meta->id() == previous_writer; });
  ASSERT_NE(persisted.end(), sealed);
  auto reopened = Segment::Open(root, schema, **sealed, ids, deletes,
                                *recovered, SegmentOptions{true, GetParam()});
  ASSERT_TRUE(reopened) << reopened.error().message();
  auto column = (*reopened)->get_scalar_indexer("number");
  ASSERT_TRUE(column && column->is_sealed());
}

TEST_P(FtsSegmentPublicationTest, WalReplayRepairsInterruptedCheckpointStats) {
  ASSERT_TRUE(segment_->flush().ok());
  auto baseline = versions_->get_current_version();
  // Reproduce the durable boundary of an interrupted checkpoint: RocksDB
  // has the new row and statistics, while the authority still references the
  // previous forward checkpoint and the new document remains in its WAL.
  auto field = segment_->get_fts_indexer("text");
  ASSERT_TRUE(field->insert(2, "beta").has_value());
  ASSERT_TRUE(field->flush().has_value());
  ASSERT_TRUE(field->ctx()->flush().ok());
  field.reset();
  segment_.reset();
  auto metadata = baseline.writing_segment_meta();
  auto wal_path = FileHelper::MakeWalPath(
      path_, 0, metadata->writing_forward_block()->id());
  WalFilePtr wal;
  ASSERT_EQ(0, WalFile::CreateAndOpen(wal_path, WalOptions{0, true}, &wal));
  Doc doc;
  doc.set_pk("a");
  doc.set("text", std::string("beta"));
  // UPSERT records its predecessor as an UPDATE before the ID map advances.
  // The authoritative deletion snapshot still retains row 100.
  ASSERT_TRUE(ids_->upsert("a", 102).ok());
  doc.set_doc_id(100);
  doc.set_operator(Operator::UPDATE);
  auto bytes = doc.serialize();
  ASSERT_EQ(0, wal->append(std::string(bytes.begin(), bytes.end())));
  ASSERT_EQ(0, wal->close());
  wal.reset();
  auto reopened =
      Segment::Open(path_, schema_, *metadata, ids_, deletes_, versions_,
                    SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
  segment_ = *reopened;
  EXPECT_TRUE(deletes_->is_deleted(100));
  EXPECT_FALSE(deletes_->is_deleted(102));
  ASSERT_NE(nullptr, segment_->fetch(102));
  EXPECT_EQ(3, segment_->get_fts_indexer("text")->total_docs());
  EXPECT_EQ(4, segment_->get_fts_indexer("text")->total_tokens());
  auto prepared = segment_->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
}

TEST_P(FtsSegmentPublicationTest, DestroyWaitsForIndependentFtsQueryOwner) {
  for (bool custom : {false, true}) {
    if (!segment_) {
      auto next = Segment::CreateAndOpen(
          path_, schema_, 1, 102, ids_, deletes_, versions_,
          SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
      ASSERT_TRUE(next.has_value());
      segment_ = *next;
      insert("c", "beta");
    }
    ASSERT_TRUE(segment_->flush().ok());
    if (custom) {
      auto prepared = segment_->prepare_fts_seal();
      ASSERT_TRUE(prepared.has_value());
      auto candidate = versions_->get_current_version();
      ASSERT_TRUE(
          candidate.add_persisted_segment_meta(prepared->metadata).ok());
      candidate.reset_writing_segment_meta(nullptr);
      ASSERT_TRUE(versions_->commit(candidate).ok());
      segment_->publish_fts_seal(std::move(*prepared));
    }
    auto query = segment_->get_fts_indexer("text");
    auto directory = FileHelper::MakeSegmentPath(path_, segment_->id());
    auto candidate = versions_->get_current_version();
    candidate.reset_writing_segment_meta(nullptr);
    if (custom) {
      ASSERT_TRUE(candidate.remove_persisted_segment_meta(segment_->id()).ok());
    }
    ASSERT_TRUE(versions_->commit(candidate).ok());
    ASSERT_TRUE(segment_->destroy().ok());
    segment_.reset();
    EXPECT_TRUE(std::filesystem::exists(directory));
    auto found = query->search(fts::TermNode("beta"), {});
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(custom ? 1 : 2, found->size());
    query.reset();
    versions_->fts_retirement()->retry();
    EXPECT_FALSE(std::filesystem::exists(directory));
  }
}

TEST_P(FtsSegmentPublicationTest,
       RecoveryChargesPinnedDirectoriesUntilDeletion) {
  ASSERT_TRUE(segment_->flush().ok());
  auto version = versions_->get_current_version();
  version.reset_writing_segment_meta(segment_->meta());
  ASSERT_TRUE(versions_->commit(version).ok());
  ASSERT_TRUE(versions_->reclaim_unreferenced_files().ok());
  auto retirement = versions_->fts_retirement();
  const auto dir = FileHelper::MakeSegmentPath(path_, segment_->id());
  const auto orphan = dir + "/fts.999.rocksdb";
  ASSERT_TRUE(std::filesystem::create_directories(orphan + "/nested"));
  std::ofstream(orphan + "/one").put('a');
  std::ofstream(orphan + "/nested/two").put('b');
  std::filesystem::resize_file(orphan + "/nested/two", 65535);
  std::filesystem::create_directory_symlink(std::filesystem::absolute(path_),
                                            orphan + "/outside");
  auto pin = retirement->track(orphan, true, false);
  const auto baseline = retirement->retired_bytes();
  ASSERT_TRUE(versions_->reclaim_unreferenced_files().ok());
  EXPECT_EQ(baseline + 65536, retirement->retired_bytes());
  ASSERT_TRUE(versions_->reclaim_unreferenced_files().ok());
  EXPECT_EQ(baseline + 65536, retirement->retired_bytes());
  pin.reset();
  versions_->fts_retirement()->retry();
  EXPECT_EQ(baseline, retirement->retired_bytes());
  EXPECT_FALSE(std::filesystem::exists(orphan));
}

TEST_P(FtsSegmentPublicationTest, SuccessorFailureAndRepeatedSwitch) {
  SegmentManager segments;
  auto failed = segments.switch_fts_writer(
      &segment_, versions_,
      [](uint64_t) -> Result<SegmentManager::FtsSuccessor> {
        return tl::make_unexpected(Status::InternalError("injected create"));
      });
  ASSERT_FALSE(failed.ok());
  EXPECT_FALSE(versions_->requires_recovery());
  insert("c", "beta");
  unsigned next_id = 1;
  auto create =
      [&](uint64_t min_doc_id) -> Result<SegmentManager::FtsSuccessor> {
    auto next = Segment::CreateAndOpen(
        path_, schema_, next_id++, min_doc_id, ids_, deletes_, versions_,
        SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
    if (!next) {
      return tl::make_unexpected(next.error());
    }
    return SegmentManager::FtsSuccessor{*next, next_id};
  };
  auto status = segments.switch_fts_writer(&segment_, versions_, create);
  ASSERT_TRUE(status.ok()) << status.message();
  insert("d", "beta");
  ASSERT_TRUE(segment_->Delete("a").ok());
  // The authority already covers this immutable file. A second switch must
  // not reopen it for sync.
  const auto old = segments.get_segments().front();
  std::string forward;
  for (const auto &block : old->meta()->persisted_blocks()) {
    if (block.type() == BlockType::SCALAR) {
      forward = FileHelper::MakeForwardBlockPath(path_, old->id(), block.id(),
                                                 !GetParam());
      break;
    }
  }
  ASSERT_FALSE(forward.empty());
  auto reject_old_sync = [&](auto stage, const auto &path) {
    return stage == DurableFile::Stage::kFileSync && path == forward
               ? Status::InternalError("already published block synced again")
               : Status::OK();
  };
  auto rejected = old->checkpoint_for_fts(reject_old_sync);
  ASSERT_FALSE(rejected.ok());
  EXPECT_EQ("already published block synced again", rejected.message());
  status =
      segments.switch_fts_writer(&segment_, versions_, create, reject_old_sync);
  ASSERT_TRUE(status.ok()) << status.message();
  EXPECT_EQ(2, segments.segment_count());
  EXPECT_EQ(2, segment_->id());
  auto version = versions_->get_current_version();
  EXPECT_EQ(2, version.persisted_segment_metas().size());
  EXPECT_EQ(1, version.delete_snapshot_path_suffix());
  auto recovered = VersionManager::Recovery(path_);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(
      2, (*recovered)->get_current_version().persisted_segment_metas().size());
}


INSTANTIATE_TEST_SUITE_P(BothBackends, FtsSegmentPublicationTest,
                         testing::Values(false, true));

TEST_P(FtsSegmentPublicationTest,
       OversizedWalRecordIsRejectedBeforePreparation) {
  auto schema = schema_;
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, true))
                  .ok());
  auto path = path_ + "/retry";
  CollectionOptions options{false, GetParam()};
  auto db = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(db) << db.error().message();
  std::vector<Doc> docs;
  for (const char *key : {"first", "second", "third"}) {
    auto &doc = docs.emplace_back();
    doc.set_pk(key);
    doc.set("text", std::string(key));
  }
  auto accepted = (*db)->insert(docs);
  ASSERT_TRUE(accepted && accepted->size() == 3);
  for (const auto &row : *accepted) {
    ASSERT_TRUE(row.ok());
  }
  ASSERT_TRUE((*db)->flush().ok());
  auto deleted = (*db)->delete_({"first"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  docs.resize(1);
  docs.front().set_pk("too-large");
  docs.front().set("payload", std::string(64u << 20, 'x'));
  auto rejected = (*db)->insert(docs);
  ASSERT_TRUE(rejected && rejected->size() == 1);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, rejected->front().code());
  EXPECT_NE(rejected->front().message().find("epoch WAL payload limit"),
            std::string::npos);
  // The serialized row limit takes precedence over an invalid token and
  // must not freeze the current buffer or emit a direct run.
  docs.front().set("payload", std::string("small"));
  docs.front().set("text", std::string(WalOperation::kPayloadLimit, 'z'));
  rejected = (*db)->insert(docs);
  ASSERT_TRUE(rejected && rejected->size() == 1);
  EXPECT_NE(rejected->front().message().find("epoch WAL payload limit"),
            std::string::npos);
  ASSERT_TRUE((*db)->flush().ok());
  ASSERT_TRUE((*db)->close().ok());
  db->reset();
  db = Collection::Open(path, options);
  ASSERT_TRUE(db) << db.error().message();
  docs.front().set_pk("fourth");
  docs.front().set("text", std::string("fourth"));
  auto retried = (*db)->insert(docs);
  ASSERT_TRUE(retried && retried->size() == 1 && retried->front().ok());
  auto rows = (*db)->fetch({"second", "third", "fourth", "too-large", "first"});
  ASSERT_TRUE(rows);
  for (const char *key : {"second", "third", "fourth"}) {
    ASSERT_TRUE(rows->at(key)) << key;
    EXPECT_EQ(key, rows->at(key)->pk_ref());
    EXPECT_EQ(key, rows->at(key)->get_ref<std::string>("text"));
  }
  EXPECT_FALSE(rows->at("too-large"));
  EXPECT_FALSE(rows->at("first"));
}

TEST_P(FtsSegmentPublicationTest,
       OversizedWalRecordAtFullSegmentDoesNotRollOver) {
  constexpr int kSegmentLimit = 1000;
  auto schema = schema_;
  schema.set_max_doc_count_per_segment(kSegmentLimit);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "payload", DataType::STRING, true))
                  .ok());
  auto path = path_ + "/full_segment_wal_limit";
  CollectionOptions options{false, GetParam()};
  auto db = Collection::CreateAndOpen(path, schema, options);
  ASSERT_TRUE(db) << db.error().message();

  for (int base = 0; base < kSegmentLimit; base += 500) {
    std::vector<Doc> seed;
    seed.reserve(500);
    for (int i = base; i < base + 500; ++i) {
      auto &doc = seed.emplace_back();
      doc.set_pk("row_" + std::to_string(i));
      doc.set("text", "tok_" + std::to_string(i));
    }
    auto accepted = (*db)->insert(seed);
    ASSERT_TRUE(accepted && accepted->size() == 500u);
    for (const auto &row : *accepted) {
      ASSERT_TRUE(row.ok()) << row.message();
    }
  }
  // Writing segment 0 is now full (doc_count == 1000), and segment 1 does not
  // exist yet. Oversized INSERT/UPSERT/UPDATE must be rejected before sealing.
  ASSERT_TRUE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 0)));
  ASSERT_FALSE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 1)));

  std::vector<Doc> oversized(1);
  oversized.front().set_pk("too-large");
  oversized.front().set("text", std::string("ignored"));
  oversized.front().set("payload", std::string(64u << 20, 'x'));

  auto ins = (*db)->insert(oversized);
  ASSERT_TRUE(ins && ins->size() == 1);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, ins->front().code());
  EXPECT_NE(ins->front().message().find("epoch WAL payload limit"),
            std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 1)));

  auto ups = (*db)->upsert(oversized);
  ASSERT_TRUE(ups && ups->size() == 1);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, ups->front().code());
  EXPECT_NE(ups->front().message().find("epoch WAL payload limit"),
            std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 1)));

  std::vector<Doc> oversized_update(1);
  oversized_update.front().set_pk("row_0");
  oversized_update.front().set("payload", std::string(64u << 20, 'y'));
  auto upd = (*db)->update(oversized_update);
  ASSERT_TRUE(upd && upd->size() == 1);
  EXPECT_EQ(StatusCode::INVALID_ARGUMENT, upd->front().code());
  EXPECT_NE(upd->front().message().find("epoch WAL payload limit"),
            std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 1)));

  // A normal write still rolls over cleanly to segment 1.
  std::vector<Doc> next(1);
  next.front().set_pk("row_1000");
  next.front().set("text", std::string("tok_1000"));
  auto rolled = (*db)->insert(next);
  ASSERT_TRUE(rolled && rolled->size() == 1 && rolled->front().ok());
  EXPECT_TRUE(std::filesystem::exists(FileHelper::MakeSegmentPath(path, 1)));

  auto rows = (*db)->fetch({"row_0", "row_999", "row_1000", "too-large"});
  ASSERT_TRUE(rows);
  for (const char *key : {"row_0", "row_999", "row_1000"}) {
    ASSERT_TRUE(rows->at(key)) << key;
  }
  EXPECT_FALSE(rows->at("too-large"));
  ASSERT_TRUE((*db)->close().ok());
}

TEST(FtsWritingRecoveryTest, CorruptCompleteEpochLeavesCommittedStateIntact) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024));
  const std::string path = "fts_writing_invalid_epoch.fixture";
  FileHelper::RemoveDirectory(path);
  struct Cleanup {
    std::string path;
    ~Cleanup() {
      FileHelper::RemoveDirectory(path);
    }
  } cleanup{path};
  CollectionSchema schema("fts");
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, true,
                      std::make_shared<FtsIndexParams>("whitespace")))
                  .ok());
  auto db = Collection::CreateAndOpen(path, schema, {});
  ASSERT_TRUE(db.has_value()) << db.error().message();
  ASSERT_TRUE((*db)->close().ok());
  auto manager = VersionManager::Recovery(path);
  ASSERT_TRUE(manager.has_value()) << manager.error().message();
  auto v = (*manager)->get_current_version();
  auto meta = v.writing_segment_meta();
  ASSERT_TRUE(meta && meta->writing_fts_checkpoint());
  const auto &root = *meta->writing_fts_checkpoint();
  const auto wal_path = FileHelper::MakeWalEpochPath(
      FileHelper::MakeSegmentPath(path, meta->id()), root.wal_epoch);
  WalFilePtr wal;
  WalOptions options;
  options.epoch = root.wal_epoch;
  ASSERT_EQ(0, WalFile::CreateAndOpen(wal_path, options, &wal));
  Doc doc;
  doc.set_pk("uncommitted");
  doc.set("text", std::string("uncommitted"));
  doc.set_operator(Operator::INSERT);
  const auto payload = doc.serialize();
  WalOperation op;
  op.new_id = meta->writing_forward_block()->min_doc_id();
  op.parent_row = root.row_frontier;
  op.epoch = root.wal_epoch;
  op.schema_identity = root.schema_identity;
  op.payload = {reinterpret_cast<const char *>(payload.data()), payload.size()};
  auto good = op.encode();
  ASSERT_TRUE(good.has_value());
  ASSERT_EQ(0, wal->append(std::move(*good)));
  ASSERT_EQ(0, wal->append("complete frame with invalid operation"));
  ASSERT_EQ(0, wal->flush());
  ASSERT_EQ(0, wal->close());

  auto bytes = [](const std::string &file) {
    std::ifstream input(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
  };
  const auto orphan = FileHelper::MakeSegmentPath(path, 123);
  ASSERT_TRUE(FileHelper::CreateDirectory(orphan));
  const auto authority = path + "/manifest.current";
  const auto before = bytes(authority);
  const auto wal_before = bytes(wal_path);
  ASSERT_FALSE(before.empty());
  for (bool read_only : {true, false}) {
    auto failed = Collection::Open(path, CollectionOptions(read_only, false));
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(before, bytes(authority));
    EXPECT_EQ(wal_before, bytes(wal_path));
    EXPECT_TRUE(std::filesystem::exists(orphan));
  }
  auto id_map = IDMap::CreateAndOpen(
      "fts",
      FileHelper::MakeFilePath(path, FileID::ID_FILE, v.id_map_path_suffix()),
      false, true);
  ASSERT_TRUE(id_map);
  uint64_t absent;
  ASSERT_TRUE(id_map->get(doc.pk_ref(), &absent).ok());
  EXPECT_EQ(INVALID_DOC_ID, absent);
}

#if GTEST_HAS_DEATH_TEST && !defined(_WIN32)
class FtsCheckpointRecoveryDeathTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    FileHelper::RemoveDirectory(path_);
    schema_.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, true,
        std::make_shared<FtsIndexParams>("whitespace")));
  }
  void TearDown() override {
    FileHelper::RemoveDirectory(path_);
  }
  void check_replayed_upserts(bool fail_manifest);
  void check_full_block_upsert(bool flush);
  std::string path_{"fts_checkpoint_crash.fixture"};
  CollectionSchema schema_{"fts"};
};

void FtsCheckpointRecoveryDeathTest::check_replayed_upserts(
    bool fail_manifest) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  ASSERT_EXIT(
      {
        ailego::LoggerBroker::SetLevel(ailego::Logger::LEVEL_FATAL);
        if (ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024) !=
                0 ||
            !FileHelper::CreateDirectory(path_)) {
          std::_Exit(1);
        }
        Version version;
        version.set_schema(schema_);
        version.set_enable_mmap(GetParam());
        auto versions = VersionManager::Create(path_, version);
        auto ids = IDMap::CreateAndOpen(
            "fts", FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0), true,
            false);
        auto deletes = std::make_shared<DeleteStore>("fts");
        if (!versions || !ids) {
          std::_Exit(2);
        }
        auto segment = Segment::CreateAndOpen(
            path_, schema_, 0, 100, ids, deletes, *versions,
            SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
        if (!segment) {
          std::_Exit(3);
        }
        auto baseline = (*versions)->get_current_version();
        baseline.reset_writing_segment_meta((*segment)->meta());
        if (!(*versions)->checkpoint(baseline).ok() ||
            (fail_manifest && !(*versions)->commit(baseline).ok())) {
          std::_Exit(4);
        }
        for (const auto &pk : {"a", "b", "a"}) {
          Doc doc;
          doc.set_pk(pk);
          doc.set("text",
                  std::string(pk == std::string("a") ? "alpha beta" : "beta"));
          if (!(*segment)->upsert(doc).ok()) {
            std::_Exit(5);
          }
        }
        if (fail_manifest) {
          const auto pending = path_ + "/manifest.current.pending";
          if (!std::filesystem::create_directory(pending)) {
            std::_Exit(6);
          }
          const auto checkpoint = (*segment)->flush();
          std::_Exit(!checkpoint.ok() && std::filesystem::remove(pending) ? 0
                                                                          : 7);
        }
        auto block = *(*segment)->meta()->writing_forward_block();
        auto file =
            FileHelper::MakeForwardBlockPath(path_, 0, block.id(), !GetParam());
        std::error_code error;
        std::filesystem::rename(file, file + ".held", error);
        if (error || !std::filesystem::create_directory(file)) {
          std::_Exit(6);
        }
        auto failed = (*segment)->prepare_fts_seal();
        if (failed || !std::filesystem::remove(file)) {
          std::_Exit(7);
        }
        std::filesystem::rename(file + ".held", file, error);
        std::_Exit(error ? 8 : 0);
      },
      testing::ExitedWithCode(0), "");
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024));
  auto versions = VersionManager::Recovery(path_);
  ASSERT_TRUE(versions.has_value()) << versions.error().message();
  auto ids = IDMap::CreateAndOpen(
      "fts", FileHelper::MakeFilePath(path_, FileID::ID_FILE, 0), false, false);
  ASSERT_NE(nullptr, ids);
  auto deletes = std::make_shared<DeleteStore>("fts");
  auto version = (*versions)->get_current_version();
  ASSERT_NE(nullptr, version.writing_segment_meta());
  auto segment = Segment::Open(
      path_, schema_, *version.writing_segment_meta(), ids, deletes, *versions,
      SegmentOptions{false, GetParam(), 64 * 1024 * 1024});
  ASSERT_TRUE(segment.has_value()) << segment.error().message();
  auto field = (*segment)->get_fts_indexer("text");
  EXPECT_TRUE(deletes->is_deleted(100));
  EXPECT_FALSE(deletes->is_deleted(102));
  fts::FtsQueryParams params;
  params.filter = (*segment)->get_filter();
  auto hits = (*segment)->fts_search("text", fts::TermNode("beta"), params);
  ASSERT_TRUE(hits) << hits.error().message();
  ASSERT_EQ(2u, hits->size());
  EXPECT_FALSE(deletes->is_deleted(101));
  EXPECT_EQ(3, field->total_docs());
  EXPECT_EQ(5, field->total_tokens());
  auto prepared = (*segment)->prepare_fts_seal();
  ASSERT_TRUE(prepared.has_value()) << prepared.error().message();
}

void FtsCheckpointRecoveryDeathTest::check_full_block_upsert(bool flush) {
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64u << 20));
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  CollectionOptions options;
  options.enable_mmap_ = GetParam();
  options.max_buffer_size_ = 1024;
  auto matches = [](Collection &collection, const char *term, size_t count) {
    SearchQuery query;
    query.target_.field_name_ = "text";
    FtsClause clause;
    clause.query_string_ = term;
    query.target_.clause_ = clause;
    query.topk_ = 10;
    auto hits = collection.query(query);
    return hits && hits->size() == count &&
           (!count || hits->front()->pk_ref() == "key");
  };
  auto write = [&] {
    auto collection = Collection::CreateAndOpen(path_, schema_, options);
    if (!collection) {
      return 1;
    }
    std::vector<Doc> batch(1);
    auto &doc = batch.front();
    doc.set_pk("key");
    doc.set("text", std::string("old ") + std::string(2048, 'x'));
    auto result = (*collection)->upsert(batch);
    if (!result || !result->front().ok()) {
      return 2;
    }
    doc.set("text", std::string("replacement"));
    result = (*collection)->upsert(batch);
    if (!result || !result->front().ok() ||
        !matches(**collection, "replacement", 1)) {
      return 3;
    }
    if (!flush) {
      std::_Exit(0);
    }
    return (*collection)->flush().ok() && (*collection)->close().ok() ? 0 : 4;
  };
  if (flush) {
    ASSERT_EQ(0, write());
  } else {
    ASSERT_EXIT(std::_Exit(write()), testing::ExitedWithCode(0), "");
  }
  auto reopened = Collection::Open(path_, options);
  ASSERT_TRUE(reopened) << reopened.error().message();
  EXPECT_TRUE(matches(**reopened, "old", 0));
  EXPECT_TRUE(matches(**reopened, "replacement", 1));
  auto docs = (*reopened)->fetch({"key"});
  ASSERT_TRUE(docs && docs->at("key"));
  EXPECT_EQ("replacement", docs->at("key")->get_ref<std::string>("text"));
  ASSERT_TRUE((*reopened)->close().ok());
}

TEST_P(FtsCheckpointRecoveryDeathTest,
       FullBlockUpsertSurvivesReopenAfterCrash) {
  check_full_block_upsert(false);
}

TEST_P(FtsCheckpointRecoveryDeathTest,
       FullBlockUpsertSurvivesReopenAfterFlush) {
  check_full_block_upsert(true);
}

TEST_P(FtsCheckpointRecoveryDeathTest,
       SourceCheckpointFailureReplaysWalWithExactFtsStatistics) {
  check_replayed_upserts(false);
}

TEST_P(FtsCheckpointRecoveryDeathTest,
       FailedAuthorityPublicationPreservesUpsertVisibility) {
  check_replayed_upserts(true);
}

TEST_P(FtsCheckpointRecoveryDeathTest,
       RunEpochReplaysResolvedReplacementsAndDeletes) {
  testing::FLAGS_gtest_death_test_style = "threadsafe";
  const CollectionOptions options(false, GetParam());
  // These returns are process exit codes so parent and child never share
  // writer objects, RocksDB state, or the exclusive collection file lock.
  auto run_writer = [&]() {
    if (ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024) != 0) {
      return 10;
    }
    auto db = Collection::CreateAndOpen(path_, schema_, options);
    if (!db) {
      return 1;
    }
    auto ok = [](const Result<WriteResults> &result) {
      return result && result->size() == 1 && result->front().ok();
    };
    std::vector<Doc> docs(1);
    docs[0].set_pk("a");
    docs[0].set("text", std::string("checkpoint"));
    if (!ok((*db)->insert(docs)) || !(*db)->flush().ok()) {
      return 2;
    }
    docs[0].set("text", std::string("replaced"));
    if (!ok((*db)->upsert(docs))) {
      return 3;
    }
    docs[0].set("text", std::string("updated"));
    if (!ok((*db)->update(docs)) || !ok((*db)->delete_({"a"}))) {
      return 4;
    }
    docs[0].set("text", std::string("survives"));
    if (!ok((*db)->upsert(docs))) {
      return 5;
    }
    std::_Exit(0);  // Close would publish the new frontier.
  };
  ASSERT_EXIT(std::_Exit(run_writer()), testing::ExitedWithCode(0), "");
  ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(64 * 1024 * 1024));
  auto denied = Collection::Open(path_, CollectionOptions(true, GetParam()));
  EXPECT_FALSE(denied.has_value());
  auto opened = Collection::Open(path_, options);
  ASSERT_TRUE(opened.has_value()) << opened.error().message();
  auto values = (*opened)->fetch({"a"});
  ASSERT_TRUE(values && values->count("a") && values->at("a"));
  EXPECT_EQ("survives", values->at("a")->get<std::string>("text"));
  auto hits = [&](std::string term) {
    SearchQuery query;
    query.target_.field_name_ = "text";
    FtsClause clause;
    clause.query_string_ = std::move(term);
    query.target_.clause_ = std::move(clause);
    query.topk_ = 10;
    return (*opened)->query(query);
  };
  for (const char *term : {"checkpoint", "replaced", "updated", "survives"}) {
    auto found = hits(term);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(std::string_view(term) == "survives" ? 1u : 0u, found->size());
  }
  ASSERT_TRUE((*opened)->flush().ok());
  auto epoch = [&]() {
    auto manager = VersionManager::Recovery(path_);
    if (!manager) {
      return uint64_t{0};
    }
    auto version = (*manager)->get_current_version();
    const auto *root = version.writing_segment_meta()->writing_fts_checkpoint();
    return root ? root->wal_epoch : 0;
  };
  auto before = epoch();
  ASSERT_GT(before, 1u);
  auto deleted = (*opened)->delete_({"a"});
  ASSERT_TRUE(deleted && deleted->front().ok());
  ASSERT_TRUE((*opened)->flush().ok());
  EXPECT_EQ(before + 1, epoch());
  ASSERT_TRUE((*opened)->close().ok());
  auto readonly = Collection::Open(path_, CollectionOptions(true, GetParam()));
  ASSERT_TRUE(readonly.has_value()) << readonly.error().message();
  values = (*readonly)->fetch({"a"});
  ASSERT_TRUE(values.has_value());
  EXPECT_TRUE(values->empty() || !values->at("a"));
}

INSTANTIATE_TEST_SUITE_P(BothBackends, FtsCheckpointRecoveryDeathTest,
                         testing::Values(false, true));
#endif

TEST(FtsPublicationRegressionTest,
     PendingSegmentSwitchRetrySerializesWithConcurrentQueriesAndSyncWal) {
  const std::string path = "fts_pending_switch_concurrent_retry.fixture";
  FileHelper::RemoveDirectory(path);
  AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });

  CollectionSchema schema("pending_switch_retry");
  schema.set_max_doc_count_per_segment(1000);
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "val", DataType::INT32, false))
                  .ok());
  auto db =
      Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
  ASSERT_TRUE(db) << db.error().message();

  for (int base = 0; base < 1000; base += 500) {
    std::vector<Doc> batch;
    batch.reserve(500);
    for (int i = base; i < base + 500; ++i) {
      Doc d;
      d.set_pk("pk_" + std::to_string(i));
      d.set<int32_t>("val", i);
      batch.push_back(std::move(d));
    }
    auto res = (*db)->insert(batch);
    ASSERT_TRUE(res && res->size() == 500u);
    for (const auto &st : *res) {
      ASSERT_TRUE(st.ok()) << st.message();
    }
  }

  // Block creation of segment 1 after segment 0 seals during rollover so
  // writing_segment_->requires_writer_switch() stays true for the next write.
  const std::string seg1_path = FileHelper::MakeSegmentPath(path, 1);
  ASSERT_FALSE(std::filesystem::exists(seg1_path));
  {
    ailego::File blocker;
    ASSERT_TRUE(blocker.create(seg1_path, 0));
  }
  {
    std::vector<Doc> trigger(1);
    trigger.front().set_pk("pk_1000");
    trigger.front().set<int32_t>("val", 1000);
    auto failed = (*db)->insert(trigger);
    ASSERT_FALSE(failed.has_value());
  }
  ASSERT_TRUE(std::filesystem::remove(seg1_path));

  std::atomic<bool> stop{false};
  std::atomic<int> query_errors{0};
  std::atomic<int> duplicate_pks{0};
  std::atomic<int> sync_errors{0};

  std::thread reader([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      SearchQuery q;
      q.topk_ = 2000;
      q.filter_ = "val >= 0";
      auto res = (*db)->query(q);
      if (!res.has_value()) {
        ++query_errors;
        continue;
      }
      std::unordered_set<std::string> seen;
      seen.reserve(res->size());
      for (const auto &doc : *res) {
        if (!doc || !seen.insert(doc->pk()).second) {
          ++duplicate_pks;
        }
      }
    }
  });
  std::thread wal_syncer([&] {
    while (!stop.load(std::memory_order_relaxed)) {
      auto st = (*db)->sync_wal();
      if (!st.ok()) {
        ++sync_errors;
      }
    }
  });

  // Retry the rollover write while readers and sync_wal run concurrently.
  for (int i = 1000; i < 1050; ++i) {
    std::vector<Doc> batch(1);
    batch.front().set_pk("pk_" + std::to_string(i));
    batch.front().set<int32_t>("val", i);
    auto res = (*db)->insert(batch);
    ASSERT_TRUE(res && res->size() == 1 && res->front().ok())
        << (res ? res->front().message() : res.error().message());
  }

  stop.store(true, std::memory_order_relaxed);
  reader.join();
  wal_syncer.join();

  EXPECT_EQ(0, query_errors.load());
  EXPECT_EQ(0, duplicate_pks.load());
  EXPECT_EQ(0, sync_errors.load());
  ASSERT_TRUE((*db)->flush().ok());
  auto fetched = (*db)->fetch({"pk_0", "pk_999", "pk_1000", "pk_1049"});
  ASSERT_TRUE(fetched);
  for (const char *pk : {"pk_0", "pk_999", "pk_1000", "pk_1049"}) {
    ASSERT_TRUE(fetched->at(pk)) << pk;
  }
  ASSERT_TRUE((*db)->close().ok());
}

TEST(FtsPublicationRegressionTest,
     ColumnDdlUncertainManifestCommitPreservesNewFilesForReopen) {
  for (bool test_alter : {false, true}) {
    SCOPED_TRACE(test_alter ? "alter_column" : "add_column");
    const std::string path = test_alter ? "fts_ddl_uncertain_alter.fixture"
                                        : "fts_ddl_uncertain_add.fixture";
    FileHelper::RemoveDirectory(path);
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });

    // Non-FTS collection uses numbered manifests (uses_commit_record() ==
    // false).
    CollectionSchema schema("ddl_uncertain");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "base", DataType::INT32, false))
                    .ok());
    auto db =
        Collection::CreateAndOpen(path, schema, CollectionOptions{false, true});
    ASSERT_TRUE(db) << db.error().message();

    std::vector<Doc> docs;
    for (int i = 0; i < 5; ++i) {
      Doc d;
      d.set_pk("row_" + std::to_string(i));
      d.set<int32_t>("base", i + 10);
      docs.push_back(std::move(d));
    }
    auto ins = (*db)->insert(docs);
    ASSERT_TRUE(ins && ins->size() == 5u);
    ASSERT_TRUE((*db)->flush().ok());
    // Ensure segment 0 is persisted so add_column / alter_column writes new
    // column files on persisted segments via PreparedColumnBatch.
    ASSERT_TRUE((*db)->optimize().ok());

    bool injected = false;
    AILEGO_DEFER([&] { Version::save_hook_for_test = {}; });
    Version::save_hook_for_test = [&](DurableFile::Stage stage,
                                      const std::string &target) -> Status {
      if (stage == DurableFile::Stage::kDirectorySync &&
          target.find("manifest.") != std::string::npos && !injected) {
        injected = true;
        return Status::InternalError("Injected post-rename directory sync EIO");
      }
      return Status::OK();
    };

    Status ddl_status;
    if (!test_alter) {
      ddl_status = (*db)->add_column(
          std::make_shared<FieldSchema>("added", DataType::INT64, true),
          "base + 1");
    } else {
      ddl_status = (*db)->alter_column(
          "base", "",
          std::make_shared<FieldSchema>("base", DataType::INT64, false));
    }
    Version::save_hook_for_test = {};
    ASSERT_TRUE(injected);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, ddl_status.code());

    // Collection is frozen due to uncertain commit until reopen.
    std::vector<Doc> blocked(1);
    blocked.front().set_pk("blocked");
    blocked.front().set<int32_t>("base", 99);
    auto blocked_res = (*db)->insert(blocked);
    ASSERT_FALSE(blocked_res.has_value());
    EXPECT_EQ(StatusCode::FAILED_PRECONDITION, blocked_res.error().code());

    db->reset();

    // Reopen selects the renamed manifest and must find the preserved new
    // column files intact.
    auto reopened = Collection::Open(path, CollectionOptions{false, true});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto rows = (*reopened)->fetch({"row_0", "row_4"});
    ASSERT_TRUE(rows.has_value()) << rows.error().message();
    ASSERT_TRUE(rows->at("row_0"));
    ASSERT_TRUE(rows->at("row_4"));
    if (!test_alter) {
      EXPECT_EQ(11, rows->at("row_0")->get<int64_t>("added").value());
      EXPECT_EQ(15, rows->at("row_4")->get<int64_t>("added").value());
    } else {
      EXPECT_EQ(10, rows->at("row_0")->get<int64_t>("base").value());
      EXPECT_EQ(14, rows->at("row_4")->get<int64_t>("base").value());
    }
    ASSERT_TRUE((*reopened)->close().ok());
  }
}

TEST(FtsPublicationRegressionTest,
     OptimizeCancelRespectsMigrationBoundaryAndNeverMasksRequiresRecovery) {
  auto make_legacy_fts = [](const std::string &path) {
    FileHelper::RemoveDirectory(path);
    CollectionSchema schema("legacy_opt_cancel");
    EXPECT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "text", DataType::STRING, false,
                        std::make_shared<FtsIndexParams>("whitespace")))
                    .ok());
    return internal::CreateLegacyFtsCollection(path, schema,
                                               CollectionOptions{false, true});
  };

  // Part 1a: cancel_optimize() invoked during legacy FTS switch preparation
  // (when prepare_fts_seal() writes the pre-seal numbered manifest checkpoint)
  // aborts cleanly before versions->commit(), leaving no manifest.current.
  {
    const std::string path = "fts_opt_cancel_before_upgrade.fixture";
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
    auto db = make_legacy_fts(path);
    ASSERT_TRUE(db.has_value()) << db.error().message();
    std::vector<Doc> seed(1);
    seed.front().set_pk("seed_doc");
    seed.front().set("text", std::string("legacyrow"));
    auto seeded = (*db)->insert(seed);
    ASSERT_TRUE(seeded && seeded->size() == 1 && seeded->front().ok());

    bool cancelled_in_hook = false;
    AILEGO_DEFER([&] { Version::save_hook_for_test = {}; });
    Version::save_hook_for_test = [&](DurableFile::Stage stage,
                                      const std::string &target) -> Status {
      if (stage == DurableFile::Stage::kRename &&
          target.find("manifest.") != std::string::npos &&
          target.find("manifest.current") == std::string::npos &&
          !cancelled_in_hook) {
        cancelled_in_hook = (*db)->cancel_optimize();
      }
      return Status::OK();
    };
    auto opt = (*db)->optimize();
    Version::save_hook_for_test = {};
    EXPECT_TRUE(cancelled_in_hook);
    EXPECT_EQ(StatusCode::CANCELLED, opt.code()) << opt.message();
    EXPECT_FALSE(std::filesystem::exists(path + "/manifest.current"));

    // Collection remains usable and legacy after cancellation.
    std::vector<Doc> docs(1);
    docs.front().set_pk("after_cancel");
    docs.front().set("text", std::string("survivor"));
    auto ins = (*db)->insert(docs);
    ASSERT_TRUE(ins && ins->size() == 1 && ins->front().ok());
    SearchQuery q;
    q.topk_ = 5;
    q.target_.field_name_ = "text";
    q.target_.clause_ = FtsClause{"survivor", ""};
    auto hits = (*db)->query(q);
    ASSERT_TRUE(hits && hits->size() == 1u);
    ASSERT_TRUE((*db)->close().ok());
  }

  // Part 1b: For an empty legacy collection with no Phase 2 work, once
  // migrate_fts_writer() crosses its atomic commit fence, cancel_optimize()
  // returns false and optimize() completes with OK instead of CANCELLED.
  {
    const std::string path = "fts_opt_cancel_after_fence.fixture";
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
    auto db = make_legacy_fts(path);
    ASSERT_TRUE(db.has_value()) << db.error().message();
    ASSERT_TRUE((*db)->flush().ok());

    bool hook_ran = false;
    bool cancel_returned = true;
    AILEGO_DEFER([&] { Version::save_hook_for_test = {}; });
    Version::save_hook_for_test = [&](DurableFile::Stage stage,
                                      const std::string &target) -> Status {
      if (stage == DurableFile::Stage::kRename &&
          target.find("manifest.current") != std::string::npos && !hook_ran) {
        hook_ran = true;
        cancel_returned = (*db)->cancel_optimize();
      }
      return Status::OK();
    };
    auto opt = (*db)->optimize();
    Version::save_hook_for_test = {};
    EXPECT_TRUE(hook_ran);
    EXPECT_FALSE(cancel_returned);
    EXPECT_TRUE(opt.ok()) << opt.message();
    EXPECT_TRUE(std::filesystem::exists(path + "/manifest.current"));
    ASSERT_TRUE((*db)->close().ok());
  }

  // Part 2: If an upgrade commit becomes uncertain (requires_recovery() ==
  // true) while cancel_optimize() is called, optimize() must return the real
  // commit error rather than masking it as Status::Cancelled().
  {
    const std::string path = "fts_opt_cancel_requires_recovery.fixture";
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
    auto db = make_legacy_fts(path);
    ASSERT_TRUE(db.has_value()) << db.error().message();
    std::vector<Doc> docs(1);
    docs.front().set_pk("doc_0");
    docs.front().set("text", std::string("alpha"));
    auto ins = (*db)->insert(docs);
    ASSERT_TRUE(ins && ins->size() == 1 && ins->front().ok());
    ASSERT_TRUE((*db)->flush().ok());

    bool injected = false;
    AILEGO_DEFER([&] { Version::save_hook_for_test = {}; });
    Version::save_hook_for_test = [&](DurableFile::Stage stage,
                                      const std::string &target) -> Status {
      if (stage == DurableFile::Stage::kDirectorySync &&
          target.find("manifest.current") != std::string::npos && !injected) {
        injected = true;
        (void)(*db)->cancel_optimize();
        return Status::InternalError("Injected authority dir sync EIO");
      }
      return Status::OK();
    };
    auto opt = (*db)->optimize();
    Version::save_hook_for_test = {};
    ASSERT_TRUE(injected);
    EXPECT_EQ(StatusCode::INTERNAL_ERROR, opt.code()) << opt.message();
    EXPECT_NE(StatusCode::CANCELLED, opt.code());

    // Writes must remain blocked until reopen.
    std::vector<Doc> more(1);
    more.front().set_pk("doc_1");
    more.front().set("text", std::string("beta"));
    auto blocked = (*db)->insert(more);
    ASSERT_FALSE(blocked.has_value());
    EXPECT_EQ(StatusCode::FAILED_PRECONDITION, blocked.error().code());
    db->reset();

    auto reopened = Collection::Open(path, CollectionOptions{false, true});
    ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
    auto rows = (*reopened)->fetch({"doc_0"});
    ASSERT_TRUE(rows && rows->at("doc_0"));
    ASSERT_TRUE((*reopened)->close().ok());
  }
}

TEST(FtsPublicationRegressionTest,
     WriterPreferringSharedMutexPreventsReaderStarvation) {
  WriterPreferringSharedMutex mtx;

  // Verify basic exclusive/shared try_lock semantics.
  ASSERT_TRUE(mtx.try_lock_shared());
  EXPECT_FALSE(mtx.try_lock());
  ASSERT_TRUE(mtx.try_lock_shared());
  mtx.unlock_shared();
  mtx.unlock_shared();
  ASSERT_TRUE(mtx.try_lock());
  EXPECT_FALSE(mtx.try_lock_shared());
  EXPECT_FALSE(mtx.try_lock());
  mtx.unlock();

  // Two overlapping readers hold the shared lock in a tight loop with a
  // multi-millisecond critical section. A reader-preferring rwlock starves
  // exclusive writers; WriterPreferringSharedMutex must hand off promptly.
  std::atomic<bool> stop{false};
  std::atomic<int> active_readers{0};
  std::atomic<bool> writer_active{false};
  std::atomic<bool> overlap_violation{false};
  std::atomic<int> ready_readers{0};
  std::vector<std::thread> readers;
  AILEGO_DEFER([&] {
    stop.store(true, std::memory_order_release);
    for (auto &th : readers) {
      if (th.joinable()) {
        th.join();
      }
    }
  });
  for (int i = 0; i < 2; ++i) {
    readers.emplace_back([&] {
      bool signaled = false;
      while (!stop.load(std::memory_order_acquire)) {
        std::shared_lock lock(mtx);
        if (writer_active.load(std::memory_order_acquire)) {
          overlap_violation.store(true, std::memory_order_release);
        }
        active_readers.fetch_add(1, std::memory_order_acq_rel);
        if (!signaled) {
          signaled = true;
          ready_readers.fetch_add(1, std::memory_order_release);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        active_readers.fetch_sub(1, std::memory_order_acq_rel);
      }
    });
  }
  while (ready_readers.load(std::memory_order_acquire) < 2) {
    std::this_thread::yield();
  }

  std::mutex done_mtx;
  std::condition_variable done_cv;
  bool writer_done = false;
  std::thread writer([&] {
    for (int i = 0; i < 15; ++i) {
      std::unique_lock lock(mtx);
      writer_active.store(true, std::memory_order_release);
      if (active_readers.load(std::memory_order_acquire) != 0) {
        overlap_violation.store(true, std::memory_order_release);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      writer_active.store(false, std::memory_order_release);
    }
    {
      std::lock_guard done_lock(done_mtx);
      writer_done = true;
    }
    done_cv.notify_all();
  });

  bool finished_in_time = false;
  {
    std::unique_lock done_lock(done_mtx);
    finished_in_time = done_cv.wait_for(done_lock, std::chrono::seconds(5),
                                        [&] { return writer_done; });
  }
  stop.store(true, std::memory_order_release);
  for (auto &th : readers) {
    th.join();
  }
  writer.join();
  EXPECT_TRUE(finished_in_time);
  EXPECT_FALSE(overlap_violation.load(std::memory_order_acquire));
}

TEST(FtsPublicationRegressionTest,
     OptimizeAfterCloseOrDestroyReturnsErrorWithoutCrash) {
  auto open_collection = [](const std::string &path) {
    FileHelper::RemoveDirectory(path);
    CollectionSchema schema("opt_closed_destroy");
    schema.add_field(std::make_shared<FieldSchema>(
        "text", DataType::STRING, false, std::make_shared<FtsIndexParams>()));
    return Collection::CreateAndOpen(path, schema,
                                     CollectionOptions{false, true});
  };

  {
    const std::string path = "fts_opt_after_close.fixture";
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
    auto col = open_collection(path);
    ASSERT_TRUE(col.has_value()) << col.error().message();
    ASSERT_TRUE((*col)->close().ok());
    auto opt = (*col)->optimize();
    EXPECT_FALSE(opt.ok());
    EXPECT_NE(StatusCode::CANCELLED, opt.code());
  }

  {
    const std::string path = "fts_opt_after_destroy.fixture";
    AILEGO_DEFER([&] { FileHelper::RemoveDirectory(path); });
    auto col = open_collection(path);
    ASSERT_TRUE(col.has_value()) << col.error().message();
    ASSERT_TRUE((*col)->destroy().ok());
    auto opt = (*col)->optimize();
    EXPECT_FALSE(opt.ok());
    EXPECT_NE(StatusCode::CANCELLED, opt.code());
  }
}

}  // namespace
}  // namespace zvec
