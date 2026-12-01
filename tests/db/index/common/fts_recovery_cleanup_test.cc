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

#include <filesystem>
#include <gtest/gtest.h>
#include <zvec/ailego/io/file.h>
#include <zvec/db/collection.h>
#include "db/common/file_helper.h"
#include "db/fts_writing_collection.h"
#include "db/index/column/fts_column/fts_file_lifetime.h"
#include "db/index/common/version_manager.h"
#include "db/index/storage/wal/wal_file.h"

namespace zvec {
namespace {

TEST(FtsRecoveryCleanupTest, ReadOnlyPreservesAndWritableRetiresKnownOrphans) {
  const std::string root = "fts_recovery_cleanup.fixture";
  FileHelper::RemoveDirectory(root);
  CollectionSchema schema{"cleanup"};
  schema.add_field(std::make_shared<FieldSchema>(
      "text", DataType::STRING, true,
      std::make_shared<FtsIndexParams>("whitespace")));
  auto collection = Collection::CreateAndOpen(root, schema, {});
  ASSERT_TRUE(collection.has_value()) << collection.error().message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  auto manager = VersionManager::Recovery(root);
  ASSERT_TRUE(manager.has_value());
  auto committed = (*manager)->get_current_version();
  ASSERT_TRUE((*manager)->commit(committed).ok());
  const auto segment =
      FileHelper::MakeSegmentPath(root, committed.writing_segment_meta()->id());
  const auto custom = FileHelper::MakeCustomFtsPath(segment, 999, 1, {});
  const auto scratch = segment + "/.fts-tmp/interrupted-job";
  ASSERT_TRUE(std::filesystem::create_directories(scratch));
  const std::vector<std::string> files{custom,
                                       scratch + "/container.pending",
                                       scratch + "/spool",
                                       root + "/manifest.999999",
                                       root + "/manifest.999998.pending",
                                       root + "/del.999999",
                                       segment + "/999.wal"};
  const std::vector<std::string> directories{scratch,
                                             segment + "/fts.999.rocksdb"};
  const std::vector<std::string> unknown{
      segment + "/fts.notes", root + "/manifest.notes",
      segment + "/fts.0999.rocksdb", root + "/del.0999999"};
  for (const auto &path : files) {
    ailego::File file;
    ASSERT_TRUE(file.create(path, 0));
  }
  for (const auto &path : directories) {
    if (path != scratch) {
      ASSERT_TRUE(std::filesystem::create_directory(path));
    }
  }
  for (const auto &path : unknown) {
    ASSERT_TRUE(std::filesystem::create_directory(path));
  }
  // A reader from an earlier manager keeps its file alive across reopen.
  auto pinned = (*manager)->fts_retirement()->track(custom, false, false);
  const auto retired_segment = root + "/999";
  ASSERT_TRUE(std::filesystem::create_directory(retired_segment));
  auto directory_pin =
      (*manager)->fts_retirement()->track(retired_segment, true, false);
  auto readonly = Collection::Open(root, CollectionOptions{true, true});
  ASSERT_TRUE(readonly.has_value()) << readonly.error().message();
  ASSERT_TRUE((*readonly)->close().ok());
  readonly->reset();
  for (const auto &path : files) {
    EXPECT_TRUE(std::filesystem::exists(path));
  }
  for (const auto &path : directories) {
    EXPECT_TRUE(std::filesystem::exists(path));
  }
  auto writable = Collection::Open(root, CollectionOptions{});
  ASSERT_TRUE(writable.has_value()) << writable.error().message();
  for (const auto &path : files) {
    EXPECT_EQ(path == custom, std::filesystem::exists(path)) << path;
  }
  for (const auto &path : directories) {
    EXPECT_FALSE(std::filesystem::exists(path)) << path;
  }
  for (const auto &path : unknown) {
    EXPECT_TRUE(std::filesystem::exists(path)) << path;
  }
  EXPECT_TRUE(std::filesystem::exists(retired_segment));
  directory_pin.reset();
  ASSERT_TRUE((*writable)->flush().ok());
  EXPECT_FALSE(std::filesystem::exists(retired_segment));
  pinned.reset();
  ASSERT_TRUE((*writable)->close().ok());
  EXPECT_FALSE(std::filesystem::exists(custom));
  writable->reset();
  FileHelper::RemoveDirectory(root);
}

TEST(FtsRecoveryCleanupTest, InterruptedFirstUpgradeKeepsLegacyRecoveryFiles) {
  const std::string root = "fts_first_upgrade_cleanup.fixture";
  FileHelper::RemoveDirectory(root);
  CollectionSchema schema{"legacy"};
  schema.add_field(std::make_shared<FieldSchema>(
      "text", DataType::STRING, true,
      std::make_shared<FtsIndexParams>("whitespace")));
  auto collection = internal::CreateLegacyFtsCollection(root, schema, {});
  ASSERT_TRUE(collection) << collection.error().message();
  ASSERT_TRUE((*collection)->close().ok());
  collection->reset();
  ASSERT_FALSE(std::filesystem::exists(root + "/manifest.current"));
  auto manager = VersionManager::Recovery(root);
  ASSERT_TRUE(manager) << manager.error().message();
  const auto &version = (*manager)->get_current_version();
  const auto segment =
      FileHelper::MakeSegmentPath(root, version.writing_segment_meta()->id());
  const auto candidate = FileHelper::MakeCustomFtsPath(segment, 42, 1, {});
  const auto legacy = segment + "/fts.42.rocksdb";
  ASSERT_TRUE(std::filesystem::create_directory(legacy));
  {
    ailego::File file;
    ASSERT_TRUE(file.create(candidate, 0));
  }
  ASSERT_TRUE((*manager)->reclaim_unreferenced_files().ok());
  EXPECT_TRUE(std::filesystem::is_directory(legacy));
  EXPECT_FALSE(std::filesystem::exists(candidate));
  FileHelper::RemoveDirectory(root);
}

TEST(FtsRecoveryCleanupTest, ReplayCanPublishAndReadoptNamesAfterCleanup) {
  const std::string root = "fts_cleanup_before_replay.fixture";
  FileHelper::RemoveDirectory(root);
  CollectionSchema schema{"replay"};
  ASSERT_TRUE(schema
                  .add_field(std::make_shared<FieldSchema>(
                      "text", DataType::STRING, true,
                      std::make_shared<FtsIndexParams>("whitespace")))
                  .ok());
  auto created = Collection::CreateAndOpen(root, schema, {});
  ASSERT_TRUE(created) << created.error().message();
  ASSERT_TRUE((*created)->close().ok());
  created->reset();

  auto manager = VersionManager::Recovery(root);
  ASSERT_TRUE(manager);
  auto version = (*manager)->get_current_version();
  const auto meta = version.writing_segment_meta();
  ASSERT_TRUE(meta && meta->writing_fts_checkpoint());
  const auto &checkpoint = *meta->writing_fts_checkpoint();
  const auto segment = FileHelper::MakeSegmentPath(root, meta->id());
  WalOptions options;
  options.epoch = checkpoint.wal_epoch;
  WalFilePtr wal;
  ASSERT_EQ(0, WalFile::CreateAndOpen(
                   FileHelper::MakeWalEpochPath(segment, options.epoch),
                   options, &wal));
  Doc doc;
  doc.set_pk("replayed");
  doc.set("text", std::string("searchable"));
  doc.set_operator(Operator::INSERT);
  auto payload = doc.serialize();
  WalOperation operation;
  operation.epoch = options.epoch;
  operation.schema_identity = checkpoint.schema_identity;
  operation.parent_row = checkpoint.row_frontier;
  operation.new_id = meta->writing_forward_block()->min_doc_id();
  operation.payload = {reinterpret_cast<const char *>(payload.data()),
                       payload.size()};
  auto encoded = operation.encode();
  ASSERT_TRUE(encoded);
  ASSERT_EQ(0, wal->append(std::move(*encoded)));
  ASSERT_EQ(0, wal->flush());
  ASSERT_EQ(0, wal->close());

  const auto run = FileHelper::MakeFtsRunPath(segment, 42, 1, {});
  const auto other_segment = FileHelper::MakeSegmentPath(root, 42);
  const std::vector<std::string> reused{
      run, root + "/manifest.42", root + "/del.42",
      root + "/manifest.current.pending",
      FileHelper::MakeWalEpochPath(segment, checkpoint.wal_epoch + 42)};
  for (const auto &path : reused) {
    ailego::File file;
    ASSERT_TRUE(file.create(path, 0));
  }
  ASSERT_TRUE(std::filesystem::create_directory(other_segment));
  bool replayed = false;
  auto opened =
      internal::OpenWithWalReplayObserver(root, {}, [&](uint64_t count) {
        EXPECT_EQ(1u, count);
        replayed = true;
        // Simulate an encoder just after exclusive rename and before owner
        // registration. The startup sweep must never retire this new run.
        for (const auto &path : reused) {
          EXPECT_FALSE(std::filesystem::exists(path)) << path;
          ailego::File file;
          EXPECT_TRUE(file.create(path, 0)) << path;
        }
        EXPECT_TRUE(std::filesystem::create_directory(other_segment));
      });
  ASSERT_TRUE(opened) << opened.error().message();
  EXPECT_TRUE(replayed);
  for (const auto &path : reused) {
    EXPECT_TRUE(std::filesystem::exists(path)) << path;
  }
  EXPECT_TRUE(std::filesystem::is_directory(other_segment));
  auto docs = (*opened)->fetch({"replayed"});
  ASSERT_TRUE(docs && docs->count("replayed"));
  ASSERT_TRUE((*opened)->close().ok());
  opened->reset();
  FileHelper::RemoveDirectory(root);
}

TEST(FtsRecoveryCleanupTest, MetadataPinsSurviveCommitUntilVersionReleased) {
  const std::string root = "fts_metadata_pins.fixture";
  FileHelper::RemoveDirectory(root);
  ASSERT_TRUE(FileHelper::CreateDirectory(root));
  Version initial;
  initial.set_schema(CollectionSchema{"pins"});
  auto manager = VersionManager::Create(root, initial);
  ASSERT_TRUE(manager.has_value());
  for (const auto &name : {"del.0", "del.1"}) {
    ailego::File file;
    ASSERT_TRUE(file.create(root + "/" + name, 0));
  }
  ASSERT_TRUE((*manager)->flush().ok());
  auto snapshot = (*manager)->get_current_version();
  auto candidate = snapshot.clone();
  candidate.set_delete_snapshot_path_suffix(1);
  ASSERT_TRUE((*manager)->commit(candidate).ok());
  candidate = Version{};
  EXPECT_TRUE(std::filesystem::exists(root + "/manifest.0"));
  EXPECT_TRUE(std::filesystem::exists(root + "/del.0"));
  snapshot = Version{};
  (*manager)->fts_retirement()->retry();
  EXPECT_FALSE(std::filesystem::exists(root + "/manifest.0"));
  EXPECT_FALSE(std::filesystem::exists(root + "/del.0"));
  EXPECT_TRUE(std::filesystem::exists(root + "/manifest.1"));
  EXPECT_TRUE(std::filesystem::exists(root + "/del.1"));
  auto recovered = VersionManager::Recovery(root);
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(1,
            (*recovered)->get_current_version().delete_snapshot_path_suffix());
  FileHelper::RemoveDirectory(root);
}

}  // namespace
}  // namespace zvec
