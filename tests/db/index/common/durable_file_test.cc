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

#include "db/common/durable_file.h"
#include <array>
#include <filesystem>
#include <utility>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"

namespace zvec {
namespace {

TEST(DurableFileTest, RenameNoReplaceRejectsEmptyAndExistingDestination) {
  if (!ailego::StagedPath::supported()) {
    GTEST_SKIP() << "Native no-replace rename is unavailable";
  }
  const std::string root = "rename-noreplace.fixture";
  std::filesystem::create_directories(root);
  const auto src1 = root + "/src1";
  const auto src2 = root + "/src2";
  const auto dst = root + "/dst";
  EXPECT_FALSE(ailego::FileHelper::RenameNoReplace("", dst));
  EXPECT_FALSE(ailego::FileHelper::RenameNoReplace(src1, ""));
  ASSERT_TRUE(DurableFile::Replace(src1, "first").status.ok());
  ASSERT_TRUE(ailego::FileHelper::RenameNoReplace(src1, dst));
  EXPECT_FALSE(FileHelper::FileExists(src1));
  EXPECT_EQ(std::filesystem::file_size(dst), 5u);
  ASSERT_TRUE(DurableFile::Replace(src2, "second").status.ok());
  EXPECT_FALSE(ailego::FileHelper::RenameNoReplace(src2, dst));
  EXPECT_EQ(std::filesystem::file_size(dst), 5u);
  EXPECT_EQ(std::filesystem::file_size(src2), 6u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST(DurableFileTest, SyncDirectoryAcceptsDirectoryAndRejectsRegularFile) {
  auto synced = DurableFile::SyncDirectory(".");
  ASSERT_TRUE(synced.ok()) << synced.message();
  const std::string path = "directory-sync.fixture";
  auto file = DurableFile::Replace(path, "data");
  ASSERT_TRUE(file.status.ok()) << file.status.message();
  EXPECT_FALSE(DurableFile::SyncDirectory(path).ok());
  EXPECT_TRUE(FileHelper::RemoveFile(path));
}

#if !defined(_WIN32) && !defined(_WIN64)
TEST(DurableFileTest, SyncsReadOnlyFiles) {
  const std::string name = "readonly.fixture";
  ASSERT_TRUE(DurableFile::Replace(name, "data").status.ok());
  std::filesystem::permissions(name, std::filesystem::perms::owner_read);
  ailego::File reader;
  ASSERT_TRUE(reader.open(name, true));
  EXPECT_TRUE(DurableFile::Sync(reader, name).ok());
  EXPECT_TRUE(reader.close_checked());
  EXPECT_TRUE(FileHelper::RemoveFile(name));
}

TEST(DurableFileTest, DoesNotReopenWriterToSync) {
  const std::string path = "writer-sync.fixture";
  auto restrict_access = [&](DurableFile::Stage stage, const std::string &) {
    if (stage == DurableFile::Stage::kFileSync) {
      // Reopening for reading would now fail for an unprivileged writer.
      std::filesystem::permissions(path + ".pending",
                                   std::filesystem::perms::none);
    }
    return Status::OK();
  };
  auto result = DurableFile::Replace(path, "data", restrict_access);
  ASSERT_TRUE(result.status.ok()) << result.status.message();
  EXPECT_TRUE(result.renamed);
  EXPECT_EQ(std::filesystem::file_size(path), 4u);
  EXPECT_TRUE(FileHelper::RemoveFile(path));
}
#endif

TEST(DurableFileTest, PublishNewNeverReplacesAnotherGeneration) {
  const std::string root = "publish-new.fixture";
  const auto scratch = root + "/scratch";
  std::filesystem::create_directories(scratch);
  const auto target = root + "/index";
  const auto source = scratch + "/private";
  ailego::File first;
  ASSERT_TRUE(first.create_exclusive(source.c_str()));
  ASSERT_EQ(first.write("first", 5), 5u);
  ASSERT_TRUE(
      DurableFile::PublishNew(std::move(first), source, target).status.ok());
  // Hard-link publication leaves the private name owned by the caller.
  if (FileHelper::FileExists(source)) {
    ASSERT_TRUE(FileHelper::RemoveFile(source));
  }
  ailego::File second;
  ASSERT_TRUE(second.create_exclusive(source.c_str()));
  ASSERT_EQ(second.write("second", 6), 6u);
  auto collision = DurableFile::PublishNew(std::move(second), source, target);
  EXPECT_EQ(collision.status.code(), StatusCode::ALREADY_EXISTS);
  EXPECT_FALSE(collision.renamed);
  EXPECT_EQ(std::filesystem::file_size(target), 5u);
  EXPECT_EQ(std::filesystem::file_size(source), 6u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST(DurableFileTest, RejectsInvalidPublicationPathsWithoutMovingSource) {
  const std::string root = "prepared.fixture";
  const auto source = root + "/source";
  std::filesystem::create_directories(root);
  ailego::File writer;
  ASSERT_TRUE(writer.create_exclusive(source.c_str()));
  ASSERT_EQ(writer.write("data", 4), 4u);
  EXPECT_EQ(DurableFile::PublishPrepared(std::move(writer), source, "other")
                .status.code(),
            StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(writer.open(source, false));
  EXPECT_EQ(
      DurableFile::PublishNew(std::move(writer), source, source).status.code(),
      StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(writer.open(source, false));
  const auto other = root + "/other";
  ASSERT_TRUE(DurableFile::Replace(other, "unrelated").status.ok());
  EXPECT_EQ(DurableFile::PublishNew(std::move(writer), other, root + "/target")
                .status.code(),
            StatusCode::INVALID_ARGUMENT);
  EXPECT_TRUE(FileHelper::FileExists(other));
  EXPECT_FALSE(FileHelper::FileExists(root + "/target"));
  EXPECT_EQ(std::filesystem::file_size(source), 4u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST(DurableFileTest, FailureBeforeRenamePreservesOldAndAfterIsUncertain) {
  const std::string path = "durable.fixture";
  for (auto failure :
       {DurableFile::Stage::kWrite, DurableFile::Stage::kFileSync,
        DurableFile::Stage::kClose, DurableFile::Stage::kRename,
        DurableFile::Stage::kDirectorySync}) {
    auto initial = DurableFile::Replace(path, "old");
    ASSERT_TRUE(initial.status.ok()) << initial.status.message();
    ASSERT_TRUE(initial.renamed);
    unsigned calls = 0;
    auto hook = [&](DurableFile::Stage stage, const std::string &destination) {
      EXPECT_EQ(path, destination);
      ++calls;
      return stage == failure ? Status::InternalError("Injected I/O failure")
                              : Status::OK();
    };
    auto outcome = DurableFile::Replace(path, "new", hook);
    ASSERT_FALSE(outcome.status.ok());
    const bool uncertain = failure == DurableFile::Stage::kDirectorySync;
    EXPECT_EQ(uncertain, outcome.renamed);
    EXPECT_GT(calls, 0u);
    ailego::File file;
    ASSERT_TRUE(file.open(path, true));
    std::array<char, 3> bytes{};
    ASSERT_EQ(bytes.size(), file.read(bytes.data(), bytes.size()));
    EXPECT_EQ(uncertain ? "new" : "old",
              std::string(bytes.data(), bytes.size()));
  }
  EXPECT_TRUE(FileHelper::RemoveFile(path));
  FileHelper::RemoveFile(path + ".pending");
}

}  // namespace
}  // namespace zvec
