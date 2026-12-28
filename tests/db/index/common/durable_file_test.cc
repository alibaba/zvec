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
#include <cerrno>
#include <filesystem>
#include <utility>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#ifdef RemoveDirectory
#undef RemoveDirectory
#endif
#endif

namespace zvec {

class DurableFileTest : public ::testing::Test {
 protected:
  static constexpr auto Sync = DurableFile::Sync;
  static constexpr auto SyncDirectory = DurableFile::SyncDirectory;
  static constexpr auto Publish = DurableFile::Publish;
};

namespace {

TEST_F(DurableFileTest, EmptyRenameReplacesStaleError) {
#if defined(_WIN32) || defined(_WIN64)
  ::SetLastError(ERROR_ALREADY_EXISTS);
  const bool renamed = ailego::FileHelper::RenameNoReplace("", "target");
  const auto error = ::GetLastError();
  EXPECT_EQ(error, ERROR_INVALID_PARAMETER);
#else
  errno = EEXIST;
  const bool renamed = ailego::FileHelper::RenameNoReplace("", "target");
  const int error = errno;
  EXPECT_EQ(error, EINVAL);
#endif
  EXPECT_FALSE(renamed);
  EXPECT_FALSE(ailego::FileHelper::GetLastErrorString().empty());
}

TEST_F(DurableFileTest, RenameNoReplaceRejectsEmptyAndExistingDestination) {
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

TEST_F(DurableFileTest, SyncDirectoryAcceptsDirectoryAndRejectsRegularFile) {
  auto synced = SyncDirectory(".");
  ASSERT_TRUE(synced.ok() || synced.code() == StatusCode::NOT_SUPPORTED)
      << synced.message();
  const std::string path = "directory-sync.fixture";
  auto file = DurableFile::Replace(path, "data");
  ASSERT_TRUE(file.status.ok()) << file.status.message();
  EXPECT_FALSE(SyncDirectory(path).ok());
  EXPECT_TRUE(FileHelper::RemoveFile(path));
}

TEST_F(DurableFileTest, OnlyUnsupportedDirectorySyncIsBestEffort) {
  const std::string path = "best-effort.fixture";
  using Stage = DurableFile::Stage;
  auto unsupported = [](Stage stage) {
    return [stage](Stage current, const std::string &) {
      return stage == current ? Status::NotSupported("injected") : Status::OK();
    };
  };
  for (auto stage :
       {Stage::kWrite, Stage::kFileSync, Stage::kClose, Stage::kRename}) {
    auto result = DurableFile::CreateNew(path, "data", unsupported(stage));
    EXPECT_EQ(result.status.code(), StatusCode::NOT_SUPPORTED);
    EXPECT_FALSE(result.renamed);
    EXPECT_FALSE(FileHelper::FileExists(path));
  }
  auto hook = unsupported(Stage::kDirectorySync);
  auto initial = DurableFile::CreateNew(path, "first", hook);
  ASSERT_TRUE(initial.status.ok()) << initial.status.message();
  EXPECT_TRUE(initial.renamed);
  EXPECT_EQ(std::filesystem::file_size(path), 5u);
  auto replaced = DurableFile::Replace(path, "second", hook);
  ASSERT_TRUE(replaced.status.ok()) << replaced.status.message();
  EXPECT_TRUE(replaced.renamed);
  EXPECT_EQ(std::filesystem::file_size(path), 6u);
  EXPECT_TRUE(FileHelper::RemoveFile(path));
}

TEST_F(DurableFileTest, PublishesInUtf8Directory) {
  const std::string root = "snapshot-目录.fixture";
  const auto dir = ailego::FileHelper::PathFromUtf8(root);
  ASSERT_TRUE(std::filesystem::create_directory(dir));
  const auto path = root + "/del.0";
  ASSERT_TRUE(DurableFile::CreateNew(path, "first").status.ok());
  ASSERT_TRUE(DurableFile::Replace(path, "second").status.ok());
  EXPECT_EQ(std::filesystem::file_size(dir / "del.0"), 6u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST_F(DurableFileTest, RejectsInvalidNamesBeforeTouchingPendingFile) {
  const std::string root = "invalid-target.fixture";
  ASSERT_TRUE(std::filesystem::create_directory(root));
  const auto pending = root + "/.pending";
  ASSERT_TRUE(DurableFile::Replace(pending, "untouched").status.ok());
  auto unexpected_write = [](DurableFile::Stage, const std::string &) {
    ADD_FAILURE() << "unexpected publication attempt";
    return Status::InternalError("unexpected write");
  };
  for (const auto &target : {std::string{}, root + "/", root + "/.",
                             root + "/..", root + std::string("/x\0y", 4)}) {
    EXPECT_EQ(
        DurableFile::Replace(target, "data", unexpected_write).status.code(),
        StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(
        DurableFile::CreateNew(target, "data", unexpected_write).status.code(),
        StatusCode::INVALID_ARGUMENT);
  }
  EXPECT_EQ(std::filesystem::file_size(pending), 9u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST_F(DurableFileTest, RenameOntoDirectoryCleansUnpublishedCandidate) {
  const std::string path = "existing-directory.fixture";
  ASSERT_TRUE(std::filesystem::create_directory(path));
  auto result = DurableFile::Replace(path, "candidate");
  EXPECT_FALSE(result.status.ok());
  EXPECT_FALSE(result.renamed);
  EXPECT_FALSE(FileHelper::FileExists(path + ".pending"));
  EXPECT_TRUE(std::filesystem::is_directory(path));
  EXPECT_TRUE(FileHelper::RemoveDirectory(path));
}

#if defined(_WIN32) || defined(_WIN64)
TEST_F(DurableFileTest, SharingViolationLeavesOldFileAndAllowsRetry) {
  const std::string path = "sharing.fixture";
  ASSERT_TRUE(DurableFile::Replace(path, "old").status.ok());
  HANDLE reader = ::CreateFileW(ailego::FileHelper::PathFromUtf8(path).c_str(),
                                GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  ASSERT_NE(reader, INVALID_HANDLE_VALUE);
  auto result = DurableFile::Replace(path, "candidate");
  ::CloseHandle(reader);
  EXPECT_EQ(result.status.code(), StatusCode::INTERNAL_ERROR);
  EXPECT_FALSE(result.renamed);
  EXPECT_FALSE(FileHelper::FileExists(path + ".pending"));
  EXPECT_EQ(std::filesystem::file_size(path), 3u);
  EXPECT_TRUE(DurableFile::Replace(path, "retry").status.ok());
  EXPECT_TRUE(FileHelper::RemoveFile(path));
}
#endif

#if !defined(_WIN32) && !defined(_WIN64)
TEST_F(DurableFileTest, SyncsReadOnlyFiles) {
  const std::string name = "readonly.fixture";
  ASSERT_TRUE(DurableFile::Replace(name, "data").status.ok());
  std::filesystem::permissions(name, std::filesystem::perms::owner_read);
  ailego::File reader;
  ASSERT_TRUE(reader.open(name, true));
  EXPECT_TRUE(Sync(reader, name).ok());
  EXPECT_TRUE(reader.close_checked());
  EXPECT_TRUE(FileHelper::RemoveFile(name));
}

TEST_F(DurableFileTest, DoesNotReopenWriterToSync) {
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

TEST_F(DurableFileTest, PublishNewNeverReplacesAnotherGeneration) {
  const std::string root = "publish-new.fixture";
  const auto scratch = root + "/scratch";
  std::filesystem::create_directories(scratch);
  const auto target = root + "/index";
  const auto source = scratch + "/private";
  ailego::File first;
  ASSERT_TRUE(first.create_exclusive(source.c_str()));
  ASSERT_EQ(first.write("first", 5), 5u);
  ASSERT_TRUE(Publish(std::move(first), source, target, {}, false).status.ok());
  // A hard-link fallback also drops the private name before directory sync.
  EXPECT_FALSE(FileHelper::FileExists(source));
  ailego::File second;
  ASSERT_TRUE(second.create_exclusive(source.c_str()));
  ASSERT_EQ(second.write("second", 6), 6u);
  auto collision = Publish(std::move(second), source, target, {}, false);
  EXPECT_EQ(collision.status.code(), StatusCode::ALREADY_EXISTS);
  EXPECT_FALSE(collision.renamed);
  EXPECT_EQ(std::filesystem::file_size(target), 5u);
  EXPECT_EQ(std::filesystem::file_size(source), 6u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST_F(DurableFileTest, RejectsInvalidPublicationPathsWithoutMovingSource) {
  const std::string root = "prepared.fixture";
  const auto source = root + "/source";
  std::filesystem::create_directories(root);
  ailego::File writer;
  ASSERT_TRUE(writer.create_exclusive(source.c_str()));
  ASSERT_EQ(writer.write("data", 4), 4u);
  EXPECT_EQ(Publish(std::move(writer), source, "other", {}, true).status.code(),
            StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(writer.open(source, false));
  EXPECT_EQ(Publish(std::move(writer), source, source, {}, false).status.code(),
            StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(writer.open(source, false));
  const auto other = root + "/other";
  ASSERT_TRUE(DurableFile::Replace(other, "unrelated").status.ok());
  EXPECT_EQ(Publish(std::move(writer), other, root + "/target", {}, false)
                .status.code(),
            StatusCode::INVALID_ARGUMENT);
  EXPECT_TRUE(FileHelper::FileExists(other));
  EXPECT_FALSE(FileHelper::FileExists(root + "/target"));
  EXPECT_EQ(std::filesystem::file_size(source), 4u);
  EXPECT_TRUE(FileHelper::RemoveDirectory(root));
}

TEST_F(DurableFileTest, FailureBeforeRenamePreservesOldAndAfterIsUncertain) {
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
    ASSERT_EQ(outcome.status.code(), StatusCode::INTERNAL_ERROR);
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
