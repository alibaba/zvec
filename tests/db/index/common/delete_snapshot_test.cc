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
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>
#include <gtest/gtest.h>
#include <zvec/ailego/hash/crc32c.h>
#include "db/index/common/delete_store.h"

namespace zvec {

class DeleteSnapshotTest : public ::testing::Test {
 protected:
  Status serialize_with_hook(ConcurrentRoaringBitmap64 &bitmap, bool overwrite,
                             const DurableFile::Hook &hook) {
    return bitmap.serialize_impl(path, overwrite, hook);
  }

  void SetUp() override {
    std::filesystem::remove_all(root);
    ASSERT_TRUE(std::filesystem::create_directory(root));
  }
  void TearDown() override {
    std::filesystem::remove_all(root);
  }

  const std::string root{"delete-snapshot.fixture"};
  const std::string path{root + "/del.0"};
};

namespace {

TEST_F(DeleteSnapshotTest, InitialSnapshotNeverOverwritesAnExistingFile) {
  DeleteStore store("collection");
  ASSERT_TRUE(store.create_initial_snapshot(path).ok());
  auto empty = DeleteStore::CreateAndLoad("collection", path);
  ASSERT_NE(empty, nullptr);
  EXPECT_TRUE(empty->empty());
  store.mark_deleted(42);
  ASSERT_TRUE(store.flush(path).ok());

  DeleteStore other("other");
  EXPECT_EQ(other.create_initial_snapshot(path).code(),
            StatusCode::ALREADY_EXISTS);
  auto reopened = DeleteStore::CreateAndLoad("collection", path);
  ASSERT_NE(reopened, nullptr);
  EXPECT_TRUE(reopened->is_deleted(42));
}

TEST_F(DeleteSnapshotTest, PreservesLegacyHeaderAndRoaringBytes) {
  // Read the on-disk layout independently of the production header.
  struct LegacyHeader {
    uint64_t magic;
    uint32_t is_32bit;
    uint32_t checksum;
    uint64_t timestamp;
    uint32_t reserved[10];
  };
  static_assert(sizeof(LegacyHeader) == 64);
  auto check = [&](uint64_t id, auto &legacy, bool is_32bit) {
    ConcurrentRoaringBitmap64 bitmap;
    bitmap.add(1);
    bitmap.add(id);
    ASSERT_TRUE(bitmap.serialize(path, true).ok());

    std::string expected(legacy.getSizeInBytes(), '\0');
    ASSERT_EQ(legacy.write(expected.data()), expected.size());
    ASSERT_EQ(std::filesystem::file_size(path),
              sizeof(LegacyHeader) + expected.size());
    std::ifstream input(path, std::ios::binary);
    LegacyHeader header{};
    ASSERT_TRUE(input.read(reinterpret_cast<char *>(&header), sizeof(header)));
    EXPECT_EQ(header.magic, 0x362DDA444AC1B99AULL);
    EXPECT_EQ(header.is_32bit, static_cast<uint32_t>(is_32bit));
    EXPECT_EQ(header.checksum,
              ailego::Crc32c::Hash(expected.data(), expected.size()));
    std::string payload(expected.size(), '\0');
    ASSERT_TRUE(input.read(payload.data(), payload.size()));
    EXPECT_EQ(payload, expected);

    ConcurrentRoaringBitmap64 reader;
    ASSERT_TRUE(reader.deserialize(path).ok());
    EXPECT_EQ(reader.cardinality(), 2u);
    EXPECT_TRUE(reader.contains(1));
    EXPECT_TRUE(reader.contains(id));
  };
  roaring::Roaring small;
  small.add(1);
  small.add(42);
  ASSERT_NO_FATAL_FAILURE(check(42, small, true));
  if (sizeof(size_t) > 4) {
    constexpr uint64_t large_id = (uint64_t{1} << 32) + 7;
    roaring::Roaring64Map large;
    large.add(uint32_t{1});
    large.add(large_id);
    ASSERT_NO_FATAL_FAILURE(check(large_id, large, false));
  }
}

TEST_F(DeleteSnapshotTest, ConcurrentCreatorsPublishExactlyOneSnapshot) {
  std::mutex mutex;
  std::condition_variable ready;
  unsigned staged = 0;
  auto before_rename = [&](DurableFile::Stage stage, const std::string &) {
    if (stage == DurableFile::Stage::kRename) {
      std::unique_lock lock(mutex);
      ++staged;
      ready.notify_all();
      if (!ready.wait_for(lock, std::chrono::seconds(10),
                          [&] { return staged == 2; })) {
        return Status::InternalError("second creator did not reach rename");
      }
    }
    return Status::OK();
  };
  std::array<Status, 2> results;
  auto publish = [&](size_t i) {
    ConcurrentRoaringBitmap64 bitmap;
    bitmap.add(i);
    results[i] = serialize_with_hook(bitmap, false, before_rename);
  };
  std::thread first(publish, 0);
  std::thread second(publish, 1);
  first.join();
  second.join();
  ASSERT_EQ(staged, 2u);
  ASSERT_NE(results[0].ok(), results[1].ok());
  const size_t winner = results[0].ok() ? 0 : 1;
  EXPECT_EQ(results[1 - winner].code(), StatusCode::ALREADY_EXISTS);
  ConcurrentRoaringBitmap64 reader;
  ASSERT_TRUE(reader.deserialize(path).ok());
  EXPECT_TRUE(reader.contains(winner));
  EXPECT_FALSE(reader.contains(1 - winner));
  for (const auto &entry : std::filesystem::directory_iterator(root)) {
    EXPECT_EQ(entry.path(), std::filesystem::path(path));
  }
}

TEST_F(DeleteSnapshotTest, ReadersCanAccessBitmapDuringFileSync) {
  ConcurrentRoaringBitmap64 bitmap;
  bitmap.add(42);
  std::future<bool> reader;
  auto during_sync = [&](DurableFile::Stage stage, const std::string &) {
    if (stage == DurableFile::Stage::kFileSync) {
      reader = std::async(std::launch::async, [&] {
        return bitmap.contains(42) && bitmap.cardinality() == 1;
      });
      if (reader.wait_for(std::chrono::seconds(5)) !=
          std::future_status::ready) {
        return Status::InternalError("reader blocked by snapshot publication");
      }
    }
    return Status::OK();
  };
  auto result = serialize_with_hook(bitmap, true, during_sync);
  ASSERT_TRUE(result.ok()) << result.message();
  ASSERT_TRUE(reader.valid());
  EXPECT_TRUE(reader.get());
}

TEST_F(DeleteSnapshotTest, FailedCreateCleansOnlyPrivateFiles) {
  for (auto stage : {DurableFile::Stage::kWrite, DurableFile::Stage::kFileSync,
                     DurableFile::Stage::kClose, DurableFile::Stage::kRename,
                     DurableFile::Stage::kDirectorySync}) {
    ConcurrentRoaringBitmap64 bitmap;
    bitmap.add(42);
    auto fail = [stage](DurableFile::Stage current, const std::string &) {
      return current == stage ? Status::InternalError("injected")
                              : Status::OK();
    };
    EXPECT_FALSE(serialize_with_hook(bitmap, false, fail).ok());
    if (stage == DurableFile::Stage::kDirectorySync) {
      ConcurrentRoaringBitmap64 reader;
      ASSERT_TRUE(reader.deserialize(path).ok());
      EXPECT_TRUE(reader.contains(42));
      ASSERT_TRUE(std::filesystem::remove(path));
    }
    EXPECT_TRUE(std::filesystem::is_empty(root));
  }
}

TEST_F(DeleteSnapshotTest, PreservesDiskErrorAndConflictStatusCodes) {
  ConcurrentRoaringBitmap64 bitmap;
  auto missing = root + "/missing/del.1";
  auto failed = bitmap.serialize(missing, true);
  EXPECT_EQ(failed.code(), StatusCode::INTERNAL_ERROR);
  EXPECT_NE(failed.message().find(missing), std::string::npos);
  EXPECT_EQ(bitmap.serialize(root, true).code(), StatusCode::INVALID_ARGUMENT);
  ASSERT_TRUE(bitmap.serialize(path, false).ok());
  EXPECT_EQ(bitmap.serialize(path, false).code(), StatusCode::ALREADY_EXISTS);
}

TEST_F(DeleteSnapshotTest, ReplacesStalePendingFileOnRetry) {
  DeleteStore store("retry");
  store.mark_deleted(7);
  std::ofstream(path + ".pending", std::ios::binary) << "incomplete";
  ASSERT_TRUE(store.flush(path).ok());
  EXPECT_FALSE(std::filesystem::exists(path + ".pending"));
  auto reader = DeleteStore::CreateAndLoad("retry", path);
  ASSERT_NE(reader, nullptr);
  EXPECT_TRUE(reader->is_deleted(7));
}

TEST_F(DeleteSnapshotTest, FailedPublicationPreservesSnapshotAndCanRetry) {
  for (auto stage : {DurableFile::Stage::kWrite, DurableFile::Stage::kFileSync,
                     DurableFile::Stage::kClose, DurableFile::Stage::kRename,
                     DurableFile::Stage::kDirectorySync}) {
    ConcurrentRoaringBitmap64 bitmap;
    bitmap.add(1);
    ASSERT_TRUE(bitmap.serialize(path, true).ok());
    bitmap.add(2);
    auto fail = [stage](DurableFile::Stage current, const std::string &) {
      return current == stage ? Status::InternalError("injected")
                              : Status::OK();
    };
    EXPECT_FALSE(serialize_with_hook(bitmap, true, fail).ok());
    ConcurrentRoaringBitmap64 reader;
    ASSERT_TRUE(reader.deserialize(path).ok());
    EXPECT_TRUE(reader.contains(1));
    EXPECT_EQ(reader.contains(2), stage == DurableFile::Stage::kDirectorySync);
    EXPECT_FALSE(std::filesystem::exists(path + ".pending"));

    ASSERT_TRUE(bitmap.serialize(path, true).ok());
    ASSERT_TRUE(reader.deserialize(path).ok());
    EXPECT_TRUE(reader.contains(2));
  }
}

}  // namespace
}  // namespace zvec
