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

#include "db/index/common/delete_store.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"

namespace zvec {

TEST(DeleteStoreTest, PreparedDeletionSnapshotStaysDirtyUntilCommit) {
  const std::string path = "./delete_store_test.bitmap";
  auto cleanup =
      ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });
  DeleteStore source("source");
  source.mark_deleted(12);
  ASSERT_FALSE(source.prepare_snapshot(path + "/missing").ok());
  EXPECT_TRUE(source.modified_since_last_flush());
  ASSERT_TRUE(source.prepare_snapshot(path).ok());
  EXPECT_TRUE(source.modified_since_last_flush());
  DeleteStore reopened("snapshot");
  ASSERT_TRUE(reopened.load(path).ok());
  EXPECT_TRUE(reopened.is_deleted(12));
  source.checkpoint_committed();
  EXPECT_FALSE(source.modified_since_last_flush());
}

TEST(DeleteStoreTest, CacheHitsIncludeHolesAndUnallocatedPages) {
  AtomicBitmapLookup lookup;
  const auto page = AtomicBitmapLookup::kPageIds;
  const auto window = AtomicBitmapLookup::kWindow;
  const auto limit = AtomicBitmapLookup::kLimit;
  EXPECT_EQ(lookup.contains(7), false);
  lookup.add(page - 1);
  lookup.add(page);
  lookup.add(page + 31);
  lookup.add(page + 32);
  EXPECT_EQ(lookup.contains(page - 1), true);
  EXPECT_EQ(lookup.contains(page), true);
  EXPECT_EQ(lookup.contains(page + 1), false);
  EXPECT_EQ(lookup.contains(page + 31), true);
  EXPECT_EQ(lookup.contains(page + 32), true);
  EXPECT_EQ(lookup.contains(window + page), false);
  EXPECT_EQ(lookup.contains(2 * page), false);

  // Replacing a word must not carry its bits forward or allow an older
  // out-of-order deletion to replace the newer word.
  lookup.add(window + page + 1);
  lookup.add(page + 2);
  EXPECT_FALSE(lookup.contains(page).has_value());
  EXPECT_EQ(lookup.contains(window + page), false);
  EXPECT_EQ(lookup.contains(window + page + 1), true);
  EXPECT_EQ(lookup.contains(window + page + 2), false);
  lookup.add(limit - 1);
  EXPECT_EQ(lookup.contains(limit - 1), true);
  EXPECT_FALSE(lookup.contains(limit).has_value());
  AtomicBitmapLookup restored(window + 5);
  EXPECT_FALSE(restored.contains(5).has_value());
  EXPECT_EQ(restored.contains(6), false);
}

TEST(DeleteStoreTest, EvictedAndUnrepresentableIdsUseRoaring) {
  if (sizeof(size_t) < 8) GTEST_SKIP();
  DeleteStore store("collisions");
  const auto window = AtomicBitmapLookup::kWindow;
  const auto limit = AtomicBitmapLookup::kLimit;
  const auto high = uint64_t{1} << 32;
  const std::array<uint64_t, 8> ids = {1,          window + 2, 3, high + 4,
                                       window + 5, limit + 6,  7, UINT64_MAX};
  for (auto id : ids) store.mark_deleted(id);
  store.mark_deleted(1);
  EXPECT_EQ(store.count(), ids.size());
  for (auto id : ids) {
    EXPECT_TRUE(store.is_deleted(id));
    EXPECT_FALSE(store.is_deleted(id - 1));
  }
  EXPECT_FALSE(store.is_deleted(2));
  EXPECT_FALSE(store.is_deleted(high + 1));
  EXPECT_FALSE(store.is_deleted(6));
}

TEST(DeleteStoreTest, RestoreAndCloneKeepIndependentDeletionState) {
  if (sizeof(size_t) < 8) GTEST_SKIP();
  const std::string path = "./delete_store_restore.bitmap";
  auto cleanup =
      ailego::ScopeGuard::Make([&] { FileHelper::RemoveFile(path); });
  const auto high = uint64_t{1} << 32;
  const auto first = high - AtomicBitmapLookup::kWindow + 4;
  DeleteStore source("source");
  const std::array<uint64_t, 5> ids = {0, first - 1, first, high - 1, high + 3};
  for (auto id : ids) source.mark_deleted(id);
  ASSERT_TRUE(source.flush(path).ok());
  auto restored = DeleteStore::CreateAndLoad("restored", path);
  ASSERT_NE(restored, nullptr);
  auto clone = restored->clone();
  restored->mark_deleted(high + 4);
  clone->mark_deleted(first + 1);
  EXPECT_FALSE(clone->is_deleted(high + 4));
  EXPECT_FALSE(restored->is_deleted(first + 1));
  for (auto id : ids) {
    EXPECT_TRUE(restored->is_deleted(id));
    EXPECT_TRUE(clone->is_deleted(id));
  }

  DeleteStore replacement("replacement");
  replacement.mark_deleted(9);
  ASSERT_TRUE(replacement.flush(path).ok());
  // A damaged 32-bit replacement must not switch the live 64-bit bitmap.
  std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
  EXPECT_FALSE(restored->load(path).ok());
  EXPECT_EQ(restored->count(), ids.size() + 1);
  EXPECT_TRUE(restored->is_deleted(high + 4));
  ASSERT_TRUE(replacement.flush(path).ok());
  ASSERT_TRUE(restored->load(path).ok());
  EXPECT_TRUE(restored->is_deleted(9));
  for (auto id : ids) EXPECT_FALSE(restored->is_deleted(id));
  EXPECT_FALSE(restored->is_deleted(high + 4));
  EXPECT_TRUE(clone->is_deleted(first));
}

TEST(DeleteStoreTest, DestructiveOperationsInvalidatePublishedWords) {
  ConcurrentRoaringBitmap64 bitmap;
  bitmap.add(2);
  bitmap.add(3);
  bitmap.remove_range_closed(2, 2);
  EXPECT_FALSE(bitmap.contains(2));
  EXPECT_TRUE(bitmap.contains(3));
  bitmap.clear();
  EXPECT_FALSE(bitmap.contains(3));
  bitmap.add(4);
  EXPECT_TRUE(bitmap.contains(4));
  ConcurrentRoaringBitmap64 other;
  other.add(9);
  other = bitmap;
  EXPECT_FALSE(other.contains(9));
  EXPECT_TRUE(other.contains(4));
}

TEST(DeleteStoreTest, ReadersObservePublishedMarksDuringConcurrentDeletes) {
  DeleteStore store("concurrent");
  constexpr size_t kCount = 32768;
  std::array<std::atomic<size_t>, 2> published{};
  std::atomic<bool> start{false};
  bool mismatch = false;
  auto write = [&](size_t lane) {
    while (!start.load()) std::this_thread::yield();
    for (size_t i = 0; i < kCount; ++i) {
      store.mark_deleted(i * 4 + lane);
      published[lane].store(i + 1);
    }
  };
  std::thread first(write, 0);
  std::thread second(write, 1);
  start.store(true);
  for (size_t i = 0; i < kCount; ++i) {
    for (size_t lane = 0; lane < 2; ++lane) {
      while (published[lane].load() <= i) std::this_thread::yield();
      if (!store.is_deleted(i * 4 + lane) || store.is_deleted(i * 4 + 2)) {
        mismatch = true;
      }
    }
  }
  first.join();
  second.join();
  EXPECT_FALSE(mismatch);
  EXPECT_EQ(store.count(), 2 * kCount);
}

}  // namespace zvec
