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
#include <string>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"

namespace zvec {

TEST(DeleteStoreTest, RangeChecksDoNotWrapWithA32BitBitmap) {
  DeleteStore store("deletes");
  store.mark_deleted(5);
  constexpr uint64_t high = uint64_t{1} << 32;
  EXPECT_EQ(1u, store.range_count(5, high));
  EXPECT_EQ(0u, store.range_count(high, high + 5));
  EXPECT_FALSE(store.is_deleted(high + 5));
}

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

}  // namespace zvec
