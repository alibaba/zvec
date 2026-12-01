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

#include "db/common/rocksdb_context.h"
#include <random>
#include <set>
#include <gtest/gtest.h>
#include <rocksdb/convenience.h>
#include <rocksdb/merge_operator.h>
#include <rocksdb/metadata.h>
#include <rocksdb/table_properties.h>
#include <rocksdb/utilities/stackable_db.h>
#include "tests/test_util.h"

namespace zvec {
namespace {

std::string large_value() {
  std::mt19937 random(17);
  std::string value(128 * 1024, '\0');
  for (auto &byte : value) byte = static_cast<char>(random() & 0xff);
  return value;
}

class RocksdbCompactionTest : public testing::Test {
 protected:
  void SetUp() override {
    path_ = std::string("./rocksdb_compaction_") +
            testing::UnitTest::GetInstance()->current_test_info()->name();
    test_util::RemoveTestPath(path_);
    std::shared_ptr<rocksdb::MergeOperator> merge_op;
    ASSERT_TRUE(
        rocksdb::MergeOperator::CreateFromString({}, "stringappend", &merge_op)
            .ok());
    ASSERT_TRUE(context_.create(path_, {"data", "other"}, merge_op).ok());
    data_ = context_.get_cf("data");
    other_ = context_.get_cf("other");
    ASSERT_NE(data_, nullptr);
    ASSERT_NE(other_, nullptr);
    for (auto *cf : {data_, other_}) {
      ASSERT_TRUE(context_.db_
                      ->SetOptions(cf, {{"disable_auto_compactions", "true"},
                                        {"target_file_size_base", "65536"}})
                      .ok());
    }
  }

  void TearDown() override {
    if (context_.db_) EXPECT_TRUE(context_.close().ok());
    test_util::RemoveTestPath(path_);
  }

  std::set<uint64_t> live_file_numbers(rocksdb::ColumnFamilyHandle *cf) {
    rocksdb::ColumnFamilyMetaData metadata;
    context_.db_->GetColumnFamilyMetaData(cf, &metadata);
    std::set<uint64_t> numbers;
    for (const auto &level : metadata.levels) {
      for (const auto &file : level.files) numbers.insert(file.file_number);
    }
    return numbers;
  }

  uint64_t merge_operands(rocksdb::ColumnFamilyHandle *cf) {
    rocksdb::TablePropertiesCollection tables;
    auto status = context_.db_->GetPropertiesOfAllTables(cf, &tables);
    EXPECT_TRUE(status.ok()) << status.ToString();
    uint64_t count = 0;
    for (const auto &table : tables) count += table.second->num_merge_operands;
    return count;
  }

  void expect_value(rocksdb::ColumnFamilyHandle *cf, const std::string &key,
                    const std::string &expected) {
    std::string actual;
    auto status = context_.db_->Get({}, cf, key, &actual);
    ASSERT_TRUE(status.ok()) << status.ToString();
    EXPECT_EQ(actual, expected);
  }

  std::string path_;
  RocksdbContext context_;
  rocksdb::ColumnFamilyHandle *data_{};
  rocksdb::ColumnFamilyHandle *other_{};
};

TEST_F(RocksdbCompactionTest, SealMaterializesOperandsOnlyInSelectedFamilies) {
  const auto clean_value = large_value();
  ASSERT_TRUE(context_.db_->Put({}, data_, "clean", clean_value).ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  const auto clean_file = live_file_numbers(data_);
  ASSERT_EQ(clean_file.size(), 1u);
  for (auto *cf : {data_, other_}) {
    ASSERT_TRUE(context_.db_->Merge({}, cf, "key", "first").ok());
    ASSERT_TRUE(context_.db_->Merge({}, cf, "key", "second").ok());
    ASSERT_TRUE(context_.db_->Flush({}, cf).ok());
    // Move the disjoint files below L0 without rewriting their records.
    ASSERT_TRUE(context_.db_->PromoteL0(cf, 1).ok());
  }
  const auto original_data = live_file_numbers(data_);
  const auto original_other = live_file_numbers(other_);
  ASSERT_EQ(original_data.size(), 2u);
  ASSERT_EQ(original_other.size(), 1u);
  ASSERT_TRUE(context_.compact().ok());
  ASSERT_EQ(live_file_numbers(data_), original_data);
  ASSERT_EQ(live_file_numbers(other_), original_other);
  ASSERT_GT(merge_operands(data_), 0u);
  ASSERT_GT(merge_operands(other_), 0u);
  expect_value(data_, "key", "first,second");

  const auto status = context_.compact(true, {"data", "missing", "unknown"});
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(live_file_numbers(data_), original_data);
  ASSERT_TRUE(context_.compact(true, {"data"}).ok());
  EXPECT_EQ(merge_operands(data_), 0u);
  const auto sealed_data = live_file_numbers(data_);
  EXPECT_NE(sealed_data, original_data);
  EXPECT_EQ(sealed_data.count(*clean_file.begin()), 1u);
  expect_value(data_, "clean", clean_value);
  EXPECT_EQ(live_file_numbers(other_), original_other);
  EXPECT_GT(merge_operands(other_), 0u);
  expect_value(data_, "key", "first,second");
  expect_value(other_, "key", "first,second");

  ASSERT_TRUE(context_.compact(true).ok());
  EXPECT_EQ(live_file_numbers(data_), sealed_data);
  EXPECT_EQ(merge_operands(other_), 0u);
  expect_value(other_, "key", "first,second");
}

TEST_F(RocksdbCompactionTest, NormalCompactionResolvesOverlappingL0Files) {
  ASSERT_TRUE(context_.db_->Put({}, data_, "changed", "old").ok());
  ASSERT_TRUE(context_.db_->Put({}, data_, "deleted", "value").ok());
  ASSERT_TRUE(context_.db_->Put({}, data_, "kept", "original").ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  ASSERT_TRUE(context_.db_->Put({}, data_, "changed", "new").ok());
  ASSERT_TRUE(context_.db_->Delete({}, data_, "deleted").ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());

  rocksdb::ColumnFamilyMetaData metadata;
  context_.db_->GetColumnFamilyMetaData(data_, &metadata);
  ASSERT_EQ(metadata.levels.at(0).files.size(), 2u);
  ASSERT_EQ(merge_operands(data_), 0u);
  ASSERT_TRUE(context_.compact().ok());
  context_.db_->GetColumnFamilyMetaData(data_, &metadata);
  EXPECT_TRUE(metadata.levels.at(0).files.empty());
  expect_value(data_, "changed", "new");
  expect_value(data_, "kept", "original");
  std::string value;
  EXPECT_TRUE(context_.db_->Get({}, data_, "deleted", &value).IsNotFound());
}

TEST_F(RocksdbCompactionTest, NormalCompactionPacksOnlyAdjacentSmallFiles) {
  const auto large = large_value();
  ASSERT_TRUE(context_.db_->Put({}, data_, "a", large).ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  const auto large_file = live_file_numbers(data_);
  ASSERT_EQ(large_file.size(), 1u);
  for (const char *key : {"b", "c", "d"}) {
    ASSERT_TRUE(context_.db_->Put({}, data_, key, key).ok());
    ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  }
  ASSERT_TRUE(context_.db_->PromoteL0(data_, 1).ok());
  ASSERT_EQ(live_file_numbers(data_).size(), 4u);

  ASSERT_TRUE(context_.compact().ok());
  const auto packed = live_file_numbers(data_);
  EXPECT_EQ(packed.size(), 2u);
  EXPECT_EQ(packed.count(*large_file.begin()), 1u);
  expect_value(data_, "a", large);
  for (const char *key : {"b", "c", "d"}) expect_value(data_, key, key);

  ASSERT_TRUE(context_.compact().ok());
  EXPECT_EQ(live_file_numbers(data_), packed);
  ASSERT_TRUE(context_.compact(true).ok());
  EXPECT_EQ(live_file_numbers(data_), packed);
}

TEST_F(RocksdbCompactionTest, SealRewritesFileCreatedAfterPropertiesRead) {
  class FlushAfterPropertiesRead : public rocksdb::StackableDB {
   public:
    using StackableDB::StackableDB;
    rocksdb::Status GetPropertiesOfAllTables(
        rocksdb::ColumnFamilyHandle *cf,
        rocksdb::TablePropertiesCollection *properties) override {
      auto status = StackableDB::GetPropertiesOfAllTables(cf, properties);
      if (!status.ok() || flushed_) return status;
      flushed_ = true;
      status = Merge({}, cf, "key", "value");
      if (!status.ok()) return status;
      return Flush({}, cf);
    }

   private:
    bool flushed_{false};
  };

  const auto clean_value = large_value();
  ASSERT_TRUE(context_.db_->Put({}, data_, "clean", clean_value).ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  ASSERT_TRUE(context_.db_->PromoteL0(data_, 1).ok());
  const auto clean_file = live_file_numbers(data_);
  ASSERT_EQ(clean_file.size(), 1u);
  context_.db_ =
      std::make_unique<FlushAfterPropertiesRead>(std::move(context_.db_));

  ASSERT_TRUE(context_.compact(true, {"data"}).ok());
  expect_value(data_, "key", "value");
  expect_value(data_, "clean", clean_value);
  EXPECT_EQ(live_file_numbers(data_).count(*clean_file.begin()), 1u);
  EXPECT_EQ(merge_operands(data_), 0u);
}

TEST_F(RocksdbCompactionTest, ReturnsColumnFamilyFailureAndCanRetry) {
  class FailRewriteOnce : public rocksdb::StackableDB {
   public:
    using StackableDB::StackableDB;
    rocksdb::Status CompactRange(const rocksdb::CompactRangeOptions &options,
                                 rocksdb::ColumnFamilyHandle *cf,
                                 const rocksdb::Slice *begin,
                                 const rocksdb::Slice *end) override {
      if (fail_ && cf->GetName() == "data" && begin && end) {
        fail_ = false;
        return rocksdb::Status::IOError("injected rewrite failure");
      }
      return StackableDB::CompactRange(options, cf, begin, end);
    }

   private:
    bool fail_{true};
  };

  ASSERT_TRUE(context_.db_->Merge({}, data_, "key", "value").ok());
  ASSERT_TRUE(context_.db_->Flush({}, data_).ok());
  ASSERT_TRUE(context_.db_->PromoteL0(data_, 1).ok());
  context_.db_ = std::make_unique<FailRewriteOnce>(std::move(context_.db_));

  ASSERT_EQ(context_.compact(true).code(), StatusCode::INTERNAL_ERROR);
  EXPECT_GT(merge_operands(data_), 0u);
  ASSERT_TRUE(context_.compact(true).ok());
  EXPECT_EQ(merge_operands(data_), 0u);
  expect_value(data_, "key", "value");
}

TEST_F(RocksdbCompactionTest, FailedResetRemovesDroppedFamilyHandle) {
  class FailCreateColumnFamily : public rocksdb::StackableDB {
   public:
    using StackableDB::StackableDB;
    rocksdb::Status CreateColumnFamily(
        const rocksdb::ColumnFamilyOptions &, const std::string &,
        rocksdb::ColumnFamilyHandle **) override {
      return rocksdb::Status::IOError("injected create failure");
    }
  };

  context_.db_ =
      std::make_unique<FailCreateColumnFamily>(std::move(context_.db_));
  ASSERT_EQ(context_.reset_cf("data").code(), StatusCode::INTERNAL_ERROR);
  EXPECT_EQ(context_.get_cf("data"), nullptr);
  ASSERT_EQ(context_.get_cf("other"), other_);
  ASSERT_TRUE(context_.db_->Put({}, other_, "key", "value").ok());
  ASSERT_TRUE(context_.flush().ok());
  expect_value(other_, "key", "value");
  EXPECT_TRUE(context_.close().ok());
}

}  // namespace
}  // namespace zvec
