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

#include <algorithm>
#include <atomic>
#include <cstring>
#include <optional>
#include <random>
#include <thread>
#include <utility>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <rocksdb/iterator.h>
#include <rocksdb/utilities/stackable_db.h>
#include "db/index/column/inverted_column/inverted_indexer.h"
#include "db/index/column/inverted_column/inverted_rocksdb_merger.h"
#include "db/sqlengine/sqlengine.h"
#include "sqlengine/mock_segment.h"
#include "tests/test_util.h"


namespace zvec {

namespace {

std::string Raw(int32_t value) {
  return std::string(reinterpret_cast<const char *>(&value), sizeof(value));
}


int32_t Decode(const std::string &value) {
  uint32_t bits = 0;
  for (unsigned char c : value) {
    bits = (bits << 8) | c;
  }
  bits ^= uint32_t{1} << 31;
  int32_t number;
  std::memcpy(&number, &bits, sizeof(number));
  return number;
}


class ReadCounter : public rocksdb::StackableDB {
 public:
  explicit ReadCounter(rocksdb::DB *db)
      : StackableDB(std::shared_ptr<rocksdb::DB>(db, [](rocksdb::DB *) {})) {}


  rocksdb::Status Get(const rocksdb::ReadOptions &options,
                      rocksdb::ColumnFamilyHandle *cf,
                      const rocksdb::Slice &key,
                      rocksdb::PinnableSlice *value) override {
    ++reads;
    if (cf && cf->GetName() == "value$TERMS") {
      ++term_gets;
    }
    if (fail_get_key && key == *fail_get_key) {
      return rocksdb::Status::IOError("injected Get failure");
    }
    return StackableDB::Get(options, cf, key, value);
  }


  rocksdb::Iterator *NewIterator(const rocksdb::ReadOptions &options,
                                 rocksdb::ColumnFamilyHandle *cf) override {
    ++reads;
    if (cf && cf->GetName() == "value$TERMS") {
      ++term_iters;
    }
    if (cf && cf->GetName() == "value$RANGES") {
      ++range_iters;
    }
    if (cf && cf->GetName() == fail_iterator_cf) {
      return rocksdb::NewErrorIterator(
          rocksdb::Status::IOError("injected iterator read failure"));
    }
    return StackableDB::NewIterator(options, cf);
  }


  rocksdb::Status Write(const rocksdb::WriteOptions &options,
                        rocksdb::WriteBatch *batch) override {
    if (fail_next_write) {
      fail_next_write = false;
      return rocksdb::Status::IOError("injected write batch failure");
    }
    return StackableDB::Write(options, batch);
  }

  using StackableDB::Flush;
  rocksdb::Status Flush(const rocksdb::FlushOptions &options,
                        rocksdb::ColumnFamilyHandle *cf) override {
    if (fail_cdf_flush && cf && cf->GetName() == INVERT_CDF) {
      return rocksdb::Status::IOError("injected CDF flush failure");
    }
    return StackableDB::Flush(options, cf);
  }

  std::optional<std::string> fail_get_key;
  std::string fail_iterator_cf;
  bool fail_next_write{false};
  bool fail_cdf_flush{false};
  std::atomic<size_t> reads{0};
  std::atomic<size_t> term_gets{0};
  std::atomic<size_t> term_iters{0};
  std::atomic<size_t> range_iters{0};
};


}  // namespace


class InvertedRangeCacheTest : public testing::Test {
 protected:
  void SetUp() override {
    path_ = std::string("./range_prefix_") +
            testing::UnitTest::GetInstance()->current_test_info()->name();
    test_util::RemoveTestPath(path_);
  }

  void TearDown() override {
    column_.reset();
    if (context_.db_) {
      context_.close();
    }
    test_util::RemoveTestPath(path_);
  }


  void create(DataType type = DataType::INT32, bool enable_range = true) {
    field_ =
        FieldSchema("value", type, true,
                    std::make_shared<InvertIndexParams>(enable_range, false));
    ASSERT_TRUE(context_
                    .create(path_, {"value$TERMS", "value$RANGES", INVERT_CDF},
                            std::make_shared<InvertedRocksdbValueMerger>())
                    .ok());
    column_ = InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                   context_, false);
    ASSERT_NE(column_, nullptr);
  }


  void reopen(bool fail_terms = false) {
    const bool was_sealed = column_->is_sealed();
    column_.reset();
    if (!context_.read_only()) {
      ASSERT_TRUE(context_.flush().ok());
    }
    ASSERT_TRUE(context_.close().ok());
    ASSERT_TRUE(
        context_
            .open(path_, true, std::make_shared<InvertedRocksdbValueMerger>())
            .ok());
    auto original = std::move(context_.db_);
    auto counter = std::make_unique<ReadCounter>(original.get());
    auto *reader = counter.get();
    if (fail_terms) reader->fail_iterator_cf = "value$TERMS";
    context_.db_ = std::move(counter);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    column_ = InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                   context_, true);
    ASSERT_NE(column_, nullptr);
    EXPECT_EQ(column_->is_sealed(), was_sealed);
    EXPECT_EQ(reader->range_iters.load(), 0);
    EXPECT_EQ(reader->term_iters.load(),
              was_sealed && column_->supports_term_bounds() ? 1u : 0u);
  }


  Status seal_with_failed_write() {
    auto original = std::move(context_.db_);
    auto writer = std::make_unique<ReadCounter>(original.get());
    auto *probe = writer.get();
    probe->fail_next_write = true;
    context_.db_ = std::move(writer);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    auto status = column_->seal();
    EXPECT_FALSE(probe->fail_next_write);
    return status;
  }


  std::vector<std::optional<int32_t>> values(bool nulls = true,
                                             bool hot = false,
                                             int32_t count = 8000) {
    std::vector<std::optional<int32_t>> data;
    for (int32_t i = 0; i < count; ++i) {
      const auto value = hot && i > 1000 && i < 7000 ? 0 : i - count / 2;
      data.emplace_back(nulls && i % 97 == 0 ? std::nullopt
                                             : std::optional<int32_t>(value));
    }
    std::mt19937 random(881);
    std::shuffle(data.begin(), data.end(), random);
    for (uint32_t i = 0; i < data.size(); ++i) {
      EXPECT_TRUE((data[i] ? column_->insert(i, Raw(*data[i]))
                           : column_->insert_null(i))
                      .ok());
    }
    return data;
  }


  template <class T, class Encode>
  void verify(const std::vector<std::optional<T>> &data,
              const std::vector<T> &bounds, Encode encode) {
    for (const auto &bound : bounds) {
      for (CompareOp op :
           {CompareOp::LT, CompareOp::LE, CompareOp::GT, CompareOp::GE}) {
        auto result = column_->search(encode(bound), op);
        ASSERT_NE(result, nullptr);
        auto it = result->create_iterator();
        size_t count = 0;
        for (uint32_t id = 0; id < data.size(); ++id) {
          if (!data[id]) {
            continue;
          }
          bool match = op == CompareOp::LT   ? *data[id] < bound
                       : op == CompareOp::LE ? *data[id] <= bound
                       : op == CompareOp::GT ? *data[id] > bound
                                             : *data[id] >= bound;
          if (!match) {
            continue;
          }
          ASSERT_TRUE(it->valid());
          ASSERT_EQ(it->doc_id(), id);
          it->next();
          ++count;
        }
        EXPECT_FALSE(it->valid());
        EXPECT_EQ(result->count(), count);
      }
    }
  }


  RangeQueryPlan range_plan(int32_t bound, CompareOp op) const {
    return column_->plan_range(column_->encode(Raw(bound)), op,
                               cached_range(column_));
  }


  const InvertedRangeCache *cached_range(
      const InvertedColumnIndexer::Ptr &column) const {
    return column->range_cache();
  }


  std::string path_;
  FieldSchema field_;
  RocksdbContext context_;
  InvertedColumnIndexer::Ptr column_;
};


namespace {

TEST_F(InvertedRangeCacheTest, ExactIntegerBoundsSurviveReopen) {
  using Match = InvertedColumnIndexer::RangeMatch;
  create();
  const auto data = values(false);
  const auto classify = [&](CompareOp op, int32_t bound) {
    return column_->classify_range(Raw(bound), op, data.size());
  };
  EXPECT_EQ(classify(CompareOp::GE, -4000), Match::Unknown);
  ASSERT_TRUE(column_->seal().ok());
  const auto check = [&]() {
    // Input is shuffled and spans both sides of the signed encoding boundary.
    EXPECT_EQ(classify(CompareOp::LT, -4000), Match::None);
    EXPECT_EQ(classify(CompareOp::LE, -4001), Match::None);
    EXPECT_EQ(classify(CompareOp::GT, 3999), Match::None);
    EXPECT_EQ(classify(CompareOp::GE, 4000), Match::None);
    EXPECT_EQ(classify(CompareOp::LT, 4000), Match::All);
    EXPECT_EQ(classify(CompareOp::LE, 3999), Match::All);
    EXPECT_EQ(classify(CompareOp::GT, -4001), Match::All);
    EXPECT_EQ(classify(CompareOp::GE, -4000), Match::All);
    EXPECT_EQ(classify(CompareOp::GT, -4000), Match::Unknown);
    EXPECT_EQ(classify(CompareOp::LT, 3999), Match::Unknown);
    EXPECT_EQ(classify(CompareOp::GE, 3999), Match::Unknown);
    EXPECT_EQ(classify(CompareOp::LE, -4000), Match::Unknown);
    EXPECT_EQ(classify(CompareOp::EQ, 0), Match::Unknown);
    EXPECT_EQ(
        column_->classify_range(Raw(4000), CompareOp::LT, data.size() + 1),
        Match::Unknown);
  };
  check();
  reopen();
  check();
}


TEST_F(InvertedRangeCacheTest, ConstantTermSurvivesDroppedRangeBuckets) {
  using Match = InvertedColumnIndexer::RangeMatch;
  create();
  for (uint32_t id = 0; id < 32; ++id) {
    ASSERT_TRUE(column_->insert(id, Raw(7)).ok());
  }
  const auto check = [&]() {
    EXPECT_EQ(cached_range(column_), nullptr);
    EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::GE, 32), Match::All);
    EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::LE, 32), Match::All);
    EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::GT, 32), Match::None);
    EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::LT, 32), Match::None);
    EXPECT_EQ(column_->classify_range("7", CompareOp::LT, 32), Match::Unknown);
  };
  {
    auto original = std::move(context_.db_);
    auto counter = std::make_unique<ReadCounter>(original.get());
    auto *reader = counter.get();
    context_.db_ = std::move(counter);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    ASSERT_TRUE(column_->seal().ok());
    // One iterator for the statistics scan and one for the optional bounds.
    EXPECT_EQ(reader->term_iters.load(), 2u);
    const auto reads = reader->reads.load();
    check();
    EXPECT_EQ(reader->reads.load(), reads);
  }
  reopen();
  check();
}


TEST_F(InvertedRangeCacheTest, EmptyVectorRangeSkipsPostingsAndVectorIndex) {
  // With one term the CDF can estimate 100% for "value < 7" and choose
  // to read the entire posting for 7 before taking its complement.
  create();
  for (uint32_t id = 0; id < 32; ++id) {
    ASSERT_TRUE(column_->insert(id, Raw(7)).ok());
  }
  ASSERT_TRUE(column_->seal().ok());

  class EmptyRangeSegment final : public MockSegment {
   public:
    uint64_t doc_count_snapshot() const override {
      return 32;
    }
    InvertedColumnIndexer::Ptr get_scalar_indexer(
        const std::string &) const override {
      return index;
    }
    CombinedVectorColumnIndexer::Ptr get_combined_vector_indexer(
        const std::string &) const override {
      ADD_FAILURE() << "Unexpected vector index access";
      return nullptr;
    }
    InvertedColumnIndexer::Ptr index;
  };
  auto segment = std::make_shared<EmptyRangeSegment>();
  segment->index = column_;
  auto schema = std::make_shared<CollectionSchema>("constant");
  ASSERT_TRUE(schema->add_field(std::make_shared<FieldSchema>(field_)).ok());
  ASSERT_TRUE(schema
                  ->add_field(std::make_shared<FieldSchema>(
                      "vec", DataType::VECTOR_FP32, 4, false,
                      std::make_shared<FlatIndexParams>(MetricType::L2)))
                  .ok());
  SearchQuery query;
  query.filter_ = "value < 7";
  query.topk_ = 1;
  query.target_.field_name_ = "vec";
  query.target_.set_vector(std::string(4 * sizeof(float), '\0'));

  auto original = std::move(context_.db_);
  auto counter = std::make_unique<ReadCounter>(original.get());
  auto *reader = counter.get();
  context_.db_ = std::move(counter);
  AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
  auto engine = sqlengine::SQLEngine::create(std::make_shared<Profiler>());
  auto result = engine->execute(schema, query, {segment});
  EXPECT_EQ(reader->reads.load(), 0u);
  ASSERT_TRUE(result.has_value()) << result.error().message();
  EXPECT_TRUE(result->empty());
}


TEST_F(InvertedRangeCacheTest, UnsignedBoundsWithoutRangeOptimization) {
  using Match = InvertedColumnIndexer::RangeMatch;
  create(DataType::UINT64, false);
  const auto raw = [](uint64_t value) {
    return std::string(reinterpret_cast<const char *>(&value), sizeof(value));
  };
  ASSERT_TRUE(column_->insert(0, raw(UINT64_MAX)).ok());
  ASSERT_TRUE(column_->insert(1, raw(0)).ok());
  ASSERT_TRUE(column_->insert_null(2).ok());
  ASSERT_TRUE(column_->seal().ok());
  const auto check = [&]() {
    EXPECT_EQ(column_->classify_range(raw(0), CompareOp::LT, 3), Match::None);
    EXPECT_EQ(column_->classify_range(raw(UINT64_MAX), CompareOp::GT, 3),
              Match::None);
    EXPECT_EQ(column_->classify_range(raw(0), CompareOp::GE, 3),
              Match::Unknown);
    EXPECT_EQ(column_->classify_range(raw(1), CompareOp::LT, 3),
              Match::Unknown);
  };
  check();
  reopen();
  check();
}


TEST_F(InvertedRangeCacheTest, OptionalTermReadFailureDisablesPruning) {
  using Match = InvertedColumnIndexer::RangeMatch;
  create(DataType::INT32, false);
  ASSERT_TRUE(column_->insert(0, Raw(7)).ok());
  {
    auto original = std::move(context_.db_);
    auto counter = std::make_unique<ReadCounter>(original.get());
    counter->fail_iterator_cf = "value$TERMS";
    context_.db_ = std::move(counter);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    ASSERT_TRUE(column_->seal().ok());
  }
  EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::GE, 1), Match::Unknown);
  ASSERT_NO_FATAL_FAILURE(reopen(/*fail_terms=*/true));
  EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::GE, 1), Match::Unknown);
  auto result = column_->search(Raw(7), CompareOp::GE);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->count(), 1u);
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_EQ(column_->classify_range(Raw(7), CompareOp::GE, 1), Match::All);
}


TEST_F(InvertedRangeCacheTest, MatchingEveryKeyDoesNotIncludeNullRows) {
  using Match = InvertedColumnIndexer::RangeMatch;
  create();
  const auto data = values(true);
  ASSERT_TRUE(column_->seal().ok());
  ASSERT_NE(cached_range(column_), nullptr);
  EXPECT_EQ(column_->classify_range(Raw(4000), CompareOp::LT, data.size()),
            Match::Unknown);
  EXPECT_EQ(column_->classify_range(Raw(4000), CompareOp::GE, data.size()),
            Match::None);
}


TEST_F(InvertedRangeCacheTest,
       PersistsSixteenthsAndLoadsThemWhenReopenedReadOnly) {
  create();
  auto data = values();
  ASSERT_EQ(cached_range(column_), nullptr);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  ASSERT_EQ(cache->prefixes.size(), 15);
  std::vector<int32_t> bounds{-5000, -1, 0, 1, 5000};
  for (const auto &prefix : cache->prefixes) {
    const auto bound = Decode(cache->buckets[prefix.end_bucket - 1].end);
    bounds.insert(bounds.end(), {bound - 1, bound, bound + 1});
    EXPECT_EQ(roaring_bitmap_get_cardinality(prefix.bitmap.get()),
              cache->buckets[prefix.end_bucket - 1].cumulative_cardinality);
    for (uint32_t id = 0; id < data.size(); ++id) {
      ASSERT_EQ(roaring_bitmap_contains(prefix.bitmap.get(), id),
                data[id].has_value() && *data[id] <= bound);
    }
  }
  std::string value;
  ASSERT_TRUE(context_.db_->Get({}, "value" + INVERT_KEY_SEALED, &value).ok());
  EXPECT_EQ(value, "sealed");
  auto *cdf = context_.get_cf(INVERT_CDF);
  ASSERT_NE(cdf, nullptr);
  ASSERT_TRUE(context_.db_->Get({}, cdf, "value", &value).ok());
  ASSERT_NE(SegmentDocRangeStat::Create(value), nullptr);
  ASSERT_TRUE(context_.db_->Get({}, cdf, "value$PREFIX$a", &value).ok());
  EXPECT_FALSE(value.empty());
  EXPECT_TRUE(context_.db_->Get({}, cdf, "value$PREFIX$o", &value).ok());
  EXPECT_TRUE(context_.db_->Get({}, cdf, "value$PREFIX$meta", &value).ok());
  verify(data, bounds, Raw);
  reopen();
  ASSERT_NE(cached_range(column_), nullptr);
  ASSERT_EQ(cached_range(column_)->prefixes.size(), 15);
  verify(data, bounds, Raw);
}


TEST_F(InvertedRangeCacheTest, CompactRunsSupportSubtractAndComplementPlans) {
  create();
  std::vector<std::optional<int32_t>> data;
  for (int32_t id = 0; id < 100000; ++id) {
    data.emplace_back(id);
    ASSERT_TRUE(column_->insert(id, Raw(id)).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  ASSERT_GT(cache->prefixes.size(), 1);
  ASSERT_TRUE(cache->prefixes[1].runs_only);
  const auto &bucket = cache->buckets[cache->prefixes[1].end_bucket - 2];
  const auto bound = Decode(bucket.end);
  for (CompareOp op : {CompareOp::LE, CompareOp::GT}) {
    const auto plan = range_plan(bound, op);
    EXPECT_EQ(plan.path, RangeQueryPath::PrefixSubtract);
  }
  verify(data, {bound - 1, bound, bound + 1, 90000}, Raw);
  reopen();
  ASSERT_TRUE(cached_range(column_)->prefixes[1].runs_only);
  verify(data, {bound, 90000}, Raw);
}


TEST_F(InvertedRangeCacheTest,
       CompleteSparseBucketsDoNotForceDenseTemporaries) {
  create();
  const auto data = values(false, false, 2 << 16);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  const auto bound = Decode(cache->buckets[2].end);
  const auto plan = range_plan(bound, CompareOp::LE);
  EXPECT_EQ(plan.path, RangeQueryPath::ScanLeft);
  EXPECT_EQ(plan.boundary_bucket, SIZE_MAX);
  EXPECT_TRUE(plan.sparse_union);
  verify(data, {bound - 1, bound, bound + 1}, Raw);
  reopen();
  EXPECT_TRUE(range_plan(bound, CompareOp::LE).sparse_union);
  verify(data, {bound}, Raw);
}


TEST_F(InvertedRangeCacheTest, LegacySealUsesRangeScansOnReadOnlyOpen) {
  create();
  const auto data = values();
  ASSERT_TRUE(column_->seal().ok());
  rocksdb::WriteBatch batch;
  ASSERT_TRUE(
      InvertedRangeCache::Delete(batch, context_.get_cf(INVERT_CDF), "value")
          .ok());
  ASSERT_TRUE(context_.db_->Write(context_.write_opts_, &batch).ok());
  auto cache = std::make_unique<InvertedRangeCache>();
  ASSERT_TRUE(InvertedRangeCache::Load(
                  context_, context_.get_cf(INVERT_CDF), "value",
                  static_cast<uint32_t>(data.size() - 1), nullptr, &cache)
                  .ok());
  EXPECT_EQ(cache, nullptr);
  reopen();
  EXPECT_TRUE(column_->is_sealed());
  EXPECT_EQ(cached_range(column_), nullptr);
  EXPECT_EQ(column_->classify_range(Raw(4000), CompareOp::GE, data.size()),
            InvertedColumnIndexer::RangeMatch::None);
  EXPECT_EQ(column_->classify_range(Raw(4000), CompareOp::LT, data.size()),
            InvertedColumnIndexer::RangeMatch::Unknown);
  verify(data, {-4001, -1, 0, 1, 4001}, Raw);
  std::string marker;
  ASSERT_TRUE(
      context_.db_
          ->Get(context_.read_opts_, "value" + INVERT_KEY_SEALED, &marker)
          .ok());
  EXPECT_EQ(marker, "sealed");
}


TEST_F(InvertedRangeCacheTest, UnsealedScansRejectIteratorErrors) {
  create();
  for (int32_t id = 0; id < 10; ++id) {
    ASSERT_TRUE(column_->insert(id, Raw(id)).ok());
  }
  ASSERT_TRUE(column_->insert_null(10).ok());
  ASSERT_TRUE(column_->flush_special_values().ok());
  reopen();
  ASSERT_FALSE(column_->is_sealed());
  auto ne = column_->search(Raw(3), CompareOp::NE);
  auto non_null = column_->search_non_null();
  ASSERT_NE(ne, nullptr);
  ASSERT_NE(non_null, nullptr);
  EXPECT_EQ(ne->count(), 9u);
  EXPECT_EQ(non_null->count(), 10u);

  auto original = std::move(context_.db_);
  auto counter = std::make_unique<ReadCounter>(original.get());
  counter->fail_iterator_cf = "value$TERMS";
  context_.db_ = std::move(counter);
  AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
  EXPECT_EQ(column_->search(Raw(3), CompareOp::NE), nullptr);
  EXPECT_EQ(column_->search_non_null(), nullptr);
}


TEST_F(InvertedRangeCacheTest, LegacyRangeScansRejectIteratorErrors) {
  create();
  values();
  ASSERT_TRUE(column_->seal().ok());
  rocksdb::WriteBatch batch;
  ASSERT_TRUE(
      InvertedRangeCache::Delete(batch, context_.get_cf(INVERT_CDF), "value")
          .ok());
  ASSERT_TRUE(context_.db_->Write(context_.write_opts_, &batch).ok());
  reopen();
  ASSERT_EQ(cached_range(column_), nullptr);

  auto original = std::move(context_.db_);
  auto counter = std::make_unique<ReadCounter>(original.get());
  auto *reader = counter.get();
  context_.db_ = std::move(counter);
  AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
  for (const char *cf : {"value$TERMS", "value$RANGES"}) {
    SCOPED_TRACE(cf);
    reader->fail_iterator_cf = cf;
    EXPECT_EQ(column_->search(Raw(0), CompareOp::LT), nullptr);
    EXPECT_EQ(column_->search(Raw(0), CompareOp::GT), nullptr);
  }
}


TEST_F(InvertedRangeCacheTest, InvalidOrUnreadablePrefixPreventsReadOnlyOpen) {
  create();
  const auto data = values();
  ASSERT_TRUE(column_->seal().ok());
  auto *cdf = context_.get_cf(INVERT_CDF);
  ASSERT_NE(cdf, nullptr);
  const char *prefix_key = "value$PREFIX$b";
  std::string prefix;
  ASSERT_TRUE(context_.db_->Get({}, cdf, prefix_key, &prefix).ok());

  {
    auto original = std::move(context_.db_);
    auto counter = std::make_unique<ReadCounter>(original.get());
    auto *reader = counter.get();
    context_.db_ = std::move(counter);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    for (const char *key : {"value$PREFIX$meta", prefix_key}) {
      SCOPED_TRACE(key);
      reader->fail_get_key = key;
      EXPECT_EQ(InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                     context_, true),
                nullptr);
    }
  }

  ASSERT_TRUE(context_.db_->Put({}, cdf, prefix_key, "invalid").ok());
  EXPECT_EQ(InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                 context_, true),
            nullptr);
  ASSERT_TRUE(context_.db_->Delete({}, cdf, prefix_key).ok());
  EXPECT_EQ(InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                 context_, true),
            nullptr);

  ASSERT_TRUE(context_.db_->Put({}, cdf, prefix_key, prefix).ok());
  reopen();
  ASSERT_NE(cached_range(column_), nullptr);
  verify(data, {-4001, -1, 0, 1, 4001}, Raw);
}


TEST_F(InvertedRangeCacheTest, SealWithoutPrefixesRemovesStaleCache) {
  create();
  const auto data = values(false, false, 1);
  auto *cdf = context_.get_cf(INVERT_CDF);
  ASSERT_NE(cdf, nullptr);
  ASSERT_TRUE(context_.db_->Put({}, cdf, "value$PREFIX$meta", "stale").ok());
  ASSERT_TRUE(context_.db_->Put({}, cdf, "value$PREFIX$a", "stale").ok());
  const auto seal_key = "value" + INVERT_KEY_SEALED;

  EXPECT_FALSE(seal_with_failed_write().ok());
  EXPECT_FALSE(column_->is_sealed());

  std::string value;
  EXPECT_TRUE(context_.db_->Get({}, seal_key, &value).IsNotFound());
  EXPECT_TRUE(context_.db_->Get({}, cdf, "value$PREFIX$meta", &value).ok());
  EXPECT_TRUE(context_.db_->Get({}, cdf, "value$PREFIX$a", &value).ok());

  ASSERT_TRUE(column_->seal().ok());
  EXPECT_TRUE(column_->is_sealed());
  EXPECT_EQ(cached_range(column_), nullptr);
  ASSERT_TRUE(context_.db_->Get({}, seal_key, &value).ok());
  EXPECT_EQ(value, "sealed");
  EXPECT_TRUE(
      context_.db_->Get({}, cdf, "value$PREFIX$meta", &value).IsNotFound());
  EXPECT_TRUE(
      context_.db_->Get({}, cdf, "value$PREFIX$a", &value).IsNotFound());
  reopen();
  EXPECT_EQ(cached_range(column_), nullptr);
  verify(data, {-1, 0, 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, FailedSealWriteDoesNotPublishAndCanBeRetried) {
  create();
  auto data = values();
  const auto status = seal_with_failed_write();
  EXPECT_EQ(status.code(), StatusCode::INTERNAL_ERROR);
  EXPECT_NE(status.message().find("injected write batch failure"),
            std::string::npos);

  std::string value;
  EXPECT_TRUE(
      context_.db_
          ->Get(context_.read_opts_, "value" + INVERT_KEY_SEALED, &value)
          .IsNotFound());
  auto *cdf = context_.get_cf(INVERT_CDF);
  ASSERT_NE(cdf, nullptr);
  EXPECT_TRUE(
      context_.db_->Get({}, cdf, "value$PREFIX$a", &value).IsNotFound());
  EXPECT_TRUE(
      context_.db_->Get({}, cdf, "value$PREFIX$meta", &value).IsNotFound());
  EXPECT_FALSE(column_->is_sealed());
  EXPECT_EQ(cached_range(column_), nullptr);
  EXPECT_EQ(column_->classify_range(Raw(4000), CompareOp::GE, data.size()),
            InvertedColumnIndexer::RangeMatch::Unknown);
  column_.reset();
  column_ = InvertedColumnIndexer::CreateAndOpen("prefix_test", field_,
                                                 context_, false);
  ASSERT_NE(column_, nullptr);
  EXPECT_FALSE(column_->is_sealed());
  EXPECT_EQ(cached_range(column_), nullptr);
  ASSERT_TRUE(column_->insert(data.size(), Raw(42)).ok());
  data.emplace_back(42);
  ASSERT_TRUE(column_->seal().ok());
  reopen();
  ASSERT_NE(cached_range(column_), nullptr);
  verify(data, {-1, 0, 42, 43}, Raw);
}


TEST_F(InvertedRangeCacheTest, CdfFlushFailureKeepsSealUnpublished) {
  create();
  const auto data = values();
  {
    auto original = std::move(context_.db_);
    auto db = std::make_unique<ReadCounter>(original.get());
    db->fail_cdf_flush = true;
    context_.db_ = std::move(db);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    auto status = column_->seal();
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.message().find("injected CDF flush failure"),
              std::string::npos);
  }
  EXPECT_FALSE(column_->is_sealed());
  std::string value;
  EXPECT_TRUE(
      context_.db_->Get({}, "value" + INVERT_KEY_SEALED, &value).IsNotFound());
  ASSERT_TRUE(column_->seal().ok());
  reopen();
  ASSERT_NE(cached_range(column_), nullptr);
  verify(data, {-1, 0, 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, RangeInputReadFailureStopsSeal) {
  create();
  const auto data = values();
  {
    auto original = std::move(context_.db_);
    auto counter = std::make_unique<ReadCounter>(original.get());
    auto *reader = counter.get();
    context_.db_ = std::move(counter);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    for (const char *cf : {"value$TERMS", "value$RANGES"}) {
      SCOPED_TRACE(cf);
      reader->fail_iterator_cf = cf;
      const auto status = column_->seal();
      EXPECT_EQ(status.code(), StatusCode::INTERNAL_ERROR);
      EXPECT_NE(status.message().find("injected iterator read failure"),
                std::string::npos);
      EXPECT_FALSE(column_->is_sealed());
      std::string marker;
      EXPECT_TRUE(context_.db_->Get({}, "value" + INVERT_KEY_SEALED, &marker)
                      .IsNotFound());
    }
  }
  ASSERT_TRUE(column_->seal().ok());
  reopen();
  ASSERT_NE(cached_range(column_), nullptr);
  verify(data, {-1, 0, 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, ExactPrefixQueriesAvoidRocksdbReads) {
  create();
  auto data = values(false);
  ASSERT_TRUE(column_->seal().ok());
  reopen();
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  const auto &prefix = cache->prefixes[3];
  const auto bound = Decode(cache->buckets[prefix.end_bucket - 1].end);
  const auto plan = range_plan(bound, CompareOp::LE);
  ASSERT_EQ(plan.path, RangeQueryPath::PrefixAdd);
  ASSERT_EQ(plan.range_begin, plan.range_end);
  ASSERT_EQ(plan.boundary_bucket, SIZE_MAX);
  const auto count = roaring_bitmap_get_cardinality(prefix.bitmap.get());
  auto original = std::move(context_.db_);
  context_.db_ = std::make_unique<ReadCounter>(original.get());
  auto *counter = static_cast<ReadCounter *>(context_.db_.get());
  for (unsigned i = 0; i < 10; ++i) {
    auto result = column_->search(Raw(bound), CompareOp::LE);
    EXPECT_NE(result, nullptr);
    if (result) {
      EXPECT_EQ(result->count(), count);
    }
    auto complement = column_->search(Raw(bound), CompareOp::GT);
    EXPECT_NE(complement, nullptr);
    if (complement) {
      EXPECT_EQ(complement->count(), data.size() - count);
    }
  }
  const auto reads = counter->reads.load();
  context_.db_ = std::move(original);
  EXPECT_EQ(reads, 0);
  EXPECT_EQ(roaring_bitmap_get_cardinality(prefix.bitmap.get()), count);
  verify(data, {bound - 1, bound, bound + 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, ExactBucketEndpointsUseOneTermGet) {
  create();
  auto data = values();
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  const size_t end = cache->prefixes[3].end_bucket;
  ASSERT_LT(end, cache->buckets.size());
  const auto upper = Decode(cache->buckets[end - 1].end);
  const auto lower = Decode(cache->buckets[end].begin);
  const auto lt = range_plan(upper, CompareOp::LT);
  const auto le = range_plan(lower, CompareOp::LE);
  EXPECT_EQ(lt.path, RangeQueryPath::PrefixSubtract);
  EXPECT_EQ(le.path, RangeQueryPath::PrefixAdd);
  EXPECT_EQ(lt.range_begin, lt.range_end);
  EXPECT_EQ(le.range_begin, le.range_end);
  auto original = std::move(context_.db_);
  context_.db_ = std::make_unique<ReadCounter>(original.get());
  auto *counter = static_cast<ReadCounter *>(context_.db_.get());
  auto left = column_->search(Raw(upper), CompareOp::LT);
  auto right = column_->search(Raw(lower), CompareOp::LE);
  EXPECT_NE(left, nullptr);
  EXPECT_NE(right, nullptr);
  EXPECT_EQ(counter->term_gets.load(), 2);
  EXPECT_EQ(counter->term_iters.load(), 0);
  EXPECT_EQ(counter->range_iters.load(), 0);
  context_.db_ = std::move(original);
  verify(data, {upper - 1, upper, upper + 1, lower - 1, lower, lower + 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, PlannerReducesOwnedRangeDecoding) {
  create();
  auto data = values(false);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  const size_t boundary = cache->buckets.size() * 9 / 10;
  ASSERT_GT(boundary, 0);
  const auto bound = Decode(cache->buckets[boundary - 1].end);
  const auto plan = range_plan(bound, CompareOp::GT);
  ASSERT_NE(plan.prefix_index, SIZE_MAX);
  EXPECT_LT(plan.range_end - plan.range_begin,
            cache->buckets.size() - boundary);
  verify(data, {bound - 1, bound, bound + 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, PlannerComplementsShortCompleteBucketScan) {
  create();
  constexpr int32_t kDocuments = 256000;
  std::vector<std::optional<int32_t>> data;
  data.reserve(kDocuments);
  for (int32_t id = 0; id < kDocuments; ++id) {
    data.emplace_back(id);
    ASSERT_TRUE(column_->insert(id, Raw(id)).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  reopen();

  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  constexpr size_t kTailBuckets = 19;
  ASSERT_GT(cache->buckets.size(), kTailBuckets);
  const size_t tail_begin = cache->buckets.size() - kTailBuckets;
  const auto bound = Decode(cache->buckets[tail_begin - 1].end);
  const auto plan = range_plan(bound, CompareOp::LE);
  EXPECT_EQ(plan.path, RangeQueryPath::ScanRight);
  EXPECT_EQ(plan.range_begin, tail_begin);
  EXPECT_EQ(plan.range_end, cache->buckets.size());
  EXPECT_EQ(plan.boundary_bucket, SIZE_MAX);
  EXPECT_TRUE(plan.flip);
  verify(data, {bound}, Raw);
}


TEST_F(InvertedRangeCacheTest, SubtractsFullBucketsAndRestoresBoundaryTerms) {
  create();
  auto data = values(true, false, 2 << 16);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  ASSERT_GE(cache->prefixes.size(), 2);
  const size_t end = cache->prefixes[1].end_bucket;
  ASSERT_GT(end, cache->prefixes[0].end_bucket + 16);
  const size_t boundary = end - 8;
  const auto &bucket = cache->buckets[boundary];
  const auto first = Decode(bucket.begin);
  const auto last = Decode(bucket.end);
  const auto middle = first + (last - first) / 2;
  ASSERT_LT(first, middle);
  ASSERT_LT(middle, last);

  const auto at_begin = range_plan(first, CompareOp::GT);
  const auto in_bucket = range_plan(middle, CompareOp::LT);
  for (const auto &plan : {at_begin, in_bucket}) {
    EXPECT_EQ(plan.path, RangeQueryPath::PrefixSubtractAddBoundary);
    EXPECT_EQ(plan.boundary_bucket, boundary);
    EXPECT_EQ(plan.range_begin, boundary);
    EXPECT_EQ(plan.range_end, end);
  }
  EXPECT_TRUE(at_begin.flip);
  EXPECT_FALSE(in_bucket.flip);
  verify(data, {first, middle, last}, Raw);
  reopen();
  verify(data, {first, middle, last}, Raw);
}


TEST_F(InvertedRangeCacheTest, MixedPrefixRestoresBoundaryTerms) {
  create();
  constexpr int32_t kFirstBlock = 1 << 16;
  constexpr int32_t kCount = kFirstBlock + (1 << 14);
  const auto data = values(true, false, kCount);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  ASSERT_GE(cache->prefixes.size(), 2);
  const auto &prefix = cache->prefixes[1];
  ASSERT_GT(prefix.end_bucket, cache->prefixes[0].end_bucket + 16);
  EXPECT_GT(
      roaring_bitmap_range_cardinality(prefix.bitmap.get(), 0, kFirstBlock),
      4096);
  const auto last_block = roaring_bitmap_range_cardinality(prefix.bitmap.get(),
                                                           kFirstBlock, kCount);
  ASSERT_GT(last_block, 0);
  ASSERT_LE(last_block, 4096);

  const auto first = Decode(cache->buckets[prefix.end_bucket - 8].begin);
  const auto plan = range_plan(first, CompareOp::GT);
  EXPECT_EQ(plan.path, RangeQueryPath::PrefixSubtractAddBoundary);
  verify(data, {first - 1, first, first + 1}, Raw);
  reopen();
  verify(data, {first}, Raw);
}


TEST_F(InvertedRangeCacheTest, RepeatedValuesAndNullsKeepUniqueBoundaries) {
  create();
  auto data = values(true, true);
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  EXPECT_LT(cache->prefixes.size(), 15);
  size_t previous = 0;
  for (const auto &prefix : cache->prefixes) {
    EXPECT_GT(prefix.end_bucket, previous);
    previous = prefix.end_bucket;
  }
  verify(data, {-5000, -3000, -1, 0, 1, 3000, 5000}, Raw);
  reopen();
  verify(data, {-1, 0, 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, ConcurrentQueriesDoNotMutateSharedPrefixes) {
  create();
  auto data = values();
  ASSERT_TRUE(column_->seal().ok());
  const auto *cache = cached_range(column_);
  ASSERT_NE(cache, nullptr);
  std::vector<std::string> snapshots;
  for (const auto &prefix : cache->prefixes) {
    std::string value;
    ASSERT_TRUE(
        InvertedIndexCodec::Serialize(prefix.bitmap.get(), &value).ok());
    snapshots.push_back(std::move(value));
  }

  std::vector<std::thread> threads;
  for (unsigned i = 0; i < 8; ++i) {
    threads.emplace_back([&, i] {
      verify(data, {-3001 + int(i), -1 + int(i), 2001 + int(i)}, Raw);
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
  for (size_t i = 0; i < snapshots.size(); ++i) {
    std::string value;
    ASSERT_TRUE(
        InvertedIndexCodec::Serialize(cache->prefixes[i].bitmap.get(), &value)
            .ok());
    EXPECT_EQ(value, snapshots[i]);
  }
}


TEST_F(InvertedRangeCacheTest, BinaryStringsKeepRangeSemantics) {
  create(DataType::STRING);
  std::vector<std::optional<std::string>> data;
  for (size_t i = 0; i < 8000; ++i) {
    data.emplace_back(std::string(1, char(i % 256)) + std::to_string(i) +
                      std::string("\0end", 4));
  }
  std::mt19937 random(881);
  std::shuffle(data.begin(), data.end(), random);
  for (uint32_t i = 0; i < data.size(); ++i) {
    ASSERT_TRUE(column_->insert(i, *data[i]).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  ASSERT_NE(cached_range(column_), nullptr);
  std::vector<std::string> bounds{"", std::string(1, '\0'),
                                  std::string(1, char(255)), *data[23],
                                  *data[5000]};
  auto encode = [](const std::string &value) { return value; };
  verify(data, bounds, encode);
  reopen();
  verify(data, bounds, encode);
}


TEST_F(InvertedRangeCacheTest, BuildRejectsNullRangeColumnFamily) {
  std::unique_ptr<InvertedRangeCache> cache;
  const auto status =
      InvertedRangeCache::Build(context_, nullptr, 0, nullptr, &cache);
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(cache, nullptr);
}


TEST_F(InvertedRangeCacheTest, SparseDocidsDoNotEnableNewComplementPlans) {
  create();
  constexpr int32_t kMaxDocId = 7998;
  for (int32_t id = 0; id <= kMaxDocId; id += 2) {
    ASSERT_TRUE(column_->insert(id, Raw(id)).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  EXPECT_EQ(cached_range(column_), nullptr);
  auto cache = std::make_unique<InvertedRangeCache>();
  const auto status = InvertedRangeCache::Build(
      context_, context_.get_cf("value$RANGES"), kMaxDocId, nullptr, &cache);
  EXPECT_TRUE(status.ok()) << status;
  EXPECT_EQ(cache, nullptr);
  auto result = column_->search(Raw(1000), CompareOp::LT);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->count(), 500);
  EXPECT_EQ(column_->classify_range(Raw(0), CompareOp::GE, kMaxDocId + 1),
            InvertedColumnIndexer::RangeMatch::Unknown);
  reopen();
  EXPECT_EQ(column_->classify_range(Raw(0), CompareOp::GE, kMaxDocId + 1),
            InvertedColumnIndexer::RangeMatch::Unknown);
}


TEST_F(InvertedRangeCacheTest, AllNullValuesUseLegacySearch) {
  create();
  std::vector<std::optional<int32_t>> data(8000);
  for (uint32_t id = 0; id < data.size(); ++id) {
    ASSERT_TRUE(column_->insert_null(id).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  EXPECT_EQ(cached_range(column_), nullptr);
  EXPECT_EQ(column_->classify_range(Raw(0), CompareOp::LT, data.size()),
            InvertedColumnIndexer::RangeMatch::Unknown);
  verify(data, {-1, 0, 1}, Raw);
  reopen();
  verify(data, {-1, 0, 1}, Raw);
}


TEST_F(InvertedRangeCacheTest, FailedDropPreservesFieldKeysAndCanBeRetried) {
  create();
  values();
  ASSERT_TRUE(column_->seal().ok());
  auto *default_cf = context_.db_->DefaultColumnFamily();
  auto *cdf = context_.get_cf(INVERT_CDF);
  ASSERT_NE(cdf, nullptr);
  const std::pair<rocksdb::ColumnFamilyHandle *, std::string> keys[] = {
      {default_cf, "value" + INVERT_KEY_MAX_ID},
      {default_cf, "value" + INVERT_KEY_NULL},
      {default_cf, "value" + INVERT_KEY_SEALED},
      {cdf, "value"},
      {cdf, "value$PREFIX$meta"},
      {cdf, "value$PREFIX$a"},
  };

  {
    auto original = std::move(context_.db_);
    auto db = std::make_unique<ReadCounter>(original.get());
    db->fail_next_write = true;
    context_.db_ = std::move(db);
    AILEGO_DEFER([&]() { context_.db_ = std::move(original); });
    const auto status = column_->drop_storage();
    EXPECT_EQ(status.code(), StatusCode::INTERNAL_ERROR);
    EXPECT_NE(status.message().find("injected write batch failure"),
              std::string::npos);
  }

  std::string value;
  for (const auto &[cf, key] : keys) {
    SCOPED_TRACE(key);
    EXPECT_TRUE(context_.db_->Get({}, cf, key, &value).ok());
  }
  ASSERT_TRUE(column_->drop_storage().ok());
  for (const auto &[cf, key] : keys) {
    SCOPED_TRACE(key);
    EXPECT_TRUE(context_.db_->Get({}, cf, key, &value).IsNotFound());
  }
}


TEST_F(InvertedRangeCacheTest, RecreatedFieldDoesNotReuseOldCache) {
  FieldSchema field("value", DataType::INT32, true,
                    std::make_shared<InvertIndexParams>(true, false));
  auto index = InvertedIndexer::CreateAndOpen("prefix_test", path_, true,
                                              {field}, false);
  ASSERT_NE(index, nullptr);
  auto column = (*index)["value"];
  for (int32_t i = 0; i < 8000; ++i) {
    ASSERT_TRUE(column->insert(i, Raw(i)).ok());
  }
  ASSERT_TRUE(index->seal().ok());
  ASSERT_NE(cached_range(column), nullptr);
  column.reset();
  ASSERT_TRUE(index->remove_column_indexer("value").ok());
  ASSERT_TRUE(index->create_column_indexer(field).ok());
  column = (*index)["value"];
  ASSERT_EQ(cached_range(column), nullptr);
  ASSERT_TRUE(column->insert(0, Raw(7)).ok());
  ASSERT_TRUE(index->seal().ok());
  EXPECT_EQ(cached_range(column), nullptr);
  auto result = column->search(Raw(100), CompareOp::LT);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->count(), 1);
}


TEST_F(InvertedRangeCacheTest, UnsupportedBucketOrderKeepsSealCompatible) {
  create(DataType::STRING);
  for (uint32_t id = 0; id < 8000; ++id) {
    const auto value =
        id < 16 ? "a" + std::string(id, '\0') : "z" + std::to_string(id);
    ASSERT_TRUE(column_->insert(id, value).ok());
  }
  ASSERT_TRUE(column_->seal().ok());
  EXPECT_EQ(cached_range(column_), nullptr);
  auto range = column_->search("z", CompareOp::LT);
  ASSERT_NE(range, nullptr);
  EXPECT_EQ(range->count(), 16);
  reopen();
  auto result = column_->search("a", CompareOp::EQ);
  ASSERT_NE(result, nullptr);
  EXPECT_EQ(result->count(), 1);
}

}  // namespace
}  // namespace zvec
