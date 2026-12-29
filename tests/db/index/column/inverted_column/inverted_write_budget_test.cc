// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/index/column/inverted_column/inverted_rocksdb_merger.h"
#include "db/index/segment/segment_helper.h"
#include "tests/test_util.h"

namespace zvec {
namespace {

using Bitmap =
    std::unique_ptr<roaring_bitmap_t, decltype(&roaring_bitmap_free)>;

std::string encode(roaring_bitmap_t *bitmap) {
  std::string value;
  EXPECT_TRUE(InvertedIndexCodec::Serialize(bitmap, &value).ok());
  return value;
}

void expect_union(const std::string &data, const roaring_bitmap_t *expected) {
  roaring_bitmap_t *raw = nullptr;
  ASSERT_TRUE(
      InvertedIndexCodec::Deserialize(data.data(), data.size(), &raw).ok());
  Bitmap actual(raw, roaring_bitmap_free);
  ASSERT_TRUE(actual);
  EXPECT_TRUE(roaring_bitmap_equals(actual.get(), expected));
}

TEST(InvertedPostingMergeTest, MixedContainersAndSmallUnsortedLists) {
  Bitmap dense(roaring_bitmap_create(), roaring_bitmap_free);
  Bitmap runs(roaring_bitmap_create(), roaring_bitmap_free);
  Bitmap sparse(roaring_bitmap_create(), roaring_bitmap_free);
  for (uint32_t i = 0; i < 65536; i += 2) roaring_bitmap_add(dense.get(), i);
  roaring_bitmap_add_range(runs.get(), 65520, 131072);
  roaring_bitmap_add_range(runs.get(), 131136, 131264);
  roaring_bitmap_add_range(runs.get(), 131520, 131584);
  roaring_bitmap_run_optimize(runs.get());
  for (uint32_t i = 2; i < 9; ++i) roaring_bitmap_add(sparse.get(), i << 16);
  const uint32_t ids[]{UINT32_MAX, 65535, 0};
  std::string small(1, 3);
  small.append(reinterpret_cast<const char *>(ids), sizeof(ids));
  const auto previous = encode(dense.get());
  const auto second = encode(runs.get());
  const auto third = encode(sparse.get());
  const rocksdb::Slice existing(previous);
  const rocksdb::Slice inputs[]{small, second, third, small};
  roaring_bitmap_or_inplace(dense.get(), runs.get());
  roaring_bitmap_or_inplace(dense.get(), sparse.get());
  roaring_bitmap_add_many(dense.get(), 3, ids);
  std::string out;
  ASSERT_TRUE(detail::InvertedPostingMerge::merge(inputs, 4, &existing, &out));
  expect_union(out, dense.get());
  InvertedRocksdbValueMerger merger;
  std::string again;
  ASSERT_TRUE(merger.PartialMerge({}, out, small, &again, nullptr));
  expect_union(again, dense.get());
}

TEST(InvertedPostingMergeTest, MatchesRoaringUnionAcrossContainerBoundaries) {
  for (uint32_t containers : {1u, 2u, 3u, 4u, 17u}) {
    SCOPED_TRACE(containers);
    Bitmap expected(roaring_bitmap_create(), roaring_bitmap_free);
    std::vector<std::string> data;
    for (uint32_t operand = 0; operand < 5; ++operand) {
      Bitmap bitmap(roaring_bitmap_create(), roaring_bitmap_free);
      for (uint32_t bucket = 0; bucket < containers; ++bucket) {
        const uint32_t base = bucket << 16;
        switch (bucket % 4) {
          case 0:
            // Exactly 4096 elements, then cross the array/bitmap boundary.
            for (uint32_t i = 0; i < 4096; ++i)
              roaring_bitmap_add(bitmap.get(), base + i * 16 + operand);
            break;
          case 1:
            roaring_bitmap_add_range(bitmap.get(), base + operand,
                                     base + 65536);
            break;
          case 2:
            roaring_bitmap_add(bitmap.get(), base + 65535 - operand);
            break;
          default:
            for (uint32_t i = 0; i < 128; ++i)
              roaring_bitmap_add_range(bitmap.get(), base + i * 512 + 62,
                                       base + i * 512 + 128 + operand);
        }
      }
      if (operand % 2) roaring_bitmap_run_optimize(bitmap.get());
      roaring_bitmap_or_inplace(expected.get(), bitmap.get());
      data.push_back(encode(bitmap.get()));
    }
    std::vector<rocksdb::Slice> slices;
    for (const auto &value : data) slices.emplace_back(value);
    std::string out;
    ASSERT_TRUE(detail::InvertedPostingMerge::merge(
        slices.data(), slices.size(), nullptr, &out));
    expect_union(out, expected.get());
  }
}

TEST(InvertedPostingMergeTest, SmallListsDeduplicateAndTruncationFails) {
  Bitmap bitmap(roaring_bitmap_create(), roaring_bitmap_free);
  roaring_bitmap_add(bitmap.get(), 1);
  roaring_bitmap_add(bitmap.get(), 65536);
  auto first = encode(bitmap.get());
  InvertedRocksdbValueMerger merger;
  std::string out;
  ASSERT_TRUE(merger.PartialMerge({}, first, first, &out, nullptr));
  expect_union(out, bitmap.get());
  EXPECT_EQ(2, out[0]);
  first.pop_back();
  EXPECT_FALSE(merger.PartialMerge({}, first, first, &out, nullptr));
  roaring_bitmap_add_range(bitmap.get(), 2, 600);
  auto larger = encode(bitmap.get());
  ASSERT_TRUE(merger.PartialMerge({}, larger, larger, &out, nullptr));
  expect_union(out, bitmap.get());
  larger.pop_back();
  EXPECT_FALSE(merger.PartialMerge({}, larger, larger, &out, nullptr));
}

class InvertedBuildBudgetTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(16u << 20));
    test_util::RemoveTestPath(path);
    const FieldSchema field{"tags", DataType::ARRAY_STRING, true,
                            std::make_shared<InvertIndexParams>()};
    const FieldSchema price{"price", DataType::STRING, true,
                            std::make_shared<InvertIndexParams>()};
    index = InvertedIndexer::CreateAndOpen("build", path, true, {field, price},
                                           false);
    ASSERT_TRUE(index);
  }
  void TearDown() override {
    index.reset();
    test_util::RemoveTestPath(path);
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0, pool.init(0));
  }
  const std::string path{"./inverted_build_budget"};
  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  InvertedIndexer::Ptr index;
};

TEST_F(InvertedBuildBudgetTest, NullBitmapFlushReleasesBudgetBeforeSeal) {
  auto column = (*index)["tags"];
  for (uint32_t id = 0; id < 4096; id += 2) {
    ASSERT_TRUE(column->insert_null(id).ok());
  }
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - 1024);
  const auto before = pool.external_used();
  EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, index->flush(true).code());
  EXPECT_EQ(before, pool.external_used());
  EXPECT_FALSE(column->is_sealed());
  ASSERT_TRUE(index->flush(false).ok());
  EXPECT_EQ(before, pool.external_used());

  // 9 KiB fits the seal reservation, but not a second copy of the NULL bitmap.
  pressure.retain_at_most(pressure.bytes() - 8192);
  const auto remaining = pool.external_used();
  ASSERT_TRUE(index->flush(true).ok());
  EXPECT_EQ(remaining, pool.external_used());
  ASSERT_TRUE(index->seal({"tags"}, nullptr, true).ok());
  EXPECT_EQ(remaining, pool.external_used());
  EXPECT_EQ(2048u, column->search_null()->count());
}

TEST_F(InvertedBuildBudgetTest, SealPressureKeepsEveryColumnWritable) {
  auto column = (*index)["tags"];
  auto price = (*index)["price"];
  ASSERT_TRUE(column->insert(0, std::vector<std::string>{"a"}).ok());
  ASSERT_TRUE(price->insert(0, std::string("one")).ok());
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - 1024);
    const auto before = pool.external_used();
    std::atomic<bool> stop{true};
    EXPECT_EQ(StatusCode::CANCELLED, index->seal({}, &stop, true).code());
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED,
              index->seal({}, nullptr, true).code());
    EXPECT_EQ(before, pool.external_used());
    EXPECT_FALSE(column->is_sealed());
    EXPECT_FALSE(price->is_sealed());
  }
  ASSERT_TRUE(column->insert(1, std::vector<std::string>{"b"}).ok());
  ASSERT_TRUE(price->insert(1, std::string("two")).ok());
  ASSERT_TRUE(index->seal({}, nullptr, true).ok());
  EXPECT_TRUE(column->is_sealed());
  EXPECT_TRUE(price->is_sealed());
  EXPECT_EQ(0u, pool.external_used());
}

TEST_F(InvertedBuildBudgetTest, RefusesBeforeRowAndRetriesWithDuplicateTerms) {
  auto strings = std::make_shared<arrow::StringBuilder>();
  arrow::ListBuilder lists(arrow::default_memory_pool(), strings);
  ASSERT_TRUE(lists.Append().ok());
  ASSERT_TRUE(strings->Append("x").ok());
  ASSERT_TRUE(strings->AppendNull().ok());
  ASSERT_TRUE(strings->Append("x").ok());
  ASSERT_TRUE(strings->Append(std::string(4096, 'a')).ok());
  std::shared_ptr<arrow::Array> array;
  ASSERT_TRUE(lists.Finish(&array).ok());
  const auto batch = arrow::RecordBatch::Make(
      arrow::schema({arrow::field("tags", array->type())}), 1, {array});
  auto column = (*index)["tags"];
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - 1024);
    const auto before = pool.external_used();
    auto status = SegmentHelper::ReduceScalarIndex(index, batch, 0, true);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, status.code());
    EXPECT_EQ(before, pool.external_used());
    EXPECT_EQ(0u, column->search_array_len(3, CompareOp::EQ)->count());
    EXPECT_EQ(0u, column->multi_search({"x"}, CompareOp::CONTAIN_ANY)->count());
    ASSERT_TRUE(SegmentHelper::ReduceScalarIndex(index, batch, 1, false).ok());
    EXPECT_EQ(before, pool.external_used());
  }
  ASSERT_TRUE(SegmentHelper::ReduceScalarIndex(index, batch, 0, true).ok());
  EXPECT_EQ(0u, pool.external_used());
  EXPECT_EQ(2u, column->search_array_len(3, CompareOp::EQ)->count());
  EXPECT_EQ(2u, column->multi_search({"x"}, CompareOp::CONTAIN_ANY)->count());
}

}  // namespace
}  // namespace zvec
