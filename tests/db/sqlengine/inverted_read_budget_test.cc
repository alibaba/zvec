// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include "db/sqlengine/planner/doc_filter.h"
#include "db/sqlengine/planner/invert_search.h"
#include "tests/test_util.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

class PostingSegment : public MockSegment {
 public:
  bool uses_buffer_storage() const override {
    return buffered;
  }
  uint64_t doc_count_snapshot() const override {
    return 4;
  }
  InvertedColumnIndexer::Ptr get_scalar_indexer(
      const std::string &field) const override {
    return (*index)[field];
  }

  bool buffered{true};
  InvertedIndexer::Ptr index;
};

class InvertedReadBudgetTest : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, pool.init(16u << 20));
    test_util::RemoveTestPath(path);
    const FieldSchema field{"tags", DataType::ARRAY_STRING, true,
                            std::make_shared<InvertIndexParams>()};
    segment->index =
        InvertedIndexer::CreateAndOpen("read", path, true, {field}, false);
    ASSERT_TRUE(segment->index);
    auto column = (*segment->index)["tags"];
    ASSERT_TRUE(column->insert(0, std::vector<std::string>{"a", "b"}).ok());
    ASSERT_TRUE(column->insert(1, std::vector<std::string>{"a"}).ok());
    ASSERT_TRUE(column->insert(2, std::vector<std::string>{}).ok());
    ASSERT_TRUE(column->insert_null(3).ok());
  }

  void TearDown() override {
    segment.reset();
    test_util::RemoveTestPath(path);
    EXPECT_EQ(0u, pool.external_used());
    EXPECT_EQ(0, pool.init(0));
  }

  QueryNode::Ptr condition(QueryNodeOp op, std::vector<std::string> values,
                           bool exclude = false) {
    auto rel = std::make_shared<QueryRelNode>();
    rel->set_op(op);
    auto id = std::make_shared<QueryIDNode>("tags");
    id->set_op(QueryNodeOp::Q_ID);
    rel->set_left(id);
    auto terms = std::make_shared<QueryListNode>();
    terms->set_exclude(exclude);
    for (const auto &value : values) {
      terms->add_value_expr(std::make_shared<QueryConstantNode>(value));
    }
    rel->set_right(terms);
    return rel;
  }

  const std::string path{"./inverted_read_budget"};
  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  std::shared_ptr<PostingSegment> segment = std::make_shared<PostingSegment>();
};

TEST_F(InvertedReadBudgetTest, RetainsChargeThroughFilterAndIterator) {
  InvertSearch search(segment.get());
  auto cond = condition(QueryNodeOp::Q_CONTAIN_ANY, {"missing", "a", "b", "a"});
  auto result = search.exec_invert_cond_tree(cond.get());
  ASSERT_TRUE(result);
  ASSERT_EQ(2u, (*result)->count());
  const size_t bytes = pool.external_used();
  ASSERT_GT(bytes, 0u);
  auto filter = (*result)->make_filter();
  auto iter = (*result)->create_iterator();
  result->reset();
  EXPECT_EQ(bytes, pool.external_used());
  EXPECT_FALSE(filter->is_filtered(0));
  EXPECT_TRUE(filter->is_filtered(2));
  filter.reset();
  EXPECT_EQ(bytes, pool.external_used());
  ASSERT_TRUE(iter->valid());
  EXPECT_EQ(0u, iter->doc_id());
  iter.reset();
  EXPECT_EQ(0u, pool.external_used());
}

TEST_F(InvertedReadBudgetTest, MissingTermsAndNegationOnSealedIndex) {
  ASSERT_TRUE(segment->index->seal().ok());
  segment->index.reset();
  const FieldSchema field{"tags", DataType::ARRAY_STRING, true,
                          std::make_shared<InvertIndexParams>()};
  segment->index =
      InvertedIndexer::CreateAndOpen("read", path, false, {field}, true);
  ASSERT_TRUE(segment->index);
  InvertSearch search(segment.get());
  auto all = condition(QueryNodeOp::Q_CONTAIN_ALL, {"a", "missing"});
  auto none = search.exec_invert_cond_tree(all.get());
  ASSERT_TRUE(none);
  EXPECT_EQ(0u, (*none)->count());
  auto negated = condition(QueryNodeOp::Q_CONTAIN_ALL, {"a", "b"}, true);
  auto result = search.exec_invert_cond_tree(negated.get());
  ASSERT_TRUE(result);
  std::vector<uint32_t> ids;
  (*result)->extract_ids(&ids);
  EXPECT_EQ((std::vector<uint32_t>{1, 2}), ids);
}

TEST_F(InvertedReadBudgetTest, PressurePropagatesAndRetrySucceeds) {
  auto cond = condition(QueryNodeOp::Q_CONTAIN_ALL, {"a", "b"});
  auto info = std::make_shared<QueryInfo>();
  info->set_invert_cond(cond);
  InvertSearch search(segment.get());
  {
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - 1024);
    const auto before = pool.external_used();
    DocFilter filter(segment, info, nullptr, nullptr);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, filter.compute_filter().code());
    EXPECT_EQ(before, pool.external_used());
    segment->buffered = false;
    auto unbudgeted = search.exec_invert_cond_tree(cond.get());
    ASSERT_TRUE(unbudgeted);
    EXPECT_EQ(1u, (*unbudgeted)->count());
    EXPECT_EQ(before, pool.external_used());
  }
  segment->buffered = true;
  auto retry = search.exec_invert_cond_tree(cond.get());
  ASSERT_TRUE(retry);
  EXPECT_EQ(1u, (*retry)->count());
  EXPECT_TRUE((*retry)->contains(0));
}

TEST_F(InvertedReadBudgetTest, LongStringLookupsBudgetTemporaryKeys) {
  const FieldSchema field{"name", DataType::STRING, false,
                          std::make_shared<InvertIndexParams>(false, true)};
  ASSERT_TRUE(segment->index->create_column_indexer(field).ok());
  constexpr size_t length = 1u << 20;
  const std::string key(length, 'x');
  ASSERT_TRUE((*segment->index)["name"]->insert(0, key).ok());
  InvertSearch search(segment.get());
  // EQ holds text and key. IN holds two inputs and one key. Suffix LIKE
  // also materializes a substring and its reversal.
  struct Lookup {
    QueryNodeOp op;
    size_t peak;
  };
  for (auto [op, peak] : {Lookup{QueryNodeOp::Q_EQ, 2 * length},
                          Lookup{QueryNodeOp::Q_IN, 3 * length},
                          Lookup{QueryNodeOp::Q_LIKE, 4 * length}}) {
    auto cond = std::make_shared<QueryRelNode>();
    cond->set_op(op);
    SCOPED_TRACE(cond->op_name());
    auto id = std::make_shared<QueryIDNode>("name");
    id->set_op(QueryNodeOp::Q_ID);
    cond->set_left(id);
    auto value = std::make_shared<QueryConstantNode>(
        op == QueryNodeOp::Q_LIKE ? "%" + key : key);
    if (op != QueryNodeOp::Q_IN) {
      cond->set_right(value);
    } else {
      auto list = std::make_shared<QueryListNode>();
      list->add_value_expr(value);
      list->add_value_expr(
          std::make_shared<QueryConstantNode>(std::string(length, 'y')));
      cond->set_right(list);
    }

    // Leave the lookup half a key short of its peak.
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - (peak - length / 2));
    const auto before = pool.external_used();
    {
      auto result = search.exec_invert_cond_tree(cond.get());
      ASSERT_FALSE(result);
      EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, result.error().code());
    }
    EXPECT_EQ(before, pool.external_used());
    segment->buffered = false;
    auto mmap = search.exec_invert_cond_tree(cond.get());
    ASSERT_TRUE(mmap);
    EXPECT_TRUE((*mmap)->contains(0));
    EXPECT_EQ(before, pool.external_used());
    segment->buffered = true;

    // IN streams lookups, so one additional key must suffice for both terms.
    pressure.retain_at_most(pressure.bytes() - length);
    auto retry = search.exec_invert_cond_tree(cond.get());
    ASSERT_TRUE(retry);
    EXPECT_EQ(1u, (*retry)->count());
    EXPECT_TRUE((*retry)->contains(0));
  }
}

TEST(InvertedPostingReadTest, LargeInListFitsReservedStringSlots) {
  constexpr size_t count = 16385;
  QueryListNode list;
  for (size_t i = 0; i < count; ++i) {
    list.add_value_expr(std::make_shared<QueryConstantNode>(std::to_string(i)));
  }
  const auto values = list.to_value_list();
  ASSERT_EQ(count, values.size());
  EXPECT_EQ(count, values.capacity());
  EXPECT_EQ("0", values.front());
  EXPECT_EQ("16384", values.back());
}

TEST_F(InvertedReadBudgetTest, CompoundConditionReleasesBothSidesOnFailure) {
  InvertSearch search(segment.get());
  auto left = condition(QueryNodeOp::Q_CONTAIN_ANY, {"b"});
  auto expr = std::make_shared<QueryNode>();
  expr->set_op(QueryNodeOp::Q_OR);
  expr->set_left(left);
  expr->set_right(condition(QueryNodeOp::Q_CONTAIN_ANY, {"a"}));
  auto one = search.exec_invert_cond_tree(left.get());
  ASSERT_TRUE(one);
  const size_t retained = pool.external_used();
  ASSERT_GT(retained, 0u);
  one->reset();
  {
    // Enough space for a leaf, but not for a second leaf while holding it.
    ailego::MemoryReservation pressure;
    pressure.add(pool.available() - (2 * retained + 512));
    const auto before = pool.external_used();
    auto rejected = search.exec_invert_cond_tree(expr.get());
    ASSERT_FALSE(rejected);
    EXPECT_EQ(StatusCode::RESOURCE_EXHAUSTED, rejected.error().code());
    EXPECT_EQ(before, pool.external_used());
  }
  auto result = search.exec_invert_cond_tree(expr.get());
  ASSERT_TRUE(result);
  EXPECT_EQ(2u, (*result)->count());
  EXPECT_EQ(retained, pool.external_used());
}

TEST(InvertedPostingReadTest, RejectsTruncatedPortableBitmap) {
  const char truncated[]{0, 58, 48, 0, 0, 1, 0, 0, 0};
  roaring_bitmap_t *bitmap = nullptr;
  EXPECT_FALSE(
      InvertedIndexCodec::Deserialize(truncated, sizeof(truncated), &bitmap)
          .ok());
  ASSERT_EQ(nullptr, bitmap);
  bitmap = roaring_bitmap_create();
  ASSERT_NE(nullptr, bitmap);
  EXPECT_FALSE(
      InvertedIndexCodec::merge_or(truncated, sizeof(truncated), true, bitmap)
          .ok());
  EXPECT_FALSE(
      InvertedIndexCodec::merge_and(truncated, sizeof(truncated), bitmap).ok());
  roaring_bitmap_free(bitmap);
}

}  // namespace
}  // namespace zvec::sqlengine
