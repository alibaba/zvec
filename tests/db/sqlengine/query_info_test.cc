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
#include <cstring>
#include <memory>
#include <vector>
#include <gmock/gmock-matchers.h>
#include <gtest/gtest.h>
#include "db/sqlengine/sqlengine_impl.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/query_params.h"
#include "zvec/db/schema.h"
#include "profiler.h"


namespace zvec::sqlengine {

class QueryInfoTest : public testing::Test {
 public:
  // Sets up the test fixture.
  static void SetUpTestSuite() {
    schema = std::make_shared<CollectionSchema>();
    auto &param = *schema;
    param.set_name("1collection");

    auto column1 = std::make_shared<FieldSchema>();
    auto vector_params = std::make_shared<FlatIndexParams>(MetricType::IP);
    column1->set_name("face_feature");
    column1->set_index_params(vector_params);
    column1->set_dimension(4);
    column1->set_data_type(DataType::VECTOR_FP32);
    param.add_field(column1);

    auto column2 = std::make_shared<FieldSchema>();
    column2->set_name("name");
    column2->set_data_type(DataType::UINT32);
    param.add_field(column2);

    auto column3 = std::make_shared<FieldSchema>();
    column3->set_name("category");
    column3->set_data_type(DataType::STRING);
    param.add_field(column3);

    auto column4 = std::make_shared<FieldSchema>();
    column4->set_name("face_feature");
    column4->set_dimension(4);
    column4->set_data_type(DataType::VECTOR_FP32);
    param.add_field(column4);

    auto column5 = std::make_shared<FieldSchema>();
    column5->set_name("1-dash_score_field");
    column5->set_dimension(5);
    column5->set_data_type(DataType::STRING);
    param.add_field(column5);

    {
      auto column = std::make_shared<FieldSchema>();
      column->set_name("name_array");
      column->set_data_type(DataType::ARRAY_UINT32);
      param.add_field(column);
    }

    {
      auto column = std::make_shared<FieldSchema>();
      column->set_name("category_array");
      column->set_data_type(DataType::ARRAY_STRING);
      param.add_field(column);
    }
  }

  // Tears down the test fixture.
  static void TearDownTestSuite() {}

 protected:
  Profiler::Ptr profiler_{new Profiler};
  inline static CollectionSchema::Ptr schema;
};


TEST_F(QueryInfoTest, BasicQueryRequest) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value()) << ret.error().c_str();
  QueryInfo::Ptr new_query_info = ret.value();
  auto &query_fields = new_query_info->query_fields();
  EXPECT_EQ(query_fields.size(), 5);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(new_query_info->query_topn(), 11);
  EXPECT_FALSE(new_query_info->filter_cond());
  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());
  EXPECT_EQ(query.target_.get_vector_clause()->query_vector_,
            vector_cond->vector_term());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_indices_,
            vector_cond->vector_sparse_indices());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_values_,
            vector_cond->vector_sparse_values());
  EXPECT_EQ(query.target_.query_params_, vector_cond->query_params());
}

TEST_F(QueryInfoTest, QueryRequestWithFilter) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);
  query.filter_ = "name<3 or name=4 or 1-dash_score_field='test'";


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();
  auto &query_fields = new_query_info->query_fields();
  EXPECT_EQ(query_fields.size(), 5);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(new_query_info->query_topn(), 11);
  EXPECT_TRUE(new_query_info->filter_cond());
  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());
  EXPECT_EQ(query.target_.get_vector_clause()->query_vector_,
            vector_cond->vector_term());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_indices_,
            vector_cond->vector_sparse_indices());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_values_,
            vector_cond->vector_sparse_values());
  EXPECT_EQ(query.target_.query_params_, vector_cond->query_params());

  EXPECT_TRUE(new_query_info->filter_cond());
  // The empty AND wrapper is removed after extracting the vector condition.
  auto filter_cond = new_query_info->filter_cond();
  ASSERT_EQ(filter_cond->op_name(), "or");
  EXPECT_EQ(filter_cond->parent(), nullptr);

  // ((name<3) or (name=4)) or (1-dash_score_field=test)
  auto right = std::dynamic_pointer_cast<QueryNode>(filter_cond);
  EXPECT_TRUE(right);
  EXPECT_EQ(right->op_name(), "or");

  // 1-dash_score_field=test
  auto number_field_filter =
      std::dynamic_pointer_cast<QueryNode>(right->right());
  ASSERT_TRUE(number_field_filter);
  EXPECT_EQ(number_field_filter->op_name(), "=");
  auto left_key =
      std::dynamic_pointer_cast<QueryIDNode>(number_field_filter->left());
  EXPECT_EQ(left_key->op_name(), "ID");
  EXPECT_EQ(left_key->value(), "1-dash_score_field");
  auto right_const = std::dynamic_pointer_cast<QueryConstantNode>(
      number_field_filter->right());
  ASSERT_TRUE(right_const);
  EXPECT_EQ(right_const->op_name(), "STRING_VALUE");
  EXPECT_EQ(right_const->value(), "test");

  // (name<3) or (name=4)
  auto left = std::dynamic_pointer_cast<QueryNode>(right->left());
  ASSERT_TRUE(left);
  EXPECT_EQ(left->op_name(), "or");
  auto or1 = std::dynamic_pointer_cast<QueryNode>(left->left());
  EXPECT_EQ(or1->op_name(), "<");
  auto id1 = std::dynamic_pointer_cast<QueryIDNode>(or1->left());
  ASSERT_TRUE(id1);
  EXPECT_EQ(id1->op_name(), "ID");
  EXPECT_EQ(id1->value(), "name");
  auto const1 = std::dynamic_pointer_cast<QueryConstantNode>(or1->right());
  ASSERT_TRUE(const1);
  EXPECT_EQ(const1->op_name(), "INT_VALUE");
  EXPECT_EQ(const1->value(), "3");
  auto or2 = std::dynamic_pointer_cast<QueryNode>(left->right());
  EXPECT_EQ(or2->op_name(), "=");
}

TEST_F(QueryInfoTest, QueryRequestWithIncludeVector) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);
  query.include_vector_ = true;


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();
  auto &query_fields = new_query_info->query_fields();
  EXPECT_EQ(query_fields.size(), 6);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(query_fields[5]->field_name(), "face_feature");
  EXPECT_EQ(new_query_info->query_topn(), 11);
  EXPECT_FALSE(new_query_info->filter_cond());
  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());
  EXPECT_EQ(query.target_.get_vector_clause()->query_vector_,
            vector_cond->vector_term());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_indices_,
            vector_cond->vector_sparse_indices());
  EXPECT_EQ(query.target_.get_vector_clause()->sparse_values_,
            vector_cond->vector_sparse_values());
  EXPECT_EQ(query.target_.query_params_, vector_cond->query_params());
}

TEST_F(QueryInfoTest, OR_ANCESTOR) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);
  query.filter_ = "name=1 and (name=2 or name=3)";


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();
}

TEST_F(QueryInfoTest, QueryRequestWithInFilter) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 10;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);
  query.filter_ =
      "name=3 or name in (1, 2, 3) or category not in (\"a\", \"b\", \"c\")";


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();

  auto &query_fields = new_query_info->query_fields();
  EXPECT_EQ(query_fields.size(), 5);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(new_query_info->query_topn(), 10);

  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());
  std::vector<float> data{1.1, 2.2, 3.3, 4.4};
  EXPECT_EQ(query.target_.get_vector_clause()->query_vector_,
            vector_cond->vector_term());

  EXPECT_TRUE(new_query_info->filter_cond());
  // The empty AND wrapper is removed after extracting the vector condition.
  auto filter_cond = new_query_info->filter_cond();
  ASSERT_EQ(filter_cond->op_name(), "or");
  EXPECT_EQ(filter_cond->parent(), nullptr);

  // (name in (3, 1, 2)) or (category not in ("a", "b", "c"))
  auto right = std::dynamic_pointer_cast<QueryNode>(filter_cond);
  EXPECT_TRUE(right);
  EXPECT_EQ(right->op_name(), "or");

  // category in ("a", "b", "c")
  auto category_filter = std::dynamic_pointer_cast<QueryNode>(right->right());
  ASSERT_TRUE(category_filter);
  EXPECT_EQ(category_filter->op_name(), " in ");
  auto left_key =
      std::dynamic_pointer_cast<QueryIDNode>(category_filter->left());
  EXPECT_EQ(left_key->op_name(), "ID");
  EXPECT_EQ(left_key->value(), "category");
  auto right_const =
      std::dynamic_pointer_cast<QueryListNode>(category_filter->right());
  ASSERT_TRUE(right_const);
  EXPECT_EQ(right_const->op_name(), "LIST_VALUE");
  EXPECT_EQ(right_const->text(), "NOT (a, b, c)");

  // name in (3, 1, 2); the set rewrite preserves first-occurrence order.
  auto name_filter = std::dynamic_pointer_cast<QueryNode>(right->left());
  ASSERT_TRUE(name_filter);
  EXPECT_EQ(name_filter->op_name(), " in ");
  auto name_key = std::dynamic_pointer_cast<QueryIDNode>(name_filter->left());
  ASSERT_TRUE(name_key);
  EXPECT_EQ(name_key->op_name(), "ID");
  EXPECT_EQ(name_key->value(), "name");
  auto name_values =
      std::dynamic_pointer_cast<QueryListNode>(name_filter->right());
  ASSERT_TRUE(name_values);
  EXPECT_EQ(name_values->op_name(), "LIST_VALUE");
  EXPECT_EQ(name_values->text(), "(3, 1, 2)");
}


TEST_F(QueryInfoTest, QueryRequestWithInFilterWrong) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());

  query.filter_ = ("name in ()");
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());

  query.filter_ = ("name in (\"a\", 2, 3)");
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());

  query.filter_ = ("name in (1.1, 2, 3)");
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());

  query.filter_ = ("category in (1.1, \"b\")");
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
}

TEST_F(QueryInfoTest, QueryRequestWithInFilterNum1024) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 10;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);

  std::string filter_str;
  for (int i = 0; i < 1024; i++) {
    if (i != 0) {
      filter_str += " or ";
    }
    filter_str += "name=" + std::to_string(i);
  }
  query.filter_ = filter_str;


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();

  auto &query_fields = new_query_info->query_fields();
  EXPECT_EQ(query_fields.size(), 5);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(new_query_info->query_topn(), 10);

  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());
}


namespace {

// QueryAnalyzer accepts at most 4096 filter relations. Q_GT is deliberately
// used because equality terms may be folded into a Q_IN expression.
constexpr int kDeepOrCount = 4096;
constexpr size_t kMaxBalancedLogicDepth = 12;

struct DeepOrTreeStats {
  bool valid = true;
  size_t logic_count = 0;
  size_t relation_count = 0;
  size_t max_logic_depth = 0;
};

DeepOrTreeStats CheckDeepOrTree(const QueryNode::Ptr &root) {
  DeepOrTreeStats stats;
  if (!root) {
    stats.valid = false;
    return stats;
  }

  struct PendingNode {
    QueryNode::Ptr node;
    size_t logic_depth;
  };

  std::vector<PendingNode> stack{{root, 0}};
  while (!stack.empty()) {
    PendingNode pending = std::move(stack.back());
    stack.pop_back();

    if (pending.node->type() == QueryNode::QueryNodeType::LOGIC_EXPR) {
      if (pending.node->op() != QueryNodeOp::Q_OR || !pending.node->left() ||
          !pending.node->right()) {
        stats.valid = false;
        return stats;
      }
      const size_t logic_depth = pending.logic_depth + 1;
      stats.max_logic_depth = std::max(stats.max_logic_depth, logic_depth);
      ++stats.logic_count;
      stack.push_back({pending.node->right(), logic_depth});
      stack.push_back({pending.node->left(), logic_depth});
      continue;
    }

    if (pending.node->type() != QueryNode::QueryNodeType::REL_EXPR ||
        pending.node->op() != QueryNodeOp::Q_GT) {
      stats.valid = false;
      return stats;
    }
    ++stats.relation_count;
  }

  return stats;
}

}  // namespace

TEST_F(QueryInfoTest, QueryRequestWithNonFoldableBalancedOr4096) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 10;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);

  std::string filter;
  filter.reserve(kDeepOrCount * 18);
  for (int i = 0; i < kDeepOrCount; ++i) {
    if (i != 0) {
      filter += " or ";
    }
    filter += "name>" + std::to_string(i);
  }
  query.filter_ = std::move(filter);

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value()) << ret.error().c_str();
  ASSERT_TRUE(ret.value()->filter_cond());

  auto root = std::dynamic_pointer_cast<QueryNode>(ret.value()->filter_cond());
  auto stats = CheckDeepOrTree(root);
  EXPECT_TRUE(stats.valid);
  EXPECT_EQ(kDeepOrCount - 1, stats.logic_count);
  EXPECT_EQ(kDeepOrCount, stats.relation_count);
  EXPECT_LE(stats.max_logic_depth, kMaxBalancedLogicDepth);
}

TEST_F(QueryInfoTest, QueryRequestWithPartiallyFoldableBalancedOr1024) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 10;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);

  constexpr int kAndOperandCount = 1022;
  std::string filter;
  filter.reserve(kAndOperandCount * 36);
  for (int i = 0; i < kAndOperandCount; ++i) {
    if (i != 0) {
      filter += " or ";
    }
    filter += "(name>" + std::to_string(i) + " and category='value')";
  }
  filter += " or name=10000 or name=10001";
  query.filter_ = std::move(filter);

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value()) << ret.error().c_str();
  ASSERT_TRUE(ret.value()->filter_cond());

  auto root = std::dynamic_pointer_cast<QueryNode>(ret.value()->filter_cond());
  ASSERT_TRUE(root);

  size_t max_or_depth = 0;
  size_t operand_count = 0;
  struct PendingNode {
    QueryNode::Ptr node;
    size_t or_depth;
  };
  std::vector<PendingNode> stack{{root, 0}};
  while (!stack.empty()) {
    PendingNode pending = std::move(stack.back());
    stack.pop_back();
    if (pending.node->op() != QueryNodeOp::Q_OR) {
      ++operand_count;
      continue;
    }
    ASSERT_TRUE(pending.node->left());
    ASSERT_TRUE(pending.node->right());
    const size_t or_depth = pending.or_depth + 1;
    max_or_depth = std::max(max_or_depth, or_depth);
    stack.push_back({pending.node->right(), or_depth});
    stack.push_back({pending.node->left(), or_depth});
  }

  EXPECT_EQ(operand_count, 1023u);
  EXPECT_LE(max_or_depth, kMaxBalancedLogicDepth);
}


TEST_F(QueryInfoTest, QueryRequestWithFilter_contain) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 10;
  query.target_.set_vector("[0.1, 0.2, 0.3, 0.4]");
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.target_.query_params_ = std::make_shared<QueryParams>(IndexType::FLAT);
  query.target_.query_params_->set_radius(0.8F);
  query.filter_ =
      R"( name_array contain_all (1, 2, 3) and )"
      R"( (name_array not contain_all (4, 5) or category_array contain_any
      ("a", "b")) )"
      R"( or category_array not contain_any ("c", "d", "e")
      )";


  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr new_query_info = ret.value();
  auto &query_fields = new_query_info->query_fields();
  // pre-defined schema field
  EXPECT_EQ(query_fields.size(), 5);
  EXPECT_EQ(query_fields[0]->field_name(), "name");
  EXPECT_EQ(query_fields[1]->field_name(), "category");
  EXPECT_EQ(query_fields[2]->field_name(), "1-dash_score_field");
  EXPECT_EQ(query_fields[3]->field_name(), "name_array");
  EXPECT_EQ(query_fields[4]->field_name(), "category_array");
  EXPECT_EQ(new_query_info->query_topn(), 10);

  EXPECT_FALSE(new_query_info->invert_cond());
  EXPECT_FALSE(new_query_info->post_filter_cond());
  EXPECT_FALSE(new_query_info->post_invert_cond());

  ASSERT_TRUE(new_query_info->vector_cond_info());
  auto vector_cond = new_query_info->vector_cond_info();
  EXPECT_EQ(1, vector_cond->batch());
  EXPECT_EQ("face_feature", vector_cond->vector_field_name());

  EXPECT_TRUE(new_query_info->filter_cond());
  // Extracting the vector condition leaves the filter subtree as the root.
  // The empty AND wrapper is removed after extracting the vector condition.
  auto filter_cond = new_query_info->filter_cond();
  ASSERT_EQ(filter_cond->op_name(), "or");
  EXPECT_EQ(filter_cond->parent(), nullptr);

  /*
                                _______________[or]_______________
                               /                                   \
                _____________[and]_____________  [category_array not
                contain_any
 ("c", "d", "e")]
               /                               \
 [name_array contain_all (1, 2, 3)]  ___________[or]______________
                                  /                              \
                   [name_array not contain_all (4, 5)]    [category_array
 contain_any ("a", "b")]
  */
  // name_array contain_all (1, 2, 3) and
  // (name_array not contain_all (4, 5) or category_array contain_any ("a",
  // "b")) or category_array not contain_any ("c", "d", "e")
  auto parent_node = std::dynamic_pointer_cast<QueryNode>(filter_cond);
  auto cur_node = std::dynamic_pointer_cast<QueryNode>(filter_cond);
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), "or");


  // category_array not contain_any ("c", "d", "e")
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->right());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), " contain_any ");
  {
    auto left_key = std::dynamic_pointer_cast<QueryIDNode>(cur_node->left());
    EXPECT_EQ(left_key->op_name(), "ID");
    EXPECT_EQ(left_key->value(), "category_array");
    auto right_const =
        std::dynamic_pointer_cast<QueryListNode>(cur_node->right());
    ASSERT_TRUE(right_const);
    EXPECT_EQ(right_const->op_name(), "LIST_VALUE");
    EXPECT_EQ(right_const->text(), "NOT (c, d, e)");
  }
  cur_node = parent_node;

  //  name_array contain_all (1, 2, 3) and
  // (name_array not contain_all (4, 5) or category_array contain_any ("a",
  // "b"))
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->left());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), "and");

  // the left side of 'and'
  // name_array contain_all (1, 2, 3)
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->left());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), " contain_all ");
  {
    auto left_key = std::dynamic_pointer_cast<QueryIDNode>(cur_node->left());
    EXPECT_EQ(left_key->op_name(), "ID");
    EXPECT_EQ(left_key->value(), "name_array");
    auto right_const =
        std::dynamic_pointer_cast<QueryListNode>(cur_node->right());
    ASSERT_TRUE(right_const);
    EXPECT_EQ(right_const->op_name(), "LIST_VALUE");
    EXPECT_EQ(right_const->text(), "(1, 2, 3)");
  }
  cur_node = parent_node;

  // the right side of 'and'
  // (name_array not contain_all (4, 5) or category_array contain_any ("a",
  // "b"))
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->right());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), "or");

  // name_array not contain_all (4, 5)
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->left());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), " contain_all ");
  {
    auto left_key = std::dynamic_pointer_cast<QueryIDNode>(cur_node->left());
    EXPECT_EQ(left_key->op_name(), "ID");
    EXPECT_EQ(left_key->value(), "name_array");
    auto right_const =
        std::dynamic_pointer_cast<QueryListNode>(cur_node->right());
    ASSERT_TRUE(right_const);
    EXPECT_EQ(right_const->op_name(), "LIST_VALUE");
    EXPECT_EQ(right_const->text(), "NOT (4, 5)");
  }
  cur_node = parent_node;

  // category_array contain_any ("a", "b"))
  parent_node = std::dynamic_pointer_cast<QueryNode>(cur_node);
  cur_node = std::dynamic_pointer_cast<QueryNode>(cur_node->right());
  EXPECT_TRUE(cur_node);
  EXPECT_EQ(cur_node->op_name(), " contain_any ");
  {
    auto left_key = std::dynamic_pointer_cast<QueryIDNode>(cur_node->left());
    EXPECT_EQ(left_key->op_name(), "ID");
    EXPECT_EQ(left_key->value(), "category_array");
    auto right_const =
        std::dynamic_pointer_cast<QueryListNode>(cur_node->right());
    ASSERT_TRUE(right_const);
    EXPECT_EQ(right_const->op_name(), "LIST_VALUE");
    EXPECT_EQ(right_const->text(), "(a, b)");
  }
  cur_node = parent_node;
}

TEST_F(QueryInfoTest, SelectNonExistField) {
  SearchQuery query;
  query.output_fields_ = {"category_array", "not_exist_field"};
  query.topk_ = 11;
  query.include_vector_ = false;

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(),
              testing::HasSubstr("not defined in schema"));
}

TEST_F(QueryInfoTest, ContainAllExceedLimit) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "name_array not contain_all (";
  for (int i = 0; i <= 32; i++) {
    query.filter_ += std::to_string(i);
    if (i < 32) {
      query.filter_ += ", ";
    }
  }
  query.filter_ += ")";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(),
              testing::HasSubstr(
                  "Contain_* rel expr only support list size no more than 32"));
}

TEST_F(QueryInfoTest, ContainAnyExceedLimit) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "name_array not contain_any (";
  for (int i = 0; i <= 32; i++) {
    query.filter_ += std::to_string(i);
    if (i < 32) {
      query.filter_ += ", ";
    }
  }
  query.filter_ += ")";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(),
              testing::HasSubstr(
                  "Contain_* rel expr only support list size no more than 32"));
}

TEST_F(QueryInfoTest, ArrayLengthNonExistField) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "array_length(not_exist_field) > 1";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(),
              testing::HasSubstr("array_length argument not found in schema"));
}

TEST_F(QueryInfoTest, ArrayLengthOnNonArrayField) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "array_length(name) > 1";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(),
              testing::HasSubstr("array_length only support array"));
}

TEST_F(QueryInfoTest, ArrayLengthInvalidArgument) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "array_length(name_array) > '1'";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(
      ret.error().message(),
      testing::HasSubstr("array_length right side only support integer"));
}

TEST_F(QueryInfoTest, ArrayLengthInvalidOp) {
  SearchQuery query;
  query.topk_ = 200;
  query.filter_ = "array_length(name_array) like '%'";
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_FALSE(ret.has_value());
  EXPECT_THAT(ret.error().message(), testing::HasSubstr("syntax error"));
}

namespace {

void VerifyDeepCopiedTree(QueryNode *orig, QueryNode *copy,
                          const GenericNode<QueryNodeOp, QueryNode> *parent) {
  if (orig == nullptr) {
    EXPECT_EQ(copy, nullptr);
    return;
  }
  ASSERT_NE(copy, nullptr);
  EXPECT_NE(orig, copy);
  EXPECT_EQ(copy->parent(), parent);
  EXPECT_EQ(copy->op(), orig->op());
  EXPECT_EQ(copy->type(), orig->type());
  EXPECT_EQ(copy->level(), orig->level());
  EXPECT_EQ(copy->or_ancestor(), orig->or_ancestor());
  EXPECT_EQ(copy->predictate_result(), orig->predictate_result());
  EXPECT_EQ(copy->text(), orig->text());

  VerifyDeepCopiedTree(orig->left_node(), copy->left_node(), copy);
  VerifyDeepCopiedTree(orig->right_node(), copy->right_node(), copy);

  if (auto *orig_rel = dynamic_cast<QueryRelNode *>(orig)) {
    auto *copy_rel = dynamic_cast<QueryRelNode *>(copy);
    ASSERT_NE(copy_rel, nullptr);
    EXPECT_EQ(copy_rel->rel_type(), orig_rel->rel_type());
    EXPECT_EQ(copy_rel->rule_result(), orig_rel->rule_result());
  } else if (auto *orig_func = dynamic_cast<QueryFuncNode *>(orig)) {
    auto *copy_func = dynamic_cast<QueryFuncNode *>(copy);
    ASSERT_NE(copy_func, nullptr);
    EXPECT_EQ(copy_func->is_feature_func(), orig_func->is_feature_func());
    VerifyDeepCopiedTree(orig_func->get_func_name_node().get(),
                         copy_func->get_func_name_node().get(), nullptr);
    ASSERT_EQ(copy_func->arguments().size(), orig_func->arguments().size());
    for (size_t i = 0; i < orig_func->arguments().size(); ++i) {
      VerifyDeepCopiedTree(orig_func->arguments()[i].get(),
                           copy_func->arguments()[i].get(), nullptr);
    }
  } else if (auto *orig_list = dynamic_cast<QueryListNode *>(orig)) {
    auto *copy_list = dynamic_cast<QueryListNode *>(copy);
    ASSERT_NE(copy_list, nullptr);
    EXPECT_EQ(copy_list->exclude(), orig_list->exclude());
    ASSERT_EQ(copy_list->value_expr_list().size(),
              orig_list->value_expr_list().size());
    for (size_t i = 0; i < orig_list->value_expr_list().size(); ++i) {
      auto *orig_item = orig_list->value_expr_list()[i].get();
      auto *copy_item = copy_list->value_expr_list()[i].get();
      const GenericNode<QueryNodeOp, QueryNode> *expected_parent =
          (orig_item && orig_item->parent() == orig_list) ? copy_list : nullptr;
      VerifyDeepCopiedTree(orig_item, copy_item, expected_parent);
    }
  }
}

QueryConstantNode *FindFirstConstant(QueryNode *node) {
  if (!node) return nullptr;
  if (auto *c = dynamic_cast<QueryConstantNode *>(node)) return c;
  if (auto *found = FindFirstConstant(node->left_node())) return found;
  if (auto *found = FindFirstConstant(node->right_node())) return found;
  if (auto *list = dynamic_cast<QueryListNode *>(node)) {
    for (const auto &item : list->value_expr_list()) {
      if (auto *found = FindFirstConstant(item.get())) return found;
    }
  }
  return nullptr;
}

QueryListNode *FindFirstList(QueryNode *node) {
  if (!node) return nullptr;
  if (auto *list = dynamic_cast<QueryListNode *>(node)) return list;
  if (auto *found = FindFirstList(node->left_node())) return found;
  return FindFirstList(node->right_node());
}

}  // namespace

TEST_F(QueryInfoTest, CloneDeepCopiesTreesAndIsolatesMutations) {
  auto clone_schema = std::make_shared<CollectionSchema>("clone_test");
  clone_schema->add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::IP)));
  clone_schema->add_field(
      std::make_shared<FieldSchema>("inv_age", DataType::INT32, false,
                                    std::make_shared<InvertIndexParams>(true)));
  clone_schema->add_field(
      std::make_shared<FieldSchema>("name", DataType::UINT32, false));
  clone_schema->add_field(
      std::make_shared<FieldSchema>("category", DataType::STRING, false));
  clone_schema->add_field(
      std::make_shared<FieldSchema>("extra", DataType::STRING, false));
  clone_schema->add_field(std::make_shared<FieldSchema>(
      "name_array", DataType::ARRAY_UINT32, false));
  clone_schema->add_field(std::make_shared<FieldSchema>(
      "category_array", DataType::ARRAY_STRING, false));

  // Include both an inverted condition and forward conditions (including a
  // SimpleRewriter-merged OR-to-IN list whose children carry parent pointers),
  // plus a real query vector and GroupBy descriptor.
  SearchQuery query;
  query.topk_ = 16;
  query.target_.field_name_ = "vec";
  const std::vector<float> qvec = {1.0f, 2.0f, 3.0f, 4.0f};
  std::string raw_vec(qvec.size() * sizeof(float), '\0');
  std::memcpy(raw_vec.data(), qvec.data(), raw_vec.size());
  query.target_.set_vector(std::move(raw_vec));
  query.filter_ =
      "inv_age >= 10 and (name = 1 or name = 2) and "
      "category not in ('a', 'b') and "
      "(array_length(name_array) > 2 or category_array contain_any ('x', 'y'))";
  query.output_fields_ = {"name", "category"};

  auto group_by = std::make_shared<GroupBy>("category", 2, 4);
  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(clone_schema, query, group_by);
  ASSERT_TRUE(ret.has_value()) << ret.error().message();
  auto original = ret.value();

  ASSERT_NE(original->invert_cond(), nullptr);
  ASSERT_NE(original->filter_cond(), nullptr);
  ASSERT_NE(original->vector_cond_info(), nullptr);
  ASSERT_NE(original->group_by(), nullptr);

  // Also populate search_cond, post_invert_cond, post_filter_cond, level,
  // rule_result, and fts_cond_info so every clone branch is exercised.
  auto make_rel = [](QueryNodeOp op, const std::string &col,
                     const std::string &val, QueryRelNode::RelType rel_type,
                     uint32_t level, bool rule_res) {
    auto rel = std::make_shared<QueryRelNode>();
    rel->set_op(op);
    rel->set_rel_type(rel_type);
    rel->set_level(level);
    rel->set_rule_result(rule_res);
    auto id = std::make_shared<QueryIDNode>(col);
    id->set_op(QueryNodeOp::Q_ID);
    auto cst = std::make_shared<QueryConstantNode>(val);
    cst->set_op(QueryNodeOp::Q_INT_VALUE);
    rel->set_left(std::move(id));
    rel->set_right(std::move(cst));
    return rel;
  };
  original->set_search_cond(make_rel(QueryNodeOp::Q_EQ, "inv_age", "7",
                                     QueryRelNode::RelType::INVERT, 3, true));
  original->set_post_invert_cond(make_rel(QueryNodeOp::Q_GT, "inv_age", "8",
                                          QueryRelNode::RelType::INVERT, 2,
                                          true));
  original->set_post_filter_cond(make_rel(QueryNodeOp::Q_LT, "name", "9",
                                          QueryRelNode::RelType::FORWARD, 1,
                                          false));
  original->set_fts_cond_info(std::make_shared<FtsCondInfo>(
      "category", std::make_unique<fts::TermNode>("alpha")));

  // Confirm SimpleRewriter produced a list node with parent pointers set.
  auto *orig_list = FindFirstList(original->filter_cond().get());
  ASSERT_NE(orig_list, nullptr);
  ASSERT_FALSE(orig_list->value_expr_list().empty());

  const std::string orig_search = original->search_cond()->text();
  const std::string orig_invert = original->invert_cond()->text();
  const std::string orig_filter = original->filter_cond()->text();
  const std::string orig_post_inv = original->post_invert_cond()->text();
  const std::string orig_post_flt = original->post_filter_cond()->text();
  const auto original_forward_fields =
      original->get_forward_filter_field_names();
  const auto original_fetched_fields =
      original->get_all_fetched_scalar_field_names();

  auto cloned = original->clone();
  ASSERT_NE(cloned, nullptr);
  EXPECT_NE(cloned.get(), original.get());
  EXPECT_EQ(cloned->query_topn(), original->query_topn());
  EXPECT_EQ(cloned->vector_cond_info().get(),
            original->vector_cond_info().get());
  EXPECT_EQ(cloned->fts_cond_info().get(), original->fts_cond_info().get());
  EXPECT_EQ(cloned->group_by().get(), original->group_by().get());
  EXPECT_EQ(cloned->all_fetched_schemas(), original->all_fetched_schemas());
  EXPECT_EQ(cloned->get_selected_scalar_field_names(),
            original->get_selected_scalar_field_names());
  EXPECT_EQ(cloned->get_forward_filter_field_names(), original_forward_fields);
  EXPECT_EQ(cloned->get_all_fetched_scalar_field_names(),
            original_fetched_fields);

  VerifyDeepCopiedTree(original->search_cond().get(),
                       cloned->search_cond().get(), nullptr);
  VerifyDeepCopiedTree(original->invert_cond().get(),
                       cloned->invert_cond().get(), nullptr);
  VerifyDeepCopiedTree(original->filter_cond().get(),
                       cloned->filter_cond().get(), nullptr);
  VerifyDeepCopiedTree(original->post_invert_cond().get(),
                       cloned->post_invert_cond().get(), nullptr);
  VerifyDeepCopiedTree(original->post_filter_cond().get(),
                       cloned->post_filter_cond().get(), nullptr);

  // Mutate cloned condition trees and field sets; original must be untouched.
  auto *cloned_inv_const = FindFirstConstant(cloned->invert_cond().get());
  auto *cloned_flt_const = FindFirstConstant(cloned->filter_cond().get());
  ASSERT_NE(cloned_inv_const, nullptr);
  ASSERT_NE(cloned_flt_const, nullptr);
  cloned_inv_const->set_text("99999");
  cloned_flt_const->set_text("88888");
  cloned->post_invert_cond()->right()->set_text("77777");
  cloned->post_filter_cond()->right()->set_text("66666");
  cloned->search_cond()->right()->set_text("55555");
  cloned->add_forward_filter_schema_ptr("extra",
                                        clone_schema->get_field("extra"));
  cloned->set_invert_cond(nullptr);
  cloned->set_filter_cond(nullptr);

  EXPECT_EQ(original->search_cond()->text(), orig_search);
  EXPECT_EQ(original->invert_cond()->text(), orig_invert);
  EXPECT_EQ(original->filter_cond()->text(), orig_filter);
  EXPECT_EQ(original->post_invert_cond()->text(), orig_post_inv);
  EXPECT_EQ(original->post_filter_cond()->text(), orig_post_flt);
  EXPECT_EQ(original->get_forward_filter_field_names(),
            original_forward_fields);
  EXPECT_EQ(original->get_all_fetched_scalar_field_names(),
            original_fetched_fields);

  // QueryVectorMatrixNode::clone must isolate its VectorMatrixNode wrapper so
  // taking query params from the clone does not steal them from the original.
  auto qparams = std::make_shared<HnswQueryParams>(64);
  auto vec_node = std::make_shared<VectorMatrixNode>(
      std::string_view("abcd"), std::string_view(), std::string_view(),
      qparams);
  auto qvec_node = std::make_shared<QueryVectorMatrixNode>(vec_node);
  qvec_node->set_op(QueryNodeOp::Q_VECTOR_MATRIX_VALUE);
  qvec_node->set_level(4);

  auto cloned_qvec =
      std::dynamic_pointer_cast<QueryVectorMatrixNode>(qvec_node->clone());
  ASSERT_NE(cloned_qvec, nullptr);
  EXPECT_NE(cloned_qvec.get(), qvec_node.get());
  EXPECT_EQ(cloned_qvec->level(), 4u);
  EXPECT_EQ(cloned_qvec->matrix(), "abcd");
  EXPECT_EQ(cloned_qvec->query_params().get(), qparams.get());

  auto taken_params = cloned_qvec->take_node()->take_query_params();
  EXPECT_EQ(taken_params.get(), qparams.get());
  EXPECT_EQ(qvec_node->query_params().get(), qparams.get());
}

}  // namespace zvec::sqlengine
