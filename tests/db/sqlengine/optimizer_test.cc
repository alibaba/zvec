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

#include <cstring>
#include <gtest/gtest.h>
#include "db/sqlengine/analyzer/query_info_helper.h"
#include "db/sqlengine/sqlengine_impl.h"
#include "zvec/db/index_params.h"
// #define private public
#include <memory>
#include "db/sqlengine/planner/optimizer.h"
#include "mock_segment.h"
// #undef private


namespace zvec::sqlengine {

class MockInvertCondOptimizer : public InvertCondOptimizer {
 public:
  explicit MockInvertCondOptimizer(CollectionSchema *collection_schema)
      : InvertCondOptimizer(collection_schema) {}

 public:
  bool invert_rule(Segment *segment, QueryRelNode *invert_cond) override;
};

bool MockInvertCondOptimizer::invert_rule(Segment *segment,
                                          QueryRelNode *invert_cond) {
  if (invert_cond->op() == QueryNodeOp::Q_IN) {
    return true;
  }

  std::string invert_value = invert_cond->right()->text();

  std::string numeric_text{""};
  QueryInfoHelper::data_buf_2_text(invert_value, DataType::INT32,
                                   &numeric_text);

  int age = atoi(numeric_text.c_str());
  std::cout << "invert cond: age is " << age << std::endl;

  // invert cond as less than 100
  if (age < 100) {
    return true;
  }

  return false;
}

class OptimizerTest : public testing::Test {
 public:
  // Sets up the test fixture.
  static void SetUpTestSuite() {
    schema = std::make_shared<CollectionSchema>();
    auto &collection_schema = *schema;
    collection_schema.set_name("collection");

    // feature field
    auto column1 = std::make_shared<FieldSchema>();
    auto vector_params = std::make_shared<FlatIndexParams>(MetricType::IP);
    column1->set_name("face_feature");
    column1->set_index_params(vector_params);
    column1->set_dimension(4);
    column1->set_data_type(DataType::VECTOR_FP32);
    collection_schema.add_field(column1);

    // invert field
    auto column2 = std::make_shared<FieldSchema>();
    column2->set_name("age");
    column2->set_data_type(DataType::INT32);
    column2->set_index_params(std::make_shared<InvertIndexParams>(false));
    collection_schema.add_field(column2);
  }

  // Tears down the test fixture.
  static void TearDownTestSuite() {}

 protected:
  inline static CollectionSchema::Ptr schema;
  Profiler::Ptr profiler_{new Profiler};
};


TEST_F(OptimizerTest, Basic) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 200";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);
}

// case 1. invert subroot same as invert cond, do nothing
TEST_F(OptimizerTest, Case1) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 12";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_FALSE(optimized);
}

// case 2.1 invert subroot is not found, all conds are forward cond
TEST_F(OptimizerTest, Case2_1) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 100 and age > 101 or age > 102";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);
}

// case 2.2 invert subroot is not found, some conds are forward cond
// while left invert cond cannot be invert cond any more
TEST_F(OptimizerTest, Case2_2) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 100 or age > 90";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_FALSE(optimized);
}


// case 3.1 subroot is found and be part of invert cond
TEST_F(OptimizerTest, Case3_1) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 100 and age > 101 and age > 10";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);
  ASSERT_TRUE(ret);
}

// case 3.2 subroot is found and be part of invert cond
TEST_F(OptimizerTest, Case3_2) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 10 and age > 11 and age > 100";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);
}

// case 3.3 subroot is found and be part of invert cond
TEST_F(OptimizerTest, Case3_3) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "(age > 10 or age > 11) and age > 100";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);
}

// case 3.4 subroot is found and be part of invert cond, but others also have
// invert
TEST_F(OptimizerTest, Case3_4) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age > 10 and (age > 101 and (age > 10 and age > 10))";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_FALSE(optimized);
}


// case 4, optimize with in expr
TEST_F(OptimizerTest, Case4) {
  SearchQuery query;
  query.output_fields_ = {"*"};
  query.topk_ = 11;
  query.target_.field_name_ = "face_feature";
  query.include_vector_ = false;
  query.filter_ = "age in (10, 20)";

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  QueryInfo::Ptr query_info = ret.value();

  Optimizer::Ptr optimizer =
      std::make_shared<MockInvertCondOptimizer>(schema.get());

  auto segment = std::make_shared<MockSegment>();

  bool optimized = optimizer->optimize(segment.get(), query_info.get());
  // in will not optimized
  ASSERT_FALSE(optimized);

  // in and optimizable, optimize optimizable
  query.filter_ = "age in (10, 20) and age > 100";
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  query_info = ret.value();
  optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_TRUE(optimized);

  // in or optimizable, not optimized
  query.filter_ = "age in (10, 20) or age > 100";
  ret = engine->build_query_info(schema, query, nullptr);
  ASSERT_TRUE(ret.has_value());
  query_info = ret.value();
  optimized = optimizer->optimize(segment.get(), query_info.get());
  ASSERT_FALSE(optimized);
}

class ThresholdInvertCondOptimizer : public InvertCondOptimizer {
 public:
  ThresholdInvertCondOptimizer(CollectionSchema *collection_schema,
                               int32_t keep_invert_below)
      : InvertCondOptimizer(collection_schema),
        keep_invert_below_(keep_invert_below) {}

 protected:
  bool invert_rule(Segment * /*segment*/, QueryRelNode *invert_cond) override {
    if (invert_cond->op() == QueryNodeOp::Q_IN ||
        invert_cond->op() == QueryNodeOp::Q_EQ) {
      return true;
    }
    const std::string encoded = invert_cond->right()->text();
    if (encoded.size() != sizeof(int32_t)) {
      ADD_FAILURE() << "Expected 4-byte encoded int32, got " << encoded.size();
      return true;
    }
    int32_t val = 0;
    std::memcpy(&val, encoded.data(), sizeof(int32_t));
    return val < keep_invert_below_;
  }

 private:
  int32_t keep_invert_below_;
};

// Verify that cloning a single analyzed QueryInfo and optimizing each clone
// with different per-segment selectivity distributions yields the exact same
// per-segment QueryInfo plans as calling build_query_info() per segment.
TEST_F(OptimizerTest, ClonedQueryInfoMatchesPerSegmentFreshBuild) {
  auto local_schema = std::make_shared<CollectionSchema>("clone_opt_test");
  local_schema->add_field(std::make_shared<FieldSchema>(
      "face_feature", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::IP)));
  local_schema->add_field(
      std::make_shared<FieldSchema>("age", DataType::INT32, false,
                                    std::make_shared<InvertIndexParams>(true)));
  local_schema->add_field(
      std::make_shared<FieldSchema>("category", DataType::STRING, false));

  const std::vector<std::string> filters = {
      "age > 50 and age > 150",
      "age > 50 and age > 150 and category = 'books'",
      "age in (10, 20) and age > 150 and category = 'books'",
  };
  // Three simulated segment distributions:
  //   seg 0: threshold 200 -> both conditions stay invert (unchanged)
  //   seg 1: threshold 10  -> all range invert conditions move to forward
  //   seg 2: threshold 100 -> partial split (age > 50 stays invert, age > 150
  //                           moves to forward)
  const std::vector<int32_t> seg_thresholds = {200, 10, 100};

  auto engine = std::make_shared<SQLEngineImpl>(std::make_shared<Profiler>());
  auto segment = std::make_shared<MockSegment>();

  for (const auto &filter : filters) {
    SearchQuery query;
    query.output_fields_ = {"*"};
    query.topk_ = 10;
    query.target_.field_name_ = "face_feature";
    query.include_vector_ = false;
    query.filter_ = filter;

    auto base_ret = engine->build_query_info(local_schema, query, nullptr);
    ASSERT_TRUE(base_ret.has_value()) << filter;
    auto base = base_ret.value();
    const std::string base_snapshot = base->to_string();

    std::vector<QueryInfo::Ptr> cloned_infos;
    cloned_infos.reserve(seg_thresholds.size());
    for (size_t i = 0; i < seg_thresholds.size(); ++i) {
      cloned_infos.push_back(base->clone());
    }

    for (size_t i = 0; i < seg_thresholds.size(); ++i) {
      ThresholdInvertCondOptimizer opt(local_schema.get(), seg_thresholds[i]);
      auto fresh_ret = engine->build_query_info(local_schema, query, nullptr);
      ASSERT_TRUE(fresh_ret.has_value());
      auto fresh = fresh_ret.value();

      const bool cloned_changed =
          opt.optimize(segment.get(), cloned_infos[i].get());
      const bool fresh_changed = opt.optimize(segment.get(), fresh.get());
      EXPECT_EQ(cloned_changed, fresh_changed) << filter << " seg=" << i;
      auto cond_text = [](const QueryNode::Ptr &node) -> std::string {
        return node ? node->text() : std::string("<null>");
      };
      EXPECT_EQ(cond_text(cloned_infos[i]->invert_cond()),
                cond_text(fresh->invert_cond()))
          << filter << " seg=" << i;
      EXPECT_EQ(cond_text(cloned_infos[i]->filter_cond()),
                cond_text(fresh->filter_cond()))
          << filter << " seg=" << i;
      EXPECT_EQ(cloned_infos[i]->all_fetched_schemas(),
                fresh->all_fetched_schemas())
          << filter << " seg=" << i;
      EXPECT_EQ(cloned_infos[i]->get_forward_filter_field_names(),
                fresh->get_forward_filter_field_names())
          << filter << " seg=" << i;
      EXPECT_EQ(cloned_infos[i]->get_all_fetched_scalar_field_names(),
                fresh->get_all_fetched_scalar_field_names())
          << filter << " seg=" << i;
      EXPECT_EQ(cloned_infos[i]->get_selected_scalar_field_names(),
                fresh->get_selected_scalar_field_names())
          << filter << " seg=" << i;
    }

    // The template QueryInfo itself was never mutated.
    EXPECT_EQ(base->to_string(), base_snapshot);
  }
}

}  // namespace zvec::sqlengine
