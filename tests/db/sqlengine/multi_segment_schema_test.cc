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

#include <cmath>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include <gtest/gtest.h>
#include "db/common/file_helper.h"
#include "zvec/db/collection.h"
#include "zvec/db/doc.h"
#include "zvec/db/index_params.h"
#include "zvec/db/options.h"
#include "zvec/db/query.h"
#include "zvec/db/schema.h"
#include "zvec/db/type.h"

namespace zvec::sqlengine {
namespace {

std::string encode_vec(const std::vector<float> &v) {
  return std::string(reinterpret_cast<const char *>(v.data()),
                     v.size() * sizeof(float));
}

Doc make_doc(const std::string &pk, int32_t pid, int64_t data_time,
             const std::string &content, const std::vector<float> &vec) {
  Doc doc;
  doc.set_pk(pk);
  doc.set<int32_t>("pid", pid);
  doc.set<int64_t>("dataTime", data_time);
  doc.set<std::string>("content", content);
  doc.set<std::vector<float>>("vec", vec);
  return doc;
}

class MultiSegmentSchemaTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
    path_ = std::string("./multi_segment_schema_test_") + info->name();
    FileHelper::RemoveDirectory(path_);
  }

  void TearDown() override {
    FileHelper::RemoveDirectory(path_);
  }

  CollectionSchema build_full_schema(uint64_t max_docs_per_segment = 0) {
    CollectionSchema schema("multi_seg_schema_test");
    if (max_docs_per_segment > 0) {
      schema.set_max_doc_count_per_segment(max_docs_per_segment);
    }
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, 4, false,
        std::make_shared<HnswIndexParams>(MetricType::L2)));
    schema.add_field(std::make_shared<FieldSchema>(
        "pid", DataType::INT32, true, std::make_shared<InvertIndexParams>()));
    schema.add_field(
        std::make_shared<FieldSchema>("dataTime", DataType::INT64, true,
                                      std::make_shared<InvertIndexParams>(
                                          /*enable_range_optimization=*/true)));
    schema.add_field(std::make_shared<FieldSchema>(
        "content", DataType::STRING, false,
        std::make_shared<FtsIndexParams>(
            "whitespace", std::vector<std::string>{"lowercase"}, "")));
    return schema;
  }

  Collection::Ptr open_sealed_plus_writing_collection() {
    auto schema = build_full_schema();
    CollectionOptions opts;
    opts.read_only_ = false;
    opts.enable_mmap_ = true;
    auto created = Collection::CreateAndOpen(path_, schema, opts);
    EXPECT_TRUE(created.has_value()) << created.error().c_str();
    if (!created) return nullptr;
    auto col = created.value();

    // Sealed segment: 20 docs with dataTime in [1000, 1019].
    std::vector<Doc> sealed_docs;
    sealed_docs.reserve(20);
    for (int i = 0; i < 20; ++i) {
      float x = static_cast<float>(i + 1);
      sealed_docs.push_back(make_doc("s_" + std::to_string(i), i % 4, 1000 + i,
                                     "alpha common", {x, 0.0f, 0.0f, 0.0f}));
    }
    auto wr1 = col->insert(sealed_docs);
    EXPECT_TRUE(wr1.has_value()) << wr1.error().c_str();
    auto opt_s = col->optimize();
    EXPECT_TRUE(opt_s.ok()) << opt_s.c_str();

    // Active writing segment (unsealed): 10 docs with dataTime in [2000, 2009].
    std::vector<Doc> writing_docs;
    writing_docs.reserve(10);
    for (int i = 0; i < 10; ++i) {
      float x = static_cast<float>(i) + 0.5f;
      writing_docs.push_back(make_doc("w_" + std::to_string(i), i % 4, 2000 + i,
                                      "alpha alpha common",
                                      {x, 0.0f, 0.0f, 0.0f}));
    }
    auto wr2 = col->insert(writing_docs);
    EXPECT_TRUE(wr2.has_value()) << wr2.error().c_str();

    return col;
  }

  std::string path_;
};

// Regression: sealed segment[0] hits ratio >= 0.9 -> single_stage_search=true,
// while active writing segment[1] is unsealed (evaluate_ratio returns 0) ->
// single_stage_search=false. Both must emit identical output schemas.
TEST_F(MultiSegmentSchemaTest, VectorQueryAcrossSealedAndWritingSegments) {
  auto col = open_sealed_plus_writing_collection();
  ASSERT_NE(col, nullptr);

  const std::vector<float> qvec{0.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<std::optional<std::vector<std::string>>> field_configs{
      std::vector<std::string>{"pid"},
      std::vector<std::string>{"pid", "dataTime"},
      std::vector<std::string>{},
      std::nullopt,
  };

  for (const auto &output_fields : field_configs) {
    SearchQuery q;
    q.topk_ = 30;
    q.filter_ = "dataTime >= 1000";
    q.output_fields_ = output_fields;
    q.include_vector_ = true;
    q.include_doc_id_ = true;
    q.target_.field_name_ = "vec";
    q.target_.set_vector(encode_vec(qvec));

    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().c_str();
    const auto &docs = res.value();
    ASSERT_EQ(docs.size(), 30u);

    std::set<std::string> pks;
    for (size_t i = 0; i < docs.size(); ++i) {
      pks.insert(docs[i]->pk());
      if (i > 0) {
        EXPECT_LE(docs[i - 1]->score(), docs[i]->score());
      }
      auto vec = docs[i]->get<std::vector<float>>("vec");
      ASSERT_TRUE(vec.has_value());
      EXPECT_EQ(vec->size(), 4u);
    }
    // Nearest doc is w_0 at x=0.5 (L2^2 = 0.25), second is s_0 at x=1.0 (1.0).
    // Global doc IDs are 0..19 for s_* and 20..29 for w_* (both s_0 and w_0
    // have segment-local row ID 0, catching any LOCAL_ROW_ID mix-up).
    EXPECT_EQ(docs[0]->pk(), "w_0");
    EXPECT_EQ(docs[0]->doc_id(), 20u);
    EXPECT_NEAR(docs[0]->score(), 0.25f, 1e-4f);
    EXPECT_EQ(docs[1]->pk(), "s_0");
    EXPECT_EQ(docs[1]->doc_id(), 0u);
    EXPECT_NEAR(docs[1]->score(), 1.0f, 1e-4f);
    EXPECT_EQ(pks.size(), 30u);
  }
}

// Reproduces the exact workflow: create collection without dataTime, add_column
// with inverted index, seal initial data, then query while writing new rows.
TEST_F(MultiSegmentSchemaTest, VectorQueryAfterAddColumnWithActiveWrites) {
  CollectionSchema schema("add_col_schema");
  schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<HnswIndexParams>(MetricType::L2)));
  schema.add_field(std::make_shared<FieldSchema>(
      "pid", DataType::INT32, true, std::make_shared<InvertIndexParams>()));

  CollectionOptions opts;
  opts.read_only_ = false;
  opts.enable_mmap_ = true;
  auto created = Collection::CreateAndOpen(path_, schema, opts);
  ASSERT_TRUE(created.has_value()) << created.error().c_str();
  auto col = created.value();

  // Dynamically add dataTime with default InvertIndexParams (range opt on).
  auto data_time_field = std::make_shared<FieldSchema>(
      "dataTime", DataType::INT64, true, std::make_shared<InvertIndexParams>());
  ASSERT_TRUE(col->add_column(data_time_field, "").ok());

  std::vector<Doc> batch1;
  for (int i = 0; i < 20; ++i) {
    Doc d;
    d.set_pk("b1_" + std::to_string(i));
    d.set<int32_t>("pid", i);
    d.set<int64_t>("dataTime", 1000 + i);
    d.set<std::vector<float>>("vec",
                              {static_cast<float>(i + 1), 0.0f, 0.0f, 0.0f});
    batch1.push_back(std::move(d));
  }
  ASSERT_TRUE(col->insert(batch1).has_value());
  ASSERT_TRUE(col->optimize().ok());

  // Continue writing into active writing segment without sealing.
  std::vector<Doc> batch2;
  for (int i = 0; i < 10; ++i) {
    Doc d;
    d.set_pk("b2_" + std::to_string(i));
    d.set<int32_t>("pid", 100 + i);
    d.set<int64_t>("dataTime", 2000 + i);
    d.set<std::vector<float>>("vec",
                              {static_cast<float>(i) + 0.5f, 0.0f, 0.0f, 0.0f});
    batch2.push_back(std::move(d));
  }
  ASSERT_TRUE(col->insert(batch2).has_value());

  SearchQuery q;
  q.topk_ = 10;
  q.filter_ = "dataTime >= 1000";
  q.output_fields_ = std::vector<std::string>{"pid"};
  q.target_.field_name_ = "vec";
  q.target_.set_vector(encode_vec({0.0f, 0.0f, 0.0f, 0.0f}));

  auto res = col->query(q);
  ASSERT_TRUE(res.has_value()) << res.error().c_str();
  ASSERT_EQ(res->size(), 10u);
  EXPECT_EQ((*res)[0]->pk(), "b2_0");
  EXPECT_EQ((*res)[0]->get<int32_t>("pid").value(), 100);
  EXPECT_EQ((*res)[1]->pk(), "b1_0");
  EXPECT_EQ((*res)[1]->get<int32_t>("pid").value(), 0);
}

// Reverse optimization order across multiple sealed segments:
//   segment[0] (sealed): dataTime in [100, 119] -> filter >= 119 matches 5% (<
//   0.9) segment[1] (sealed): dataTime in [1000, 1019] -> filter >= 119 matches
//   100% (>= 0.9) segment[2] (writing): dataTime = 2000 -> unsealed (ratio = 0)
// Previously segment[0] had narrower schema than segment[1], causing silent
// column-position shifts in ExecBatch::ToRecordBatch.
TEST_F(MultiSegmentSchemaTest, ReverseSealedSegmentOptimizationOrder) {
  auto schema = build_full_schema();
  CollectionOptions opts;
  opts.read_only_ = false;
  opts.enable_mmap_ = true;
  auto created = Collection::CreateAndOpen(path_, schema, opts);
  ASSERT_TRUE(created.has_value()) << created.error().c_str();
  auto col = created.value();

  // Fill segment[0] (20 docs) and seal it via create_iterator().
  std::vector<Doc> seg0_docs;
  for (int i = 0; i < 20; ++i) {
    seg0_docs.push_back(make_doc("seg0_" + std::to_string(i), i, 100 + i,
                                 "needle",
                                 {static_cast<float>(i + 1), 0, 0, 0}));
  }
  ASSERT_TRUE(col->insert(seg0_docs).has_value());
  {
    auto it = col->create_iterator();
    ASSERT_TRUE(it.has_value()) << it.error().c_str();
  }

  // Fill segment[1] (20 docs) and seal it as a second persisted segment.
  std::vector<Doc> seg1_docs;
  for (int i = 0; i < 20; ++i) {
    seg1_docs.push_back(make_doc("seg1_" + std::to_string(i), 100 + i, 1000 + i,
                                 "needle needle",
                                 {static_cast<float>(i) + 0.25f, 0, 0, 0}));
  }
  ASSERT_TRUE(col->insert(seg1_docs).has_value());
  {
    auto it = col->create_iterator();
    ASSERT_TRUE(it.has_value()) << it.error().c_str();
  }

  // Populate active writing segment[2] (unsealed).
  std::vector<Doc> seg2_docs{
      make_doc("seg2_0", 200, 2000, "needle", {0.1f, 0, 0, 0}),
  };
  ASSERT_TRUE(col->insert(seg2_docs).has_value());

  // 1. Vector query (filter column omitted from output_fields).
  {
    SearchQuery q;
    q.topk_ = 30;
    q.filter_ = "dataTime >= 119";
    q.output_fields_ = std::vector<std::string>{"pid"};
    q.target_.field_name_ = "vec";
    q.target_.set_vector(encode_vec({0.0f, 0.0f, 0.0f, 0.0f}));

    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().c_str();
    // Matches: seg0_19 (1) + seg1_0..19 (20) + seg2_0 (1) = 22.
    ASSERT_EQ(res->size(), 22u);
    EXPECT_EQ((*res)[0]->pk(), "seg2_0");
    EXPECT_NEAR((*res)[0]->score(), 0.01f, 1e-4f);
    EXPECT_EQ((*res)[1]->pk(), "seg1_0");
    EXPECT_NEAR((*res)[1]->score(), 0.0625f, 1e-4f);
    EXPECT_EQ((*res)[1]->get<int32_t>("pid").value(), 100);
  }

  // 2. FTS query (filter column omitted from output_fields).
  {
    SearchQuery q;
    q.topk_ = 30;
    q.filter_ = "dataTime >= 119";
    q.output_fields_ = std::vector<std::string>{"pid"};
    q.target_.field_name_ = "content";
    FtsClause fts;
    fts.query_string_ = "needle";
    q.target_.clause_ = fts;

    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().c_str();
    ASSERT_EQ(res->size(), 22u);
    for (size_t i = 1; i < res->size(); ++i) {
      EXPECT_GE((*res)[i - 1]->score(), (*res)[i]->score());
    }
  }

  // 3. Scalar-only query (mixes invert_scan and forward_scan across segments).
  {
    SearchQuery q;
    q.topk_ = 30;
    q.filter_ = "dataTime >= 119";
    q.output_fields_ = std::vector<std::string>{"pid"};

    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().c_str();
    ASSERT_EQ(res->size(), 22u);
    std::set<std::string> pks;
    for (const auto &doc : *res) {
      pks.insert(doc->pk());
      ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
    }
    EXPECT_TRUE(pks.count("seg0_19"));
    EXPECT_TRUE(pks.count("seg1_0"));
    EXPECT_TRUE(pks.count("seg2_0"));
  }
}

TEST_F(MultiSegmentSchemaTest, FtsQueryAcrossSealedAndWritingSegments) {
  auto col = open_sealed_plus_writing_collection();
  ASSERT_NE(col, nullptr);

  std::unordered_map<std::string, float> expected_x;
  for (int i = 0; i < 20; ++i) {
    expected_x.emplace("s_" + std::to_string(i), i + 1.0f);
  }
  for (int i = 0; i < 10; ++i) {
    expected_x.emplace("w_" + std::to_string(i), i + 0.5f);
  }

  for (bool include_vector : {false, true}) {
    for (const auto &output_fields :
         std::vector<std::optional<std::vector<std::string>>>{
             std::vector<std::string>{"pid"},
             std::vector<std::string>{"pid", "dataTime"},
             std::vector<std::string>{},
             std::nullopt,
         }) {
      SearchQuery q;
      q.topk_ = 30;
      q.filter_ = "dataTime >= 1000";
      q.output_fields_ = output_fields;
      q.include_vector_ = include_vector;
      q.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = "alpha";
      q.target_.clause_ = fts;

      auto res = col->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().c_str();
      auto remaining = expected_x;
      ASSERT_EQ(res->size(), remaining.size());
      for (size_t i = 0; i < res->size(); ++i) {
        if (i > 0) {
          EXPECT_GE((*res)[i - 1]->score(), (*res)[i]->score());
        }
        const auto &doc = (*res)[i];
        auto expected = remaining.find(doc->pk());
        ASSERT_NE(expected, remaining.end()) << doc->pk();
        auto vec = doc->get<std::vector<float>>("vec");
        ASSERT_EQ(vec.has_value(), include_vector) << doc->pk();
        if (include_vector) {
          EXPECT_EQ(*vec, (std::vector<float>{expected->second, 0, 0, 0}))
              << doc->pk();
        }
        remaining.erase(expected);
      }
    }
  }
}

TEST_F(MultiSegmentSchemaTest,
       FtsQueryIncludeVectorSingleSegmentDenseAndSparse) {
  CollectionSchema schema("fts_include_vec_test");
  schema.add_field(std::make_shared<FieldSchema>(
      "content", DataType::STRING, false,
      std::make_shared<FtsIndexParams>(
          "whitespace", std::vector<std::string>{"lowercase"}, "")));
  schema.add_field(std::make_shared<FieldSchema>(
      "vec", DataType::VECTOR_FP32, 4, false,
      std::make_shared<FlatIndexParams>(MetricType::L2)));
  schema.add_field(std::make_shared<FieldSchema>(
      "sparse", DataType::SPARSE_VECTOR_FP32, 0, false,
      std::make_shared<FlatIndexParams>(MetricType::IP)));

  CollectionOptions opts;
  opts.read_only_ = false;
  opts.enable_mmap_ = true;
  auto created = Collection::CreateAndOpen(path_, schema, opts);
  ASSERT_TRUE(created.has_value()) << created.error().c_str();
  auto col = created.value();

  std::vector<Doc> docs;
  {
    Doc d0;
    d0.set_pk("d0");
    d0.set<std::string>("content", "hello world");
    d0.set<std::vector<float>>("vec", {1.5f, 2.5f, 3.5f, 4.5f});
    d0.set("sparse", std::make_pair(std::vector<uint32_t>{1, 7},
                                    std::vector<float>{0.25f, 0.75f}));
    docs.push_back(std::move(d0));

    Doc d1;
    d1.set_pk("d1");
    d1.set<std::string>("content", "hello hello");
    d1.set<std::vector<float>>("vec", {5.0f, 6.0f, 7.0f, 8.0f});
    d1.set("sparse",
           std::make_pair(std::vector<uint32_t>{}, std::vector<float>{}));
    docs.push_back(std::move(d1));
  }
  auto inserted = col->insert(docs);
  ASSERT_TRUE(inserted.has_value()) << inserted.error().c_str();
  for (const auto &status : *inserted) {
    ASSERT_TRUE(status.ok()) << status.c_str();
  }

  SearchQuery q;
  q.topk_ = 10;
  q.include_vector_ = true;
  q.target_.field_name_ = "content";
  FtsClause fts;
  fts.query_string_ = "hello";
  q.target_.clause_ = fts;

  auto res = col->query(q);
  ASSERT_TRUE(res.has_value()) << res.error().c_str();
  ASSERT_EQ(res->size(), 2u);
  EXPECT_EQ((*res)[0]->pk(), "d1");
  EXPECT_EQ((*res)[0]->get<std::vector<float>>("vec").value(),
            (std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f}));
  auto empty_sparse =
      (*res)[0]->get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
          "sparse");
  ASSERT_TRUE(empty_sparse.has_value());
  EXPECT_TRUE(empty_sparse->first.empty());
  EXPECT_TRUE(empty_sparse->second.empty());
  EXPECT_FALSE((*res)[0]->is_null("sparse"));

  EXPECT_EQ((*res)[1]->pk(), "d0");
  EXPECT_EQ((*res)[1]->get<std::vector<float>>("vec").value(),
            (std::vector<float>{1.5f, 2.5f, 3.5f, 4.5f}));
  auto sp =
      (*res)[1]->get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
          "sparse");
  ASSERT_TRUE(sp.has_value());
  EXPECT_EQ(sp->first, (std::vector<uint32_t>{1, 7}));
  EXPECT_EQ(sp->second, (std::vector<float>{0.25f, 0.75f}));
}

TEST_F(MultiSegmentSchemaTest, ScalarOnlyQueryAcrossSealedAndWritingSegments) {
  auto col = open_sealed_plus_writing_collection();
  ASSERT_NE(col, nullptr);

  // Check global document IDs with the filter column selected or omitted, and
  // with vector output enabled or disabled.
  for (bool include_vector : {false, true}) {
    for (const auto &output_fields :
         std::vector<std::optional<std::vector<std::string>>>{
             std::vector<std::string>{"pid"},
             std::vector<std::string>{"pid", "dataTime"},
             std::vector<std::string>{},
             std::nullopt,
         }) {
      SearchQuery q;
      q.topk_ = 30;
      q.filter_ = "dataTime >= 1000";
      q.output_fields_ = output_fields;
      q.include_vector_ = include_vector;
      q.include_doc_id_ = true;

      auto res = col->query(q);
      ASSERT_TRUE(res.has_value()) << res.error().c_str();
      ASSERT_EQ(res->size(), 30u);

      std::unordered_map<std::string, uint64_t> pk_to_doc_id;
      for (const auto &doc : *res) {
        pk_to_doc_id[doc->pk()] = doc->doc_id();
        if (include_vector) {
          auto vec = doc->get<std::vector<float>>("vec");
          ASSERT_TRUE(vec.has_value());
          EXPECT_EQ(vec->size(), 4u);
        }
      }
      EXPECT_EQ(pk_to_doc_id.size(), 30u);
      // s_0 and w_0 both have segment-local row ID 0; assert their global
      // document IDs (0 and 20) to verify GLOBAL_DOC_ID was projected intact.
      ASSERT_EQ(pk_to_doc_id.count("s_0"), 1u);
      ASSERT_EQ(pk_to_doc_id.count("w_0"), 1u);
      EXPECT_EQ(pk_to_doc_id["s_0"], 0u);
      EXPECT_EQ(pk_to_doc_id["w_0"], 20u);
      for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(pk_to_doc_id["s_" + std::to_string(i)],
                  static_cast<uint64_t>(i));
      }
      for (int i = 0; i < 10; ++i) {
        EXPECT_EQ(pk_to_doc_id["w_" + std::to_string(i)],
                  static_cast<uint64_t>(20 + i));
      }
    }
  }
}

TEST_F(MultiSegmentSchemaTest,
       GroupByVectorQueryAcrossSealedAndWritingSegments) {
  auto col = open_sealed_plus_writing_collection();
  ASSERT_NE(col, nullptr);

  GroupByVectorQuery q;
  q.filter_ = "dataTime >= 1000";
  q.output_fields_ = std::vector<std::string>{"pid"};
  q.group_by_field_name_ = "pid";
  q.group_count_ = 4;
  q.topk_per_group_ = 2;
  q.target_.field_name_ = "vec";
  q.target_.set_vector(encode_vec({0.0f, 0.0f, 0.0f, 0.0f}));

  auto res = col->group_by_query(q);
  ASSERT_TRUE(res.has_value()) << res.error().c_str();
  ASSERT_EQ(res->size(), 4u);
  for (const auto &group : *res) {
    ASSERT_EQ(group.docs_.size(), 2u);
    EXPECT_LE(group.docs_[0].score(), group.docs_[1].score());
  }
}

TEST_F(MultiSegmentSchemaTest, ScalarNoFilterWithPartialDeletes) {
  auto col = open_sealed_plus_writing_collection();
  ASSERT_NE(col, nullptr);

  // Uniform no-filter scalar query (zero deletes -> no LOCAL_ROW_ID scanned).
  {
    SearchQuery q;
    q.topk_ = 30;
    q.output_fields_ = std::vector<std::string>{"pid"};
    auto res = col->query(q);
    ASSERT_TRUE(res.has_value()) << res.error().c_str();
    ASSERT_EQ(res->size(), 30u);
  }

  // Delete one doc in the sealed segment while leaving the writing segment
  // untouched, then re-run a no-filter scalar query.
  auto del_res = col->delete_({"s_0"});
  ASSERT_TRUE(del_res.has_value()) << del_res.error().c_str();

  SearchQuery q;
  q.topk_ = 30;
  q.output_fields_ = std::vector<std::string>{"pid"};
  auto res = col->query(q);
  ASSERT_TRUE(res.has_value()) << res.error().c_str();
  ASSERT_EQ(res->size(), 29u);
  for (const auto &doc : *res) {
    EXPECT_NE(doc->pk(), "s_0");
    ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
  }
}

// Regression: duplicate output fields (both explicit duplicates and '*'
// combined with an already-expanded field) must be deduplicated in the
// analyzer so scalar scans, FTS queries, and vector queries with high-match
// range filters all resolve columns cleanly on single and multiple segments.
TEST_F(MultiSegmentSchemaTest, DuplicateOutputFieldsAfterAsteriskExpansion) {
  auto run_queries = [](const Collection::Ptr &col, size_t expected_count) {
    const std::vector<std::vector<std::string>> dup_selections{
        {"pid", "pid"},
        {"*", "pid"},
        {"pid", "*"},
    };
    const std::vector<float> qvec{0.0f, 0.0f, 0.0f, 0.0f};

    for (const auto &fields : dup_selections) {
      // 1. Scalar scan without filter.
      {
        SearchQuery q;
        q.topk_ = 50;
        q.output_fields_ = fields;
        auto res = col->query(q);
        ASSERT_TRUE(res.has_value()) << res.error().c_str();
        ASSERT_EQ(res->size(), expected_count);
        for (const auto &doc : *res) {
          ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
        }
      }
      // 2. Scalar scan with high-match range filter.
      {
        SearchQuery q;
        q.topk_ = 50;
        q.filter_ = "dataTime >= 1000";
        q.output_fields_ = fields;
        auto res = col->query(q);
        ASSERT_TRUE(res.has_value()) << res.error().c_str();
        ASSERT_EQ(res->size(), expected_count);
        for (const auto &doc : *res) {
          ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
        }
      }
      // 3. FTS query with high-match range filter.
      {
        SearchQuery q;
        q.topk_ = 50;
        q.filter_ = "dataTime >= 1000";
        q.output_fields_ = fields;
        q.target_.field_name_ = "content";
        FtsClause fts;
        fts.query_string_ = "alpha";
        q.target_.clause_ = fts;
        auto res = col->query(q);
        ASSERT_TRUE(res.has_value()) << res.error().c_str();
        ASSERT_EQ(res->size(), expected_count);
        for (const auto &doc : *res) {
          ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
        }
      }
      // 4. Vector query with high-match range filter (triggers single-stage).
      {
        SearchQuery q;
        q.topk_ = 50;
        q.filter_ = "dataTime >= 1000";
        q.output_fields_ = fields;
        q.target_.field_name_ = "vec";
        q.target_.set_vector(encode_vec(qvec));
        auto res = col->query(q);
        ASSERT_TRUE(res.has_value()) << res.error().c_str();
        ASSERT_EQ(res->size(), expected_count);
        for (const auto &doc : *res) {
          ASSERT_TRUE(doc->get<int32_t>("pid").has_value());
        }
      }
    }
  };

  // Single sealed segment.
  {
    auto schema = build_full_schema();
    CollectionOptions opts;
    opts.read_only_ = false;
    opts.enable_mmap_ = true;
    std::string single_path = path_ + "_single";
    FileHelper::RemoveDirectory(single_path);
    auto created = Collection::CreateAndOpen(single_path, schema, opts);
    ASSERT_TRUE(created.has_value()) << created.error().c_str();
    auto col = created.value();

    std::vector<Doc> docs;
    for (int i = 0; i < 20; ++i) {
      docs.push_back(make_doc("s_" + std::to_string(i), i % 4, 1000 + i,
                              "alpha common",
                              {static_cast<float>(i + 1), 0.0f, 0.0f, 0.0f}));
    }
    ASSERT_TRUE(col->insert(docs).has_value());
    ASSERT_TRUE(col->optimize().ok());
    run_queries(col, 20u);
    col->close();
    FileHelper::RemoveDirectory(single_path);
  }

  // Multi-segment (sealed + writing).
  {
    auto col = open_sealed_plus_writing_collection();
    ASSERT_NE(col, nullptr);
    run_queries(col, 30u);
  }
}

}  // namespace
}  // namespace zvec::sqlengine
