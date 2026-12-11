// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
#include <arrow/api.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include "db/common/file_helper.h"
#include "db/sqlengine/planner/rank_batch.h"
#include "db/sqlengine/planner/topk_merge_node.h"
#include "zvec/db/collection.h"
#include "zvec/db/index_params.h"
#include "mock_segment.h"

namespace zvec::sqlengine {
namespace {

std::string EncodeDense(const std::vector<float> &values) {
  std::string raw(values.size() * sizeof(float), '\0');
  std::memcpy(raw.data(), values.data(), raw.size());
  return raw;
}

std::pair<std::string, std::string> EncodeSparse(
    const std::vector<uint32_t> &indices, const std::vector<float> &values) {
  std::string raw_indices(indices.size() * sizeof(uint32_t), '\0');
  std::string raw_values(values.size() * sizeof(float), '\0');
  std::memcpy(raw_indices.data(), indices.data(), raw_indices.size());
  std::memcpy(raw_values.data(), values.data(), raw_values.size());
  return {std::move(raw_indices), std::move(raw_values)};
}

int EnsureMemoryPoolInitialized() {
  static const int pool_initialized =
      ailego::MemoryLimitPool::get_instance().init(2UL << 30);
  return pool_initialized;
}

TEST(TopKMergeMaterializationTest, FtsGroupedAndInterleavedRanksMatchMmap) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "fts_merge_materialization_test_collection";
  std::vector<std::vector<Doc::Ptr>> expected;
  for (const bool mmap : {true, false}) {
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("fts_merge_order");
    schema->set_max_doc_count_per_segment(1000);
    for (const auto &field : {"tied", "content"})
      ASSERT_TRUE(schema
                      ->add_field(std::make_shared<FieldSchema>(
                          field, DataType::STRING, false,
                          std::make_shared<FtsIndexParams>()))
                      .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    const std::string content[] = {"needle needle needle",
                                   "needle hay hay hay hay hay hay hay hay",
                                   "needle needle", "hay"};
    for (int batch = 0; batch < 2; ++batch) {
      std::vector<Doc> docs;
      // A persisted segment requires at least 1000 rows; only four match.
      for (int row = 0; row < 1000; ++row) {
        const int key = batch * 1000 + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<std::string>("tied", row < 4 ? "same" : "other");
        doc.set<std::string>("content", row < 4 ? content[row] : "hay");
        if (key % 3)
          doc.set<std::string>("payload", "payload" + std::to_string(key));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();
    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);
    for (size_t test = 0; test < 3; ++test) {
      SearchQuery query;
      query.target_.field_name_ = test == 2 ? "content" : "tied";
      FtsClause fts;
      fts.query_string_ = test == 2 ? "needle" : "same";
      query.target_.clause_ = fts;
      query.topk_ = test == 1 ? 1 : 8;
      query.include_vector_ = false;
      query.output_fields_ = std::vector<std::string>{"payload"};
      auto result = collection->query(query);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), test == 1 ? 1u : test == 2 ? 6u : 8u);
      size_t switches = 0;
      for (size_t row = 0; row < result->size(); ++row) {
        const auto &doc = (*result)[row];
        const int key = std::stoi(doc->pk());
        const int seg_row = key % 1000;
        EXPECT_LT(seg_row, test == 2 ? 3 : 4);
        if (key % 3) {
          EXPECT_EQ(doc->get<std::string>("payload"),
                    "payload" + std::to_string(key));
        } else {
          EXPECT_FALSE(doc->has("payload"));
        }
        if (row > 0) {
          EXPECT_GE((*result)[row - 1]->score(), doc->score());
          switches += std::stoi((*result)[row - 1]->pk()) / 1000 != key / 1000;
        }
      }
      if (test == 0) {
        EXPECT_EQ(switches, 1u);
      }
      if (test == 2) {
        EXPECT_GT(switches, 1u);
      }
      if (mmap) {
        expected.push_back(std::move(*result));
      } else {
        // Equal scores do not define a cross-backend row order. For topk=1,
        // any of the full tied result set is a valid winner at the boundary.
        const auto &candidates = expected[test == 1 ? 0 : test];
        std::unordered_set<std::string> seen;
        for (size_t row = 0; row < result->size(); ++row) {
          const auto &actual = (*result)[row];
          EXPECT_TRUE(seen.insert(actual->pk()).second);
          EXPECT_FLOAT_EQ(actual->score(), expected[test][row]->score());
          const auto reference = std::find_if(
              candidates.begin(), candidates.end(),
              [&](const Doc::Ptr &doc) { return doc->pk() == actual->pk(); });
          ASSERT_NE(reference, candidates.end()) << actual->pk();
          EXPECT_FLOAT_EQ(actual->score(), (*reference)->score());
          EXPECT_EQ(actual->get<std::string>("payload"),
                    (*reference)->get<std::string>("payload"));
        }
      }
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  expected.clear();
  FileHelper::RemoveDirectory(path);
}

TEST(TopKMergeMaterializationTest, VectorInterleavedDenseAndSparseMatchMmap) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "vector_merge_materialization_test_collection";

  static constexpr int kSegments = 3;
  static constexpr int kRowsPerSeg = 1000;

  // Expected vector payloads keyed by pk so we verify every returned vector
  // stays paired with its exact primary key and score.
  auto make_ip_vec = [](int seg, int row) -> std::vector<float> {
    const int key = seg * kRowsPerSeg + row;
    // Dim 0 produces interleaved IP scores across segments:
    // rank = row * 3 + seg -> score = 10000 - rank.
    // Dim 1 produces non-monotonic grouped IP scores across segments
    // (seg 2, then seg 0, then seg 1: 2,2,2,2,0,0,0,0,1,1,1,1).
    // Dims 2..3 uniquely identify (seg, row).
    const float interleaved_score =
        10000.0f - static_cast<float>(row * kSegments + seg);
    const int seg_group_rank = seg == 2 ? 3 : (seg == 0 ? 2 : 1);
    const float grouped_score =
        row < 4 ? static_cast<float>(seg_group_rank * 10000 - row)
                : static_cast<float>(1000 - row);
    return {interleaved_score, grouped_score, static_cast<float>(key),
            static_cast<float>(seg * 17 + row % 13) + 0.25f};
  };

  auto make_l2_vec = [](int seg, int row) -> std::vector<float> {
    // Query is {0, 0, 0, 0}. Squared L2 distance is strictly increasing by
    // (row * 3 + seg), interleaving winners across segments 0, 1, 2, 0, 1, 2...
    const float dist_base = static_cast<float>(row * kSegments + seg + 1);
    return {dist_base, static_cast<float>(seg) * 0.1f,
            static_cast<float>(row) * 0.01f, 0.5f};
  };

  auto make_sparse_vec =
      [](int seg,
         int row) -> std::pair<std::vector<uint32_t>, std::vector<float>> {
    const uint32_t key = static_cast<uint32_t>(seg * kRowsPerSeg + row);
    // Index 0 carries the interleaved IP score; index (10 + key) uniquely
    // identifies the document.
    const float score = 10000.0f - static_cast<float>(row * kSegments + seg);
    return {{0u, 10u + key}, {score, static_cast<float>(key + 1) * 0.5f}};
  };

  struct QueryCase {
    std::string name;
    SearchQuery query;
    bool expect_interleaved;
    bool descending;
    std::string vector_field;
    bool is_sparse;
  };

  std::vector<QueryCase> cases;
  auto add_dense_case = [&](const std::string &name, const std::string &field,
                            const std::vector<float> &qvec, bool include_vector,
                            bool expect_interleaved, bool descending,
                            const std::string &filter = "") {
    SearchQuery q;
    q.target_.field_name_ = field;
    q.target_.set_vector(EncodeDense(qvec));
    q.topk_ = 12;
    q.filter_ = filter;
    q.include_vector_ = include_vector;
    q.output_fields_ = std::vector<std::string>{"payload"};
    cases.push_back(
        {name, std::move(q), expect_interleaved, descending, field, false});
  };

  add_dense_case("ip_interleaved_no_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 false, true, true);
  add_dense_case("ip_interleaved_with_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 true, true, true);
  add_dense_case("ip_grouped_with_vec", "vec_ip", {0.0f, 1.0f, 0.0f, 0.0f},
                 true, false, true);
  add_dense_case("l2_interleaved_no_vec", "vec_l2", {0.0f, 0.0f, 0.0f, 0.0f},
                 false, true, false);
  add_dense_case("l2_interleaved_with_vec", "vec_l2", {0.0f, 0.0f, 0.0f, 0.0f},
                 true, true, false);
  add_dense_case("ip_filtered_with_vec", "vec_ip", {1.0f, 0.0f, 0.0f, 0.0f},
                 true, true, true, "tag >= 5");

  for (bool include_vector : {false, true}) {
    SearchQuery q;
    q.target_.field_name_ = "vec_sparse";
    auto [idx_raw, val_raw] = EncodeSparse({0u}, {1.0f});
    q.target_.set_sparse_vector(std::move(idx_raw), std::move(val_raw));
    q.topk_ = 12;
    q.include_vector_ = include_vector;
    q.output_fields_ = std::vector<std::string>{"payload"};
    cases.push_back({include_vector ? "sparse_interleaved_with_vec"
                                    : "sparse_interleaved_no_vec",
                     std::move(q), true, true, "vec_sparse", true});
  }

  std::vector<std::vector<Doc::Ptr>> expected;
  std::vector<GroupResult> expected_group_by;

  for (const bool mmap : {true, false}) {
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("vector_merge_order");
    schema->set_max_doc_count_per_segment(kRowsPerSeg);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "tag", DataType::INT64, false,
                        std::make_shared<InvertIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "grp", DataType::STRING, false))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec_ip", DataType::VECTOR_FP32, uint32_t{4}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::IP, QuantizeType::UNDEFINED)))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "vec_l2", DataType::VECTOR_FP32, uint32_t{4}, false,
                        std::make_shared<FlatIndexParams>(
                            MetricType::L2, QuantizeType::UNDEFINED)))
                    .ok());
    ASSERT_TRUE(
        schema
            ->add_field(std::make_shared<FieldSchema>(
                "vec_sparse", DataType::SPARSE_VECTOR_FP32, uint32_t{0}, false,
                std::make_shared<FlatIndexParams>(MetricType::IP,
                                                  QuantizeType::UNDEFINED)))
            .ok());

    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    for (int seg = 0; seg < kSegments; ++seg) {
      std::vector<Doc> docs;
      docs.reserve(kRowsPerSeg);
      for (int row = 0; row < kRowsPerSeg; ++row) {
        const int key = seg * kRowsPerSeg + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<int64_t>("tag", row);
        doc.set<std::string>("grp", "g" + std::to_string(key % 3));
        if (key % 4 != 0) {
          doc.set<std::string>("payload", "payload_" + std::to_string(key));
        }
        doc.set<std::vector<float>>("vec_ip", make_ip_vec(seg, row));
        doc.set<std::vector<float>>("vec_l2", make_l2_vec(seg, row));
        doc.set<std::pair<std::vector<uint32_t>, std::vector<float>>>(
            "vec_sparse", make_sparse_vec(seg, row));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);

    for (size_t idx = 0; idx < cases.size(); ++idx) {
      const auto &tc = cases[idx];
      SCOPED_TRACE(tc.name + (mmap ? "_mmap" : "_buffered"));
      auto result = collection->query(tc.query);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), static_cast<size_t>(tc.query.topk_));

      size_t switches = 0;
      for (size_t i = 0; i < result->size(); ++i) {
        const auto &doc = (*result)[i];
        const int key = std::stoi(doc->pk());
        const int seg = key / kRowsPerSeg;
        const int row = key % kRowsPerSeg;
        if (i > 0) {
          if (tc.descending) {
            EXPECT_GE((*result)[i - 1]->score(), doc->score());
          } else {
            EXPECT_LE((*result)[i - 1]->score(), doc->score());
          }
          switches += std::stoi((*result)[i - 1]->pk()) / kRowsPerSeg != seg;
        }
        EXPECT_FALSE(doc->has("tag"));
        if (key % 4 != 0) {
          EXPECT_EQ(doc->get<std::string>("payload"),
                    "payload_" + std::to_string(key));
        } else {
          EXPECT_FALSE(doc->has("payload"));
        }
        if (tc.query.include_vector_) {
          auto ip = doc->get<std::vector<float>>("vec_ip");
          ASSERT_TRUE(ip.has_value());
          EXPECT_EQ(*ip, make_ip_vec(seg, row));
          auto l2 = doc->get<std::vector<float>>("vec_l2");
          ASSERT_TRUE(l2.has_value());
          EXPECT_EQ(*l2, make_l2_vec(seg, row));
          auto sp =
              doc->get<std::pair<std::vector<uint32_t>, std::vector<float>>>(
                  "vec_sparse");
          ASSERT_TRUE(sp.has_value());
          EXPECT_EQ(*sp, make_sparse_vec(seg, row));
        } else {
          EXPECT_FALSE(doc->has("vec_ip"));
          EXPECT_FALSE(doc->has("vec_l2"));
          EXPECT_FALSE(doc->has("vec_sparse"));
        }
      }
      if (tc.expect_interleaved) {
        EXPECT_GT(switches, 2u);
      } else {
        EXPECT_EQ(switches, 2u);
        const std::vector<int> expected_segs = {2, 2, 2, 2, 0, 0,
                                                0, 0, 1, 1, 1, 1};
        for (size_t i = 0; i < result->size(); ++i) {
          EXPECT_EQ(std::stoi((*result)[i]->pk()) / kRowsPerSeg,
                    expected_segs[i]);
        }
      }

      if (mmap) {
        expected.push_back(std::move(*result));
      } else {
        ASSERT_EQ(result->size(), expected[idx].size());
        for (size_t i = 0; i < result->size(); ++i) {
          EXPECT_EQ((*result)[i]->pk(), expected[idx][i]->pk());
          EXPECT_FLOAT_EQ((*result)[i]->score(), expected[idx][i]->score());
          EXPECT_EQ((*result)[i]->get<std::string>("payload"),
                    expected[idx][i]->get<std::string>("payload"));
        }
      }
    }

    // Verify GROUP BY remains on its existing path and matches mmap.
    GroupByVectorQuery gq;
    gq.target_.field_name_ = "vec_ip";
    gq.target_.set_vector(EncodeDense({1.0f, 0.0f, 0.0f, 0.0f}));
    gq.group_by_field_name_ = "grp";
    gq.group_count_ = 3;
    gq.topk_per_group_ = 2;
    gq.include_vector_ = true;
    gq.output_fields_ = std::vector<std::string>{"payload"};
    auto group_res = collection->group_by_query(gq);
    ASSERT_TRUE(group_res) << group_res.error().message();
    ASSERT_EQ(group_res->size(), 3u);
    if (mmap) {
      expected_group_by = std::move(*group_res);
    } else {
      ASSERT_EQ(group_res->size(), expected_group_by.size());
      for (size_t g = 0; g < group_res->size(); ++g) {
        EXPECT_EQ((*group_res)[g].group_by_value_,
                  expected_group_by[g].group_by_value_);
        ASSERT_EQ((*group_res)[g].docs_.size(),
                  expected_group_by[g].docs_.size());
        for (size_t d = 0; d < (*group_res)[g].docs_.size(); ++d) {
          EXPECT_EQ((*group_res)[g].docs_[d].pk(),
                    expected_group_by[g].docs_[d].pk());
          EXPECT_FLOAT_EQ((*group_res)[g].docs_[d].score(),
                          expected_group_by[g].docs_[d].score());
        }
      }
    }

    // Verify GROUP BY handles duplicate output_fields across both normal and
    // single-stage (invert->forward rewrite, hitting PlanInfo::project) paths.
    for (const std::string &filter :
         {std::string(""), std::string("tag >= 0")}) {
      for (const std::vector<std::string> &fields :
           {std::vector<std::string>{"payload", "payload"},
            std::vector<std::string>{"*", "payload"}}) {
        GroupByVectorQuery dup_gq;
        dup_gq.target_.field_name_ = "vec_ip";
        dup_gq.target_.set_vector(EncodeDense({1.0f, 0.0f, 0.0f, 0.0f}));
        dup_gq.group_by_field_name_ = "grp";
        dup_gq.group_count_ = 3;
        dup_gq.topk_per_group_ = 2;
        dup_gq.filter_ = filter;
        dup_gq.include_vector_ = true;
        dup_gq.output_fields_ = fields;
        auto dup_res = collection->group_by_query(dup_gq);
        ASSERT_TRUE(dup_res) << dup_res.error().message();
        ASSERT_EQ(dup_res->size(), 3u);
        for (const auto &group : *dup_res) {
          ASSERT_EQ(group.docs_.size(), 2u);
          for (const auto &doc : group.docs_) {
            const int key = std::stoi(doc.pk());
            if (key % 4 != 0) {
              EXPECT_EQ(doc.get<std::string>("payload"),
                        "payload_" + std::to_string(key));
            } else {
              EXPECT_FALSE(doc.has("payload"));
            }
          }
        }
      }
    }

    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  expected.clear();
  expected_group_by.clear();
  FileHelper::RemoveDirectory(path);
}

TEST(TopKMergeMaterializationTest, CreateReturnsErrorOnEmptySegments) {
  auto result = TopKMergeNode::Create({}, {}, nullptr, true, nullptr);
  ASSERT_FALSE(result.has_value());
  EXPECT_EQ(result.error().code(), StatusCode::INTERNAL_ERROR);
}

TEST(TopKMergeMaterializationTest, CandidatesHeapOrderAndCompactLayout) {
  static_assert(sizeof(RankedDoc) <= 24);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  TopKCandidates desc(3, true);
  desc.offer({0, 0, 10, 1.0f});
  desc.offer({1, 0, 11, 2.0f});
  desc.offer({2, 0, 12, 2.0f});
  desc.offer({0, 1, 13, nan});
  desc.offer({1, 1, 14, 3.0f});
  desc.finish();
  ASSERT_EQ(desc.rows().size(), 3u);
  EXPECT_EQ(desc.rows()[0].row, 14);
  // Tie on score 2.0 breaks by higher segment index first.
  EXPECT_EQ(desc.rows()[1].segment, 2u);
  EXPECT_EQ(desc.rows()[2].segment, 1u);

  TopKCandidates asc(3, false);
  asc.offer({0, 0, 20, nan});
  asc.offer({0, 1, 21, 5.0f});
  asc.offer({1, 0, 22, 1.0f});
  asc.offer({2, 0, 23, 3.0f});
  asc.finish();
  ASSERT_EQ(asc.rows().size(), 3u);
  EXPECT_EQ(asc.rows()[0].row, 22);
  EXPECT_EQ(asc.rows()[1].row, 23);
  EXPECT_EQ(asc.rows()[2].row, 21);
}

TEST(TopKMergeMaterializationTest, CandidatesHeapGrowsOnDemandForHugeLimit) {
  TopKCandidates zero(0, true);
  zero.offer({0, 0, 1, 1.0f});
  zero.finish();
  EXPECT_TRUE(zero.rows().empty());
  EXPECT_EQ(zero.rows().capacity(), 0u);

  TopKCandidates huge_empty(5000003u, true);
  huge_empty.finish();
  EXPECT_TRUE(huge_empty.rows().empty());
  EXPECT_EQ(huge_empty.rows().capacity(), 0u);

  TopKCandidates huge(static_cast<size_t>(std::numeric_limits<int32_t>::max()),
                      true);
  EXPECT_EQ(huge.rows().capacity(), 0u);
  huge.offer({0, 0, 10, 1.5f});
  huge.offer({1, 0, 20, 2.5f});
  huge.finish();
  ASSERT_EQ(huge.rows().size(), 2u);
  EXPECT_LE(huge.rows().capacity(), 16u);
  EXPECT_EQ(huge.rows()[0].row, 20);
  EXPECT_EQ(huge.rows()[1].row, 10);

  // Growing up to a bounded limit must cap both size and capacity at limit.
  TopKCandidates bounded(100, true);
  EXPECT_EQ(bounded.rows().capacity(), 0u);
  for (int i = 0; i < 250; ++i) {
    bounded.offer({static_cast<size_t>(i % 3), static_cast<uint64_t>(i), i,
                   static_cast<float>(i)});
  }
  bounded.finish();
  ASSERT_EQ(bounded.rows().size(), 100u);
  EXPECT_LE(bounded.rows().capacity(), 100u);
  EXPECT_EQ(bounded.rows().front().row, 249);
  EXPECT_EQ(bounded.rows().back().row, 150);
}

TEST(TopKMergeMaterializationTest,
     FtsDuplicateOutputFieldsAndHugeMultiQueryCandidates) {
  ASSERT_EQ(0, EnsureMemoryPoolInitialized());
  const std::string path = "fts_dup_fields_and_huge_candidates_collection";
  for (const bool mmap : {true, false}) {
    SCOPED_TRACE(mmap ? "mmap" : "buffered");
    FileHelper::RemoveDirectory(path);
    auto schema = std::make_shared<CollectionSchema>("fts_dup_and_huge");
    schema->set_max_doc_count_per_segment(1000);
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "content", DataType::STRING, false,
                        std::make_shared<FtsIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    ->add_field(std::make_shared<FieldSchema>(
                        "payload", DataType::STRING, true))
                    .ok());
    auto created = Collection::CreateAndOpen(path, *schema,
                                             CollectionOptions{false, mmap});
    ASSERT_TRUE(created) << created.error().message();
    auto collection = std::move(*created);
    for (int seg = 0; seg < 2; ++seg) {
      std::vector<Doc> docs;
      docs.reserve(1000);
      for (int row = 0; row < 1000; ++row) {
        const int key = seg * 1000 + row;
        Doc doc;
        doc.set_pk(std::to_string(key));
        doc.set<std::string>("content",
                             row == 0 ? "raretoken needle" : "common hay");
        doc.set<std::string>("payload", "payload_" + std::to_string(key));
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(collection->insert(docs));
      ASSERT_TRUE(collection->flush().ok());
    }
    ASSERT_TRUE(collection->close().ok());
    collection.reset();

    auto opened = Collection::Open(path, CollectionOptions{true, mmap});
    ASSERT_TRUE(opened) << opened.error().message();
    collection = std::move(*opened);

    // Repeated scalar output fields (explicit duplicate and "*" + explicit)
    // must match the deduplicated query on pk, score, and field values for both
    // single-segment and multi-segment collections.
    auto run_fts = [&](const std::vector<std::string> &fields) {
      SearchQuery query;
      query.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = "raretoken";
      query.target_.clause_ = fts;
      query.topk_ = 4;
      query.output_fields_ = fields;
      return collection->query(query);
    };
    auto baseline = run_fts({"payload"});
    ASSERT_TRUE(baseline) << baseline.error().message();
    ASSERT_EQ(baseline->size(), 2u);
    for (const std::vector<std::string> &fields :
         {std::vector<std::string>{"payload", "payload"},
          std::vector<std::string>{"*", "payload"}}) {
      auto result = run_fts(fields);
      ASSERT_TRUE(result) << result.error().message();
      ASSERT_EQ(result->size(), baseline->size());
      std::unordered_set<std::string> pks;
      for (size_t i = 0; i < result->size(); ++i) {
        const auto &doc = (*result)[i];
        pks.insert(doc->pk());
        EXPECT_EQ(doc->pk(), (*baseline)[i]->pk());
        EXPECT_FLOAT_EQ(doc->score(), (*baseline)[i]->score());
        EXPECT_EQ(doc->get<std::string>("payload"), "payload_" + doc->pk());
      }
      EXPECT_TRUE(pks.count("0") && pks.count("1000"));
    }

    // MultiQuery with unchecked huge sub-query num_candidates_ and only 2 hits.
    MultiQuery mq;
    mq.topk = 2;
    mq.output_fields = std::vector<std::string>{"payload", "payload"};
    for (const char *term : {"raretoken", "needle"}) {
      SubQuery sub;
      sub.target_.field_name_ = "content";
      FtsClause fts;
      fts.query_string_ = term;
      sub.target_.clause_ = fts;
      sub.num_candidates_ = std::numeric_limits<int32_t>::max();
      mq.queries.push_back(std::move(sub));
    }
    auto mq_result = collection->query(mq);
    ASSERT_TRUE(mq_result) << mq_result.error().message();
    ASSERT_EQ(mq_result->size(), 2u);
    std::unordered_set<std::string> mq_pks;
    for (const auto &doc : *mq_result) {
      mq_pks.insert(doc->pk());
      EXPECT_EQ(doc->get<std::string>("payload"), "payload_" + doc->pk());
    }
    EXPECT_TRUE(mq_pks.count("0") && mq_pks.count("1000"));

    ASSERT_TRUE(collection->close().ok());
    collection.reset();
  }
  FileHelper::RemoveDirectory(path);
}

class MinimalFetchSegment : public MockSegment {
 public:
  explicit MinimalFetchSegment(SegmentID id) : id_(id) {}

  SegmentID id() const override {
    return id_;
  }

  TablePtr fetch(const std::vector<std::string> &columns,
                 const std::vector<int> &indices) const override {
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;
    for (const auto &col : columns) {
      fields.push_back(arrow::field(col, arrow::utf8()));
      arrow::StringBuilder builder;
      for (int row : indices) {
        if (!builder
                 .Append("s" + std::to_string(id_) + "_" + std::to_string(row))
                 .ok()) {
          return nullptr;
        }
      }
      auto arr = builder.Finish();
      if (!arr.ok()) return nullptr;
      arrays.push_back(arr.MoveValueUnsafe());
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)),
                              std::move(arrays),
                              static_cast<int64_t>(indices.size()));
  }

 private:
  SegmentID id_;
};

TEST(TopKMergeMaterializationTest,
     SingleSegmentWindowUsesPoolAndBoundsUnreadBackpressure) {
  auto make_rank_plan = [](int total_batches, int batch_rows, int fetch_limit,
                           std::shared_ptr<std::atomic<int>> produced,
                           std::function<void(int)> on_batch) -> PlanInfo::Ptr {
    auto schema = MakeRankBatchSchema();
    arrow::Int32Builder row_builder;
    arrow::FloatBuilder score_builder;
    for (int i = 0; i < batch_rows; ++i) {
      EXPECT_TRUE(row_builder.Append(i).ok());
      EXPECT_TRUE(score_builder.Append(static_cast<float>(i + 1)).ok());
    }
    auto batch =
        arrow::RecordBatch::Make(schema, batch_rows,
                                 {row_builder.Finish().ValueOrDie(),
                                  score_builder.Finish().ValueOrDie()});
    using Batch = std::optional<arrow::compute::ExecBatch>;
    arrow::AsyncGenerator<Batch> gen =
        [produced, batch, total_batches,
         on_batch = std::move(on_batch)]() -> arrow::Future<Batch> {
      const int idx = produced->fetch_add(1, std::memory_order_relaxed);
      if (idx >= total_batches) {
        produced->fetch_sub(1, std::memory_order_relaxed);
        return arrow::Future<Batch>::MakeFinished(std::nullopt);
      }
      if (on_batch) on_batch(idx);
      return arrow::Future<Batch>::MakeFinished(
          arrow::compute::ExecBatch(*batch));
    };
    arrow::acero::Declaration node{
        "source",
        arrow::acero::SourceNodeOptions{schema, std::move(gen),
                                        arrow::compute::Ordering::Implicit()}};
    node = arrow::acero::Declaration{
        "fetch",
        {std::move(node)},
        arrow::acero::FetchNodeOptions{0, fetch_limit}};
    return std::make_shared<PlanInfo>(std::move(node), std::move(schema));
  };

  auto drain_merge = [](const std::shared_ptr<TopKMergeNode> &merge) {
    auto gen = merge->gen();
    int64_t total_rows = 0;
    for (;;) {
      auto next = gen().result();
      EXPECT_TRUE(next.ok()) << next.status().ToString();
      if (!next.ok() || !next->has_value()) break;
      total_rows += (*next)->length;
    }
    return total_rows;
  };

  // Case 1: query_thread_count=1 (2 segments -> two 1-segment windows) and
  // query_thread_count=2 with 3 segments (final 1-segment window) must still
  // dispatch segment recall onto the pool rather than the caller thread.
  for (const auto &[pool_threads, num_segments] :
       std::vector<std::pair<uint32_t, size_t>>{{1, 2}, {2, 3}}) {
    ailego::ThreadPool pool(pool_threads, false);
    const auto caller_tid = std::this_thread::get_id();
    std::mutex mu;
    std::vector<std::thread::id> recall_tids;
    std::vector<PlanInfo::Ptr> plans;
    std::vector<Segment::Ptr> segments;
    for (size_t s = 0; s < num_segments; ++s) {
      auto produced = std::make_shared<std::atomic<int>>(0);
      plans.push_back(make_rank_plan(1, 4, 4, produced, [&](int batch_idx) {
        if (batch_idx == 0) {
          std::lock_guard<std::mutex> lock(mu);
          recall_tids.push_back(std::this_thread::get_id());
        }
      }));
      segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(4);
    auto merge_res =
        TopKMergeNode::Create(std::move(plans), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    EXPECT_EQ(drain_merge(*merge_res), 4);
    ASSERT_EQ(recall_tids.size(), num_segments);
    for (const auto &tid : recall_tids) {
      EXPECT_NE(tid, caller_tid);
      EXPECT_GE(pool.indexof(tid), 0);
    }
  }

  // Case 2: Calling from a thread already inside the pool must run inline
  // without deadlocking.
  {
    ailego::ThreadPool pool(1, false);
    int64_t rows_on_worker = -1;
    pool.execute_and_wait([&]() {
      std::vector<PlanInfo::Ptr> plans;
      std::vector<Segment::Ptr> segments;
      for (size_t s = 0; s < 2; ++s) {
        auto produced = std::make_shared<std::atomic<int>>(0);
        plans.push_back(make_rank_plan(1, 3, 3, produced, nullptr));
        segments.push_back(std::make_shared<MinimalFetchSegment>(s));
      }
      auto query_info = std::make_shared<QueryInfo>();
      query_info->set_query_topn(3);
      auto merge_res = TopKMergeNode::Create(std::move(plans),
                                             std::move(segments), query_info,
                                             /*descending=*/true, &pool);
      ASSERT_TRUE(merge_res) << merge_res.error().message();
      rows_on_worker = drain_merge(*merge_res);
    });
    EXPECT_EQ(rows_on_worker, 3);
  }

  // Case 3: In a 2-segment window producing 98 batches each, the unread
  // segment must not queue all 98 batches while the other segment is collected.
  {
    ailego::ThreadPool pool(2, false);
    auto seg0_produced = std::make_shared<std::atomic<int>>(0);
    auto seg1_produced = std::make_shared<std::atomic<int>>(0);
    std::atomic<int> seg0_count_while_reading_seg1{-1};

    std::vector<PlanInfo::Ptr> plans;
    std::vector<Segment::Ptr> segments;
    // TopKMergeNode iterates end-1 down to 0, so segment 1 is collected first
    // while segment 0 waits unread in the same 2-segment window.
    plans.push_back(make_rank_plan(98, 1024, 100000, seg0_produced, nullptr));
    plans.push_back(
        make_rank_plan(98, 1024, 100000, seg1_produced, [&](int batch_idx) {
          if (batch_idx == 1) {
            seg0_count_while_reading_seg1.store(
                seg0_produced->load(std::memory_order_relaxed),
                std::memory_order_relaxed);
          }
        }));
    segments.push_back(std::make_shared<MinimalFetchSegment>(0));
    segments.push_back(std::make_shared<MinimalFetchSegment>(1));

    auto query_info = std::make_shared<QueryInfo>();
    query_info->set_query_topn(5);
    auto merge_res =
        TopKMergeNode::Create(std::move(plans), std::move(segments), query_info,
                              /*descending=*/true, &pool);
    ASSERT_TRUE(merge_res) << merge_res.error().message();
    EXPECT_EQ(drain_merge(*merge_res), 5);
    EXPECT_EQ(seg0_count_while_reading_seg1.load(), 1);
    EXPECT_EQ(seg0_produced->load(), 98);
    EXPECT_EQ(seg1_produced->load(), 98);
  }

  // Case 4: A std::bad_alloc thrown during StartProducing() on one segment
  // must convert into an OutOfMemory error without deadlocking ~ExecPlanImpl(),
  // and must release the unread peer segment in the same window without
  // draining its remaining batches.
  {
    ailego::ThreadPool pool(2, false);
    auto seg0_produced = std::make_shared<std::atomic<int>>(0);
    std::weak_ptr<int> seg0_lease;
    {
      auto lease = std::make_shared<int>(1);
      seg0_lease = lease;
      std::vector<PlanInfo::Ptr> plans;
      std::vector<Segment::Ptr> segments;
      plans.push_back(
          make_rank_plan(98, 1024, 100000, seg0_produced, [lease](int) {}));
      auto bad_alloc_schema = MakeRankBatchSchema();
      using Batch = std::optional<arrow::compute::ExecBatch>;
      arrow::AsyncGenerator<Batch> throwing_gen = []() -> arrow::Future<Batch> {
        throw std::bad_alloc();
      };
      arrow::acero::Declaration throwing_node{
          "source", arrow::acero::SourceNodeOptions{
                        bad_alloc_schema, std::move(throwing_gen),
                        arrow::compute::Ordering::Implicit()}};
      throwing_node =
          arrow::acero::Declaration{"fetch",
                                    {std::move(throwing_node)},
                                    arrow::acero::FetchNodeOptions{0, 10}};
      plans.push_back(std::make_shared<PlanInfo>(std::move(throwing_node),
                                                 std::move(bad_alloc_schema)));
      segments.push_back(std::make_shared<MinimalFetchSegment>(0));
      segments.push_back(std::make_shared<MinimalFetchSegment>(1));

      auto query_info = std::make_shared<QueryInfo>();
      query_info->set_query_topn(10);
      auto merge_res = TopKMergeNode::Create(std::move(plans),
                                             std::move(segments), query_info,
                                             /*descending=*/true, &pool);
      ASSERT_TRUE(merge_res) << merge_res.error().message();
      auto gen = (*merge_res)->gen();
      auto res = gen().result();
      ASSERT_FALSE(res.ok());
      EXPECT_TRUE(res.status().IsOutOfMemory()) << res.status().ToString();
    }
    EXPECT_LE(seg0_produced->load(std::memory_order_relaxed), 2);
    EXPECT_TRUE(seg0_lease.expired());

    // Subsequent normal query on the same pool must complete cleanly.
    std::vector<PlanInfo::Ptr> followup_plans;
    std::vector<Segment::Ptr> followup_segments;
    for (size_t s = 0; s < 2; ++s) {
      auto produced = std::make_shared<std::atomic<int>>(0);
      followup_plans.push_back(make_rank_plan(1, 3, 3, produced, nullptr));
      followup_segments.push_back(std::make_shared<MinimalFetchSegment>(s));
    }
    auto followup_qi = std::make_shared<QueryInfo>();
    followup_qi->set_query_topn(4);
    auto followup_merge = TopKMergeNode::Create(
        std::move(followup_plans), std::move(followup_segments), followup_qi,
        /*descending=*/true, &pool);
    ASSERT_TRUE(followup_merge) << followup_merge.error().message();
    EXPECT_EQ(drain_merge(*followup_merge), 4);
  }
}

}  // namespace
}  // namespace zvec::sqlengine
