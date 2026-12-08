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

#include <string>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include "ailego/pattern/scope_guard.h"
#include "db/common/constants.h"
#include "db/common/file_helper.h"
#include "../ailego/buffer/pool_payload_budget.h"

namespace zvec::test {

TEST(FlatCollectionBudgetStatusTest,
     SelectiveFilterQueryReturnsResourceExhaustedAndRetries) {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = MIN_MEMORY_LIMIT_BYTES;
  config.query_thread_count = 2;
  ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());

  auto &budget = ailego::PoolPayloadBudget::get_instance();
  const auto previous_capacity = budget.capacity();
  if (previous_capacity == 0) {
    ASSERT_EQ(0, budget.init(128UL << 20));
  }
  const auto restore_budget = ailego::ScopeGuard::Make([&] {
    if (previous_capacity == 0) {
      budget.init(0);
    }
  });

  constexpr uint32_t kDim = 256;

  // Test both single-segment (VectorRecallNode directly) and multi-segment
  // (SegmentNode -> VectorRecallNode) Arrow execution plans.
  for (const int total_docs : {256, 1200}) {
    SCOPED_TRACE("total_docs=" + std::to_string(total_docs));
    const std::string path =
        "./flat_collection_budget_status_test_" + std::to_string(total_docs);
    FileHelper::RemoveDirectory(path);
    const auto cleanup =
        ailego::ScopeGuard::Make([&] { FileHelper::RemoveDirectory(path); });

    CollectionSchema schema("flat_budget_collection");
    schema.set_max_doc_count_per_segment(1000);
    schema.add_field(std::make_shared<FieldSchema>(
        "tag", DataType::INT32, false, std::make_shared<InvertIndexParams>()));
    schema.add_field(std::make_shared<FieldSchema>(
        "grp", DataType::STRING, false, std::make_shared<InvertIndexParams>()));
    schema.add_field(std::make_shared<FieldSchema>(
        "vec", DataType::VECTOR_FP32, kDim, false,
        std::make_shared<FlatIndexParams>(MetricType::L2)));

    size_t expected_selected = 0;
    {
      auto created = Collection::CreateAndOpen(
          path, schema,
          CollectionOptions{/*read_only=*/false, /*enable_mmap=*/false});
      ASSERT_TRUE(created.has_value()) << created.error().message();
      auto col = created.value();
      std::vector<Doc> docs;
      docs.reserve(512);
      for (int i = 0; i < total_docs; ++i) {
        Doc d;
        d.set_pk("pk_" + std::to_string(i));
        // Selective filter (< 2.5% per segment) with hits in both segments
        // when total_docs == 1200, exercising SegmentNode -> VectorRecallNode.
        const bool selected =
            (i == 0 || i == 43 || i == 86 || i == 129 || i == 172 ||
             i == 215 || i == 1005 || i == 1048);
        if (selected) ++expected_selected;
        d.set<int32_t>("tag", selected ? 1 : 0);
        d.set<std::string>("grp", (i % 2 == 0) ? "even" : "odd");
        std::vector<float> v(kDim, static_cast<float>(i) * 0.01f);
        v[0] = static_cast<float>(i);
        d.set<std::vector<float>>("vec", std::move(v));
        docs.push_back(std::move(d));
        if (docs.size() == 512 || i + 1 == total_docs) {
          auto inserted = col->insert(docs);
          ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
          for (const auto &st : inserted.value()) {
            ASSERT_TRUE(st.ok()) << st.message();
          }
          docs.clear();
        }
      }
      ASSERT_TRUE(col->flush().ok());
      ASSERT_TRUE(col->optimize().ok());
      ASSERT_TRUE(col->close().ok());
    }

    auto opened = Collection::Open(
        path, CollectionOptions{/*read_only=*/true, /*enable_mmap=*/false});
    ASSERT_TRUE(opened.has_value()) << opened.error().message();
    auto col = opened.value();

    std::vector<float> qvec(kDim, 0.0f);
    qvec[0] = 43.0f;
    const std::string qbytes(reinterpret_cast<const char *>(qvec.data()),
                             qvec.size() * sizeof(float));

    SearchQuery sq;
    sq.topk_ = static_cast<int>(expected_selected);
    sq.filter_ = "tag = 1";
    sq.include_vector_ = true;
    sq.output_fields_ = std::vector<std::string>{"tag", "grp"};
    sq.target_.field_name_ = "vec";
    sq.target_.set_vector(qbytes);

    GroupByVectorQuery gq;
    gq.group_by_field_name_ = "grp";
    gq.group_count_ = 2;
    gq.topk_per_group_ = 4;
    gq.filter_ = "tag = 1";
    gq.include_vector_ = true;
    gq.output_fields_ = std::vector<std::string>{"tag", "grp"};
    gq.target_.field_name_ = "vec";
    gq.target_.set_vector(qbytes);

    auto baseline = col->query(sq);
    ASSERT_TRUE(baseline.has_value()) << baseline.error().message();
    ASSERT_EQ(baseline.value().size(), expected_selected);
    std::vector<std::string> expected_pks;
    for (const auto &d : baseline.value()) {
      expected_pks.push_back(d->pk());
    }

    auto baseline_group = col->group_by_query(gq);
    ASSERT_TRUE(baseline_group.has_value()) << baseline_group.error().message();
    ASSERT_EQ(baseline_group.value().size(), 2u);

    // Evict cached Buffer Pool pages and exhaust remaining budget so Flat
    // candidate reading fails with NoMemory -> StatusCode::RESOURCE_EXHAUSTED.
    for (int i = 0; i < 16; ++i) {
      ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(64UL
                                                                        << 20);
    }
    {
      const size_t available = budget.available();
      ASSERT_GT(available, 0u);
      ASSERT_TRUE(budget.try_charge_external(available));
      const auto release =
          ailego::ScopeGuard::Make([&] { budget.release_external(available); });

      auto failed = col->query(sq);
      ASSERT_FALSE(failed.has_value());
      EXPECT_EQ(failed.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << failed.error().message();

      auto failed_group = col->group_by_query(gq);
      ASSERT_FALSE(failed_group.has_value());
      EXPECT_EQ(failed_group.error().code(), StatusCode::RESOURCE_EXHAUSTED)
          << failed_group.error().message();
    }

    // After releasing budget, both selective-filter query and group_by_query
    // recover cleanly and return the exact baseline results.
    auto retried = col->query(sq);
    ASSERT_TRUE(retried.has_value()) << retried.error().message();
    ASSERT_EQ(retried.value().size(), expected_pks.size());
    for (size_t i = 0; i < expected_pks.size(); ++i) {
      EXPECT_EQ(retried.value()[i]->pk(), expected_pks[i]);
      auto v = retried.value()[i]->get<std::vector<float>>("vec");
      ASSERT_TRUE(v.has_value());
      EXPECT_EQ(v.value().size(), kDim);
    }

    auto retried_group = col->group_by_query(gq);
    ASSERT_TRUE(retried_group.has_value()) << retried_group.error().message();
    EXPECT_EQ(retried_group.value().size(), baseline_group.value().size());

    ASSERT_TRUE(col->close().ok());
  }
}

}  // namespace zvec::test
