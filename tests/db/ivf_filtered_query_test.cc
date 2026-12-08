// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/db/collection.h>
#include <zvec/db/config.h>
#include <zvec/db/doc.h>
#include <zvec/db/index_params.h>
#include <zvec/db/options.h>
#include <zvec/db/query.h>
#include <zvec/db/query_params.h>
#include <zvec/db/schema.h>
#include <zvec/db/type.h>
#include "ailego/pattern/scope_guard.h"

namespace zvec {
namespace {

constexpr char kCollectionPath[] = "ivf_filtered_query_collection";
constexpr uint32_t kDocCount = 2000;
constexpr uint32_t kDimension = 8;
constexpr int kCentroidCount = 8;

void InitializeConfig() {
  GlobalConfig::ConfigData config;
  config.memory_limit_bytes = 512ULL * 1024 * 1024;
  config.query_thread_count = 2;
  config.optimize_thread_count = 1;
  ASSERT_TRUE(GlobalConfig::Instance().initialize(config).ok());
}

class IVFFilteredQueryTest
    : public testing::TestWithParam<std::tuple<bool, QuantizeType>> {
 public:
  static void SetUpTestSuite() {
    ASSERT_NO_FATAL_FAILURE(InitializeConfig());
  }

 protected:
  void SetUp() override {
    ailego::FileHelper::RemoveDirectory(kCollectionPath);
  }

  void TearDown() override {
    collection_.reset();
    ailego::FileHelper::RemoveDirectory(kCollectionPath);
  }

  static std::vector<float> Vector(uint32_t id) {
    // Exactly representable in both FP32 and FP16, with no distance ties.
    return std::vector<float>(kDimension, static_cast<float>(id + 1) / 16);
  }

  void create() {
    CollectionSchema schema("ivf_filtered_query");
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "category", DataType::INT32, false,
                        std::make_shared<InvertIndexParams>()))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "ordinal", DataType::INT32, false))
                    .ok());
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "embedding", DataType::VECTOR_FP32, kDimension, false,
                        std::make_shared<IVFIndexParams>(
                            MetricType::L2, kCentroidCount, 3, false,
                            std::get<1>(GetParam()))))
                    .ok());
    auto result = Collection::CreateAndOpen(
        kCollectionPath, schema,
        CollectionOptions{false, std::get<0>(GetParam())});
    ASSERT_TRUE(result.has_value()) << result.error().message();
    collection_ = std::move(result.value());

    std::vector<Doc> docs;
    docs.reserve(128);
    for (uint32_t id = 0; id < kDocCount; ++id) {
      Doc doc;
      doc.set_pk("doc_" + std::to_string(id));
      ASSERT_TRUE(doc.set<int32_t>("category", id % 20));
      ASSERT_TRUE(doc.set<int32_t>("ordinal", id));
      ASSERT_TRUE(doc.set<std::vector<float>>("embedding", Vector(id)));
      docs.emplace_back(std::move(doc));
      if (docs.size() == 128 || id + 1 == kDocCount) {
        auto inserted = collection_->insert(docs);
        ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
        ASSERT_EQ(docs.size(), inserted->size());
        for (const auto &status : inserted.value()) {
          ASSERT_TRUE(status.ok()) << status.message();
        }
        docs.clear();
      }
    }
  }

  void expect_query(const std::string &filter,
                    const std::vector<uint32_t> &expected,
                    int nprobe = kCentroidCount) {
    SCOPED_TRACE(filter);
    SearchQuery query;
    query.filter_ = filter;
    query.topk_ = 5;
    query.output_fields_ = {"category", "ordinal"};
    query.include_vector_ = true;
    query.target_.field_name_ = "embedding";
    query.target_.query_params_ = std::make_shared<IVFQueryParams>(nprobe);
    const std::vector<float> vector(kDimension, 0.0F);
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(vector.data()),
                    vector.size() * sizeof(float)));

    auto result = collection_->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(expected.size(), result->size());
    for (size_t i = 0; i < expected.size(); ++i) {
      const auto id = expected[i];
      const auto &doc = result->at(i);
      ASSERT_NE(nullptr, doc);
      EXPECT_EQ("doc_" + std::to_string(id), doc->pk());
      EXPECT_EQ(static_cast<int32_t>(id % 20), doc->get<int32_t>("category"));
      EXPECT_EQ(static_cast<int32_t>(id), doc->get<int32_t>("ordinal"));
      const auto stored = doc->get<std::vector<float>>("embedding");
      ASSERT_TRUE(stored.has_value());
      EXPECT_EQ(Vector(id), stored.value());
      const float value = static_cast<float>(id + 1) / 16;
      EXPECT_FLOAT_EQ(kDimension * value * value, doc->score());
    }
  }

  void check_filters() {
    // Below, exactly at, and above the default 10% brute-force cutoff.
    ASSERT_NO_FATAL_FAILURE(expect_query("category = 3", {3, 23, 43, 63, 83}));
    ASSERT_NO_FATAL_FAILURE(
        expect_query("category IN (3, 4)", {3, 4, 23, 24, 43}));
    ASSERT_NO_FATAL_FAILURE(
        expect_query("category IN (3, 4, 5)", {3, 4, 5, 23, 24}));
    ASSERT_NO_FATAL_FAILURE(expect_query("category = 99", {}));
    // Candidate-key BF must preserve the forward predicate and must not be
    // restricted to the nearest centroid, which contains none of these rows.
    ASSERT_NO_FATAL_FAILURE(expect_query("category = 3 AND ordinal >= 503",
                                         {503, 523, 543, 563, 583}, 1));
    ASSERT_NO_FATAL_FAILURE(expect_query("", {0, 1, 2, 3, 4}));
  }

  Collection::Ptr collection_;
};

TEST_P(IVFFilteredQueryTest, PreservesFiltersBeforeBuildAfterBuildAndReopen) {
  create();
  ASSERT_FALSE(HasFatalFailure());
  // The mutable index is Flat even though the schema declares IVF.
  check_filters();
  ASSERT_FALSE(HasFatalFailure());
  ASSERT_TRUE(collection_->flush().ok());
  ASSERT_TRUE(collection_->optimize(OptimizeOptions{1}).ok());
  auto stats = collection_->stats();
  ASSERT_TRUE(stats.has_value()) << stats.error().message();
  ASSERT_EQ(kDocCount, stats->doc_count);
  ASSERT_FLOAT_EQ(1.0F, stats->index_completeness.at("embedding"));
  check_filters();
  ASSERT_FALSE(HasFatalFailure());

  collection_.reset();
  auto result = Collection::Open(
      kCollectionPath, CollectionOptions{true, std::get<0>(GetParam())});
  ASSERT_TRUE(result.has_value()) << result.error().message();
  collection_ = std::move(result.value());
  check_filters();
}

INSTANTIATE_TEST_SUITE_P(
    StorageAndQuantization, IVFFilteredQueryTest,
    testing::Combine(testing::Bool(), testing::Values(QuantizeType::UNDEFINED,
                                                      QuantizeType::FP16)));

TEST(IVFCentroidReopenTest, ReadOnlyCollectionFitsTightBudget) {
  ASSERT_NO_FATAL_FAILURE(InitializeConfig());
  constexpr uint32_t kRows = 4096;
  constexpr uint32_t kBatch = 256;
  constexpr uint32_t kQueryRow = 3017;
  constexpr int kCentroids = 1024;
  const auto vector_for = [](uint32_t id) {
    std::vector<float> vector(kDimension);
    for (uint32_t j = 0; j < kDimension; ++j) {
      vector[j] = static_cast<float>((((id + 1) * (13 + j * 7)) ^ (id >> j)) %
                                     8191);
    }
    return vector;
  };

  for (bool mmap : {true, false}) {
    SCOPED_TRACE(mmap ? "mmap" : "Buffer Pool");
    const char *path = mmap ? "ivf_tight_reopen_mmap" : "ivf_tight_reopen_bp";
    ailego::FileHelper::RemoveDirectory(path);
    const auto cleanup = ailego::ScopeGuard::Make(
        [path] { ailego::FileHelper::RemoveDirectory(path); });
    CollectionSchema schema("ivf_tight_reopen");
    ASSERT_TRUE(schema.add_field(std::make_shared<FieldSchema>(
                                   "embedding", DataType::VECTOR_FP32,
                                   kDimension, false))
                    .ok());
    auto created = Collection::CreateAndOpen(path, schema, {false, mmap});
    ASSERT_TRUE(created.has_value()) << created.error().message();
    auto collection = std::move(*created);
    for (uint32_t first = 0; first < kRows; first += kBatch) {
      std::vector<Doc> docs;
      docs.reserve(kBatch);
      for (uint32_t id = first; id < first + kBatch; ++id) {
        Doc doc;
        doc.set_pk(std::to_string(id));
        ASSERT_TRUE(doc.set("embedding", vector_for(id)));
        docs.emplace_back(std::move(doc));
      }
      auto inserted = collection->insert(docs);
      ASSERT_TRUE(inserted.has_value()) << inserted.error().message();
      for (const auto &status : *inserted) {
        ASSERT_TRUE(status.ok()) << status.message();
      }
    }
    ASSERT_TRUE(collection->create_index(
                              "embedding",
                              std::make_shared<IVFIndexParams>(
                                  MetricType::L2, kCentroids, 1, false),
                              {1})
                    .ok());
    ASSERT_TRUE(collection->optimize({1}).ok());
    ASSERT_TRUE(collection->close().ok());
    collection.reset();

    {
      // Leave room for opening the Collection, including Buffer Pool pages
      // when enabled. A centroid reverse map would exhaust the budget.
      const size_t headroom = (mmap ? 64 : 192) * 1024;
      auto &budget = ailego::MemoryLimitPool::get_instance();
      const size_t available = budget.available();
      ASSERT_GT(available, headroom);
      ailego::MemoryReservation pressure;
      pressure.add(available - headroom);
      auto reopened = Collection::Open(path, {true, mmap});
      ASSERT_TRUE(reopened.has_value()) << reopened.error().message();
      collection = std::move(*reopened);
    }

    SearchQuery query;
    query.topk_ = 1;
    query.target_.field_name_ = "embedding";
    query.target_.query_params_ = std::make_shared<IVFQueryParams>(1);
    const auto vector = vector_for(kQueryRow);
    query.target_.set_vector(
        std::string(reinterpret_cast<const char *>(vector.data()),
                    vector.size() * sizeof(float)));
    auto result = collection->query(query);
    ASSERT_TRUE(result.has_value()) << result.error().message();
    ASSERT_EQ(1u, result->size());
    EXPECT_EQ(std::to_string(kQueryRow), result->front()->pk());
    EXPECT_FLOAT_EQ(0.0f, result->front()->score());
    EXPECT_TRUE(collection->close().ok());
  }
}

}  // namespace
}  // namespace zvec
