// Copyright 2025-present the zvec project
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/db/collection.h>

namespace zvec {
namespace {
namespace fs = std::filesystem;

class VectorIndexPublicationTest : public testing::TestWithParam<bool> {
 protected:
  void SetUp() override {
    ASSERT_EQ(0, ailego::MemoryLimitPool::get_instance().init(256UL << 20));
    path_ = GetParam() ? "vector_ddl_ipc" : "vector_ddl_parquet";
    fs::remove_all(path_);
    CollectionSchema schema("vector_ddl");
    auto flat = std::make_shared<FlatIndexParams>(DefaultVectorIndexParams);
    ASSERT_TRUE(schema
                    .add_field(std::make_shared<FieldSchema>(
                        "vec", DataType::VECTOR_FP32, 4, false, flat))
                    .ok());
    auto opened = Collection::CreateAndOpen(path_, schema, {false, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);

    // Seal each document separately to exercise multi-segment publication.
    for (const auto &[key, value] : vectors_) {
      std::vector<Doc> docs(1);
      docs.front().set_pk(key);
      ASSERT_TRUE(docs.front().set("vec", value));
      auto inserted = collection_->insert(docs);
      ASSERT_TRUE(inserted) << inserted.error().message();
      ASSERT_EQ(1u, inserted->size());
      ASSERT_TRUE(inserted->front().ok()) << inserted->front().message();
      auto iterator = collection_->create_iterator();
      ASSERT_TRUE(iterator) << iterator.error().message();
    }
    ASSERT_EQ(2u, files().size());
  }

  void TearDown() override {
    collection_.reset();
    fs::remove_all(path_);
  }

  void reopen() {
    ASSERT_TRUE(collection_->close().ok());
    collection_.reset();
    auto opened = Collection::Open(path_, {false, GetParam()});
    ASSERT_TRUE(opened) << opened.error().message();
    collection_ = std::move(*opened);
  }

  fs::path next_manifest() const {
    uint64_t next = 0;
    for (const auto &entry : fs::directory_iterator(path_)) {
      const auto name = entry.path().filename().string();
      if (entry.is_regular_file() && name.find("manifest.") == 0) {
        next = std::max<uint64_t>(next, std::stoull(name.substr(9)) + 1);
      }
    }
    return fs::path(path_) / ("manifest." + std::to_string(next));
  }

  std::set<fs::path> files() const {
    std::set<fs::path> paths;
    for (const auto &entry : fs::recursive_directory_iterator(path_)) {
      if (entry.is_regular_file() && entry.path().extension() == ".proxima") {
        paths.insert(entry.path());
      }
    }
    return paths;
  }

  void expect_readable(const VectorIndexParams &expected) {
    auto schema = collection_->schema();
    ASSERT_TRUE(schema) << schema.error().message();
    EXPECT_EQ(expected, *schema->get_field("vec")->index_params());
    auto rows = collection_->fetch({"one", "two"}, std::nullopt, true);
    ASSERT_TRUE(rows) << rows.error().message();
    for (const auto &[key, value] : vectors_) {
      ASSERT_TRUE(rows->count(key) && rows->at(key)) << key;
      EXPECT_EQ(value, rows->at(key)->get<std::vector<float>>("vec"));
    }

    // For the first vector, L2 picks itself and IP picks the longer vector.
    const auto &v = vectors_.front().second;
    SearchQuery query;
    query.topk_ = 1;
    query.target_.field_name_ = "vec";
    query.target_.set_vector(std::string(
        reinterpret_cast<const char *>(v.data()), v.size() * sizeof(float)));
    auto hits = collection_->query(query);
    ASSERT_TRUE(hits) << hits.error().message();
    ASSERT_EQ(1u, hits->size());
    EXPECT_EQ(expected.metric_type() == MetricType::L2 ? "one" : "two",
              hits->front()->pk());
  }

  std::string path_;
  Collection::Ptr collection_;
  const std::vector<std::pair<std::string, std::vector<float>>> vectors_{
      {"one", {1, 0, 0, 0}}, {"two", {2, 0, 0, 0}}};
};

TEST_P(VectorIndexPublicationTest, FailedPublishDiscardsOnlyNewFiles) {
  // Changing the metric forces both a new Flat file and a quantized index.
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 200,
                                                QuantizeType::FP16);
  const VectorIndexParams &flat = DefaultVectorIndexParams;
  for (bool drop : {false, true}) {
    SCOPED_TRACE(drop ? "drop_index" : "create_index");
    auto change = [&] {
      return drop ? collection_->drop_index("vec")
                  : collection_->create_index("vec", hnsw);
    };
    const auto before = files();
    const auto blocked = next_manifest();
    ASSERT_TRUE(fs::create_directory(blocked));
    for (int attempt = 0; attempt < 2; ++attempt) {
      const auto status = change();
      ASSERT_FALSE(status.ok());
      ASSERT_NE(std::string::npos, status.message().find("publish manifest"))
          << status.message();
      EXPECT_EQ(before, files());
      ASSERT_NO_FATAL_FAILURE(expect_readable(drop ? *hnsw : flat));
    }
    ASSERT_TRUE(fs::remove(blocked));
    ASSERT_NO_FATAL_FAILURE(reopen());
    EXPECT_EQ(before, files());
    const auto status = change();
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(drop ? 2u : 4u, files().size());
    ASSERT_NO_FATAL_FAILURE(expect_readable(drop ? flat : *hnsw));
  }
}

TEST_P(VectorIndexPublicationTest, QuantizedBuildPreservesReusedFlatFiles) {
  // The unchanged metric lets each segment reuse its one Flat reader.
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::IP, 16, 200,
                                                QuantizeType::FP16);
  const auto raw = files();
  const auto blocked = next_manifest();
  ASSERT_TRUE(fs::create_directory(blocked));
  ASSERT_FALSE(collection_->create_index("vec", hnsw).ok());
  EXPECT_EQ(raw, files());
  ASSERT_NO_FATAL_FAILURE(expect_readable(DefaultVectorIndexParams));

  ASSERT_TRUE(fs::remove(blocked));
  ASSERT_TRUE(collection_->create_index("vec", hnsw).ok());
  const auto built = files();
  EXPECT_EQ(4u, built.size());
  for (const auto &path : raw) EXPECT_TRUE(built.count(path));
  ASSERT_NO_FATAL_FAILURE(expect_readable(*hnsw));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_readable(*hnsw));
}

TEST_P(VectorIndexPublicationTest, QuantizingHnswRebuildsRawFlatIndex) {
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::L2);
  ASSERT_TRUE(collection_->create_index("vec", hnsw).ok());
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_readable(*hnsw));
  const auto original = files();
  ASSERT_EQ(2u, original.size());

  // Even with the same metric, an HNSW file cannot serve as the raw Flat
  // index that a quantized field opens alongside its quantized index.
  auto quantized = std::make_shared<HnswIndexParams>(MetricType::L2, 16, 200,
                                                     QuantizeType::FP16);
  ASSERT_TRUE(collection_->create_index("vec", quantized).ok());
  const auto built = files();
  EXPECT_EQ(4u, built.size());
  for (const auto &path : original) EXPECT_FALSE(built.count(path));
  ASSERT_NO_FATAL_FAILURE(expect_readable(*quantized));
  ASSERT_NO_FATAL_FAILURE(reopen());
  ASSERT_NO_FATAL_FAILURE(expect_readable(*quantized));
}

#ifndef _WIN32
TEST_P(VectorIndexPublicationTest, FailedRetirementKeepsNewReadersLive) {
  auto hnsw = std::make_shared<HnswIndexParams>(MetricType::L2);
  const VectorIndexParams &flat = DefaultVectorIndexParams;
  for (bool drop : {false, true}) {
    SCOPED_TRACE(drop ? "drop_index" : "create_index");
    auto change = [&] {
      return drop ? collection_->drop_index("vec")
                  : collection_->create_index("vec", hnsw);
    };
    // POSIX keeps the open file readable but unlinking its old name fails
    // when the collection retires this reader after manifest publication.
    const auto before = files();
    ASSERT_EQ(2u, before.size());
    const auto &old = *before.begin();
    fs::rename(old, old.string() + ".moved");
    ASSERT_NO_FATAL_FAILURE(expect_readable(drop ? *hnsw : flat));
    const auto next = next_manifest();
    const auto status = change();
    ASSERT_TRUE(fs::is_regular_file(next)) << status.message();
    EXPECT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(2u, files().size());
    const auto &expected = drop ? flat : *hnsw;
    ASSERT_NO_FATAL_FAILURE(expect_readable(expected));
    ASSERT_TRUE(change().ok());
    ASSERT_NO_FATAL_FAILURE(expect_readable(expected));
    ASSERT_NO_FATAL_FAILURE(reopen());
    ASSERT_NO_FATAL_FAILURE(expect_readable(expected));
  }
}
#endif

INSTANTIATE_TEST_SUITE_P(StorageModes, VectorIndexPublicationTest,
                         testing::Bool());
}  // namespace
}  // namespace zvec
