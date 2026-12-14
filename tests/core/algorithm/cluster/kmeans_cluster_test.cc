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
#include <cstring>
#include <limits>
#include <random>
#include <type_traits>
#include <gtest/gtest.h>
#include <zvec/ailego/container/params.h>
#include "cluster/cluster_params.h"
#include "turbo/quantizer/quantizer.h"
#include "zvec/core/framework/index_framework.h"
#include "zvec/core/framework/index_meta.h"

using namespace zvec::core;
using namespace zvec::ailego;

TEST(KmeansCluster, General) {
  // Prepare index data
  const uint32_t count = 5000u;
  const uint32_t dimension = 33u;

  IndexMeta index_meta;
  index_meta.set_meta(IndexMeta::DataType::DT_FP32, dimension);
  index_meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());

  std::shared_ptr<CompactIndexFeatures> features(
      new CompactIndexFeatures(index_meta));

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 5.0);

  for (uint32_t i = 0; i < count; ++i) {
    std::vector<float> vec(dimension);
    for (size_t j = 0; j < dimension; ++j) {
      vec[j] = dist(gen);
    }
    features->emplace(vec.data());
  }

  // Create a Kmeans cluster
  // IndexCluster::Pointer cluster = std::make_shared<KmeansCluster>();
  IndexCluster::Pointer cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_TRUE(!!cluster);

  zvec::ailego::Params params;
  params.set("zvec.general.cluster.count", 1);
  params.set("zvec.kmeans.cluster.count", 56);

  ASSERT_EQ(0, cluster->init(index_meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  cluster->suggest(64u);

  auto threads = std::make_shared<SingleQueueIndexThreads>();

  std::cout << "---------- FIRST ----------\n";
  std::vector<IndexCluster::Centroid> centroids;
  std::vector<uint32_t> labels;
  ASSERT_NE(0, cluster->classify(threads, centroids));
  ASSERT_NE(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- SECOND ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  std::cout << "---------- THIRD ----------\n";
  ASSERT_EQ(0, cluster->cluster(threads, centroids));

  for (const auto &it : centroids) {
    const auto &vec = it.vector<float>();

    std::cout << it.follows() << " (" << it.score() << ") { " << vec[0] << ", "
              << vec[1] << ", " << vec[2] << ", ... , " << vec[vec.size() - 2]
              << ", " << vec[vec.size() - 1] << " }" << std::endl;
    ASSERT_EQ(0u, it.similars().size());
  }

  ASSERT_EQ(0, cluster->classify(threads, centroids));
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
}

namespace {

template <typename T>
void CheckCosineRouting(IndexMeta::DataType type, const char *name) {
  static constexpr size_t kCoordinateBytes = sizeof(T);
  static constexpr size_t kDim = 2 + sizeof(float) / kCoordinateBytes;
  IndexMeta meta(type, kDim);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  auto point = [](float degrees) {
    const float angle = degrees * 0.01745329252f;
    std::vector<T> row(kDim);
    row[0] = std::cos(angle);
    row[1] = std::sin(angle);
    const float original_norm = 4.25f;
    std::memcpy(static_cast<void *>(row.data() + 2), &original_norm,
                sizeof(float));
    return row;
  };
  // After the first update the direction of center A is unchanged, but
  // its length is cos(54 degrees). Without re-normalization, +54 switches
  // to B at 110 degrees in the second iteration.
  for (float angle : {-54.f, 54.f, 110.f}) {
    features->emplace(point(angle).data());
  }
  IndexCluster::CentroidList cents;
  for (float angle : {0.f, 110.f}) {
    cents.emplace_back(point(angle).data(), meta.element_size());
  }
  auto cluster = IndexFactory::CreateCluster(name);
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(2u, cents[0].follows());
  EXPECT_EQ(1u, cents[1].follows());
  for (const auto &cent : cents) {
    const T *v = static_cast<const T *>(cent.feature());
    const auto &view = cent.vector<T>();
    ASSERT_EQ(kDim, view.size());
    EXPECT_EQ(v, view.data());
    EXPECT_EQ(meta.element_size(), cent.buffer().size());
    EXPECT_NEAR(1.f, std::hypot(float(v[0]), float(v[1])), 1e-3);
    float norm;
    std::memcpy(&norm, v + 2, sizeof(norm));
    EXPECT_EQ(1.f, norm);
  }
}

TEST(KmeansCluster, NormalizesCosineCoordinatesAtEveryIteration) {
  for (const char *name : {"KmeansCluster", "BatchKmeansCluster"}) {
    SCOPED_TRACE(name);
    CheckCosineRouting<float>(IndexMeta::DT_FP32, name);
    CheckCosineRouting<Float16>(IndexMeta::DT_FP16, name);
  }
}

TEST(KmeansCluster, PreservesCosineDirectionForEmptyAndCancellingClusters) {
  IndexMeta meta(IndexMeta::DT_FP32, 3);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  const float a[] = {1, 0, 7}, b[] = {-1, 0, 9}, seed[] = {0, 1, 1};
  features->emplace(a);
  features->emplace(b);
  IndexCluster::CentroidList cents(2,
                                   IndexCluster::Centroid(seed, sizeof(seed)));
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  ASSERT_EQ(0, cluster->mount(features));
  ASSERT_EQ(0, cluster->cluster(
                   std::make_shared<SingleQueueIndexThreads>(1, false), cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(2u, cents[0].follows());
  EXPECT_EQ(0u, cents[1].follows());
  for (const auto &cent : cents) {
    EXPECT_EQ(0, std::memcmp(cent.feature(), seed, sizeof(seed)));
  }
}

TEST(KmeansCluster, RejectsInvalidCosineLayout) {
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    IndexMeta meta(type, sizeof(float) / IndexMeta::UnitSizeof(type));
    meta.set_metric("Cosine", 0, Params());
    EXPECT_EQ(IndexError_InvalidArgument, cluster->init(meta, Params()));
    meta.set_meta(type, 0);
    meta.set_extra_meta_size(sizeof(float));
    EXPECT_EQ(IndexError_InvalidArgument, cluster->init(meta, Params()));
    meta.set_meta(type, 4);
    meta.set_extra_meta_size(2);
    EXPECT_EQ(IndexError_InvalidArgument, cluster->init(meta, Params()));
  }
}

TEST(KmeansCluster, AcceptsTurboCosineRecords) {
  IndexMeta raw(IndexMeta::DT_FP32, 4);
  raw.set_metric("Cosine", 0, Params());
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  for (const char *name : {"Fp32Quantizer", "Fp16Quantizer"}) {
    SCOPED_TRACE(name);
    auto quantizer = IndexFactory::CreateQuantizer(name);
    ASSERT_NE(nullptr, quantizer);
    ASSERT_EQ(0, quantizer->init(raw, Params()));
    const auto &meta = quantizer->meta();
    ASSERT_EQ(sizeof(float), meta.extra_meta_size());
    ASSERT_EQ(meta.element_size(),
              quantizer->quantized_datapoint_vector_length());
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    IndexCluster::CentroidList cents;
    // Only the last coordinate distinguishes these directions.
    const float a[] = {0, 0, 0, 2}, b[] = {0, 0, 0, -3};
    std::string row(meta.element_size(), '\0');
    for (auto v : {a, b}) {
      quantizer->quantize_data(v, row.data());
      cents.emplace_back(row.data(), row.size());
    }
    features->emplace(cents[1].feature());
    features->emplace(cents[0].feature());
    features->emplace(cents[1].feature());
    auto cluster = IndexFactory::CreateCluster("KmeansCluster");
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, Params()));
    ASSERT_EQ(0, cluster->mount(features));
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ((std::vector<uint32_t>{1, 0, 1}), labels);
    ASSERT_EQ(0, cluster->classify(threads, cents));
    EXPECT_EQ(1u, cents[0].similars().size());
    EXPECT_EQ(2u, cents[1].similars().size());
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    ASSERT_EQ(2u, cents.size());
    EXPECT_EQ(1u, cents[0].follows());
    EXPECT_EQ(2u, cents[1].follows());
    for (const auto &cent : cents) {
      ASSERT_EQ(meta.element_size(), cent.size());
      float norm;
      std::memcpy(&norm, cent.buffer().data() + cent.size() - sizeof(norm),
                  sizeof(norm));
      EXPECT_FLOAT_EQ(1.0f, norm);
    }
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ((std::vector<uint32_t>{1, 0, 1}), labels);
  }
}

TEST(KmeansCluster, Int8FeatureBytesCannotBeMistakenForCosineHistory) {
  IndexMeta meta(IndexMeta::DT_INT8, 32);
  meta.set_metric("SquaredEuclidean", 0, Params());
  // All 32 bytes are coordinates, including the former cosine footer tag.
  const uint64_t row[] = {0, 0, 1, 0x7fc07e017fc07e02ULL};
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  features->emplace(row);
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  cluster->suggest(1);
  ASSERT_EQ(0, cluster->mount(features));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  IndexCluster::CentroidList cents;
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  ASSERT_EQ(sizeof(row), cents[0].size());
  EXPECT_EQ(0, std::memcmp(row, cents[0].feature(), sizeof(row)));
  std::vector<uint32_t> labels;
  ASSERT_EQ(0, cluster->label(threads, cents, &labels));
  EXPECT_EQ((std::vector<uint32_t>{0}), labels);
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, cents, &bundle));
  EXPECT_EQ(2u, bundle->count());
}

TEST(KmeansCluster, BatchCosinePreservesSumAcrossCalls) {
  IndexMeta meta(IndexMeta::DT_FP32, 3);
  meta.set_metric("Cosine", 0, Params());
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  const float x[] = {1, 0, 1}, nx[] = {-1, 0, 1}, y[] = {0, 1, 1};
  const float invalid[] = {std::numeric_limits<float>::infinity(), 0, 1};
  // All four batches return x. Resetting the worker preserves the caller's
  // zero sum. Only a non-finite sum falls back to follows() copies of x.
  struct Case {
    const char *name;
    std::vector<const float *> first_batch;
    bool reset;
    float prior_x;
  };
  const Case cases[] = {
      {"partial cancellation", {x, nx, x}, false, 1.f},
      {"exact cancellation", {x, nx}, false, 0.f},
      {"reset", {x, nx}, true, 0.f},
      {"non-finite", {x, invalid}, false, 2.f},
  };
  for (const auto &test : cases) {
    SCOPED_TRACE(test.name);
    auto cluster = IndexFactory::CreateCluster("BatchKmeansCluster");
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, Params()));
    IndexCluster::CentroidList cents;
    cents.emplace_back(x, sizeof(x));
    auto first = std::make_shared<CompactIndexFeatures>(meta);
    for (auto row : test.first_batch) first->emplace(row);
    ASSERT_EQ(0, cluster->mount(first));
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    ASSERT_EQ(1u, cents.size());
    ASSERT_EQ(test.first_batch.size(), cents[0].follows());
    ASSERT_EQ(0, std::memcmp(cents[0].feature(), x, sizeof(x)));
    if (test.reset) {
      ASSERT_EQ(0, cluster->reset());
    }

    auto second = std::make_shared<CompactIndexFeatures>(meta);
    second->emplace(y);
    ASSERT_EQ(0, cluster->mount(second));
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    ASSERT_EQ(1u, cents.size());
    EXPECT_EQ(test.first_batch.size() + 1, cents[0].follows());
    const auto *v = static_cast<const float *>(cents[0].feature());
    const float norm = std::hypot(test.prior_x, 1.f);
    EXPECT_NEAR(test.prior_x / norm, v[0], 1e-6f);
    EXPECT_NEAR(1.f / norm, v[1], 1e-6f);
    EXPECT_FLOAT_EQ(1.f, v[2]);
  }
}

TEST(KmeansCluster, BatchCosineTracksSurvivingAndReplacedCenters) {
  IndexMeta meta(IndexMeta::DT_FP32, 3);
  meta.set_metric("Cosine", 0, Params());
  Params params;
  params.set(KMEANS_CLUSTER_BATCH, true);
  params.set(KMEANS_CLUSTER_PURGE_EMPTY, true);
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  const float x[] = {1, 0, 1}, nx[] = {-1, 0, 1}, y[] = {0, 1, 1};
  IndexCluster::CentroidList cents;
  cents.emplace_back(nx, sizeof(nx));
  cents.emplace_back(x, sizeof(x));
  const float a[] = {0.6f, 0.8f, 1}, b[] = {0.6f, -0.8f, 1};
  auto first = std::make_shared<CompactIndexFeatures>(meta);
  first->emplace(a);
  first->emplace(b);
  ASSERT_EQ(0, cluster->mount(first));
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  ASSERT_EQ(2u, cents[0].follows());

  // Purging the first cluster moves the sum (1.2, 0) into slot zero.
  auto second = std::make_shared<CompactIndexFeatures>(meta);
  second->emplace(y);
  ASSERT_EQ(0, cluster->mount(second));
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  ASSERT_EQ(3u, cents[0].follows());
  const auto *v = static_cast<const float *>(cents[0].feature());
  EXPECT_NEAR(1.2f / std::hypot(1.2f, 1.f), v[0], 1e-6f);
  EXPECT_NEAR(1.f / std::hypot(1.2f, 1.f), v[1], 1e-6f);

  // An explicitly replaced seed with the same count starts a new history.
  cents[0].set_feature(y, sizeof(y));
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  EXPECT_EQ(4u, cents[0].follows());
  EXPECT_EQ(0, std::memcmp(cents[0].feature(), y, sizeof(y)));
}

class CosineBatchTest : public testing::Test {
 protected:
  using Centers = IndexCluster::CentroidList;
  IndexMeta meta{IndexMeta::DT_FP32, 3};
  IndexThreads::Pointer threads =
      std::make_shared<SingleQueueIndexThreads>(1, false);
  const float x[3]{1, 0, 1}, nx[3]{-1, 0, 1}, y[3]{0, 1, 1};
  Centers centers{IndexCluster::Centroid(x, sizeof(x))};
  IndexCluster::Pointer cluster =
      IndexFactory::CreateCluster("BatchKmeansCluster");

  void SetUp() override {
    meta.set_metric("Cosine", 0, Params());
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, Params()));
  }

  void train(Centers &cents, std::initializer_list<const float *> rows) {
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    for (auto row : rows) features->emplace(row);
    ASSERT_EQ(0, cluster->mount(features));
    ASSERT_EQ(0, cluster->cluster(threads, cents));
  }

  void check(const IndexCluster::Centroid &cent, size_t count, float sx,
             float sy) {
    EXPECT_EQ(count, cent.follows());
    const float norm = std::hypot(sx, sy);
    const auto *v = static_cast<const float *>(cent.feature());
    EXPECT_NEAR(sx / norm, v[0], 1e-6f);
    EXPECT_NEAR(sy / norm, v[1], 1e-6f);
    EXPECT_FLOAT_EQ(1.f, v[2]);
  }
};

TEST_F(CosineBatchTest, KeepsRoutingFeatureAccessorsAndSize) {
  EXPECT_EQ(meta.element_size(), centers[0].buffer().size());
  train(centers, {x, nx, x});
  ASSERT_EQ(1u, centers.size());
  const auto &cent = centers[0];
  static_assert(std::is_same_v<decltype(cent.buffer()), const std::string &>);
  static_assert(std::is_same_v<decltype(cent.vector<float>()),
                               const NumericalVector<float> &>);
  EXPECT_TRUE(cent.is_matched(meta));
  EXPECT_EQ(meta.element_size(), cent.size());
  EXPECT_EQ(cent.size(), cent.buffer().size());
  EXPECT_EQ(cent.feature(), cent.buffer().data());
  const auto &view = cent.vector<float>();
  ASSERT_EQ(3u, view.size());
  EXPECT_EQ(cent.feature(), view.data());
  EXPECT_FLOAT_EQ(1.f, view.back());
  EXPECT_EQ(view.end(), view.begin() + 3);
  EXPECT_EQ(0, std::memcmp(cent.feature(), x, sizeof(x)));
  EXPECT_EQ(2u, cent.cosine_sum_size());
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  const auto features = bundle->get("IndexCluster.Centroids.Features");
  ASSERT_EQ(sizeof(x), features.size());
  EXPECT_EQ(0, std::memcmp(features.buffer(), x, sizeof(x)));

  auto copy = cent;
  EXPECT_EQ(3u, copy.mutable_vector<float>()->size());
  EXPECT_EQ(meta.element_size(), copy.buffer().size());
  EXPECT_EQ(0u, copy.cosine_sum_size());
  EXPECT_EQ(2u, cent.cosine_sum_size());
  copy = cent;
  copy.set_feature(cent.vector<float>());
  EXPECT_EQ(0u, copy.cosine_sum_size());
  EXPECT_EQ(cent.buffer(), copy.buffer());
  copy.set_feature(copy.vector<float>());
  EXPECT_EQ(cent.buffer(), copy.buffer());
}

TEST_F(CosineBatchTest, FeatureCopiesSurviveMutation) {
  train(centers, {x, nx, x});
  auto &cent = centers.at(0);
  auto bytes = cent.buffer();
  auto coords = cent.vector<float>();
  (*cent.mutable_vector<float>())[0] = 0.5f;
  EXPECT_NE(bytes.data(), cent.feature());
  EXPECT_NE(coords.data(), cent.feature());
  EXPECT_EQ(0, std::memcmp(bytes.data(), x, sizeof(x)));
  EXPECT_FLOAT_EQ(1.f, coords[0]);
}

TEST_F(CosineBatchTest, SwitchingToBatchKeepsTheUnnormalizedSum) {
  cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  train(centers, {x, nx, x});
  check(centers.at(0), 3, 1, 0);
  Params params;
  params.set(KMEANS_CLUSTER_BATCH, true);
  ASSERT_EQ(0, cluster->update(params));
  train(centers, {y});
  check(centers.at(0), 4, 1, 1);
}

TEST_F(CosineBatchTest, ResumesOrdinaryFitFromCheckpointInBatchMode) {
  auto initial = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, initial);
  ASSERT_EQ(0, initial->init(meta, Params()));
  auto rows = std::make_shared<CompactIndexFeatures>(meta);
  rows->emplace(x);
  rows->emplace(nx);
  ASSERT_EQ(0, initial->mount(rows));
  ASSERT_EQ(0, initial->cluster(threads, centers));

  // The fallback direction is x, but the two samples cancel exactly.
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  Centers restored;
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &restored));
  train(restored, {y});
  check(restored.at(0), 3, 0, 1);
}

TEST_F(CosineBatchTest, KeepsIndependentHistoriesWithIdenticalDirections) {
  auto other = centers;
  train(centers, {x, x, x});
  train(other, {x, nx, x});
  auto copy = other;
  train(centers, {y});
  train(other, {y});
  train(copy, {nx, y});
  check(centers[0], 4, 3, 1);
  check(other[0], 4, 1, 1);
  check(copy[0], 5, 0, 1);
}

TEST_F(CosineBatchTest, ReorderingAndZeroIterationsPreserveThePrior) {
  centers.emplace_back(nx, sizeof(nx));
  const float a[] = {0.6f, 0.8f, 1}, b[] = {0.6f, -0.8f, 1};
  train(centers, {a, b, nx});
  ASSERT_EQ(2u, centers.size());
  std::swap(centers[0], centers[1]);
  Params params;
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 0u);
  ASSERT_EQ(0, cluster->update(params));
  train(centers, {x});
  ASSERT_EQ(2u, centers[1].follows());
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  ASSERT_EQ(0, cluster->update(params));
  train(centers, {a});
  check(centers[1], 3, 1.8f, 0.8f);
}

TEST_F(CosineBatchTest, StratifiedTrainingRestoresBothLevels) {
  cluster = IndexFactory::CreateCluster("StratifiedCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(STRATIFIED_CLUSTER_FIRST_CLASS, "BatchKmeansCluster");
  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "BatchKmeansCluster");
  params.set(STRATIFIED_CLUSTER_FIRST_COUNT, 1u);
  params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1u);
  ASSERT_EQ(0, cluster->init(meta, params));
  train(centers, {x, nx, x});
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  Centers restored;
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &restored));
  train(restored, {y});
  ASSERT_EQ(1u, restored.size());
  ASSERT_EQ(1u, restored[0].subitems().size());
  check(restored[0], 4, 1, 1);
  check(restored[0].subitems()[0], 4, 1, 1);
}

TEST_F(CosineBatchTest, LoadsOldSeedsAndDistinguishesAnExactZeroSum) {
  train(centers, {x, nx});
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  Centers restored;
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &restored));
  train(restored, {y});
  check(restored[0], 3, 0, 1);

  auto legacy = std::make_shared<TrivialIndexBundle>();
  for (const char *key :
       {"IndexCluster.Centroids.Indexes", "IndexCluster.Centroids.Features"}) {
    legacy->set(key, bundle->get(key));
  }
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, legacy, &restored));
  train(restored, {y});
  check(restored[0], 3, 2, 1);
  legacy->set("IndexCluster.Centroids.CosineSums", x, sizeof(x));
  EXPECT_NE(0, IndexCluster::Deserialize(meta, legacy, &restored));
}

TEST_F(CosineBatchTest, UsesLegacyMeanLengthOnlyForBatchWeight) {
  // Old checkpoints stored the arithmetic mean of the two points at +/-32
  // degrees. Its length would incorrectly send +54 to the center at +110.
  const float rad = std::acos(-1.f) / 180.f;
  const float old_mean[] = {std::cos(32 * rad), 0, 4};
  const float other[] = {std::cos(110 * rad), std::sin(110 * rad), 5};
  const float query[] = {std::cos(54 * rad), std::sin(54 * rad), 6};
  centers[0].set_feature(old_mean, sizeof(old_mean));
  centers[0].set_follows(2);
  centers.emplace_back(other, sizeof(other));
  centers[1].set_follows(1);
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  ASSERT_EQ(2u, bundle->count());
  Centers restored;
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &restored));
  train(restored, {query});
  ASSERT_EQ(2u, restored.size());
  check(restored[0], 3, 2 * old_mean[0] + query[0], query[1]);
  check(restored[1], 1, other[0], other[1]);
}

TEST_F(CosineBatchTest, SerializesOnlyCentersWithBatchHistory) {
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  EXPECT_EQ(2u, bundle->count());
  auto mixed = centers;
  train(centers, {x, nx, x});
  mixed.push_back(centers[0]);
  mixed.emplace_back(nx, sizeof(nx));
  ASSERT_EQ(0, IndexCluster::Serialize(meta, mixed, &bundle));
  ASSERT_EQ(3u, bundle->count());
  Centers restored;
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &restored));
  ASSERT_EQ(3u, restored.size());
  EXPECT_TRUE(restored[0].cosine_sum().empty());
  EXPECT_EQ((std::vector<double>{1, 0}), restored[1].cosine_sum());
  EXPECT_TRUE(restored[2].cosine_sum().empty());
  restored[1].set_follows(1);
  EXPECT_TRUE(restored[1].cosine_sum().empty());
  centers[0].mutable_buffer()->assign(reinterpret_cast<const char *>(y),
                                      sizeof(y));
  EXPECT_TRUE(centers[0].cosine_sum().empty());
}

TEST(KmeansCluster, NormalizesBeforeRoundingToHalf) {
  IndexMeta meta(IndexMeta::DT_FP16, 4);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  auto add = [&](float x, float y) {
    Float16 row[4];
    row[0] = x;
    row[1] = y;
    const float norm = 1.f;
    std::memcpy(static_cast<void *>(row + 2), &norm, sizeof(norm));
    features->emplace(row);
  };
  // The sum is (0, 2^-24). Its mean rounds to zero in FP16.
  add(1.f, 0.f);
  add(-1.f, 0.f);
  add(1.f, 0x1p-14f + 0x1p-24f);
  add(-1.f, -0x1p-14f);
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  ASSERT_EQ(0, cluster->mount(features));
  IndexCluster::CentroidList cents;
  cents.emplace_back(features->element(0), meta.element_size());
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  const auto *v = static_cast<const Float16 *>(cents[0].feature());
  EXPECT_EQ(0.f, float(v[0]));
  EXPECT_EQ(1.f, float(v[1]));
}

template <typename T>
void CheckGenericCosineNorm(IndexMeta::DataType type) {
  // Equal directions must route together despite different original norms.
  constexpr size_t coordinates = 37, centers = 35;
  constexpr size_t coordinate_bytes = sizeof(T);
  constexpr size_t dim = coordinates + sizeof(float) / coordinate_bytes;
  IndexMeta meta(type, dim);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  IndexCluster::CentroidList centroids;
  // One FP16 word of this finite float encodes a NaN.
  const uint32_t norm_bits = 0x3f80fe00;
  float awkward_norm;
  std::memcpy(&awkward_norm, &norm_bits, sizeof(awkward_norm));
  const float norms[] = {awkward_norm, 1.0f, 10000.0f};
  for (size_t i = 0; i < centers * 3; ++i) {
    std::vector<T> row(dim, static_cast<T>(0.0f));
    row[i % centers] = static_cast<T>(1.0f);
    std::memcpy(static_cast<void *>(row.data() + coordinates),
                &norms[i / centers], sizeof(float));
    features->emplace(row.data());
    if (i < centers) {
      centroids.emplace_back(row.data(), row.size() * sizeof(T));
    }
  }
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 4U);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  auto threads = std::make_shared<SingleQueueIndexThreads>(2U, false);
  ASSERT_EQ(0, cluster->cluster(threads, centroids));
  ASSERT_EQ(centers, centroids.size());
  std::vector<uint32_t> labels;
  ASSERT_EQ(0, cluster->label(threads, centroids, &labels));
  ASSERT_EQ(centers * 3, labels.size());
  for (size_t i = 0; i < labels.size(); ++i) {
    EXPECT_EQ(i % centers, labels[i]);
    float original_norm;
    std::memcpy(&original_norm,
                static_cast<const T *>(features->element(i)) + coordinates,
                sizeof(original_norm));
    EXPECT_FLOAT_EQ(norms[i / centers], original_norm);
  }
  for (const auto &centroid : centroids) {
    ASSERT_EQ(dim * sizeof(T), centroid.size());
    const auto *row = static_cast<const T *>(centroid.feature());
    float squared_norm = 0;
    for (size_t d = 0; d < coordinates; ++d) {
      squared_norm += float(row[d]) * float(row[d]);
    }
    EXPECT_NEAR(1.0f, squared_norm, 1e-3f);
    float stored_norm;
    std::memcpy(&stored_norm, row + coordinates, sizeof(stored_norm));
    EXPECT_FLOAT_EQ(1.0f, stored_norm);
    EXPECT_EQ(3U, centroid.follows());
  }
}

TEST(KmeansCluster, GenericCosineIgnoresOriginalNorm) {
  CheckGenericCosineNorm<float>(IndexMeta::DT_FP32);
  CheckGenericCosineNorm<Float16>(IndexMeta::DT_FP16);
}

}  // namespace
