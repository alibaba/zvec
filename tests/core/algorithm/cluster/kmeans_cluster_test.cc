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

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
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
  // Direct consumers must be able to score the stored centroid as-is.
  auto metric = IndexFactory::CreateMetric("Cosine");
  ASSERT_NE(nullptr, metric);
  ASSERT_EQ(0, metric->init(meta, Params()));
  auto distance = metric->distance();
  ASSERT_TRUE(distance);
  float score = -1.f;
  distance(cents[0].feature(), point(0.f).data(), kDim, &score);
  EXPECT_NEAR(0.f, score, 1e-6f);

  std::vector<uint32_t> labels;
  ASSERT_EQ(0, cluster->label(threads, cents, &labels));
  EXPECT_EQ((std::vector<uint32_t>{0, 0, 1}), labels);
  ASSERT_EQ(0, cluster->classify(threads, cents));
  EXPECT_EQ(2u, cents[0].similars().size());
  EXPECT_EQ(1u, cents[1].similars().size());
}

TEST(KmeansCluster, ReturnsUnitCentroidsForCosineDistances) {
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
  const float a[] = {1, 0, 7}, b[] = {-1, 0, 9}, seed[] = {0, 1, 5};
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
  EXPECT_EQ(0, std::memcmp(cents[0].feature(), seed, sizeof(seed)));
  EXPECT_EQ(0, std::memcmp(cents[1].feature(), seed, sizeof(seed)));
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
  ASSERT_EQ(0, cluster->reset());
  ASSERT_EQ(0, cluster->cleanup());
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

class CosineBatchTest : public testing::Test {
 protected:
  IndexMeta meta{IndexMeta::DT_FP32, 3};
  IndexThreads::Pointer threads =
      std::make_shared<SingleQueueIndexThreads>(1, false);
  const float x[3]{1, 0, 1}, nx[3]{-1, 0, 1}, y[3]{0, 1, 1};
  IndexCluster::CentroidList centers{IndexCluster::Centroid(x, sizeof(x))};
  IndexCluster::Pointer cluster =
      IndexFactory::CreateCluster("BatchKmeansCluster");

  void SetUp() override {
    meta.set_metric("Cosine", 0, Params());
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, Params()));
  }

  void train(std::initializer_list<const float *> rows) {
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    for (auto row : rows) features->emplace(row);
    ASSERT_EQ(0, cluster->mount(features));
    ASSERT_EQ(0, cluster->cluster(threads, centers));
  }

  void check(size_t count, float sx, float sy) {
    ASSERT_EQ(1u, centers.size());
    EXPECT_EQ(count, centers[0].follows());
    const auto *v = static_cast<const float *>(centers[0].feature());
    const float length = std::hypot(sx, sy);
    EXPECT_NEAR(sx / length, v[0], 1e-6f);
    EXPECT_NEAR(sy / length, v[1], 1e-6f);
    EXPECT_FLOAT_EQ(1.f, v[2]);
  }
};

TEST_F(CosineBatchTest, WeightsUnitCentroidByFollowsAcrossBatches) {
  train({x, nx, x});
  check(3, 1, 0);
  IndexBundle::Pointer bundle;
  ASSERT_EQ(0, IndexCluster::Serialize(meta, centers, &bundle));
  ASSERT_EQ(0, IndexCluster::Deserialize(meta, bundle, &centers));

  // Three observations contribute 3x. Adding y gives atan(1/3) = 18.43 degrees.
  train({y});
  check(4, 3, 1);
}

TEST_F(CosineBatchTest, WeightsRetainedDirectionAfterCancellation) {
  train({x, nx});
  check(2, 1, 0);
  ASSERT_EQ(0, cluster->reset());

  // Cancellation retains x with two observations. Adding y gives 26.57 degrees.
  train({y});
  check(3, 2, 1);
}

TEST_F(CosineBatchTest, NonFiniteSumKeepsPreviousCenter) {
  const float invalid[] = {std::numeric_limits<float>::infinity(), 0, 1};
  train({x, invalid});
  EXPECT_EQ(0, std::memcmp(centers[0].feature(), x, sizeof(x)));
}

std::array<Float16, 4> HalfPoint(float x, float y, float norm = 1.f) {
  std::array<Float16, 4> row{x, y, 0.f, 0.f};
  std::memcpy(static_cast<void *>(row.data() + 2), &norm, sizeof(norm));
  return row;
}

TEST(KmeansCluster, NormalizesBeforeRoundingToHalf) {
  IndexMeta meta(IndexMeta::DT_FP16, 4);
  meta.set_metric("Cosine", 0, Params());
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  constexpr float t = 0x1p-14f, s = 0x1p-24f;
  for (float dx : {0.f, 5.f}) {
    SCOPED_TRACE(dx);
    // The sum is (dx, 1) * 2^-24. Rounding the mean to half first
    // loses both coordinates for dx=0 and the y coordinate for dx=5.
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    features->emplace(HalfPoint(1, t + s).data());
    features->emplace(HalfPoint(-1, -t).data());
    features->emplace(HalfPoint(t + dx * s, 1).data());
    features->emplace(HalfPoint(-t, -1).data());
    ASSERT_EQ(0, cluster->mount(features));
    IndexCluster::CentroidList cents;
    cents.emplace_back(features->element(0), meta.element_size());
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    ASSERT_EQ(1u, cents.size());
    const auto *v = static_cast<const Float16 *>(cents[0].feature());
    const float length = std::hypot(dx, 1.f);
    EXPECT_NEAR(dx / length, float(v[0]), 1e-3);
    EXPECT_NEAR(1.f / length, float(v[1]), 1e-3);

    // For a +y query the trained center must beat a competitor at y=0.1.
    cents.emplace_back(HalfPoint(std::sqrt(.99f), .1f).data(),
                       meta.element_size());
    auto query = std::make_shared<CompactIndexFeatures>(meta);
    query->emplace(HalfPoint(0, 1).data());
    ASSERT_EQ(0, cluster->mount(query));
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ((std::vector<uint32_t>{0}), labels);
  }
}

TEST(KmeansCluster, TinyOriginalNormDoesNotScaleHalfBatchHistory) {
  IndexMeta meta(IndexMeta::DT_FP16, 4);
  meta.set_metric("Cosine", 0, Params());
  IndexCluster::CentroidList centers;
  centers.emplace_back(HalfPoint(1, 0, 0x1p-20f).data(), meta.element_size());
  centers[0].set_follows(1);
  auto rows = std::make_shared<CompactIndexFeatures>(meta);
  rows->emplace(HalfPoint(0, 1).data());
  auto cluster = IndexFactory::CreateCluster("BatchKmeansCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  ASSERT_EQ(0, cluster->mount(rows));
  ASSERT_EQ(
      0, cluster->cluster(std::make_shared<SingleQueueIndexThreads>(1, false),
                          centers));
  const auto *v = static_cast<const Float16 *>(centers[0].feature());
  EXPECT_NEAR(std::sqrt(0.5f), float(v[0]), 1e-3);
  EXPECT_NEAR(std::sqrt(0.5f), float(v[1]), 1e-3);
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
