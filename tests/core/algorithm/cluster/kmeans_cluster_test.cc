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
#include <string>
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
  // Odd coordinate count also exercises unaligned trailing floats for FP16.
  static constexpr size_t kCoords = 3;
  static constexpr size_t kNormBytes = sizeof(float);
  static constexpr size_t kDim = kCoords + kNormBytes / sizeof(T);
  IndexMeta meta(type, kDim);
  meta.set_metric("Cosine", 0, Params());
  auto point = [](float degrees, float original_norm) {
    const float angle = degrees * 0.01745329252f;
    std::vector<T> row(kDim, static_cast<T>(0.f));
    row[0] = std::cos(angle);
    row[1] = std::sin(angle);
    std::memcpy(static_cast<void *>(row.data() + kCoords), &original_norm,
                kNormBytes);
    return row;
  };
  // One FP16 halfword of this finite float encodes a NaN; trailing norms must
  // never enter accumulation or routing.
  const uint32_t norm_bits = 0x3f80fe00;
  float awkward_norm;
  std::memcpy(&awkward_norm, &norm_bits, sizeof(awkward_norm));

  // After the first update the mean of +/-54 deg has length cos(54 deg).
  // Without re-normalization, +54 switches to B at 110 deg on iteration 2.
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  features->emplace(point(-54.f, awkward_norm).data());
  features->emplace(point(54.f, 10000.f).data());
  features->emplace(point(110.f, 4.25f).data());
  IndexCluster::CentroidList cents;
  cents.emplace_back(point(0.f, awkward_norm).data(), meta.element_size());
  cents.emplace_back(point(110.f, 4.25f).data(), meta.element_size());

  auto cluster = IndexFactory::CreateCluster(name);
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  params.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2u);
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
  float score = -1.f;
  metric->distance()(cents[0].feature(), point(0.f, 1.f).data(), kDim, &score);
  EXPECT_NEAR(0.f, score, 1e-6f);
  float stored_norm = 0.f;
  std::memcpy(&stored_norm,
              static_cast<const T *>(cents[0].feature()) + kCoords, kNormBytes);
  EXPECT_FLOAT_EQ(1.f, stored_norm);

  std::vector<uint32_t> labels;
  ASSERT_EQ(0, cluster->label(threads, cents, &labels));
  EXPECT_EQ((std::vector<uint32_t>{0, 0, 1}), labels);
  ASSERT_EQ(0, cluster->classify(threads, cents));
  EXPECT_EQ(2u, cents[0].similars().size());
  EXPECT_EQ(1u, cents[1].similars().size());
}

TEST(KmeansCluster, ReturnsUnitCentroidsForCosineDistances) {
  for (const char *name :
       {"KmeansCluster", "BatchKmeansCluster", "OptKmeansCluster"}) {
    SCOPED_TRACE(name);
    CheckCosineRouting<float>(IndexMeta::DT_FP32, name);
    CheckCosineRouting<Float16>(IndexMeta::DT_FP16, name);
  }
}

class CosineClusterTest : public testing::TestWithParam<std::string> {};

INSTANTIATE_TEST_SUITE_P(Clusterers, CosineClusterTest,
                         testing::Values("KmeansCluster", "OptKmeansCluster"));

TEST_P(CosineClusterTest, PreservesCosineDirectionForDegenerateClusters) {
  IndexMeta meta(IndexMeta::DT_FP32, 3);
  meta.set_metric("Cosine", 0, Params());
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  auto cluster = IndexFactory::CreateCluster(GetParam());
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));

  // Cancelling cluster (0) and empty cluster (1) both keep their direction.
  const float a[] = {1, 0, 7}, b[] = {-1, 0, 9}, seed[] = {0, 1, 5};
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  features->emplace(a);
  features->emplace(b);
  IndexCluster::CentroidList cents(2,
                                   IndexCluster::Centroid(seed, sizeof(seed)));
  ASSERT_EQ(0, cluster->mount(features));
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(2u, cents[0].follows());
  EXPECT_EQ(0u, cents[1].follows());
  const bool opt = GetParam() == "OptKmeansCluster";
  const float expected[] = {0, 1, opt ? 1.f : 5.f};
  EXPECT_EQ(0, std::memcmp(cents[0].feature(), expected, sizeof(expected)));
  EXPECT_EQ(0, std::memcmp(cents[1].feature(), expected, sizeof(expected)));

  // Non-finite sums also keep the previous direction.
  const float invalid[] = {std::numeric_limits<float>::infinity(), 0, 1};
  auto bad_features = std::make_shared<CompactIndexFeatures>(meta);
  bad_features->emplace(a);
  bad_features->emplace(invalid);
  IndexCluster::CentroidList single{IndexCluster::Centroid(a, sizeof(a))};
  ASSERT_EQ(0, cluster->mount(bad_features));
  ASSERT_EQ(0, cluster->cluster(threads, single));
  ASSERT_EQ(1u, single.size());
  const float previous[] = {1, 0, opt ? 1.f : 7.f};
  EXPECT_EQ(0, std::memcmp(single[0].feature(), previous, sizeof(previous)));
}

TEST_P(CosineClusterTest, RejectsInvalidCosineLayout) {
  auto cluster = IndexFactory::CreateCluster(GetParam());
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

TEST_P(CosineClusterTest, AcceptsTurboCosineRecords) {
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
    const float a[] = {0, 0, 0, 2}, b[] = {0, 0, 0, -3};
    IndexCluster::CentroidList cents;
    std::string row(meta.element_size(), '\0');
    for (auto v : {a, b}) {
      quantizer->quantize_data(v, row.data());
      cents.emplace_back(row.data(), row.size());
    }
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    features->emplace(cents[1].feature());
    features->emplace(cents[0].feature());
    features->emplace(cents[1].feature());

    auto cluster = IndexFactory::CreateCluster(GetParam());
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, Params()));
    ASSERT_EQ(0, cluster->mount(features));
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    ASSERT_EQ(2u, cents.size());
    for (const auto &centroid : cents) {
      ASSERT_EQ(meta.element_size(), centroid.size());
      float norm;
      std::memcpy(&norm,
                  centroid.buffer().data() + centroid.size() - sizeof(norm),
                  sizeof(norm));
      EXPECT_FLOAT_EQ(1.f, norm);
    }
    EXPECT_EQ(1u, cents[0].follows());
    EXPECT_EQ(2u, cents[1].follows());
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ((std::vector<uint32_t>{1, 0, 1}), labels);
  }
}

TEST_P(CosineClusterTest, NormalizesBeforeRoundingToHalf) {
  IndexMeta meta(IndexMeta::DT_FP16, 4);
  meta.set_metric("Cosine", 0, Params());
  auto half = [](float x, float y) {
    std::array<Float16, 4> row{x, y, 0.f, 0.f};
    constexpr float norm = 1.f;
    std::memcpy(static_cast<void *>(row.data() + 2), &norm, sizeof(norm));
    return row;
  };
  auto cluster = IndexFactory::CreateCluster(GetParam());
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, Params()));
  auto threads = std::make_shared<SingleQueueIndexThreads>(1, false);
  constexpr float t = 0x1p-14f, s = 0x1p-24f;
  for (float dx : {0.f, 5.f}) {
    SCOPED_TRACE(dx);
    // The sum is (dx, 1) * 2^-24; rounding the mean to half first loses y.
    auto features = std::make_shared<CompactIndexFeatures>(meta);
    features->emplace(half(1, t + s).data());
    features->emplace(half(-1, -t).data());
    features->emplace(half(t + dx * s, 1).data());
    features->emplace(half(-t, -1).data());
    ASSERT_EQ(0, cluster->mount(features));
    IndexCluster::CentroidList cents{
        IndexCluster::Centroid(features->element(0), meta.element_size())};
    ASSERT_EQ(0, cluster->cluster(threads, cents));
    const auto *v = static_cast<const Float16 *>(cents[0].feature());
    const float len = std::hypot(dx, 1.f);
    EXPECT_NEAR(dx / len, float(v[0]), 1e-3);
    EXPECT_NEAR(1.f / len, float(v[1]), 1e-3);

    cents.emplace_back(half(std::sqrt(.99f), .1f).data(), meta.element_size());
    auto query = std::make_shared<CompactIndexFeatures>(meta);
    query->emplace(half(0, 1).data());
    ASSERT_EQ(0, cluster->mount(query));
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ((std::vector<uint32_t>{0}), labels);
  }
}

}  // namespace
