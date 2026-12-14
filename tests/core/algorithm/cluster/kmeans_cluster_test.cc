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
#include <random>
#include <gtest/gtest.h>
#include <zvec/ailego/container/params.h>
#include "cluster/cluster_params.h"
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
  constexpr size_t kDim = 2 + sizeof(float) / sizeof(T);
  IndexMeta meta(type, kDim);
  meta.set_metric("Cosine", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  auto point = [](float degrees) {
    const float angle = degrees * 0.01745329252f;
    std::vector<T> row(kDim);
    row[0] = std::cos(angle);
    row[1] = std::sin(angle);
    const float original_norm = 4.25f;
    std::memcpy(row.data() + 2, &original_norm, sizeof(float));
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
    meta.set_meta(type, 4);
    meta.set_extra_meta_size(sizeof(float));
    EXPECT_EQ(IndexError_InvalidArgument, cluster->init(meta, Params()));
  }
}

}  // namespace
