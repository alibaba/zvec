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
#include <random>
#include <gtest/gtest.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/ailego/parallel/thread_pool.h>

#define protected public
#define private public
#include <turbo/algorithm/kmeans.h>

using namespace zvec;

using SmallInnerProductKmeansContext =
    turbo::NumericalInnerProductKmeansContext<float, 2>;
using SmallInnerProductKmeans =
    ailego::LloydCluster<float, ailego::ThreadPool,
                         SmallInnerProductKmeansContext,
                         ailego::NumericalVectorArray<float>>;
using SmallInnerProductKmc2Generator =
    turbo::Kmc2CentroidsGenerator<SmallInnerProductKmeans, ailego::ThreadPool>;

namespace {

struct RejectSecondSubmission {
  struct Group {
    ailego::ClosureHandler pending;
    bool reject = true;
    int submitted = 0;
    bool waited = false;
    void submit(ailego::ClosureHandler task) {
      if (!reject) {
        task->run();
        return;
      }
      if (++submitted == 2) throw std::bad_alloc();
      pending = std::move(task);
    }
    void wait_finish() {
      waited = true;
      if (pending) pending->run();
      pending.reset();
    }
  };
  bool reject = true;
  std::shared_ptr<Group> group;
  auto make_group() {
    group = std::make_shared<Group>();
    group->reject = reject;
    return group;
  }
  size_t count() const {
    return 1;
  }
};

TEST(LloydStatusTest, FailedSubmissionDrainsInitializationAndAssignment) {
  using Pool = RejectSecondSubmission;
  using Algo = turbo::NumericalKmeans<float, Pool>;
  Pool pool;
  Algo algorithm(2, 4);
  float row[4] = {};
  for (int i = 0; i < 65; ++i) {
    row[0] = i;
    algorithm.append(row, 4);
  }
  for (bool af : {false, true}) {
    turbo::Kmc2CentroidsGenerator<Algo, Pool> g;
    g.set_assumption_free(af);
    EXPECT_EQ(ailego::LloydStatus::kNoMemory,
              algorithm.init_centroids(pool, g));
    EXPECT_TRUE(pool.group->waited);
    EXPECT_FALSE(pool.group->pending);
    EXPECT_TRUE(algorithm.centroids().empty());
  }
  ASSERT_EQ(ailego::LloydStatus::kOk, algorithm.init_centroids(pool));
  double cost = -1;
  EXPECT_EQ(ailego::LloydStatus::kNoMemory,
            algorithm.cluster_once(pool, &cost));
  EXPECT_TRUE(pool.group->waited);
  EXPECT_FALSE(pool.group->pending);
  EXPECT_EQ(-1, cost);
  pool.reject = false;
  EXPECT_EQ(ailego::LloydStatus::kOk, algorithm.cluster_once(pool, &cost));
  EXPECT_GE(cost, 0);
}

struct FailingDistance : turbo::NumericalKmeansContext<float> {
  static void Distance(const float *, const float *, size_t, float *) {
    throw std::runtime_error("injected distance failure");
  }
};

TEST(LloydStatusTest, DistinguishesMissingCentroidsFromWorkerExceptions) {
  using Pool = ailego::ThreadPool;
  using Algo = turbo::NumericalKmeans<float, Pool, FailingDistance>;
  Pool pool(1, false);
  Algo algorithm(2, 4);
  const float row[4] = {};
  algorithm.append(row, 4);
  EXPECT_EQ(ailego::LloydStatus::kCentroidMismatch,
            algorithm.init_centroids(pool));
  double cost = -1;
  EXPECT_EQ(ailego::LloydStatus::kCentroidMismatch,
            algorithm.cluster_once(pool, &cost));
  turbo::Kmc2CentroidsGenerator<Algo, Pool> g;
  for (bool af : {false, true}) {
    g.set_assumption_free(af);
    EXPECT_EQ(ailego::LloydStatus::kError, algorithm.init_centroids(pool, g));
    EXPECT_TRUE(algorithm.centroids().empty());
  }
  algorithm.mutable_centroids()->append(row, 4);
  algorithm.mutable_centroids()->append(row, 4);
  EXPECT_EQ(ailego::LloydStatus::kError, algorithm.cluster_once(pool, &cost));
  EXPECT_EQ(-1, cost);
}

}  // namespace

TEST(NumericalInnerProductKmeans, Kmc2UsesCosineWeightForNormalizedVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {1.0f, 0.0f};
  const float feature[] = {0.6f, 0.8f};
  kmeans.mutable_centroids()->append(centroid, 2);

  std::vector<float> centroid_norms;
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, 0.4f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Kmc2UsesNonNegativeWeightForRawVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {3.0f, 4.0f};
  const float feature[] = {6.0f, 8.0f};
  kmeans.mutable_centroids()->append(centroid, 2);

  std::vector<float> centroid_norms;
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, 0.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Kmc2NormalizesEachCandidateCentroid) {
  SmallInnerProductKmeans kmeans(2, 2, true);
  const float centroids[][2] = {{100.0f, 0.0f}, {0.0f, 1.0f}};
  const float feature[] = {0.1f, 1.0f};
  for (const auto &centroid : centroids) {
    kmeans.mutable_centroids()->append(centroid, 2);
  }

  std::vector<float> centroid_norms;
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, std::sqrt(1.01f) - 1.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Afkmc2UsesSphericalWeights) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {1.0f, 0.0f};
  const float features[][2] = {{0.6f, 0.8f}, {-1.0f, 0.0f}};
  kmeans.mutable_centroids()->append(centroid, 2);
  for (const auto &feature : features) {
    kmeans.append(feature, 2);
  }

  float weights[2] = {};
  SmallInnerProductKmc2Generator::UpdateMatrixScores(&kmeans, 0, 1, weights);

  EXPECT_NEAR(weights[0], 0.4f, 1e-6f);
  EXPECT_NEAR(weights[1], 2.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans, Afkmc2UsesNonNegativeWeightForRawVectors) {
  SmallInnerProductKmeans kmeans(1, 2, true);
  const float centroid[] = {3.0f, 4.0f};
  const float feature[] = {6.0f, 8.0f};
  kmeans.mutable_centroids()->append(centroid, 2);
  kmeans.append(feature, 2);

  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateCacheScores(&kmeans, &weight);

  EXPECT_NEAR(weight, 0.0f, 1e-6f);
}

TEST(NumericalInnerProductKmeans,
     Afkmc2UsesUniformProbabilitiesForZeroWeights) {
  std::vector<float> probabilities = {0.0f, 0.0f};

  SmallInnerProductKmc2Generator::NormalizeProbabilities(&probabilities);

  ASSERT_EQ(2u, probabilities.size());
  EXPECT_FLOAT_EQ(0.5f, probabilities[0]);
  EXPECT_FLOAT_EQ(0.5f, probabilities[1]);
}

TEST(NumericalInnerProductKmeans, NonSphericalKmc2KeepsInnerProductScore) {
  SmallInnerProductKmeans kmeans(1, 2, false);
  const float centroid[] = {1.0f, 0.0f};
  const float feature[] = {0.6f, 0.8f};
  kmeans.mutable_centroids()->append(centroid, 2);

  std::vector<float> centroid_norms;
  SmallInnerProductKmc2Generator::UpdateCentroidNorms(&kmeans, &centroid_norms);
  float weight = 0.0f;
  SmallInnerProductKmc2Generator::UpdateBenchScores(
      &kmeans, feature, centroid_norms.data(), &weight);

  EXPECT_NEAR(weight, -0.6f, 1e-6f);
}

TEST(NumericalKmeans, FP32_General) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, FP16_General) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<ailego::Float16, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(0.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<ailego::Float16, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, INT8_General) {
  const size_t DIMENSION = 20 * 4;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalKmeans<int8_t, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-127, 127);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<int8_t, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = (int8_t)dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NibbleKmeans, INT4_General) {
  const size_t DIMENSION = 32;
  const size_t K_VALUE = 63;
  const size_t COUNT = 40000u;

  turbo::NumericalKmeans<int8_t, ailego::ThreadPool> kmeans1;
  turbo::NibbleKmeans<int32_t, ailego::ThreadPool> kmeans2;
  kmeans1.reset(K_VALUE, DIMENSION);
  kmeans2.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-8, 7);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::NumericalVector<int8_t> vec1(DIMENSION);
    ailego::NibbleVector<int32_t> vec2(DIMENSION);

    for (size_t j = 0; j < DIMENSION; ++j) {
      int8_t val = (int8_t)dist(gen);
      vec1[j] = val;
      vec2.set(j, val);
    }
    kmeans1.append(vec1.data(), vec1.size());
    kmeans2.append(vec2.data(), vec2.size());
  }

  ailego::ThreadPool pool;
  {
    const turbo::NumericalKmeans<int8_t, ailego::ThreadPool> &kmeans1_ref =
        kmeans1;
    turbo::Kmc2CentroidsGenerator<decltype(kmeans1_ref), ailego::ThreadPool> g;

    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans1.init_centroids(pool));

    g.set_chain_length(20);
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans1.init_centroids(pool, g));

    g.set_assumption_free(true);
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans1.init_centroids(pool, g));

    // Shared centroids
    auto centroids = kmeans1.centroids();
    for (size_t i = 0; i < centroids.count(); ++i) {
      ailego::NibbleVector<int8_t> nvec;
      nvec.assign(centroids[i], centroids.dimension());
      kmeans2.mutable_centroids()->append(
          reinterpret_cast<const uint32_t *>(nvec.data()), nvec.dimension());
    }
  }

  double prev_sse1 = 0.0;
  double prev_sse2 = 0.0;
  for (size_t i = 0; i < 18; ++i) {
    double sse1 = 0.0;
    double sse2 = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans1.cluster_once(pool, &sse1));
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans2.cluster_once(pool, &sse2));
    printf("1: (%zu) SSE: %f -> %f = %f\n", i, prev_sse1, sse1,
           sse1 - prev_sse1);
    printf("2: (%zu) SSE: %f -> %f = %f\n", i, prev_sse2, sse2,
           sse2 - prev_sse2);
    prev_sse1 = sse1;
    prev_sse2 = sse2;
  }

  auto &cluster1 = kmeans1.context().clusters();
  auto &cluster2 = kmeans2.context().clusters();
  for (size_t i = 0; i < cluster1.size(); ++i) {
    // printf("(%zu) INT8 %f: %zu\n", i, cluster1[i].cost(),
    //        cluster1[i].count());
    // printf("(%zu) INT4 %f: %zu\n", i, cluster2[i].cost(),
    //        cluster2[i].count());

    for (size_t j = 0; j < cluster1[i].accum_.size(); ++j) {
      EXPECT_DOUBLE_EQ(cluster1[i].accum_[j], cluster2[i].accum_[j]);
    }
  }
}

TEST(NumericalKmeans, FP32_General_InnerProduct) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalInnerProductKmeansContext, NormalizeFloatingPointCentroid) {
  float centroid[] = {3.0f, 4.0f};
  float norm = 0.0f;

  turbo::NumericalInnerProductKmeansContext<float>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 5.0f);
  EXPECT_FLOAT_EQ(centroid[0], 0.6f);
  EXPECT_FLOAT_EQ(centroid[1], 0.8f);
}

TEST(NumericalKmeansContext, NormalizeFloatingPointCentroid) {
  float centroid[] = {3.0f, 4.0f};
  float norm = 0.0f;

  turbo::NumericalKmeansContext<float>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 5.0f);
  EXPECT_FLOAT_EQ(centroid[0], 0.6f);
  EXPECT_FLOAT_EQ(centroid[1], 0.8f);
}

TEST(NumericalKmeansContext, KeepIntegerCentroidUnchanged) {
  int8_t centroid[] = {3, 4};
  float norm = 1.0f;

  turbo::NumericalKmeansContext<int8_t>::Norm2(centroid, 2, &norm);

  EXPECT_FLOAT_EQ(norm, 0.0f);
  EXPECT_EQ(centroid[0], 3);
  EXPECT_EQ(centroid[1], 4);
}

TEST(NumericalKmeans, FP16_General_InnerProduct) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<ailego::Float16, ailego::ThreadPool>
      kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<ailego::Float16, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, INT8_General_InnerProduct) {
  const size_t DIMENSION = 20 * 4;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<int8_t, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(-127, 127);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<int8_t, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = (int8_t)dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}

TEST(NumericalKmeans, FP32_General_InnerProduct_Spherical) {
  const size_t DIMENSION = 20;
  const size_t K_VALUE = 20;
  const size_t COUNT = 20000u;

  turbo::NumericalInnerProductKmeans<float, ailego::ThreadPool> kmeans;
  kmeans.reset(K_VALUE, DIMENSION, true);

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dist(-1.0, 1.0);

  for (size_t i = 0; i < COUNT; ++i) {
    ailego::FixedVector<float, DIMENSION> vec;
    for (size_t j = 0; j < DIMENSION; ++j) {
      vec[j] = dist(gen);
    }
    kmeans.append(vec.data(), vec.size());
  }

  ailego::ThreadPool pool;
  double prev_sse = 0.0;
  for (size_t i = 0; i < 20; ++i) {
    double sse = 0.0;
    ASSERT_EQ(ailego::LloydStatus::kOk, kmeans.cluster_once(pool, &sse));
    printf("(%zu) SSE: %f -> %f = %f\n", i, prev_sse, sse, sse - prev_sse);
    prev_sse = sse;
  }

  for (auto &it : kmeans.context().clusters()) {
    printf("%f: %zu\n", it.cost(), it.count());
  }
}
