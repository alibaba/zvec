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
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <list>
#include <random>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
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

using Status = ailego::LloydStatus;
struct LloydPoolScope {
  ailego::MemoryLimitPool &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ~LloydPoolScope() {
    EXPECT_EQ(0, pool.init(previous));
  }
};

TEST(KmeansContext, ResetsWithinSingleRoundBudget) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  ailego::MemoryReservation filler;
  ASSERT_GT(pool.available(), 192UL << 10);
  filler.add(pool.available() - (192UL << 10));
  const size_t baseline = pool.external_used();

  auto check = [&](auto context) {
    // One set of double accumulators needs 128 KiB. Two cannot coexist.
    constexpr size_t kDim = 2048;
    constexpr size_t kClusters = 8;
    using Store = typename decltype(context)::StoreType;
    std::array<Store, kDim> row{};
    row.fill(1);
    ASSERT_NO_THROW(context.reset(kClusters, kDim));
    const size_t used = pool.external_used();
    ASSERT_GE(used - baseline, kClusters * kDim * sizeof(double));
    for (size_t round = 0; round < 3; ++round) {
      context[0].append(row.data(), kDim, 3.0f);
      ASSERT_NO_THROW(context.reset(kClusters, kDim));
      EXPECT_EQ(used, pool.external_used());
      EXPECT_EQ(0u, context[0].count());
      EXPECT_DOUBLE_EQ(0.0, context[0].cost());
      std::array<Store, kDim> zero{};
      context[0].append(zero.data(), kDim, 0.0f);
      context[0].centroid(zero.data(), kDim);
      EXPECT_EQ(Store{}, zero[0]);
    }
  };
  check(turbo::NumericalKmeansContext<float>::BudgetedContext{});
  check(turbo::NumericalInnerProductKmeansContext<float>::BudgetedContext{});
  check(turbo::NibbleKmeansContext<int32_t>::BudgetedContext{});
  check(turbo::NibbleInnerProductKmeansContext<int32_t>::BudgetedContext{});
  EXPECT_EQ(baseline, pool.external_used());
}


class TestLloydMatrix : public ailego::LloydClusterMatrixStorage {
 public:
  int write(size_t offset, const void *data, size_t bytes) override {
    if (error) return error;
    write_usage = ailego::MemoryLimitPool::get_instance().external_used();
    contents.resize(offset + bytes);
    std::memcpy(contents.data() + offset, data, bytes);
    return 0;
  }
  int read(size_t offset, void *out, size_t bytes) const override {
    if (error) return error;
    ++reads;
    read_usage = ailego::MemoryLimitPool::get_instance().external_used();
    if (offset > contents.size() || bytes > contents.size() - offset) return -1;
    std::memcpy(out, contents.data() + offset, bytes);
    return 0;
  }
  int error{0};
  size_t write_usage{0};
  mutable std::atomic<size_t> reads{0};
  mutable std::atomic<size_t> read_usage{0};
  std::vector<char> contents;
};

TEST(LloydMatrix, ChargesOnlyLiveBatchesAndPreservesLayout) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  ailego::ThreadPool threads(1, false);
  constexpr size_t dim = 256;
  const size_t baseline = pool.external_used();
  auto check = [&](auto &algorithm, size_t row_bytes, bool budgeted) {
    using Algorithm = std::decay_t<decltype(algorithm)>;
    using Store = typename Algorithm::StoreType;
    const size_t batch = Algorithm::BatchCount * row_bytes;
    auto matrix = std::make_shared<TestLloydMatrix>();
    EXPECT_EQ(budgeted, Algorithm::kBudgeted);
    algorithm.prepare_features(2 * Algorithm::BatchCount, matrix);
    std::vector<Store> row(row_bytes / sizeof(Store));
    for (size_t i = 0; i < row.size(); ++i) row[i] = static_cast<Store>(i % 7);
    for (size_t i = 0; i < 2 * Algorithm::BatchCount; ++i) {
      algorithm.append(row.data(), dim);
    }
    ASSERT_EQ(0, algorithm.matrix_status());
    ASSERT_EQ(2 * batch, matrix->contents.size());
    const size_t write = matrix->write_usage - baseline;
    if (budgeted) {
      // Both feature_cache_ and writer_ are live during flush.
      EXPECT_GE(write, 2 * batch);
      EXPECT_LT(write, 3 * batch);
    } else {
      EXPECT_EQ(0u, write);
    }

    ASSERT_EQ(Status::kOk, algorithm.init_centroids(threads));
    ASSERT_EQ(0, algorithm.matrix_status());
    // Only the resident centroid remains charged after initialization.
    const size_t resident_after_init = pool.external_used() - baseline;
    if (budgeted) {
      EXPECT_GE(resident_after_init, row_bytes);
      EXPECT_LT(resident_after_init, batch);
      const size_t first_read = matrix->read_usage.load() - baseline;
      EXPECT_GE(first_read, batch);
      EXPECT_LT(first_read, 2 * batch);
    } else {
      EXPECT_EQ(0u, resident_after_init);
      EXPECT_EQ(0u, matrix->read_usage.load() - baseline);
    }
    // More than one batch of samples forces both blocks to be read. Each
    // block is read once even when many of its rows are sampled.
    using Generator =
        turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool>;
    {
      typename Algorithm::ContainerType benches(dim);
      matrix->reads = 0;
      ASSERT_TRUE(Generator::RandomSelectBenches(
          &algorithm, Algorithm::BatchCount + 1, &benches));
      EXPECT_EQ(2u, matrix->reads.load());
      EXPECT_EQ(Algorithm::BatchCount + 1, benches.count());
      const size_t second_read = matrix->read_usage.load() - baseline;
      if (budgeted) {
        EXPECT_GE(second_read, resident_after_init + 3 * batch);
        EXPECT_LT(second_read, resident_after_init + 4 * batch);
      } else {
        EXPECT_EQ(0u, second_read);
      }
    }
    // Temporary benches and read scratch are released; resident centroid stays.
    EXPECT_EQ(baseline + resident_after_init, pool.external_used());
    ASSERT_EQ(1u, algorithm.centroids().count());
    EXPECT_EQ(0, std::memcmp(algorithm.centroids()[0], row.data(), row_bytes));
    double cost = -1;
    ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
    EXPECT_DOUBLE_EQ(0.0, cost);
    EXPECT_EQ(2 * Algorithm::BatchCount, algorithm.context()[0].count());
    if (budgeted) {
      EXPECT_GE(pool.external_used() - baseline,
                2 * row_bytes + dim * sizeof(double));
    } else {
      EXPECT_EQ(baseline, pool.external_used());
    }
  };
  using Dense = turbo::NumericalKmeans<float, ailego::ThreadPool>;
  using Packed = turbo::NibbleKmeans<int32_t, ailego::ThreadPool>;
  {
    Dense dense(1, dim);
    Packed packed(1, dim);
    check(dense, dim * sizeof(float), false);
    check(packed, dim / 2, false);
  }
  {
    Dense::BudgetedCluster dense(1, dim);
    check(dense, dim * sizeof(float), true);
  }
  {
    Packed::BudgetedCluster packed(1, dim);
    check(packed, dim / 2, true);
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydMatrix, PreservesStorageErrorsUntilReset) {
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  ailego::ThreadPool threads(1, false);
  std::array<float, 32> row{};
  Algorithm algorithm(1, row.size());
  auto matrix = std::make_shared<TestLloydMatrix>();
  constexpr int write_error = -101, init_error = -102, worker_error = -103;
  for (int error : {write_error, init_error, worker_error, 0}) {
    SCOPED_TRACE(error);
    algorithm.reset(1, row.size());
    algorithm.prepare_features(Algorithm::BatchCount, matrix);
    matrix->error = error == write_error ? error : 0;
    for (size_t i = 0; i < Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), row.size());
    EXPECT_EQ(matrix->error, algorithm.matrix_status());
    EXPECT_EQ(matrix->error ? 0u : Algorithm::BatchCount,
              algorithm.feature_matrix_count());
    matrix->error = error == init_error ? error : 0;
    EXPECT_EQ((error == 0 || error == worker_error) ? Status::kOk
                                                    : Status::kStorageError,
              algorithm.init_centroids(threads));
    EXPECT_EQ(error == worker_error ? 0 : error, algorithm.matrix_status());
    matrix->error = error == worker_error ? error : 0;
    double cost = 0.0;
    EXPECT_EQ(error == 0 ? Status::kOk : Status::kStorageError,
              algorithm.cluster_once(threads, &cost));
    EXPECT_EQ(error, algorithm.matrix_status());
  }
}

TEST(LloydMatrix, RejectsOverBudgetBatchesAndReleasesScratch) {
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t dim = 256;
  constexpr size_t batch = Algorithm::BatchCount * dim * sizeof(float);
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  ailego::ThreadPool threads(1, false);
  const size_t baseline = pool.external_used();
  std::array<float, dim> row{};
  auto matrix = std::make_shared<TestLloydMatrix>();
  {
    Algorithm algorithm(1, dim);
    algorithm.prepare_features(Algorithm::BatchCount, matrix);
    for (size_t i = 1; i < Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), dim);
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), batch / 2);
    filler.add(pool.available() - batch / 2);
    // Synchronous import propagates allocation failure to the training caller.
    EXPECT_THROW(algorithm.append(row.data(), dim), std::bad_alloc);
    EXPECT_TRUE(matrix->contents.empty());
    EXPECT_EQ(0u, algorithm.feature_matrix_count());
  }
  EXPECT_EQ(baseline, pool.external_used());
  {
    Algorithm algorithm(1, dim);
    algorithm.prepare_features(Algorithm::BatchCount + 1, matrix);
    for (size_t i = 0; i <= Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), dim);
    ASSERT_EQ(1u, algorithm.feature_cache().count());
    EXPECT_LT(pool.external_used() - baseline, batch / 2);
    algorithm.mutable_centroids()->append(row.data(), dim);
    // Staging is already gone. One read buffer fits, but two do not.
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), batch * 3 / 2);
    filler.add(pool.available() - batch * 3 / 2);
    double cost = 0;
    EXPECT_EQ(Status::kNoMemory, algorithm.cluster_once(threads, &cost));
    // Both buffers must be admitted before issuing the first read.
    EXPECT_EQ(0u, matrix->read_usage.load());
    EXPECT_EQ(0, algorithm.matrix_status());
    filler.retain_at_most(0);
    ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
    EXPECT_EQ(Algorithm::BatchCount + 1, algorithm.context()[0].count());
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, ChargesCentroidsTransposeAndKmc2Benches) {
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  using Generator =
      turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool>;
  constexpr size_t kCentroids = 64;
  constexpr size_t kDim = 256;
  constexpr size_t kChainLen = 32;
  constexpr size_t kCentroidsBytes = kCentroids * kDim * sizeof(float);
  constexpr size_t kBenchesBytes = kChainLen * kDim * sizeof(float);

  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  ailego::ThreadPool threads(2, false);
  const size_t baseline = pool.external_used();

  std::vector<float> row(kDim, 1.0f);
  {
    Algorithm algorithm(kCentroids, kDim);
    auto matrix = std::make_shared<TestLloydMatrix>();
    algorithm.prepare_features(2 * Algorithm::BatchCount, matrix);
    for (size_t i = 0; i < 2 * Algorithm::BatchCount; ++i) {
      row[0] = static_cast<float>(i);
      algorithm.append(row.data(), kDim);
    }
    ASSERT_EQ(0, algorithm.matrix_status());

    // Both K-MC2 generators release temporary benches and scores on failure.
    for (bool assumption_free : {false, true}) {
      SCOPED_TRACE(assumption_free);
      Algorithm small(kCentroids, kDim);
      auto small_matrix = std::make_shared<TestLloydMatrix>();
      small.prepare_features(Algorithm::BatchCount, small_matrix);
      for (size_t i = 0; i < Algorithm::BatchCount; ++i) {
        row[0] = static_cast<float>(i);
        small.append(row.data(), kDim);
      }
      // Include actual string capacity and allocator overhead in the baseline.
      small.mutable_centroids()->reserve(kCentroids);
      const size_t before_init = pool.external_used();
      {
        ailego::MemoryReservation filler;
        // Allow the first read + reverse transpose and half a bench.
        constexpr size_t batch = Algorithm::BatchCount * kDim * sizeof(float);
        constexpr size_t remaining = 2 * batch + kBenchesBytes / 2;
        ASSERT_GT(pool.available(), remaining);
        filler.add(pool.available() - remaining);
        Generator gen;
        gen.set_chain_length(kChainLen);
        gen.set_assumption_free(assumption_free);
        EXPECT_EQ(Status::kNoMemory, small.init_centroids(threads, gen));
        EXPECT_EQ(0u, small.centroids().count());
        // The first center, optional AF scoring and the bench read all ran.
        EXPECT_EQ(assumption_free ? 3u : 2u, small_matrix->reads.load());
      }
      // All temporary benches, scores and probabilities were released.
      EXPECT_EQ(before_init, pool.external_used());
    }
    EXPECT_GE(pool.external_used(), baseline);

    // Successful KMC2 init charges centroids_ while releasing benches.
    Generator gen;
    gen.set_chain_length(kChainLen);
    gen.set_assumption_free(false);
    ASSERT_EQ(Status::kOk, algorithm.init_centroids(threads, gen));
    ASSERT_EQ(kCentroids, algorithm.centroids().count());
    const size_t after_init_used = pool.external_used() - baseline;
    EXPECT_GE(after_init_used, kCentroidsBytes);

    // Insufficient headroom for centroids_matrix_ + context_ rejects
    // cluster_once() with kNoMemory and leaves no leaked temporary memory.
    const size_t before_oom_cluster = pool.external_used();
    {
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), kCentroidsBytes / 2);
      filler.add(pool.available() - kCentroidsBytes / 2);
      double cost = 0.0;
      EXPECT_EQ(Status::kNoMemory, algorithm.cluster_once(threads, &cost));
    }
    EXPECT_LE(pool.external_used(), before_oom_cluster + kCentroidsBytes);

    // Sufficient headroom completes cluster_once() and keeps centroids_,
    // centroids_matrix_, and double accumulators charged while alive.
    double cost = 0.0;
    ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
    const size_t expected_resident =
        2 * kCentroidsBytes + kCentroids * kDim * sizeof(double);
    EXPECT_GE(pool.external_used() - baseline, expected_resident);
  }
  // Destruction releases all budgeted containers back to baseline.
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, PagedCentroidsAndConcurrentTrainingReleaseBudgetOnRetry) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(28UL << 20));

  // Single-chunk large-dim test via NumericalKmeans with 256 centroids x 4096.
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t kCentroids = 256;
  constexpr size_t kDim = 4096;
  constexpr size_t kRows = 256;
  ailego::ThreadPool threads(2, false);
  const size_t baseline = pool.external_used();

  auto run_chunk = [&](size_t headroom_bytes) -> bool {
    ailego::MemoryReservation filler;
    if (pool.available() > headroom_bytes) {
      filler.add(pool.available() - headroom_bytes);
    }
    try {
      Algorithm algorithm(kCentroids, kDim);
      auto matrix = std::make_shared<TestLloydMatrix>();
      algorithm.prepare_features(kRows, matrix);
      std::vector<float> row(kDim, 0.0f);
      for (size_t i = 0; i < kRows; ++i) {
        row[i % kDim] = static_cast<float>(i + 1);
        algorithm.append(row.data(), kDim);
        if (algorithm.matrix_status() != 0) return false;
      }
      turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
      gen.set_chain_length(0);
      if (algorithm.init_centroids(threads, gen) != Status::kOk) return false;
      if (algorithm.matrix_status() != 0) return false;
      double cost = 0.0;
      if (algorithm.cluster_once(threads, &cost) != Status::kOk) return false;
      return algorithm.matrix_status() == 0;
    } catch (const std::bad_alloc &) {
      return false;
    }
  };

  // 14 MiB headroom covers 8 MiB accumulators + batch I/O, but NOT the extra
  // 8 MiB for Lloyd centroids_ (4 MiB) + centroids_matrix_ (4 MiB).
  EXPECT_FALSE(run_chunk(14UL << 20));
  EXPECT_EQ(baseline, pool.external_used());

  // 24 MiB headroom covers all 16 MiB of Lloyd resident state + batch scratch.
  EXPECT_TRUE(run_chunk(24UL << 20));
  EXPECT_EQ(baseline, pool.external_used());

  // Multi-threaded multi-chunk overlapping workspaces fail cleanly under tight
  // headroom, release all budget, and succeed once headroom is sufficient.
  auto run_parallel = [&](size_t headroom_bytes) -> int {
    ailego::MemoryReservation filler;
    if (pool.available() > headroom_bytes) {
      filler.add(pool.available() - headroom_bytes);
    }
    constexpr int kWorkers = 4;
    ailego::ThreadPool workers(kWorkers, false);
    auto group = workers.make_group();
    // Keep completed rounds resident even if the host provides fewer
    // threads than requested. A barrier inside the group would deadlock.
    std::array<std::unique_ptr<Algorithm>, kWorkers> live;
    std::atomic<int> failures{0};
    for (int c = 0; c < kWorkers; ++c) {
      group->submit(ailego::Closure::New([&slot = live[c], &failures, c] {
        try {
          ailego::ThreadPool local(1, false);
          // 128 x 512 FP32 per chunk: centroids (256 KiB) + transpose (256 KiB)
          // + double context (512 KiB) = >= 1 MiB per concurrent chunk.
          slot = std::make_unique<Algorithm>(128, 512);
          auto &algo = *slot;
          auto matrix = std::make_shared<TestLloydMatrix>();
          algo.prepare_features(128, matrix);
          std::vector<float> row(512, static_cast<float>(c + 1));
          for (size_t i = 0; i < 128; ++i) {
            row[i % 512] = static_cast<float>(i + c);
            algo.append(row.data(), 512);
          }
          turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
          gen.set_chain_length(4);
          if (algo.init_centroids(local, gen) != Status::kOk) {
            ++failures;
            return;
          }
          double cost = 0.0;
          if (algo.cluster_once(local, &cost) != Status::kOk ||
              algo.matrix_status() != 0) {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        } catch (const std::bad_alloc &) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }));
    }
    group->wait_finish();
    return failures.load(std::memory_order_relaxed);
  };

  // 4 concurrent chunks need >= 4 MiB total; 2 MiB headroom must reject.
  EXPECT_GT(run_parallel(2UL << 20), 0);
  EXPECT_EQ(baseline, pool.external_used());
  EXPECT_EQ(0, run_parallel(16UL << 20));
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(NumericalKmeans, MatrixAssignmentsMatchScalarWithNanAndTies) {
  using Context = turbo::NumericalKmeansContext<float, 4>;
  using Algorithm = ailego::LloydCluster<float, ailego::ThreadPool, Context,
                                         ailego::NumericalVectorArray<float>>;
  ailego::ThreadPool pool(1, false);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  // Duplicate centers occur within and across centroid blocks. The final
  // center also exercises the non-transposed trailing-center path.
  const float centers[] = {nan, 0.0f, 0.0f, 2.0f, nan, 2.0f, 4.0f, nan, 8.0f};
  const float features[] = {
      0.0f, 1.0f, nan,  3.0f, -0.0f, 2.0f,
      5.0f, 8.0f, 9.0f, inf,  -inf,  std::numeric_limits<float>::max(),
      0.0f};
  std::array<size_t, 9> expected{};
  double expected_cost = 0.0;
  for (float feature : features) {
    Algorithm scalar(9, 1);
    for (float center : centers) scalar.mutable_centroids()->append(&center, 1);
    scalar.append(&feature, 1);
    double cost = 0.0;
    ASSERT_EQ(Status::kOk, scalar.cluster_once(pool, &cost));
    expected_cost += cost;
    for (size_t i = 0; i < expected.size(); ++i)
      expected[i] += scalar.context()[i].count();
  }
  EXPECT_EQ((std::array<size_t, 9>{4, 4, 0, 2, 0, 0, 1, 0, 2}), expected);
  Algorithm matrix(9, 1);
  for (float center : centers) matrix.mutable_centroids()->append(&center, 1);
  for (float feature : features) matrix.append(&feature, 1);
  double cost = 0.0;
  ASSERT_EQ(Status::kOk, matrix.cluster_once(pool, &cost));
  EXPECT_DOUBLE_EQ(expected_cost, cost);
  for (size_t i = 0; i < expected.size(); ++i)
    EXPECT_EQ(expected[i], matrix.context()[i].count()) << "centroid=" << i;
}

TEST(LloydBudget, ImportRetiresStagingBeforeEveryTailLength) {
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t dim = 1024, batch = Algorithm::BatchCount;
  constexpr size_t row_bytes = dim * sizeof(float);
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  const size_t baseline = pool.external_used();
  std::vector<float> row(dim);
  for (bool paged : {false, true}) {
    for (size_t blocks = 0; blocks <= 2; ++blocks) {
      const size_t full = blocks * batch;
      const size_t resident = paged ? 0 : full * row_bytes;
      for (size_t tail = 0; tail < batch; ++tail) {
        SCOPED_TRACE(::testing::Message() << "paged=" << paged
                                          << " full=" << full
                                          << " tail=" << tail);
        // Fit the input block and optional writer, with less than a row
        // left for allocator overhead. The tail must reuse that budget.
        const size_t room = resident + (paged ? 2 : 1) * batch * row_bytes +
                            row_bytes / 2;
        ailego::MemoryReservation filler;
        ASSERT_GT(pool.available(), room);
        filler.add(pool.available() - room);
        const size_t before = pool.external_used();
        auto check_charge = [&](size_t payload) {
          const size_t charged = pool.external_used() - before;
          EXPECT_GE(charged, payload);
          EXPECT_LT(charged, payload + row_bytes / 2);
        };
        Algorithm algorithm(1, dim);
        auto matrix = paged ? std::make_shared<TestLloydMatrix>() : nullptr;
        algorithm.prepare_features(full + tail, matrix);
        check_charge(resident);
        for (size_t i = 0; i < full + tail; ++i) {
          row[0] = static_cast<float>(i);
          algorithm.append(row.data(), dim);
          if (i + 1 < full) {
            // First append reserves one batch. Only a paged write needs
            // another block, which is reused until the final write.
            const size_t buffers = paged && i + 1 >= batch ? 2 : 1;
            check_charge(resident + buffers * batch * row_bytes);
          } else {
            check_charge(resident + tail * row_bytes);
          }
        }
        ASSERT_EQ(0, algorithm.matrix_status());
        EXPECT_EQ(full, algorithm.feature_matrix_count());
        if (paged) EXPECT_EQ(full * row_bytes, matrix->contents.size());
        ASSERT_EQ(tail, algorithm.feature_cache().count());
        for (size_t i = 0; i < tail; ++i) {
          EXPECT_EQ(static_cast<float>(full + i),
                    algorithm.feature_cache()[i][0]);
        }
        algorithm.release_training_matrices();
        EXPECT_EQ(before, pool.external_used());
      }
    }
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, TailOnlyUsesOneResidentRowCache) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  const size_t baseline = pool.external_used();
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t dim = 256, count = 17, payload = count * dim * sizeof(float);
  std::array<float, dim> row{};
  {
    Algorithm algorithm(1, dim);
    ailego::MemoryReservation filler;
    filler.add(pool.available() - payload * 3 / 2);
    const size_t before = pool.external_used();
    algorithm.prepare_features(count);
    for (size_t i = 0; i < count; ++i) algorithm.append(row.data(), dim);
    EXPECT_EQ(0u, algorithm.feature_matrix_count());
    EXPECT_EQ(count, algorithm.feature_cache().count());
    EXPECT_GE(pool.external_used() - before, payload);
    EXPECT_LT(pool.external_used() - before, payload * 3 / 2);
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, SingleBatchBudgetProcessesEveryBlockAfterRetry) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  const size_t baseline = pool.external_used();
  using Algorithm =
      turbo::NumericalInnerProductKmeans<float,
                                         ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t dim = 512,
                   batch = Algorithm::BatchCount * dim * sizeof(float);
  ailego::ThreadPool threads(6, false);
  for (bool af : {false, true}) {
    SCOPED_TRACE(af);
    Algorithm algorithm(1, dim, true);
    auto matrix = std::make_shared<TestLloydMatrix>();
    algorithm.prepare_features(6 * Algorithm::BatchCount, matrix);
    std::array<float, dim> row{};
    row[0] = 1;
    for (size_t i = 0; i < 6 * Algorithm::BatchCount; ++i)
      algorithm.append(row.data(), dim);
    turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
    gen.set_assumption_free(af);
    {
      // Allow one read + reverse transpose, the centroid, scores and one task.
      ailego::MemoryReservation filler;
      filler.add(pool.available() - batch * 5 / 2);
      ASSERT_EQ(Status::kOk, algorithm.init_centroids(threads, gen));
      EXPECT_EQ(af ? 7u : 1u, matrix->reads.load());
    }
    matrix->reads = 0;
    double cost = 123.0;
    {
      ailego::MemoryReservation filler;
      filler.add(pool.available() - batch * 3 / 2);
      EXPECT_EQ(Status::kNoMemory, algorithm.cluster_once(threads, &cost));
      EXPECT_EQ(0u, matrix->reads.load());
      EXPECT_DOUBLE_EQ(123.0, cost);
    }
    {
      ailego::MemoryReservation filler;
      filler.add(pool.available() - batch * 5 / 2);
      ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
      EXPECT_EQ(6u, matrix->reads.load());
      EXPECT_EQ(6 * Algorithm::BatchCount, algorithm.context()[0].count());
      EXPECT_FLOAT_EQ(1.0f, algorithm.centroids()[0][0]);
    }
    // The next round can use parallel batches again when the limit lifts.
    matrix->reads = 0;
    ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
    EXPECT_EQ(6u, matrix->reads.load());
    EXPECT_GE(matrix->read_usage.load() - baseline,
              2 * batch * std::min<size_t>(threads.count(), 2));
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(LloydBudget, ResidentExtraLanesDoNotWaitOnTightBudget) {
  LloydPoolScope scope;
  auto &pool = scope.pool;
  ASSERT_EQ(0, pool.init(16UL << 20));
  const size_t baseline = pool.external_used();
  using Algorithm =
      turbo::NumericalKmeans<float, ailego::ThreadPool>::BudgetedCluster;
  constexpr size_t dim = 1024, rows = 256,
                   batch = Algorithm::BatchCount * dim * sizeof(float);
  ailego::ThreadPool threads(4, false);
  {
    Algorithm algorithm(1, dim);
    algorithm.prepare_features(rows);
    std::vector<float> row(dim, 1.0f);
    for (size_t i = 0; i < rows; ++i) algorithm.append(row.data(), dim);
    turbo::Kmc2CentroidsGenerator<Algorithm, ailego::ThreadPool> gen;
    gen.set_chain_length(0);
    ASSERT_EQ(Status::kOk, algorithm.init_centroids(threads, gen));

    // Warm up persistent centroids_matrix_ and context_ storage once so the
    // boundary sweep measures only lane allocations during cluster_once().
    double cost = 0.0;
    ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
    size_t primary_charge = 0;
    {
      const size_t before = pool.external_used();
      Algorithm::Batch probe(dim);
      probe.rows.resize(Algorithm::BatchCount);
      primary_charge = pool.external_used() - before;
    }

    // Sweep both near-zero margins (0-96 B, where MSVC std::list's empty
    // sentinel node would fail) and the exact second-lane boundary margins.
    for (const size_t extra :
         {size_t{0}, size_t{32}, size_t{64}, size_t{96}, batch - 1, batch,
          batch + 64, batch + 128, batch + 256}) {
      SCOPED_TRACE(extra);
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), primary_charge + extra);
      filler.add(pool.available() - (primary_charge + extra));
      const auto before = pool.stats();
      for (int iter = 0; iter < 4; ++iter) {
        ASSERT_EQ(Status::kOk, algorithm.cluster_once(threads, &cost));
        EXPECT_EQ(rows, algorithm.context()[0].count());
        EXPECT_FLOAT_EQ(1.0f, algorithm.centroids()[0][0]);
      }
      const auto after = pool.stats();
      EXPECT_EQ(before.capacity_wait_timeouts, after.capacity_wait_timeouts);
    }
  }
  EXPECT_EQ(baseline, pool.external_used());
}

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
  SmallInnerProductKmeans::ContainerType rows(2);
  SmallInnerProductKmc2Generator::UpdateMatrixScores(
      &kmeans, kmeans.feature_matrix()[0], rows, weights);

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
