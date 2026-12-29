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

#include <atomic>
#include <cmath>
#include <cstring>
#include <random>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/container/params.h>
#include "cluster/cluster_params.h"
#include "cluster/holder_cluster.h"
#include "cluster/paged_kmeans_workspace.h"
#include "zvec/core/framework/index_framework.h"
#include "zvec/core/framework/index_meta.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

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
TEST(KmeansCluster, EvictedMeansRetainExactSumsAndResetOnlyWorkerRows) {
  auto &pool = PoolPayloadBudget::get_instance();
  const size_t previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_EQ(0, pool.init(4u << 20));

  // Each record crosses a page. Clearing 16 MiB of worker sums must
  // preserve the batch prior, including precision beyond a float.
  constexpr size_t kDim = 2049;
  NumericalVectorMean<float> mean(kDim);
  PagedKmeansWorkspace pages;
  ASSERT_EQ(0, pages.init("./kmeans-test", 0, kDim * sizeof(float), 1, 1024,
                          mean.state().bytes));
  std::vector<float> value(kDim, 0.f);
  value.back() = 1e8f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  value.back() = 1.f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  PagedKmeansWorkspace::Scratch scratch;
  ASSERT_EQ(0, pages.write(0, mean, scratch));
  ASSERT_EQ(0, pages.clear_shards());
  ASSERT_EQ(0, pages.write(pages.shard(0), mean, scratch));
  ASSERT_EQ(0, pages.clear_shards());
  ASSERT_EQ(0, pages.read(pages.shard(0), mean, scratch));
  EXPECT_EQ(0u, mean.count());
  ASSERT_EQ(0, pages.read(0, mean, scratch));
  EXPECT_EQ(2u, mean.count());
  value.back() = -1e8f;
  ASSERT_TRUE(mean.plus(value.data(), kDim * sizeof(float)));
  ASSERT_TRUE(mean.mean(value.data(), kDim * sizeof(float)));
  EXPECT_FLOAT_EQ(1.f / 3, value.back());
}

TEST(KmeansCluster, PagesTrainingCorpusLargerThanPoolAndPreservesMount) {
  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t kDim = 256, kCount = 8192;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  for (size_t i = 0; i < kCount; ++i) {
    NumericalVector<float> row(kDim);
    row[0] = (i % 4) * 2.f;
    input->emplace(i, std::move(row));
  }
  auto mounted = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> a(kDim), b(kDim);
  b[0] = 6;
  mounted->emplace(b.data());
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  ASSERT_EQ(0, pool.init(4u << 20));
  for (const char *name : {"KmeansCluster", "BatchKmeansCluster"}) {
    SCOPED_TRACE(name);
    auto cluster = IndexFactory::CreateCluster(name);
    ASSERT_NE(nullptr, cluster);
    auto *streaming = dynamic_cast<HolderCluster *>(cluster.get());
    ASSERT_NE(nullptr, streaming);
    Params params;
    params.set(CLUSTER_TRAINING_STORAGE_PATH, "./kmeans-test");
    params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
    ASSERT_EQ(0, cluster->init(meta, params));
    ASSERT_EQ(0, cluster->mount(mounted));
    IndexCluster::CentroidList cents;
    cents.emplace_back(a.data(), meta.element_size());
    cents.emplace_back(b.data(), meta.element_size());
    ASSERT_EQ(0, streaming->cluster_holder(threads, input, cents));
    ASSERT_EQ(2u, cents.size());
    EXPECT_EQ(kCount / 2, cents[0].follows());
    EXPECT_EQ(kCount / 2, cents[1].follows());
    EXPECT_FLOAT_EQ(1.f, cents[0].vector<float>()[0]);
    EXPECT_FLOAT_EQ(5.f, cents[1].vector<float>()[0]);
    std::vector<uint32_t> labels;
    ASSERT_EQ(0, cluster->label(threads, cents, &labels));
    EXPECT_EQ(std::vector<uint32_t>{1}, labels);
  }
}

TEST(KmeansCluster, BatchPriorsSurviveRejectedWorkspaceAndRetry) {
  auto &pool = MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(8u << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr size_t dim = 1024;
  IndexMeta meta(IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto features = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> row(dim, 2.f);
  features->emplace(row.data());
  features->emplace(row.data());
  auto threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  auto cluster = IndexFactory::CreateCluster("BatchKmeansCluster");
  Params params;
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 3u);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(features));
  std::fill(row.begin(), row.end(), 6.f);
  IndexCluster::CentroidList cents;
  cents.emplace_back(row.data(), meta.element_size());
  cents[0].set_follows(2);
  const auto baseline = pool.external_used();
  {
    MemoryReservation filler;
    ASSERT_GT(pool.available(), 4096u);
    filler.add(pool.available() - 4096u);
    EXPECT_EQ(IndexError_NoMemory, cluster->cluster(threads, cents));
    EXPECT_FLOAT_EQ(6.f, cents[0].vector<float>()[0]);
    EXPECT_EQ(2u, cents[0].follows());
  }
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  EXPECT_EQ(4u, cents[0].follows());
  EXPECT_FLOAT_EQ(4.f, cents[0].vector<float>()[0]);
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(KmeansCluster, OrdinalInputSkipsStagingAndUsesPerWorkerReaders) {
  class OrdinalKmeansHolder final : public IndexHolder,
                                    public OrdinalAccessHolder {
   public:
    OrdinalKmeansHolder(size_t count, size_t dim) : dim_(dim) {
      rows_.resize(count * dim, 0.0f);
      for (size_t i = 0; i < count; ++i) {
        rows_[i * dim] = static_cast<float>((i % 4) * 2);
      }
    }

    size_t count() const override {
      return rows_.size() / dim_;
    }
    size_t dimension() const override {
      return dim_;
    }
    size_t element_size() const override {
      return dim_ * sizeof(float);
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DT_FP32;
    }
    bool multipass() const override {
      return true;
    }

    int create_ordinal_reader(Reader::Pointer *out) override {
      reader_calls.fetch_add(1, std::memory_order_relaxed);
      if (reader_error != 0) return reader_error;
      class GuardedReader : public Reader {
       public:
        explicit GuardedReader(OrdinalKmeansHolder *owner) : owner_(owner) {}
        int read(size_t ordinal, uint64_t *key, const void **data) override {
          if (in_use_.exchange(true, std::memory_order_acq_rel)) {
            owner_->concurrent_reader_conflict.store(true,
                                                     std::memory_order_relaxed);
          }
          auto release = ScopeGuard::Make(
              [&] { in_use_.store(false, std::memory_order_release); });
          if (ordinal >= owner_->count()) return IndexError_OutOfRange;
          owner_->ordinal_reads.fetch_add(1, std::memory_order_relaxed);
          *key = ordinal;
          *data = owner_->rows_.data() + ordinal * owner_->dim_;
          return 0;
        }
        void reset() override {}

       private:
        OrdinalKmeansHolder *owner_;
        std::atomic<bool> in_use_{false};
      };
      *out = std::make_unique<GuardedReader>(this);
      return 0;
    }

    Iterator::Pointer create_iterator() override {
      iterator_calls.fetch_add(1, std::memory_order_relaxed);
      class Iter : public Iterator {
       public:
        explicit Iter(const OrdinalKmeansHolder *owner) : owner_(owner) {}
        const void *data() const override {
          return owner_->rows_.data() + pos_ * owner_->dim_;
        }
        uint64_t key() const override {
          return pos_;
        }
        bool is_valid() const override {
          return pos_ < owner_->count();
        }
        void next() override {
          ++pos_;
        }

       private:
        const OrdinalKmeansHolder *owner_;
        size_t pos_{0};
      };
      return std::make_unique<Iter>(this);
    }

    size_t dim_;
    std::vector<float> rows_;
    int reader_error{0};
    std::atomic<size_t> reader_calls{0};
    std::atomic<size_t> iterator_calls{0};
    std::atomic<size_t> ordinal_reads{0};
    std::atomic<bool> concurrent_reader_conflict{false};
  };

  auto &pool = PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_EQ(0, pool.init(4u << 20));

  constexpr size_t kDim = 256;
  constexpr size_t kCount = 4096;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<OrdinalKmeansHolder>(kCount, kDim);
  auto threads = std::make_shared<SingleQueueIndexThreads>(4, false);

  // 1. PagedKmeansWorkspace skips input_bytes reservation on ordinal bind.
  {
    PagedKmeansWorkspace ws;
    ASSERT_EQ(0, ws.init("", /*staged_count=*/0, meta.element_size(), 0, 8,
                         kDim * sizeof(double)));
    ASSERT_EQ(0, ws.bind_ordinal_input(input, input.get(), kCount));
    EXPECT_EQ(0u, ws.staged_feature_count());
    EXPECT_EQ(kCount, ws.feature_count());
    EXPECT_TRUE(ws.uses_ordinal_input());
  }

  // 2. Multi-threaded KmeansCluster reads ordinal input directly (no stage())
  //    with per-worker readers and zero sharing conflicts; also exercises
  //    KmeansCluster::update() for CLUSTER_BUDGET_WORKSPACE.
  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  auto *streaming = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, streaming);
  Params init_params;
  init_params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  ASSERT_EQ(0, cluster->init(meta, init_params));
  Params update_params;
  update_params.set(CLUSTER_BUDGET_WORKSPACE, true);
  ASSERT_EQ(0, cluster->update(update_params));

  std::vector<float> a(kDim, 0.0f), b(kDim, 0.0f);
  b[0] = 6.0f;
  IndexCluster::CentroidList seeds;
  seeds.emplace_back(a.data(), meta.element_size());
  seeds.emplace_back(b.data(), meta.element_size());

  // Reader creation OOM propagates immediately without consuming input.
  input->reader_error = IndexError_NoMemory;
  IndexCluster::CentroidList cents = seeds;
  EXPECT_EQ(IndexError_NoMemory,
            streaming->cluster_holder(threads, input, cents));
  EXPECT_EQ(0u, input->iterator_calls.load());

  // Retry succeeds via direct ordinal path (iterator_calls stays 0).
  input->reader_error = 0;
  cents = seeds;
  ASSERT_EQ(0, streaming->cluster_holder(threads, input, cents));
  EXPECT_EQ(0u, input->iterator_calls.load());
  EXPECT_GT(input->ordinal_reads.load(), 0u);
  EXPECT_FALSE(input->concurrent_reader_conflict.load());
  ASSERT_EQ(2u, cents.size());
  EXPECT_EQ(kCount / 2, cents[0].follows());
  EXPECT_EQ(kCount / 2, cents[1].follows());
  EXPECT_FLOAT_EQ(1.f, cents[0].vector<float>()[0]);
  EXPECT_FLOAT_EQ(5.f, cents[1].vector<float>()[0]);

  // All four shards plus a reader would exhaust this budget. A single
  // reader and its two accumulator rows fit without a capacity wait.
  {
    auto &limit = MemoryLimitPool::get_instance();
    MemoryReservation filler;
    ASSERT_GT(limit.available(), 20UL << 10);
    filler.add(limit.available() - (20UL << 10));
    const auto timeouts = limit.stats().capacity_wait_timeouts;
    const auto readers = input->reader_calls.load();
    auto constrained = seeds;
    ASSERT_EQ(0, streaming->cluster_holder(threads, input, constrained));
    EXPECT_EQ(readers + 1, input->reader_calls.load());
    EXPECT_EQ(timeouts, limit.stats().capacity_wait_timeouts);
    ASSERT_EQ(cents.size(), constrained.size());
    for (size_t i = 0; i < cents.size(); ++i) {
      EXPECT_EQ(cents[i].follows(), constrained[i].follows());
      EXPECT_EQ(cents[i].buffer(), constrained[i].buffer());
    }
  }

  // 3. NotImplemented falls back cleanly to stage() in one pass.
  input->reader_error = IndexError_NotImplemented;
  cents = seeds;
  ASSERT_EQ(0, streaming->cluster_holder(threads, input, cents));
  EXPECT_EQ(1u, input->iterator_calls.load());
  EXPECT_EQ(kCount / 2, cents[0].follows());
  EXPECT_EQ(kCount / 2, cents[1].follows());

  // Force paged shards. Leave room for a second worker, but less than one
  // persistent writer's staging buffer beyond the two metadata estimates.
  const size_t temporary =
      VecBufferPool::metadata_bytes_for_page_count(1, true, true);
  const size_t staging = VecBufferPool::kWritebackBatchPages * kVectorPageSize;
  ASSERT_EQ(0, pool.init(2 * temporary + staging / 2));
  update_params.set(CLUSTER_TRAINING_STORAGE_PATH, "./kmeans-test");
  ASSERT_EQ(0, cluster->update(update_params));
  input->reader_error = 0;
  const auto readers = input->reader_calls.load();
  auto two_threads = std::make_shared<SingleQueueIndexThreads>(2, false);
  auto paged = seeds;
  ASSERT_EQ(0, streaming->cluster_holder(two_threads, input, paged));
  EXPECT_EQ(readers + 2, input->reader_calls.load());
  ASSERT_EQ(cents.size(), paged.size());
  for (size_t i = 0; i < cents.size(); ++i) {
    EXPECT_EQ(cents[i].follows(), paged[i].follows());
    EXPECT_EQ(cents[i].buffer(), paged[i].buffer());
  }
}

TEST(KmeansCluster, MultiThreadRequestFallsBackToSingleWorkerUnderTightBudget) {
  auto &pool = MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(16u << 20));
  auto restore = ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();

  constexpr size_t kDim = 1024;
  constexpr size_t kCount = 8;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto mounted = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> row(kDim, 0.0f);
  for (size_t i = 0; i < kCount; ++i) {
    std::fill(row.begin(), row.end(), static_cast<float>(i + 1));
    mounted->emplace(row.data());
  }

  auto one_thread = std::make_shared<SingleQueueIndexThreads>(1, false);
  auto four_threads = std::make_shared<SingleQueueIndexThreads>(4, false);

  auto cluster = IndexFactory::CreateCluster("KmeansCluster");
  ASSERT_NE(nullptr, cluster);
  Params params;
  params.set(CLUSTER_BUDGET_WORKSPACE, true);
  params.set(KMEANS_CLUSTER_COUNT, 1u);
  params.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(mounted));

  IndexCluster::CentroidList expected;
  ASSERT_EQ(0, cluster->cluster(one_thread, expected));
  ASSERT_EQ(1u, expected.size());
  EXPECT_EQ(kCount, expected[0].follows());
  EXPECT_FLOAT_EQ(4.5f, expected[0].vector<float>()[0]);
  EXPECT_EQ(baseline, pool.external_used());

  auto check_budget = [&](size_t room) {
    SCOPED_TRACE(room);
    for (const auto &threads : {one_thread, four_threads}) {
      SCOPED_TRACE(threads->count());
      MemoryReservation filler;
      ASSERT_GT(pool.available(), room);
      filler.add(pool.available() - room);
      IndexCluster::CentroidList cents;
      const auto timeouts = pool.stats().capacity_wait_timeouts;
      ASSERT_EQ(0, cluster->cluster(threads, cents));
      EXPECT_EQ(timeouts, pool.stats().capacity_wait_timeouts);
      ASSERT_EQ(1u, cents.size());
      EXPECT_EQ(expected[0].follows(), cents[0].follows());
      EXPECT_EQ(expected[0].buffer(), cents[0].buffer());
    }
    EXPECT_EQ(baseline, pool.external_used());
  };
  // Only the mandatory worker fits at these budgets.
  for (size_t room : {44UL << 10, 48UL << 10, 52UL << 10}) check_budget(room);
  // Sweep the first optional worker's admission boundary in steps smaller
  // than a lane descriptor, allowing for allocator and ABI differences.
  for (size_t room = 60UL << 10; room < (62UL << 10); room += 80)
    check_budget(room);

  // Sequential one-pass holder under a tight budget also commits the shrunk
  // layout before consuming the holder once.
  class CountingHolder final : public IndexHolder {
   public:
    CountingHolder(size_t count, size_t dim) : dim_(dim) {
      rows_.resize(count * dim, 0.0f);
      for (size_t i = 0; i < count; ++i) {
        std::fill(rows_.begin() + i * dim, rows_.begin() + (i + 1) * dim,
                  static_cast<float>(i + 1));
      }
    }
    size_t count() const override {
      return rows_.size() / dim_;
    }
    size_t dimension() const override {
      return dim_;
    }
    size_t element_size() const override {
      return dim_ * sizeof(float);
    }
    IndexMeta::DataType data_type() const override {
      return IndexMeta::DT_FP32;
    }
    bool multipass() const override {
      return false;
    }
    Iterator::Pointer create_iterator() override {
      iterator_calls.fetch_add(1, std::memory_order_relaxed);
      class Iter : public Iterator {
       public:
        explicit Iter(const CountingHolder *owner) : owner_(owner) {}
        const void *data() const override {
          return owner_->rows_.data() + pos_ * owner_->dim_;
        }
        uint64_t key() const override {
          return pos_;
        }
        bool is_valid() const override {
          return pos_ < owner_->count();
        }
        void next() override {
          ++pos_;
        }

       private:
        const CountingHolder *owner_;
        size_t pos_{0};
      };
      return std::make_unique<Iter>(this);
    }
    size_t dim_;
    std::vector<float> rows_;
    std::atomic<size_t> iterator_calls{0};
  };

  auto *streaming = dynamic_cast<HolderCluster *>(cluster.get());
  ASSERT_NE(nullptr, streaming);
  auto sequential = std::make_shared<CountingHolder>(kCount, kDim);
  {
    // Staged input (32 KiB) + 1 worker layout (~41 KiB) fits in 96 KiB,
    // whereas 4 worker shards + optional lanes exceed 96 KiB.
    constexpr size_t room = 96UL << 10;
    MemoryReservation filler;
    ASSERT_GT(pool.available(), room);
    filler.add(pool.available() - room);
    IndexCluster::CentroidList cents;
    ASSERT_EQ(0, streaming->cluster_holder(four_threads, sequential, cents));
    EXPECT_EQ(1u, sequential->iterator_calls.load());
    ASSERT_EQ(1u, cents.size());
    EXPECT_EQ(expected[0].follows(), cents[0].follows());
    EXPECT_FLOAT_EQ(expected[0].vector<float>()[0],
                    cents[0].vector<float>()[0]);
  }
  EXPECT_EQ(baseline, pool.external_used());
}

}  // namespace
