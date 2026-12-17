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

#include <cstring>
#include <limits>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_trainer.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/holder_cluster.h"
#include "algorithm/cluster/workspace_cluster.h"
#include "../../../ailego/buffer/pool_payload_budget.h"
#include "../../../lloyd_allocation_probe.h"

using zvec::ailego::Params;

namespace zvec {
namespace core {
namespace {

struct ClusterCalls {
  int holder_result{0};
  int child_result{0};
  size_t holder_calls{0};
  size_t mount_calls{0};
  std::vector<float> values;
};

ClusterCalls calls;

// Record the actual trainer input independently of KMeans' implementation.
class RecordingHolderCluster : public IndexCluster, public HolderCluster {
 public:
  int init(const IndexMeta &, const Params &) override {
    return 0;
  }
  int cleanup() override {
    return 0;
  }
  int reset() override {
    calls.values.clear();
    return 0;
  }
  int update(const Params &) override {
    return 0;
  }
  void suggest(uint32_t) override {}
  int mount(IndexFeatures::Pointer features) override {
    ++calls.mount_calls;
    calls.values.clear();
    for (size_t i = 0; i < features->count(); ++i) {
      append(features->element(i));
    }
    return 0;
  }
  int cluster(IndexThreads::Pointer, CentroidList &cents) override {
    if (calls.values.empty()) {
      return IndexError_InvalidArgument;
    }
    cents.emplace_back(&calls.values.front(), sizeof(float));
    cents.back().set_follows(calls.values.size());
    return 0;
  }
  int classify(IndexThreads::Pointer, CentroidList &) override {
    return IndexError_NotImplemented;
  }
  int label(IndexThreads::Pointer, const CentroidList &,
            std::vector<uint32_t> *) override {
    return IndexError_NotImplemented;
  }
  int cluster_holder(IndexThreads::Pointer threads, IndexHolder::Pointer holder,
                     CentroidList &cents) override {
    ++calls.holder_calls;
    if (calls.holder_result != 0) {
      return calls.holder_result;
    }
    for (auto iter = holder->create_iterator(); iter->is_valid();
         iter->next()) {
      append(iter->data());
    }
    return cluster(std::move(threads), cents);
  }

 private:
  static void append(const void *data) {
    float value = 0.0f;
    std::memcpy(&value, data, sizeof(value));
    calls.values.push_back(value);
  }
};

INDEX_FACTORY_REGISTER_CLUSTER(RecordingHolderCluster);

class TrainerTestHolder : public MultiPassIndexHolder<IndexMeta::DT_FP32> {
 public:
  TrainerTestHolder() : MultiPassIndexHolder(1) {
    for (uint32_t i = 0; i < 16; ++i) {
      zvec::ailego::NumericalVector<float> value(1);
      value[0] = static_cast<float>(i);
      emplace(i, std::move(value));
    }
  }
  size_t count() const override {
    return reported_count;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    ++iterator_calls;
    auto source = MultiPassIndexHolder::create_iterator();
    if (failed_row == std::numeric_limits<size_t>::max()) return source;
    return std::make_unique<ReadErrorIterator>(std::move(source), failed_row);
  }
  size_t reported_count{16};
  size_t iterator_calls{0};
  size_t failed_row{std::numeric_limits<size_t>::max()};

 private:
  class ReadErrorIterator : public IndexHolder::Iterator {
   public:
    ReadErrorIterator(Pointer source, size_t failed_row)
        : source_(std::move(source)), failed_row_(failed_row) {}
    const void *data() const override {
      return source_->data();
    }
    bool is_valid() const override {
      return status() == 0 && source_->is_valid();
    }
    int status() const override {
      return row_ == failed_row_ ? IndexError_ReadData : 0;
    }
    uint64_t key() const override {
      return source_->key();
    }
    void next() override {
      ++row_;
      source_->next();
    }

   private:
    Pointer source_;
    const size_t failed_row_;
    size_t row_{0};
  };
};

class StratifiedTrainerInputTest : public ::testing::Test {
 protected:
  void SetUp() override {
    calls = {};
  }
  IndexTrainer::Pointer make_trainer(uint32_t sample_count,
                                     float ratio = 0.0f) {
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    Params params;
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, "RecordingHolderCluster");
    params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, sample_count);
    params.set(STRATIFIED_TRAINER_SAMPLE_RATIO, ratio);
    EXPECT_NE(nullptr, trainer);
    if (trainer) {
      EXPECT_EQ(0, trainer->init(IndexMeta(IndexMeta::DT_FP32, 1), params));
    }
    return trainer;
  }
  IndexThreads::Pointer threads =
      std::make_shared<SingleQueueIndexThreads>(1, false);
};

// Split deterministically without submitting work to the second-level pool.
class TwoParents : public RecordingHolderCluster {
 public:
  int mount(IndexFeatures::Pointer input) override {
    input_ = std::move(input);
    return 0;
  }
  int cluster(IndexThreads::Pointer, CentroidList &cents) override {
    cents.clear();
    for (size_t i = 0; i < 2; ++i) {
      cents.emplace_back(input_->element(i), sizeof(float));
    }
    return 0;
  }
  int classify(IndexThreads::Pointer, CentroidList &cents) override {
    for (size_t i = 0; i < input_->count(); ++i) {
      cents[i % 2].mutable_similars()->push_back(input_->element(i));
    }
    return 0;
  }

 private:
  IndexFeatures::Pointer input_;
};

class SecondChildFailure : public RecordingHolderCluster {
 public:
  int cluster(IndexThreads::Pointer threads, CentroidList &cents) override {
    if (calls.values.front() == 1.0f) {
      if (calls.child_result == IndexError_NoMemory) throw std::bad_alloc();
      if (calls.child_result != 0) return calls.child_result;
    }
    return RecordingHolderCluster::cluster(std::move(threads), cents);
  }
};

INDEX_FACTORY_REGISTER_CLUSTER(TwoParents);
INDEX_FACTORY_REGISTER_CLUSTER(SecondChildFailure);

TEST_F(StratifiedTrainerInputTest, FailedRetrainKeepsCompleteTreeAndStats) {
  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);
  Params params;
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2*1");
  params.set(STRATIFIED_TRAINER_CLASS_NAME, "TwoParents*SecondChildFailure");
  ASSERT_EQ(0, trainer->init(IndexMeta(IndexMeta::DT_FP32, 1), params));
  auto full = std::make_shared<TrainerTestHolder>();
  auto small = std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(1);
  for (uint32_t i = 0; i < 4; ++i) {
    ailego::NumericalVector<float> row(1);
    row[0] = static_cast<float>(i);
    small->emplace(i, row);
  }
  auto check_tree = [&](size_t count) {
    EXPECT_EQ(count, trainer->stats().trained_count());
    IndexCluster::CentroidList tree;
    ASSERT_EQ(0, IndexCluster::Deserialize(trainer->meta(), trainer->indexes(),
                                           &tree));
    ASSERT_EQ(2u, tree.size());
    for (auto &parent : tree) {
      ASSERT_EQ(1u, parent.subitems().size());
      EXPECT_EQ(count / 2, parent.subitems().front().follows());
    }
  };
  ASSERT_EQ(0, trainer->train(threads, full));
  check_tree(16);
  // With one worker, the first parent has completed before the second fails.
  for (auto error :
       {IndexError_Busy, IndexError_ReadData, IndexError_NoMemory}) {
    calls.child_result = error;
    calls.mount_calls = 0;
    ASSERT_EQ(error, trainer->train(threads, small));
    EXPECT_EQ(2u, calls.mount_calls);
    check_tree(16);
  }
  calls.child_result = 0;
  ASSERT_EQ(0, trainer->train(threads, small));
  check_tree(4);
}

TEST_F(StratifiedTrainerInputTest, RetrainingCopiesSeedsWithoutOldAssignments) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto features = [&](size_t rows) {
    auto input = std::make_shared<CompactIndexFeatures>(meta);
    for (size_t i = 0; i < rows; ++i) {
      const float value = static_cast<float>(i);
      input->emplace(&value);
    }
    return input;
  };
  Params first, second, params;
  first.set(KMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  second.set(CLUSTER_BUDGET_WORKSPACE, true);
  second.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  second.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  params.set(STRATIFIED_CLUSTER_FIRST_CLASS, "KmeansCluster");
  params.set(STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
  params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
  params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, first);
  params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, second);
  auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  constexpr size_t rows = 65536;
  auto large = features(rows);
  ASSERT_EQ(0, cluster->mount(large));
  IndexCluster::CentroidList tree;
  ASSERT_EQ(0, cluster->cluster(threads, tree));
  ASSERT_EQ(0, cluster->classify(threads, tree));
  ASSERT_EQ(1u, tree.size());
  ASSERT_EQ(rows, tree[0].similars().size());
  ASSERT_EQ(1u, tree[0].subitems().size());
  ASSERT_EQ(rows, tree[0].subitems()[0].similars().size());
  const auto *parent_rows = tree[0].similars().data();
  const auto *child_rows = tree[0].subitems()[0].similars().data();
  const auto child_center = tree[0].subitems()[0].buffer();

  auto small = features(16);
  ASSERT_EQ(0, cluster->mount(small));
  // The existing child seed must win over a new suggestion of two.
  params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 2U);
  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "MissingChildCluster");
  ASSERT_EQ(0, cluster->update(params));
  const auto baseline = pool.external_used();
  EXPECT_EQ(IndexError_NoExist, cluster->cluster(threads, tree));
  ASSERT_EQ(1u, tree.size());
  ASSERT_EQ(1u, tree[0].subitems().size());
  EXPECT_EQ(parent_rows, tree[0].similars().data());
  EXPECT_EQ(child_rows, tree[0].subitems()[0].similars().data());
  EXPECT_EQ(child_center, tree[0].subitems()[0].buffer());
  EXPECT_EQ(baseline, pool.external_used());

  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "OptKmeansCluster");
  ASSERT_EQ(0, cluster->update(params));
  // Reject any attempt to duplicate either old assignment array.
  AllocationProbe probe{AllocationProbe::VectorBytes<const void *>(rows), false,
                        1};
  EXPECT_EQ(0, probe.run([&] { return cluster->cluster(threads, tree); }));
  EXPECT_EQ(0, probe.hits.load());
  EXPECT_EQ(baseline, pool.external_used());
  ASSERT_EQ(1u, tree.size());
  ASSERT_EQ(1u, tree[0].subitems().size());
  EXPECT_EQ(16u, tree[0].similars().size());
  EXPECT_EQ(16u, tree[0].subitems()[0].follows());
  EXPECT_TRUE(tree[0].subitems()[0].similars().empty());
}

TEST_F(StratifiedTrainerInputTest, ReplacedSeedsReleaseTheirReservations) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  constexpr size_t dim = 64;
  IndexMeta meta(IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> row(dim, 1.0f);
  input->emplace(row.data());
  Params level, params;
  level.set(CLUSTER_BUDGET_WORKSPACE, true);
  level.set(OPTKMEANS_CLUSTER_PURGE_EMPTY, true);
  level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  params.set(STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
  params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
  params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, level);
  params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
  auto *workspace = dynamic_cast<WorkspaceCluster *>(cluster.get());
  ASSERT_NE(nullptr, workspace);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(input));
  IndexCluster::CentroidList tree;
  for (int round = 0; round < 3; ++round) {
    SCOPED_TRACE(round);
    if (round == 2) {
      // An unused parent and its child are discarded before child training.
      auto unused = tree.front();
      row.front() = 42.0f;
      unused.set_feature(row.data(), meta.element_size());
      tree.push_back(std::move(unused));
    }
    ailego::MemoryReservation memory;
    ASSERT_EQ(0, workspace->cluster_with_workspace(threads, tree, memory));
    ASSERT_EQ(1u, tree.size());
    ASSERT_EQ(1u, tree[0].subitems().size());
    // Purging may leave spare parent slots. Only the two live features
    // and the actual capacities of their lists should remain charged.
    const size_t slots = tree.capacity() + tree[0].subitems().capacity();
    const size_t published = slots * sizeof(IndexCluster::Centroid) +
                             tree[0].buffer().capacity() + 1 +
                             tree[0].subitems()[0].buffer().capacity() + 1;
    EXPECT_EQ(published, memory.bytes());
    EXPECT_EQ(baseline + published, pool.external_used());
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST_F(StratifiedTrainerInputTest, NestedFirstStageOwnsOnlyLiveSubtrees) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  IndexThreads::Pointer parallel =
      std::make_shared<SingleQueueIndexThreads>(4, false);
  for (size_t dim : {1u, 64u}) {
    IndexMeta meta(IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    auto input = std::make_shared<CompactIndexFeatures>(meta);
    std::vector<float> row(dim);
    for (size_t i = 0; i < 4; ++i) {
      row[0] = static_cast<float>(i);
      input->emplace(row.data());
    }
    Params level;
    level.set(CLUSTER_BUDGET_WORKSPACE, true);
    level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
    level.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
    for (bool charge_root : {false, true}) {
      SCOPED_TRACE(::testing::Message() << dim << " " << charge_root);
      Params root = level, nested, params;
      root.set(CLUSTER_BUDGET_WORKSPACE, charge_root);
      nested.set(STRATIFIED_CLUSTER_FIRST_COUNT, 4U);
      nested.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
      nested.set(STRATIFIED_CLUSTER_FIRST_PARAMS, root);
      nested.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
      params.set(STRATIFIED_CLUSTER_FIRST_CLASS, "StratifiedCluster");
      params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, nested);
      params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
      params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
      auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
      auto *workspace = dynamic_cast<WorkspaceCluster *>(cluster.get());
      ASSERT_NE(nullptr, workspace);
      ASSERT_EQ(0, cluster->init(meta, params));
      ASSERT_EQ(0, cluster->mount(input));
      IndexCluster::CentroidList tree;
      auto level_bytes = [](const IndexCluster::CentroidList &list) {
        size_t bytes = list.capacity() * sizeof(IndexCluster::Centroid);
        for (const auto &item : list) {
          if (item.buffer().capacity() > std::string().capacity())
            bytes += item.buffer().capacity() + 1;
        }
        return bytes;
      };
      for (const auto &workers : {threads, parallel}) {
        // Both a new tree and a seeded retry replace all four child lists.
        ailego::MemoryReservation memory;
        ASSERT_EQ(0, workspace->cluster_with_workspace(workers, tree, memory));
        ASSERT_EQ(4u, tree.size());
        size_t live = charge_root ? level_bytes(tree) : 0;
        for (const auto &parent : tree) {
          ASSERT_EQ(1u, parent.subitems().size());
          EXPECT_EQ(1u, parent.subitems().front().follows());
          live += level_bytes(parent.subitems());
        }
        EXPECT_EQ(live, memory.bytes());
        EXPECT_EQ(baseline + live, pool.external_used());
      }
      EXPECT_EQ(baseline, pool.external_used());
    }
  }
}

TEST_F(StratifiedTrainerInputTest, ReorderedParentsKeepTheirOwnChildBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  const float value = 1;
  input->emplace(&value);
  Params level, params;
  level.set(CLUSTER_BUDGET_WORKSPACE, true);
  level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  for (bool purge : {false, true}) {
    level.set(OPTKMEANS_CLUSTER_PURGE_EMPTY, purge);
    params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, level);
    auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
    auto *workspace = dynamic_cast<WorkspaceCluster *>(cluster.get());
    ASSERT_NE(nullptr, workspace);
    ASSERT_EQ(0, cluster->init(meta, params));
    ASSERT_EQ(0, cluster->mount(input));
    // The first parent is empty and moves behind the live parent. Only
    // the latter replaces its child list. The two lists differ in size.
    IndexCluster::CentroidList tree;
    for (float v : {42.f, value}) {
      auto &parent = tree.emplace_back(&v, sizeof(v));
      parent.mutable_subitems()->emplace_back(&v, sizeof(v));
      if (v != value) parent.mutable_subitems()->emplace_back(&v, sizeof(v));
    }
    ailego::MemoryReservation memory;
    ASSERT_EQ(0, workspace->cluster_with_workspace(threads, tree, memory));
    ASSERT_EQ(purge ? 1u : 2u, tree.size());
    ASSERT_EQ(1u, tree[0].subitems().size());
    if (!purge) ASSERT_EQ(2u, tree[1].subitems().size());
    size_t slots = tree.capacity();
    for (const auto &item : tree) slots += item.subitems().capacity();
    EXPECT_EQ(slots * sizeof(IndexCluster::Centroid), memory.bytes());
    EXPECT_EQ(baseline + memory.bytes(), pool.external_used());
  }
  EXPECT_EQ(baseline, pool.external_used());
}

TEST_F(StratifiedTrainerInputTest,
       NestedReplacementFailureKeepsTreeAndReleasesCandidate) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  IndexCluster::CentroidList tree;
  for (float v : {0.f, 1.f}) {
    input->emplace(&v);
    auto &parent = tree.emplace_back(&v, sizeof(v));
    parent.mutable_subitems()->emplace_back(&v, sizeof(v));
  }
  Params level, nested, params;
  level.set(CLUSTER_BUDGET_WORKSPACE, true);
  level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  nested.set(STRATIFIED_CLUSTER_FIRST_PARAMS, level);
  nested.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  params.set(STRATIFIED_CLUSTER_FIRST_CLASS, "StratifiedCluster");
  params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, nested);
  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "SecondChildFailure");
  auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
  auto *workspace = dynamic_cast<WorkspaceCluster *>(cluster.get());
  ASSERT_NE(nullptr, workspace);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(input));
  const auto *parents = tree.data();
  const auto *children = tree.front().subitems().data();
  // One worker completes the first replacement before the next child fails.
  calls.child_result = IndexError_Busy;
  ailego::MemoryReservation memory;
  EXPECT_EQ(IndexError_Busy,
            workspace->cluster_with_workspace(threads, tree, memory));
  EXPECT_EQ(2u, calls.mount_calls);
  EXPECT_EQ(0u, memory.bytes());
  EXPECT_EQ(baseline, pool.external_used());
  ASSERT_EQ(2u, tree.size());
  EXPECT_EQ(parents, tree.data());
  EXPECT_EQ(children, tree.front().subitems().data());
  EXPECT_EQ(1u, tree.front().subitems().size());
  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "OptKmeansCluster");
  params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  ASSERT_EQ(0, cluster->update(params));
  ASSERT_EQ(0, cluster->cluster(threads, tree));
  EXPECT_EQ(2u, tree.size());
  EXPECT_EQ(baseline, pool.external_used());
}

TEST_F(StratifiedTrainerInputTest,
       RetainsCompletedChildrenUntilTreePublication) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  IndexCluster::CentroidList seeds;
  constexpr size_t parents = 32, children = 64;
  for (size_t i = 0; i < parents; ++i) {
    const float center = static_cast<float>(i * 1000);
    seeds.emplace_back(&center, sizeof(center));
    for (size_t j = 0; j < children; ++j) {
      const float value = center + j;
      input->emplace(&value);
    }
  }
  Params level, params;
  level.set(CLUSTER_BUDGET_WORKSPACE, true);
  level.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, level);
  params.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  params.set(STRATIFIED_CLUSTER_SECOND_COUNT, static_cast<uint32_t>(children));
  auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(input));
  auto output = seeds;
  {
    // Each child fits in isolation. Even with one worker the completed
    // children must remain charged while the next child is training.
    constexpr size_t room =
        parents * children * sizeof(IndexCluster::Centroid) / 2;
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), room);
    filler.add(pool.available() - room);
    EXPECT_EQ(IndexError_NoMemory, cluster->cluster(threads, output));
    ASSERT_EQ(seeds.size(), output.size());
    for (size_t i = 0; i < parents; ++i) {
      EXPECT_EQ(seeds[i].buffer(), output[i].buffer());
      EXPECT_TRUE(output[i].subitems().empty());
    }
  }
  EXPECT_EQ(baseline, pool.external_used());
  ASSERT_EQ(
      0, cluster->cluster(std::make_shared<SingleQueueIndexThreads>(4, false),
                          output));
  ASSERT_EQ(parents, output.size());
  for (const auto &parent : output)
    EXPECT_EQ(children, parent.subitems().size());
  EXPECT_EQ(baseline, pool.external_used());
}

class RejectChildSubmission : public SingleQueueIndexThreads {
 public:
  struct Group : public TaskGroup {
    void submit(ailego::ClosureHandler &&task) override {
      if (pending) throw std::bad_alloc();
      pending = std::move(task);
    }
    bool is_finished() const override {
      return !pending;
    }
    void wait_finish() override {
      if (pending) pending->run();
      pending.reset();
      waited = true;
    }
    ailego::ClosureHandler pending;
    bool waited = false;
  };
  explicit RejectChildSubmission(size_t skip = 0)
      : SingleQueueIndexThreads(1, false), skip_(skip) {}
  TaskGroup::Pointer make_group() override {
    if (skip_) {
      --skip_;
      return SingleQueueIndexThreads::make_group();
    }
    return group;
  }
  std::shared_ptr<Group> group = std::make_shared<Group>();

 private:
  size_t skip_;
};

TEST_F(StratifiedTrainerInputTest,
       FirstLevelFailureDrainsBeforeDiscardingTree) {
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  IndexCluster::CentroidList seeds;
  for (float v : {0.f, 1.f}) {
    input->emplace(&v);
    seeds.emplace_back(&v, sizeof(v));
  }
  for (bool opt : {false, true}) {
    SCOPED_TRACE(opt);
    Params first, params;
    first.set(opt ? OPTKMEANS_CLUSTER_MAX_ITERATIONS
                  : KMEANS_CLUSTER_MAX_ITERATIONS,
              1U);
    params.set(STRATIFIED_CLUSTER_FIRST_CLASS,
               opt ? "OptKmeansCluster" : "KmeansCluster");
    params.set(STRATIFIED_CLUSTER_FIRST_PARAMS, first);
    params.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
    auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
    ASSERT_NE(nullptr, cluster);
    ASSERT_EQ(0, cluster->init(meta, params));
    ASSERT_EQ(0, cluster->mount(input));
    // One seeded round runs split + update (OptKmeans uses one tail task),
    // then classification runs assignment + merge. Reject the second
    // submission in each group that borrows the candidate tree.
    auto output = seeds;
    for (size_t skip = opt ? 1 : 0; skip < (opt ? 3u : 4u); ++skip) {
      SCOPED_TRACE(skip);
      auto rejecting = std::make_shared<RejectChildSubmission>(skip);
      EXPECT_EQ(IndexError_NoMemory, cluster->cluster(rejecting, output));
      EXPECT_TRUE(rejecting->group->waited);
      EXPECT_TRUE(rejecting->group->is_finished());
      ASSERT_EQ(seeds.size(), output.size());
      for (size_t i = 0; i < seeds.size(); ++i) {
        EXPECT_EQ(seeds[i].buffer(), output[i].buffer());
        EXPECT_TRUE(output[i].similars().empty());
      }
    }
    ASSERT_EQ(0, cluster->cluster(threads, output));
    for (const auto &parent : output) EXPECT_EQ(1u, parent.subitems().size());
  }
}

TEST_F(StratifiedTrainerInputTest,
       ChildSetupFailurePreservesSeedsAndDrainsTasks) {
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  for (float v : {0.f, 1.f}) input->emplace(&v);
  Params params;
  params.set(STRATIFIED_CLUSTER_FIRST_CLASS, "TwoParents");
  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "MissingChildCluster");
  auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
  ASSERT_NE(nullptr, cluster);
  ASSERT_EQ(0, cluster->init(meta, params));
  ASSERT_EQ(0, cluster->mount(input));
  float seed = 9;
  IndexCluster::CentroidList cents;
  cents.emplace_back(&seed, sizeof(seed));
  const auto original = cents.front().buffer();
  ASSERT_EQ(IndexError_NoExist, cluster->cluster(threads, cents));
  ASSERT_EQ(1u, cents.size());
  EXPECT_EQ(original, cents.front().buffer());

  params.set(STRATIFIED_CLUSTER_SECOND_CLASS, "RecordingHolderCluster");
  ASSERT_EQ(0, cluster->update(params));
  auto rejecting = std::make_shared<RejectChildSubmission>();
  EXPECT_EQ(IndexError_NoMemory, cluster->cluster(rejecting, cents));
  EXPECT_TRUE(rejecting->group->waited);
  EXPECT_TRUE(rejecting->group->is_finished());
  ASSERT_EQ(1u, cents.size());
  EXPECT_EQ(original, cents.front().buffer());
  ASSERT_EQ(0, cluster->cluster(threads, cents));
  ASSERT_EQ(2u, cents.size());
  for (const auto &parent : cents) EXPECT_EQ(1u, parent.subitems().size());
}

TEST_F(StratifiedTrainerInputTest, FullSamplesUseHolderAndPreserveOrder) {
  for (uint32_t sample_count : {0u, 16u, 32u}) {
    SCOPED_TRACE(sample_count);
    calls = {};
    auto trainer = make_trainer(sample_count);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(0u, calls.mount_calls);
    EXPECT_EQ(16u, trainer->stats().trained_count());
    ASSERT_EQ(16u, calls.values.size());
    for (size_t i = 0; i < calls.values.size(); ++i) {
      EXPECT_FLOAT_EQ(static_cast<float>(i), calls.values[i]);
    }
  }
}

TEST_F(StratifiedTrainerInputTest, SamplingKeepsTheReservoirSequence) {
  for (bool use_ratio : {false, true}) {
    SCOPED_TRACE(use_ratio);
    calls = {};
    auto trainer = make_trainer(use_ratio ? 0u : 4u, use_ratio ? 0.25f : 0.0f);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    SampleIndexFeatures<CompactIndexFeatures> expected(
        IndexMeta(IndexMeta::DT_FP32, 1), 4);
    for (auto iter = holder->create_iterator(); iter->is_valid();
         iter->next()) {
      expected.emplace(iter->data());
    }
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(0u, calls.holder_calls);
    EXPECT_EQ(1u, calls.mount_calls);
    EXPECT_EQ(4u, trainer->stats().trained_count());
    ASSERT_EQ(expected.count(), calls.values.size());
    for (size_t i = 0; i < calls.values.size(); ++i) {
      float value = 0.0f;
      std::memcpy(&value, expected.element(i), sizeof(value));
      EXPECT_FLOAT_EQ(value, calls.values[i]);
    }
  }
}

TEST_F(StratifiedTrainerInputTest, MaterializationPropagatesReadErrors) {
  for (uint32_t sample_count : {0u, 4u}) {
    for (size_t failed_row : {0u, 15u}) {
      SCOPED_TRACE(sample_count);
      SCOPED_TRACE(failed_row);
      calls = {};
      auto trainer = make_trainer(sample_count);
      ASSERT_NE(nullptr, trainer);
      auto holder = std::make_shared<TrainerTestHolder>();
      holder->reported_count = std::numeric_limits<size_t>::max();
      holder->failed_row = failed_row;
      EXPECT_EQ(IndexError_ReadData, trainer->train(threads, holder));
      EXPECT_EQ(0u, calls.mount_calls);
      EXPECT_EQ(0u, trainer->stats().trained_count());
    }
  }
}

TEST_F(StratifiedTrainerInputTest, UnsupportedHolderFallsBackButErrorsDoNot) {
  for (int result : {IndexError_NotImplemented, IndexError_InvalidArgument,
                     IndexError_NoMemory}) {
    SCOPED_TRACE(result);
    calls = {};
    calls.holder_result = result;
    auto trainer = make_trainer(32);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    const bool fallback = result == IndexError_NotImplemented;
    EXPECT_EQ(fallback ? 0 : result, trainer->train(threads, holder));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(fallback ? 1u : 0u, calls.mount_calls);
    EXPECT_EQ(fallback ? 1u : 0u, holder->iterator_calls);
    if (fallback) {
      EXPECT_EQ(16u, trainer->stats().trained_count());
    }
  }
}

TEST_F(StratifiedTrainerInputTest, UnknownSizeMaterializesActualSampleCount) {
  for (uint32_t sample_count : {0u, 4u, 32u}) {
    SCOPED_TRACE(sample_count);
    calls = {};
    auto trainer = make_trainer(sample_count);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    holder->reported_count = std::numeric_limits<size_t>::max();
    ASSERT_EQ(0, trainer->train(threads, holder));
    EXPECT_EQ(0u, calls.holder_calls);
    EXPECT_EQ(1u, calls.mount_calls);
    EXPECT_EQ(sample_count == 4u ? 4u : 16u, trainer->stats().trained_count());
  }
}

TEST_F(StratifiedTrainerInputTest, FullRatiosAvoidOverflowAndUseHolder) {
  for (float ratio : {1.0f, 2.0f, std::numeric_limits<float>::max()}) {
    SCOPED_TRACE(ratio);
    calls = {};
    auto trainer = make_trainer(0, ratio);
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0,
              trainer->train(threads, std::make_shared<TrainerTestHolder>()));
    EXPECT_EQ(1u, calls.holder_calls);
    EXPECT_EQ(0u, calls.mount_calls);
    EXPECT_EQ(16u, trainer->stats().trained_count());
  }
}

TEST_F(StratifiedTrainerInputTest, InvalidRatiosDoNotConsumeInput) {
  for (float ratio : {-1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    SCOPED_TRACE(ratio);
    auto trainer = make_trainer(0, ratio);
    ASSERT_NE(nullptr, trainer);
    auto holder = std::make_shared<TrainerTestHolder>();
    EXPECT_EQ(IndexError_InvalidArgument, trainer->train(threads, holder));
    EXPECT_EQ(0u, holder->iterator_calls);
  }
  auto trainer = make_trainer(4, 0.25f);
  ASSERT_NE(nullptr, trainer);
  auto holder = std::make_shared<TrainerTestHolder>();
  holder->reported_count = std::numeric_limits<size_t>::max();
  EXPECT_EQ(IndexError_InvalidArgument, trainer->train(threads, holder));
  EXPECT_EQ(0u, holder->iterator_calls);
  EXPECT_EQ(0u, calls.holder_calls);
  EXPECT_EQ(0u, calls.mount_calls);
}

TEST_F(StratifiedTrainerInputTest, OptKmeansHolderClusterPropagatesReadErrors) {
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2");
  params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
  for (size_t failed_row : {0u, 15u}) {
    SCOPED_TRACE(failed_row);
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->init(meta, params));
    auto holder = std::make_shared<TrainerTestHolder>();
    holder->failed_row = failed_row;
    EXPECT_EQ(IndexError_ReadData, trainer->train(threads, holder));
  }
}

TEST_F(StratifiedTrainerInputTest, CleanupResetsLevelParamsAcrossReinit) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr uint32_t kDim = 64u, kCount = 64u;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  ailego::NumericalVector<float> row(kDim);
  for (uint32_t i = 0; i < kCount; ++i) {
    row[0] = static_cast<float>(i);
    holder->emplace(i, row);
  }

  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);

  const std::string level_key = STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1";
  Params plain_params;
  plain_params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2");
  plain_params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");

  Params budgeted_level;
  budgeted_level.set(CLUSTER_BUDGET_WORKSPACE, true);
  budgeted_level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1u);
  budgeted_level.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0u);
  Params budgeted_params = plain_params;
  budgeted_params.set(level_key, budgeted_level);

  auto train_under_4k = [&]() {
    ailego::MemoryReservation filler;
    EXPECT_GT(pool.available(), 4096u);
    filler.add(pool.available() - 4096u);
    return trainer->train(threads, holder);
  };

  // 1. Unbudgeted init succeeds even with only 4 KiB pool headroom.
  ASSERT_EQ(0, trainer->init(meta, plain_params));
  ASSERT_EQ(0, train_under_4k());

  // 2. After cleanup(), enabling CLUSTER_BUDGET_WORKSPACE must take effect.
  ASSERT_EQ(0, trainer->cleanup());
  ASSERT_EQ(0, trainer->init(meta, budgeted_params));
  EXPECT_EQ(IndexError_NoMemory, train_under_4k());

  // 3. After cleanup(), disabling CLUSTER_BUDGET_WORKSPACE must take effect.
  ASSERT_EQ(0, trainer->cleanup());
  ASSERT_EQ(0, trainer->init(meta, plain_params));
  EXPECT_EQ(0, train_under_4k());

  // 4. Two-level -> cleanup() -> one-level reinit must not retain old levels.
  Params two_level = plain_params;
  two_level.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "2*2");
  two_level.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "2",
                budgeted_level);
  ASSERT_EQ(0, trainer->cleanup());
  ASSERT_EQ(0, trainer->init(meta, two_level));
  EXPECT_EQ(IndexError_NoMemory, train_under_4k());
  ASSERT_EQ(0, trainer->cleanup());
  ASSERT_EQ(0, trainer->init(meta, plain_params));
  EXPECT_EQ(0, train_under_4k());
}

TEST_F(StratifiedTrainerInputTest,
       ReinitInvalidatesPreviousModelAcrossConfigs) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  const std::string trainer_file = "stratified_trainer_reinit_model.bin";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    std::remove(trainer_file.c_str());
    EXPECT_EQ(0, pool.init(previous));
  });

  constexpr uint32_t kDim = 2u;
  IndexMeta ip_meta(IndexMeta::DT_FP32, kDim);
  ip_meta.set_metric("InnerProduct", 0, Params());
  auto ip_holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  ailego::NumericalVector<float> ip_vec(kDim);
  ip_vec[0] = 3.0f;
  ip_vec[1] = 4.0f;
  for (uint32_t i = 0; i < 64u; ++i) ip_holder->emplace(i, ip_vec);

  IndexMeta l2_meta(IndexMeta::DT_FP32, kDim);
  l2_meta.set_metric("SquaredEuclidean", 0, Params());
  auto l2_holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(kDim);
  ailego::NumericalVector<float> l2_vec(kDim);
  l2_vec[0] = 100.0f;
  l2_vec[1] = 200.0f;
  for (uint32_t i = 0; i < 256u; ++i) l2_holder->emplace(i, l2_vec);

  const std::string level_key = STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1";
  Params budgeted_level;
  budgeted_level.set(CLUSTER_BUDGET_WORKSPACE, true);
  budgeted_level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  budgeted_level.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0u);

  Params budgeted_params;
  budgeted_params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
  budgeted_params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
  budgeted_params.set(level_key, budgeted_level);

  auto read_centroid = [](const IndexTrainer &t, float *x, float *y) -> int {
    IndexCluster::CentroidList list;
    auto bundle = t.indexes();
    if (!bundle) return IndexError_InvalidArgument;
    int ret = IndexCluster::Deserialize(t.meta(), std::move(bundle), &list);
    if (ret != 0 || list.empty()) return ret != 0 ? ret : IndexError_NoReady;
    const auto *coords = static_cast<const float *>(list.front().feature());
    *x = coords[0];
    *y = coords[1];
    return 0;
  };

  // 1. Same-config retrain failure preserves previous centroids, meta, stats.
  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);
  ASSERT_EQ(0, trainer->init(ip_meta, budgeted_params));
  ASSERT_EQ(0, trainer->train(threads, ip_holder));
  EXPECT_EQ(64u, trainer->stats().trained_count());
  float cx = 0.0f, cy = 0.0f;
  ASSERT_EQ(0, read_centroid(*trainer, &cx, &cy));
  EXPECT_NEAR(0.6f, cx, 1e-4f);
  EXPECT_NEAR(0.8f, cy, 1e-4f);

  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), 64u);
    filler.add(pool.available() - 64u);
    EXPECT_EQ(IndexError_NoMemory, trainer->train(threads, ip_holder));
  }
  EXPECT_EQ("InnerProduct", trainer->meta().metric_name());
  EXPECT_EQ(64u, trainer->stats().trained_count());
  ASSERT_EQ(0, read_centroid(*trainer, &cx, &cy));
  EXPECT_NEAR(0.6f, cx, 1e-4f);
  EXPECT_NEAR(0.8f, cy, 1e-4f);

  // Dump the trained InnerProduct model for load() + re-init verification.
  std::remove(trainer_file.c_str());
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(trainer_file));
  ASSERT_EQ(0, trainer->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  // 2. Switching InnerProduct -> SquaredEuclidean via init() invalidates old
  // centroids and stats so a failed train() cannot publish stale centroids.
  ASSERT_EQ(0, trainer->init(l2_meta, budgeted_params));
  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), 64u);
    filler.add(pool.available() - 64u);
    EXPECT_EQ(IndexError_NoMemory, trainer->train(threads, l2_holder));
  }
  EXPECT_EQ("SquaredEuclidean", trainer->meta().metric_name());
  EXPECT_EQ(0u, trainer->stats().trained_count());
  EXPECT_NE(0, read_centroid(*trainer, &cx, &cy));

  // 3. Loading an old model, re-initializing with a new config, and hitting
  // OOM must also invalidate the old centroids before releasing budget to
  // retry.
  auto loaded = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, loaded);
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(trainer_file, false));
  ASSERT_EQ(0, loaded->load(storage));
  ASSERT_EQ(0, read_centroid(*loaded, &cx, &cy));
  EXPECT_NEAR(0.6f, cx, 1e-4f);
  EXPECT_NEAR(0.8f, cy, 1e-4f);

  ASSERT_EQ(0, loaded->init(l2_meta, budgeted_params));
  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), 64u);
    filler.add(pool.available() - 64u);
    EXPECT_EQ(IndexError_NoMemory, loaded->train(threads, l2_holder));
  }
  EXPECT_EQ("SquaredEuclidean", loaded->meta().metric_name());
  EXPECT_EQ(0u, loaded->stats().trained_count());
  EXPECT_NE(0, read_centroid(*loaded, &cx, &cy));

  // 4. Retrying after releasing budget matches a fresh trainer.
  ASSERT_EQ(0, loaded->train(threads, l2_holder));
  EXPECT_EQ(256u, loaded->stats().trained_count());
  ASSERT_EQ(0, read_centroid(*loaded, &cx, &cy));
  EXPECT_NEAR(100.0f, cx, 1e-3f);
  EXPECT_NEAR(200.0f, cy, 1e-3f);

  auto fresh = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, fresh);
  ASSERT_EQ(0, fresh->init(l2_meta, budgeted_params));
  ASSERT_EQ(0, fresh->train(threads, l2_holder));
  float fx = 0.0f, fy = 0.0f;
  ASSERT_EQ(0, read_centroid(*fresh, &fx, &fy));
  EXPECT_FLOAT_EQ(fx, cx);
  EXPECT_FLOAT_EQ(fy, cy);
  EXPECT_EQ(fresh->stats().trained_count(), loaded->stats().trained_count());
}

}  // namespace
}  // namespace core
}  // namespace zvec
