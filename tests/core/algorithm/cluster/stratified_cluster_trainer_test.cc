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

#include "algorithm/cluster/stratified_cluster_trainer.h"
#include <cstring>
#include <limits>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_trainer.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/holder_cluster.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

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
                     CentroidList &cents,
                     ailego::MemoryReservation &) override {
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
  IndexTrainer::Pointer make_trainer(uint32_t sample_count, float ratio = 0.0f,
                                     const Params &level = {}) {
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    Params params;
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, "RecordingHolderCluster");
    params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, sample_count);
    params.set(STRATIFIED_TRAINER_SAMPLE_RATIO, ratio);
    params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1", level);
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

TEST_F(StratifiedTrainerInputTest,
       BudgetedReservoirPreservesOrderAndReadsSourceOnce) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  auto reference = make_trainer(4);
  ASSERT_EQ(0,
            reference->train(threads, std::make_shared<TrainerTestHolder>()));
  const auto expected = calls.values;
  for (bool spill : {false, true}) {
    for (bool fallback : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "spill=" << spill << " fallback=" << fallback);
      Params level;
      level.set(CLUSTER_BUDGET_WORKSPACE, true);
      if (spill)
        level.set(CLUSTER_TRAINING_STORAGE_PATH, "./trainer-reservoir");
      auto trainer = make_trainer(4, 0, level);
      auto input = std::make_shared<TrainerTestHolder>();
      if (spill) input->reported_count = SIZE_MAX;
      calls = {};
      calls.holder_result = fallback ? IndexError_NotImplemented : 0;
      input->failed_row = 15;
      EXPECT_EQ(IndexError_ReadData, trainer->train(threads, input));
      EXPECT_EQ(0u, calls.holder_calls);
      EXPECT_EQ(0u, trainer->stats().trained_count());
      EXPECT_EQ(baseline, pool.external_used());
      input->failed_row = SIZE_MAX;
      ASSERT_EQ(0, trainer->train(threads, input));
      EXPECT_EQ(2u, input->iterator_calls);
      EXPECT_EQ(1u, calls.holder_calls);
      EXPECT_EQ(fallback ? 1u : 0u, calls.mount_calls);
      EXPECT_EQ(expected, calls.values);
      EXPECT_EQ(expected.size(), trainer->stats().trained_count());
      EXPECT_EQ(baseline, pool.external_used());
    }
  }
}

TEST_F(StratifiedTrainerInputTest,
       BudgetedTreeSurvivesFailedRetrainUntilCleanup) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  for (const char *algorithm :
       {"OptKmeansCluster", "KmeansCluster", "BatchKmeansCluster"}) {
    for (bool nested : {false, true}) {
      SCOPED_TRACE(::testing::Message() << algorithm << " nested=" << nested);
      Params params, level;
      level.set(CLUSTER_BUDGET_WORKSPACE, true);
      level.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
      level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2u);
      params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, nested ? "2*2" : "2");
      params.set(STRATIFIED_TRAINER_CLASS_NAME, algorithm);
      params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1", level);
      if (nested)
        params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "2", level);
      auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
      ASSERT_EQ(0, trainer->init(meta, params));
      auto input = std::make_shared<TrainerTestHolder>();
      ASSERT_EQ(0, trainer->train(threads, input));
      auto *tree = dynamic_cast<StratifiedClusterTrainer *>(trainer.get());
      ASSERT_NE(nullptr, tree);
      ASSERT_FALSE(tree->centroids().empty());
      const auto *published = tree->centroids().data();
      const auto live = pool.external_used();
      EXPECT_GT(live, baseline);
      auto check_tree = [&](const auto &self,
                            const IndexCluster::CentroidList &list,
                            size_t *bytes) -> void {
        *bytes += list.capacity() * sizeof(IndexCluster::Centroid);
        for (const auto &c : list) {
          EXPECT_TRUE(c.similars().empty());
          EXPECT_EQ(0u, c.similars().capacity());
          if (c.buffer().capacity() > std::string().capacity()) {
            *bytes += c.buffer().capacity() + 1;
          }
          if (!c.subitems().empty()) {
            self(self, c.subitems(), bytes);
          }
        }
      };
      size_t measured_bytes = 0;
      check_tree(check_tree, tree->centroids(), &measured_bytes);
      EXPECT_EQ(measured_bytes, live - baseline);
      for (const auto &c : tree->centroids()) {
        if (nested && c.follows()) EXPECT_FALSE(c.subitems().empty());
      }
      {
        ailego::MemoryReservation filler;
        filler.add(pool.available() - 8);
        ASSERT_EQ(IndexError_NoMemory, trainer->train(threads, input));
      }
      EXPECT_EQ(published, tree->centroids().data());
      EXPECT_EQ(live, pool.external_used());
      input->failed_row = 15;
      EXPECT_EQ(IndexError_ReadData, trainer->train(threads, input));
      EXPECT_EQ(16u, trainer->stats().trained_count());
      EXPECT_EQ(published, tree->centroids().data());
      EXPECT_EQ(live, pool.external_used());
      input->failed_row = SIZE_MAX;
      ASSERT_EQ(0, trainer->train(threads, input));
      ASSERT_EQ(0, trainer->cleanup());
      EXPECT_EQ(baseline, pool.external_used());
    }
  }

  // Nested StratifiedCluster combinations (both KmeansCluster*StratifiedCluster
  // and StratifiedCluster*KmeansCluster) must recursively release all subtree
  // similars vectors and match exact tree capacity accounting before release.
  auto large_input =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DT_FP32>>(1);
  for (uint32_t i = 0; i < 8192u; ++i) {
    ailego::NumericalVector<float> val(1);
    val[0] = static_cast<float>(i % 17);
    large_input->emplace(i, std::move(val));
  }
  for (const char *combo :
       {"KmeansCluster*StratifiedCluster", "StratifiedCluster*KmeansCluster"}) {
    SCOPED_TRACE(combo);
    Params level, nested_level, params;
    level.set(CLUSTER_BUDGET_WORKSPACE, true);
    level.set(KMEANS_CLUSTER_MAX_ITERATIONS, 2u);
    level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2u);
    nested_level.set(CLUSTER_BUDGET_WORKSPACE, true);
    nested_level.set(STRATIFIED_CLUSTER_FIRST_CLASS, "KmeansCluster");
    nested_level.set(STRATIFIED_CLUSTER_SECOND_CLASS, "KmeansCluster");
    nested_level.set(STRATIFIED_CLUSTER_FIRST_COUNT, 1u);
    nested_level.set(STRATIFIED_CLUSTER_SECOND_COUNT, 1u);
    nested_level.set(STRATIFIED_CLUSTER_FIRST_PARAMS, level);
    nested_level.set(STRATIFIED_CLUSTER_SECOND_PARAMS, level);

    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1*1");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, combo);
    const bool first_nested =
        std::string(combo).rfind("StratifiedCluster", 0) == 0;
    params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1",
               first_nested ? nested_level : level);
    params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "2",
               first_nested ? level : nested_level);

    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_EQ(0, trainer->init(meta, params));
    ASSERT_EQ(0, trainer->train(threads, large_input));
    auto *tree = dynamic_cast<StratifiedClusterTrainer *>(trainer.get());
    ASSERT_NE(nullptr, tree);
    ASSERT_FALSE(tree->centroids().empty());

    auto check_tree = [&](const auto &self,
                          const IndexCluster::CentroidList &list,
                          size_t *bytes) -> void {
      *bytes += list.capacity() * sizeof(IndexCluster::Centroid);
      for (const auto &c : list) {
        EXPECT_TRUE(c.similars().empty());
        EXPECT_EQ(0u, c.similars().capacity());
        if (c.buffer().capacity() > std::string().capacity()) {
          *bytes += c.buffer().capacity() + 1;
        }
        if (!c.subitems().empty()) {
          self(self, c.subitems(), bytes);
        }
      }
    };
    size_t measured_bytes = 0;
    check_tree(check_tree, tree->centroids(), &measured_bytes);
    const size_t live = pool.external_used();
    EXPECT_EQ(measured_bytes, live - baseline);

    // Failed retrain preserves published tree and exact charge.
    const auto *published = tree->centroids().data();
    {
      ailego::MemoryReservation filler;
      filler.add(pool.available() - 8);
      ASSERT_EQ(IndexError_NoMemory, trainer->train(threads, large_input));
    }
    EXPECT_EQ(published, tree->centroids().data());
    EXPECT_EQ(live, pool.external_used());

    // Successful retrain keeps every subtree clear and charge exact.
    ASSERT_EQ(0, trainer->train(threads, large_input));
    measured_bytes = 0;
    check_tree(check_tree, tree->centroids(), &measured_bytes);
    EXPECT_EQ(measured_bytes, pool.external_used() - baseline);

    // Dump and load into a fresh trainer releases budgeted reservation cleanly.
    const std::string dump_path =
        std::string("nested_tree_") + (first_nested ? "sk" : "ks") + ".idx";
    auto rm_dump = ailego::ScopeGuard::Make(
        [&] { ailego::File::RemovePath(dump_path); });
    {
      auto dumper = IndexFactory::CreateDumper("FileDumper");
      ASSERT_NE(nullptr, dumper);
      ASSERT_EQ(0, dumper->create(dump_path));
      ASSERT_EQ(0, trainer->dump(dumper));
      ASSERT_EQ(0, dumper->close());
    }
    {
      auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init({}));
      ASSERT_EQ(0, storage->open(dump_path, false));
      ASSERT_EQ(0, trainer->load(storage));
    }
    EXPECT_EQ(baseline, pool.external_used());
    measured_bytes = 0;
    check_tree(check_tree, tree->centroids(), &measured_bytes);
    EXPECT_GT(measured_bytes, 0u);

    ASSERT_EQ(0, trainer->cleanup());
    EXPECT_EQ(baseline, pool.external_used());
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

TEST_F(StratifiedTrainerInputTest, KmeansDoesNotReopenAfterReadFailure) {
  // Advancing a one-pass iterator erases the row. A second pass would
  // silently train on the remaining rows and publish a different mean.
  struct Holder : OnePassIndexHolder<IndexMeta::DT_FP32> {
    Holder() : OnePassIndexHolder(1) {}
    struct FailingIterator : Iterator {
      using Iterator::Iterator;
      void next() override {
        Iterator::next();
        failed = true;
      }
      bool is_valid() const override {
        return !failed && Iterator::is_valid();
      }
      int status() const override {
        return failed ? IndexError_NotImplemented : 0;
      }
      bool failed{false};
    };
    IndexHolder::Iterator::Pointer create_iterator() override {
      if (++opens == 1) return std::make_unique<FailingIterator>(this);
      return OnePassIndexHolder::create_iterator();
    }
    size_t opens{0};
  };

  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  IndexMeta meta(IndexMeta::DT_FP32, 1);
  meta.set_metric("SquaredEuclidean", 0, Params());
  for (const char *name : {"KmeansCluster", "BatchKmeansCluster"}) {
    SCOPED_TRACE(name);
    Params params, level;
    level.set(CLUSTER_BUDGET_WORKSPACE, true);
    params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
    params.set(STRATIFIED_TRAINER_CLASS_NAME, name);
    params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1", level);
    auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->init(meta, params));
    auto holder = std::make_shared<Holder>();
    ASSERT_TRUE(holder->emplace(0, ailego::NumericalVector<float>(1, 13.f)));
    ASSERT_TRUE(holder->emplace(1, ailego::NumericalVector<float>(1, 1.f)));
    EXPECT_EQ(IndexError_ReadData, trainer->train(threads, holder));
    EXPECT_EQ(1u, holder->opens);
    EXPECT_EQ(1u, holder->count());
    EXPECT_EQ(0u, trainer->stats().trained_count());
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
       StratifiedClusterPropagatesBudgetAndRespectsChildOverrides) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();

  constexpr uint32_t kDim = 129U, kCount = 256U;
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto input = std::make_shared<CompactIndexFeatures>(meta);
  std::vector<float> row(kDim, 0.0f);
  for (uint32_t i = 0; i < kCount; ++i) {
    row[0] = static_cast<float>(i);
    input->emplace(row.data());
  }
  auto two_threads = std::make_shared<SingleQueueIndexThreads>(2, false);

  auto run_under_room = [&](const Params &params, size_t room) {
    auto cluster = IndexFactory::CreateCluster("StratifiedCluster");
    EXPECT_NE(nullptr, cluster);
    EXPECT_EQ(0, cluster->init(meta, params));
    EXPECT_EQ(0, cluster->mount(input));
    ailego::MemoryReservation filler;
    EXPECT_GT(pool.available(), room);
    filler.add(pool.available() - room);
    IndexCluster::CentroidList cents;
    return cluster->cluster(two_threads, cents);
  };

  // 1. Parent CLUSTER_BUDGET_WORKSPACE=true propagates to both children when
  //    neither specifies an explicit setting.
  Params parent_budgeted;
  parent_budgeted.set(CLUSTER_BUDGET_WORKSPACE, true);
  parent_budgeted.set(STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
  parent_budgeted.set(STRATIFIED_CLUSTER_SECOND_COUNT, 3U);
  EXPECT_EQ(IndexError_NoMemory, run_under_room(parent_budgeted, 64UL << 10));
  EXPECT_EQ(baseline, pool.external_used());

  // 2. Explicit child CLUSTER_BUDGET_WORKSPACE=false overrides the parent.
  Params unbudgeted_child;
  unbudgeted_child.set(CLUSTER_BUDGET_WORKSPACE, false);
  unbudgeted_child.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  Params both_disabled = parent_budgeted;
  both_disabled.set(STRATIFIED_CLUSTER_FIRST_PARAMS, unbudgeted_child);
  both_disabled.set(STRATIFIED_CLUSTER_SECOND_PARAMS, unbudgeted_child);
  EXPECT_EQ(0, run_under_room(both_disabled, 64UL << 10));
  EXPECT_EQ(baseline, pool.external_used());

  // 3. Disabling only the first child still propagates the parent budget to
  //    the second child (which lacks an explicit setting).
  Params second_inherits = parent_budgeted;
  second_inherits.set(STRATIFIED_CLUSTER_FIRST_PARAMS, unbudgeted_child);
  EXPECT_EQ(IndexError_NoMemory, run_under_room(second_inherits, 64UL << 10));
  EXPECT_EQ(baseline, pool.external_used());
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

  Params budgeted_level, budgeted_params;
  budgeted_level.set(CLUSTER_BUDGET_WORKSPACE, true);
  budgeted_level.set(OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2u);
  budgeted_level.set(OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0u);
  budgeted_params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, "1");
  budgeted_params.set(STRATIFIED_TRAINER_CLASS_NAME, "OptKmeansCluster");
  budgeted_params.set(STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1",
                      budgeted_level);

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

  auto trainer = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, trainer);
  ASSERT_EQ(0, trainer->init(ip_meta, budgeted_params));
  const auto baseline = pool.external_used();
  ASSERT_EQ(0, trainer->train(threads, ip_holder));
  EXPECT_GT(pool.external_used(), baseline);
  float cx = 0.0f, cy = 0.0f;
  ASSERT_EQ(0, read_centroid(*trainer, &cx, &cy));
  EXPECT_NEAR(0.6f, cx, 1e-4f);
  EXPECT_NEAR(0.8f, cy, 1e-4f);

  // Same-config failure preserves previous centroids and stats.
  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), 64u);
    filler.add(pool.available() - 64u);
    EXPECT_EQ(IndexError_NoMemory, trainer->train(threads, ip_holder));
  }
  EXPECT_EQ(64u, trainer->stats().trained_count());
  ASSERT_EQ(0, read_centroid(*trainer, &cx, &cy));
  EXPECT_NEAR(0.6f, cx, 1e-4f);

  std::remove(trainer_file.c_str());
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(trainer_file));
  ASSERT_EQ(0, trainer->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  ASSERT_EQ(0, trainer->init(l2_meta, budgeted_params));
  EXPECT_EQ(baseline, pool.external_used());

  // Loading an old model, re-initializing with a new config, and hitting OOM
  // must invalidate old centroids and stats rather than publishing stale data.
  auto loaded = IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, loaded);
  auto storage = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(trainer_file, false));
  ASSERT_EQ(0, loaded->load(storage));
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

  const auto before_train = pool.external_used();
  ASSERT_EQ(0, loaded->train(threads, l2_holder));
  EXPECT_EQ(256u, loaded->stats().trained_count());
  ASSERT_EQ(0, read_centroid(*loaded, &cx, &cy));
  EXPECT_NEAR(100.0f, cx, 1e-3f);
  EXPECT_NEAR(200.0f, cy, 1e-3f);

  ASSERT_EQ(0, loaded->load(storage));
  EXPECT_EQ(before_train, pool.external_used());
}

}  // namespace
}  // namespace core
}  // namespace zvec
