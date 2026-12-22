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
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <new>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/container/params.h>
#include <zvec/core/framework/index_cluster.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "cluster_params.h"
#include "holder_cluster.h"
#include "workspace_cluster.h"

namespace zvec {
namespace core {

namespace {

using CentroidList = IndexCluster::CentroidList;

// Materialize each row pointer once, independent of worker count. Only the
// pointer lists need to survive until the last child finishes training.
int AssignRows(IndexCluster &cluster, const IndexThreads::Pointer &threads,
               const IndexFeatures &features, CentroidList &cents,
               ailego::MemoryReservation &assignments) {
  ailego::MemoryReservation label_memory;
  std::vector<uint32_t> labels;
  ailego::ReserveVectorCapacity(labels, label_memory, features.count());
  int ret = cluster.label(threads, cents, &labels);
  if (ret) return ret;
  if (labels.size() != features.count()) return IndexError_Mismatch;
  ailego::BudgetedVector<size_t> counts(cents.size(), 0);
  for (auto label : labels) {
    if (label >= counts.size()) return IndexError_Mismatch;
    ++counts[label];
  }
  for (size_t i = 0; i < cents.size(); ++i) {
    ailego::MemoryReservation memory;
    auto &rows = *cents[i].mutable_similars();
    std::vector<const void *>().swap(rows);
    ailego::ReserveVectorCapacity(rows, memory, counts[i]);
    assignments.absorb(std::move(memory));
  }
  for (size_t i = 0; i < labels.size(); ++i)
    cents[labels[i]].mutable_similars()->push_back(features.element(i));
  return 0;
}

// Release temporary row-pointer assignments and their vector capacity across
// every level of a centroid tree before releasing the reservation or features.
void ClearTreeSimilars(CentroidList &cents) {
  for (auto &centroid : cents) {
    std::vector<const void *>().swap(*centroid.mutable_similars());
    if (!centroid.subitems().empty()) {
      ClearTreeSimilars(*centroid.mutable_subitems());
    }
  }
}

// A list owns its slots and feature buffers. Keep child reservations separate
// until the outermost publication, even if an earlier stage built the tree.
struct TreeBudget {
  TreeBudget() = default;
  TreeBudget(TreeBudget &&) noexcept = default;
  TreeBudget &operator=(TreeBudget &&) noexcept = default;

  uintptr_t storage{0};
  ailego::MemoryReservation level;
  ailego::BudgetedVector<TreeBudget> children;

  void publish(ailego::MemoryReservation &out) noexcept {
    out.absorb(std::move(level));
    for (auto &child : children) child.publish(out);
  }

  // Flat clustering can reorder or purge parents. Moving a centroid transfers
  // its child vector's allocation unchanged, including any spare capacity.
  void align_children(const CentroidList &list) {
    if (children.empty()) return;
    size_t first = 0;
    while (first < list.size() && first < children.size() &&
           children[first].storage == key(list[first].subitems()))
      ++first;
    if (first == list.size() || first == children.size()) {
      children.resize(list.size());
      return;
    }

    // Only a reordered suffix needs a lookup. Index the destinations, then
    // move each surviving reservation to its slot without copying the tree.
    using Slot = std::pair<uintptr_t, size_t>;
    ailego::BudgetedVector<Slot> order;
    order.reserve(list.size() - first);
    for (size_t i = first; i < list.size(); ++i)
      order.emplace_back(key(list[i].subitems()), i);
    std::sort(order.begin(), order.end());
    if (children.size() < list.size()) children.resize(list.size());
    for (size_t i = first; i < children.size(); ++i) {
      while (auto id = children[i].storage) {
        auto it = std::lower_bound(order.begin(), order.end(), Slot{id, 0});
        if (it == order.end() || it->first != id) {
          children[i] = TreeBudget{};
          break;
        }
        if (it->second == i) break;
        std::swap(children[i], children[it->second]);
      }
    }
    children.resize(list.size());
  }

  static uintptr_t key(const CentroidList &list) {
    return list.capacity() ? reinterpret_cast<uintptr_t>(list.data()) : 0;
  }
};

// A seed carries the center, batch statistics and child seeds. Assignments
// borrow rows from the previous mount and must be rebuilt by classify().
void CopySeeds(const CentroidList &seeds, CentroidList &out,
               TreeBudget *memory) {
  if (seeds.empty()) return;
  if (memory) {
    ailego::ReserveVectorCapacity(out, memory->level, seeds.size());
  } else {
    out.reserve(seeds.size());
  }
  for (const auto &seed : seeds) {
    auto &copy = out.emplace_back();
    if (memory) {
      ailego::MemoryReservation feature;
      ailego::ReserveStringCapacity(*copy.mutable_buffer(), feature,
                                    seed.size());
      memory->level.absorb(std::move(feature));
    }
    copy.mutable_buffer()->assign(seed.buffer());
    copy.set_score(seed.score());
    copy.set_follows(seed.follows());
    if (seed.subitems().empty()) continue;
    if (memory && memory->children.empty())
      memory->children.resize(seeds.size());
    CopySeeds(seed.subitems(), *copy.mutable_subitems(),
              memory ? &memory->children[out.size() - 1] : nullptr);
  }
  if (memory) memory->storage = TreeBudget::key(out);
}

// In-place Kmeans can purge features while retaining the vector capacity.
size_t LevelBytes(const CentroidList &seeds) {
  size_t bytes = seeds.capacity() * sizeof(IndexCluster::Centroid);
  for (const auto &seed : seeds) {
    if (seed.buffer().capacity() > std::string().capacity())
      bytes += seed.buffer().capacity() + 1;
  }
  return bytes;
}

}  // namespace

/*! Stratified Cluster
 */
class StratifiedCluster : public WorkspaceCluster {
 public:
  //! Constructor
  StratifiedCluster() = default;

  //! Destructor
  ~StratifiedCluster() override = default;

  //! Initialize Cluster
  int init(const IndexMeta &meta, const ailego::Params &params) override {
    meta_ = meta;
    has_budget_workspace_ = false;
    budget_workspace_ = false;
    default_path_.clear();
    has_training_path_ = false;
    training_path_.clear();
    this->update_params(params);
    return 0;
  }

  //! Cleanup Cluster
  int cleanup() override {
    features_.reset();
    return 0;
  }

  //! Reset Cluster
  int reset() override {
    features_.reset();
    return 0;
  }

  //! Update Cluster
  int update(const ailego::Params &params) override {
    this->update_params(params);
    return 0;
  }

  //! Suggest dividing to K clusters
  void suggest(uint32_t k) override {
    cluster_count_ = k;
  }

  //! Mount features
  int mount(IndexFeatures::Pointer feats) override {
    if (!feats) {
      return IndexError_InvalidArgument;
    }
    if (!feats->is_matched(meta_)) {
      return IndexError_Mismatch;
    }
    features_ = std::move(feats);
    return 0;
  }

  //! Cluster
  int cluster_with_workspace(IndexThreads::Pointer threads, CentroidList &cents,
                             ailego::MemoryReservation &memory) override;

  //! Classify
  int classify(IndexThreads::Pointer threads,
               IndexCluster::CentroidList &cents) override;

  //! Label
  int label(IndexThreads::Pointer threads,
            const IndexCluster::CentroidList &cents,
            std::vector<uint32_t> *out) override;

 protected:
  //! Test if it is valid
  bool is_valid() const {
    if (!features_ || !features_->count()) {
      return false;
    }
    return true;
  }

  //! Update parameters
  void update_params(const ailego::Params &params);

  //! Check Centroids
  bool check_centroids(const IndexCluster::CentroidList &cents);

  //! Initialize Sub Clusters
  int init_sub_clusters(IndexCluster::Pointer *first,
                        IndexCluster::Pointer *second);

  //! Initialize First Cluster
  int init_first_cluster(IndexCluster::Pointer *first);

  //! Initialize Second Cluster
  int init_second_cluster(IndexCluster::Pointer *second,
                          IndexFeatures::Pointer features);

 private:
  ailego::Params effective_child_params(const ailego::Params &child) const {
    ailego::Params merged = child;
    if (has_budget_workspace_ && !merged.has(CLUSTER_BUDGET_WORKSPACE)) {
      merged.set(CLUSTER_BUDGET_WORKSPACE, budget_workspace_);
    }
    if (!merged.has(CLUSTER_TRAINING_STORAGE_PATH) &&
        !merged.has(CLUSTER_DEFAULT_STORAGE_PATH) &&
        (!merged.has(CLUSTER_BUDGET_WORKSPACE) ||
         merged.get_as_bool(CLUSTER_BUDGET_WORKSPACE))) {
      if (has_training_path_)
        merged.set(CLUSTER_TRAINING_STORAGE_PATH, training_path_);
      else if (!default_path_.empty())
        merged.set(CLUSTER_DEFAULT_STORAGE_PATH, default_path_);
    }
    return merged;
  }

  int cluster_candidate(IndexThreads::Pointer threads, CentroidList &candidate,
                        TreeBudget &budget, const CentroidList *seeds = nullptr,
                        bool nested = false);

  //! Members
  IndexMeta meta_{};
  IndexFeatures::Pointer features_{};
  uint32_t cluster_count_{0u};
  uint32_t thread_count_{0u};
  uint32_t first_cluster_count_{0u};
  uint32_t second_cluster_count_{0u};
  bool auto_tuning_{false};
  bool has_budget_workspace_{false};
  bool budget_workspace_{false};
  bool has_training_path_{false};
  std::string training_path_{};
  std::string default_path_;
  std::string first_cluster_class_{"OptKmeansCluster"};
  std::string second_cluster_class_{"OptKmeansCluster"};
  ailego::Params first_cluster_params_{};
  ailego::Params second_cluster_params_{};

  // TODO: Maybe optimize later
  uint32_t second_threads_count_{10u};  // todo
};

int StratifiedCluster::cluster_with_workspace(
    IndexThreads::Pointer threads, CentroidList &cents,
    ailego::MemoryReservation &memory) try {
  TreeBudget budget;
  CentroidList candidate;
  int ret = cluster_candidate(std::move(threads), candidate, budget, &cents);
  if (ret != 0) return ret;
  cents.swap(candidate);
  budget.publish(memory);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_Runtime;
}

int StratifiedCluster::cluster_candidate(IndexThreads::Pointer threads,
                                         CentroidList &candidate,
                                         TreeBudget &budget,
                                         const CentroidList *seeds,
                                         bool nested) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (!this->check_centroids(seeds ? *seeds : candidate)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  IndexCluster::Pointer first_cluster;
  int result = init_first_cluster(&first_cluster);
  if (result != 0) {
    LOG_ERROR("Failed to initialize the first cluster.");
    return result;
  }

  if (first_cluster_count_) {
    first_cluster->suggest(first_cluster_count_);
  }

  const auto first_params = effective_child_params(first_cluster_params_);
  const auto second_params = effective_child_params(second_cluster_params_);
  const bool active = ailego::MemoryLimitPool::get_instance().capacity() != 0;
  const bool budget_children = active && UsesClusterBudget(second_params);
  const bool charge =
      budget_children || (active && UsesClusterBudget(first_params));
  if (seeds && !seeds->empty()) {
    CopySeeds(*seeds, candidate, charge ? &budget : nullptr);
  }

  // Nested stages already operate on an unpublished tree. Only a flat
  // replacement retires the previous list, leaving surviving children intact.
  auto train = [](IndexCluster &cluster, const IndexThreads::Pointer &pool,
                  CentroidList &output, TreeBudget &owner) {
    if (auto *nested_cluster = dynamic_cast<StratifiedCluster *>(&cluster))
      return nested_cluster->cluster_candidate(pool, output, owner, nullptr,
                                               /*nested=*/true);
    if (auto *child = dynamic_cast<WorkspaceCluster *>(&cluster)) {
      const uintptr_t before = TreeBudget::key(output);
      ailego::MemoryReservation replacement;
      int ret = child->cluster_with_workspace(pool, output, replacement);
      if (ret != 0) return ret;
      if (replacement.bytes() || TreeBudget::key(output) != before) {
        owner.level.swap(replacement);
      } else if (owner.level.bytes()) {
        owner.level.retain_at_most(LevelBytes(output));
      }
    } else {
      int ret = cluster.cluster(pool, output);
      if (ret != 0) return ret;
      if (owner.level.bytes()) owner.level.retain_at_most(LevelBytes(output));
    }
    owner.storage = TreeBudget::key(output);
    owner.align_children(output);
    return 0;
  };

  // The first clustering
  LOG_DEBUG("Clustering with first cluster: %s.", first_cluster_class_.c_str());
  result = train(*first_cluster, threads, candidate, budget);
  if (result != 0) {
    LOG_ERROR("Failed to cluster in first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  ailego::MemoryReservation assignments;
  // Clear temporary row-pointer vectors before their MemoryReservation is
  // released (and always release nested assignments before returning to the
  // parent). Standalone unbudgeted IndexCluster::cluster() keeps its contract.
  AILEGO_DEFER([&] {
    if (charge || nested) {
      ClearTreeSimilars(candidate);
    }
  });
  if (charge && dynamic_cast<WorkspaceCluster *>(first_cluster.get())) {
    result =
        AssignRows(*first_cluster, threads, *features_, candidate, assignments);
  } else {
    result = first_cluster->classify(threads, candidate);
  }
  if (result != 0) {
    LOG_ERROR("Failed to classify in first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  // Cleanup for saving memory
  first_cluster.reset();

  // Each task owns one stable slot. No worker resizes the parent vector.
  if (budget.children.empty() && budget_children)
    budget.children.resize(candidate.size());

  // Calculate the total cluster count
  uint32_t total_cluster_count = candidate.size() * second_cluster_count_;
  if (cluster_count_) {
    total_cluster_count = cluster_count_;
  }

  auto cluster_child = [&](size_t index,
                           const IndexThreads::Pointer &curr_threads) {
    auto &it = candidate[index];
    IndexCluster::Pointer second_cluster;
    std::shared_ptr<FlexibleIndexFeatures> features =
        std::make_shared<FlexibleIndexFeatures>(meta_, it.similars().data(),
                                                it.similars().size());

    int ret = this->init_second_cluster(&second_cluster, features);
    if (ret != 0) {
      LOG_ERROR("Failed to initialize the second cluster.");
      return ret;
    }

    if (auto_tuning_) {
      if (total_cluster_count) {
        double factor = static_cast<double>(it.similars().size()) /
                        static_cast<double>(this->features_->count());
        second_cluster->suggest(std::max(
            static_cast<uint32_t>(std::floor(total_cluster_count * factor)),
            1u));
      }
    } else if (second_cluster_count_) {
      second_cluster->suggest(second_cluster_count_);
    }

    LOG_DEBUG("Clustering with second cluster: %s.",
              second_cluster_class_.c_str());
    TreeBudget unbudgeted;
    auto &owner = budget.children.empty() ? unbudgeted : budget.children[index];
    ret = train(*second_cluster, curr_threads, *it.mutable_subitems(), owner);
    if (ret != 0) {
      LOG_ERROR("Failed to cluster in second cluster: %s.",
                second_cluster_class_.c_str());
    }
    return ret;
  };

  // Budgeted children share one MemoryLimitPool. Run them sequentially with
  // the caller's thread pool so concurrent matrices cannot starve each other.
  if (budget_children) {
    for (size_t i = 0; i < candidate.size(); ++i) {
      if (candidate[i].similars().empty()) continue;
      int ret = cluster_child(i, threads);
      if (ret != 0) return ret;
      const size_t freed =
          candidate[i].similars().capacity() * sizeof(const void *);
      std::vector<const void *>().swap(*candidate[i].mutable_similars());
      if (assignments.bytes()) {
        (void)assignments.take(freed);
      }
    }
    return 0;
  }

  // Use thread_threads cluster instead
  uint32_t tail_threads = threads->count() % second_threads_count_;
  std::vector<std::shared_ptr<IndexThreads>> threads_cluster;

  // TODO: reusing threads pool?
  // Incase the threads count less than second threads count
  if (threads->count() / second_threads_count_ == 0) {
    for (size_t threads_idx = 0; threads_idx < tail_threads; threads_idx++) {
      std::shared_ptr<IndexThreads> curr_threads =
          std::make_shared<SingleQueueIndexThreads>(1, false);
      threads_cluster.push_back(curr_threads);
    }
  } else {
    for (size_t threads_idx = 0; threads_idx < second_threads_count_;
         threads_idx++) {
      uint32_t curr_threads_count = threads->count() / second_threads_count_;
      if (threads_idx >= second_threads_count_ - tail_threads) {
        curr_threads_count++;
      }
      std::shared_ptr<IndexThreads> curr_threads =
          std::make_shared<SingleQueueIndexThreads>(curr_threads_count, false);
      threads_cluster.push_back(curr_threads);
    }
  }

  auto task_group = threads->make_group();
  if (!task_group) return IndexError_Runtime;

  // Keep the original index status from either side of the queue. Even if
  // submission fails, accepted tasks still reference the candidate tree.
  std::atomic<int> first_error{0};
  auto run_checked = [&](auto &&operation) noexcept {
    if (first_error.load() != 0) return;
    int status;
    try {
      status = operation();
    } catch (const std::bad_alloc &) {
      status = IndexError_NoMemory;
    } catch (...) {
      status = IndexError_Runtime;
    }
    if (status != 0) {
      int expected = 0;
      first_error.compare_exchange_strong(expected, status);
    }
  };

  for (size_t i = 0; i < candidate.size() && first_error.load() == 0; ++i) {
    if (candidate[i].similars().empty()) continue;
    auto curr_threads = threads_cluster[i % threads_cluster.size()];
    auto task = [&, i, curr_threads] {
      run_checked([&] { return cluster_child(i, curr_threads); });
    };
    run_checked([&] {
      task_group->submit(ailego::Closure::New(std::move(task)));
      return 0;
    });
  }
  task_group->wait_finish();
  return first_error.load();
}

int StratifiedCluster::classify(IndexThreads::Pointer threads,
                                IndexCluster::CentroidList &cents) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  IndexCluster::Pointer first_cluster, second_cluster;
  int result = init_sub_clusters(&first_cluster, &second_cluster);
  if (result != 0) {
    LOG_ERROR("Failed to initialize the subclusters.");
    return result;
  }

  // The first classifying
  result = first_cluster->classify(threads, cents);
  if (result != 0) {
    LOG_ERROR("Failed to classify in first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  // Cleanup for saving memory
  first_cluster.reset();

  std::shared_ptr<FlexibleIndexFeatures> shell =
      std::make_shared<FlexibleIndexFeatures>(meta_);

  // The second classifying
  for (IndexCluster::Centroid &it : cents) {
    const auto &feats = it.similars();

    if (feats.empty()) {
      continue;
    }

    shell->mount(feats.data(), feats.size());
    result = second_cluster->mount(shell);
    if (result != 0) {
      LOG_ERROR("Failed to mount features for second cluster: %s.",
                second_cluster_class_.c_str());
      return result;
    }

    result = second_cluster->classify(threads, *it.mutable_subitems());
    if (result != 0) {
      LOG_ERROR("Failed to classify in second cluster: %s.",
                second_cluster_class_.c_str());
      return result;
    }
  }
  return 0;
}

int StratifiedCluster::label(IndexThreads::Pointer threads,
                             const IndexCluster::CentroidList &cents,
                             std::vector<uint32_t> *out) {
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  if (cents.empty()) {
    LOG_ERROR("The input centroid's list is empty.");
    return IndexError_InvalidArgument;
  }

  if (!this->check_centroids(cents)) {
    LOG_ERROR("The input centroid's list includes some invalid centroids.");
    return IndexError_InvalidArgument;
  }

  if (!this->is_valid()) {
    LOG_ERROR("The cluster is not ready.");
    return IndexError_NoReady;
  }

  IndexCluster::Pointer first_cluster;
  int result = init_first_cluster(&first_cluster);
  if (result != 0) {
    LOG_ERROR("Failed to initialize the subclusters.");
    return result;
  }

  result = first_cluster->label(threads, cents, out);
  if (result != 0) {
    LOG_ERROR("Failed to label in first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }
  return 0;
}

void StratifiedCluster::update_params(const ailego::Params &params) {
  params.get(GENERAL_THREAD_COUNT, &thread_count_);
  params.get(GENERAL_CLUSTER_COUNT, &cluster_count_);
  params.get(STRATIFIED_CLUSTER_COUNT, &cluster_count_);
  params.get(STRATIFIED_CLUSTER_FIRST_COUNT, &first_cluster_count_);
  params.get(STRATIFIED_CLUSTER_SECOND_COUNT, &second_cluster_count_);
  params.get(STRATIFIED_CLUSTER_FIRST_CLASS, &first_cluster_class_);
  params.get(STRATIFIED_CLUSTER_SECOND_CLASS, &second_cluster_class_);
  params.get(STRATIFIED_CLUSTER_FIRST_PARAMS, &first_cluster_params_);
  params.get(STRATIFIED_CLUSTER_SECOND_PARAMS, &second_cluster_params_);
  params.get(STRATIFIED_CLUSTER_AUTO_TUNING, &auto_tuning_);
  params.get(STRATIFIED_CLUSTER_SECOND_POOL_COUNT, &second_threads_count_);
  if (params.has(CLUSTER_BUDGET_WORKSPACE)) {
    has_budget_workspace_ = true;
    params.get(CLUSTER_BUDGET_WORKSPACE, &budget_workspace_);
  }
  params.get(CLUSTER_DEFAULT_STORAGE_PATH, &default_path_);
  if (params.has(CLUSTER_TRAINING_STORAGE_PATH)) {
    has_training_path_ = true;
    params.get(CLUSTER_TRAINING_STORAGE_PATH, &training_path_);
  }
}

bool StratifiedCluster::check_centroids(
    const IndexCluster::CentroidList &cents) {
  for (const auto &it : cents) {
    if (it.size() != meta_.element_size()) {
      return false;
    }
  }
  return true;
}

int StratifiedCluster::init_sub_clusters(IndexCluster::Pointer *first,
                                         IndexCluster::Pointer *second) {
  IndexCluster::Pointer first_cluster =
      IndexFactory::CreateCluster(first_cluster_class_);

  if (!first_cluster) {
    LOG_ERROR("Failed to create first cluster: %s.",
              first_cluster_class_.c_str());
    return IndexError_NoExist;
  }

  IndexCluster::Pointer second_cluster =
      IndexFactory::CreateCluster(second_cluster_class_);

  if (!second_cluster) {
    LOG_ERROR("Failed to create second cluster: %s.",
              first_cluster_class_.c_str());
    return IndexError_NoExist;
  }

  int result =
      first_cluster->init(meta_, effective_child_params(first_cluster_params_));
  if (result != 0) {
    LOG_ERROR("Failed to initialize first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  result = second_cluster->init(meta_,
                                effective_child_params(second_cluster_params_));
  if (result != 0) {
    LOG_ERROR("Failed to initialize second cluster: %s.",
              second_cluster_class_.c_str());
    return result;
  }

  result = first_cluster->mount(features_);
  if (result != 0) {
    LOG_ERROR("Failed to mount features for first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  *first = std::move(first_cluster);
  *second = std::move(second_cluster);
  return 0;
}

int StratifiedCluster::init_first_cluster(IndexCluster::Pointer *first) {
  IndexCluster::Pointer first_cluster =
      IndexFactory::CreateCluster(first_cluster_class_);

  if (!first_cluster) {
    LOG_ERROR("Failed to create first cluster: %s.",
              first_cluster_class_.c_str());
    return IndexError_NoExist;
  }

  int result =
      first_cluster->init(meta_, effective_child_params(first_cluster_params_));
  if (result != 0) {
    LOG_ERROR("Failed to initialize first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  result = first_cluster->mount(features_);
  if (result != 0) {
    LOG_ERROR("Failed to mount features for first cluster: %s.",
              first_cluster_class_.c_str());
    return result;
  }

  *first = std::move(first_cluster);
  return 0;
}

int StratifiedCluster::init_second_cluster(IndexCluster::Pointer *second,
                                           IndexFeatures::Pointer features) {
  IndexCluster::Pointer second_cluster =
      IndexFactory::CreateCluster(second_cluster_class_);

  if (!second_cluster) {
    LOG_ERROR("Failed to create second cluster: %s.",
              second_cluster_class_.c_str());
    return IndexError_NoExist;
  }

  int result = second_cluster->init(
      meta_, effective_child_params(second_cluster_params_));
  if (result != 0) {
    LOG_ERROR("Failed to initialize second cluster: %s.",
              second_cluster_class_.c_str());
    return result;
  }

  result = second_cluster->mount(features);
  if (result != 0) {
    LOG_ERROR("Failed to mount features for second cluster: %s.",
              second_cluster_class_.c_str());
    return result;
  }

  *second = std::move(second_cluster);
  return 0;
}

INDEX_FACTORY_REGISTER_CLUSTER(StratifiedCluster);

}  // namespace core
}  // namespace zvec
