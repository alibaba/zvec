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
#include "stratified_cluster_trainer.h"
#include <cmath>
#include <type_traits>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_helper.h>
#include "utility/ordinal_access_holder.h"
#include "cluster_params.h"
#include "cluster_sample.h"
#include "holder_cluster.h"
#include "workspace_cluster.h"

namespace zvec {
namespace core {

namespace {
// Mounted multi-level clusters retain row pointers until classification
// finishes. Keep the contiguous fallback buffer charged for that lifetime.
class TrainingFeatures : public CoherentIndexFeatures {
 public:
  explicit TrainingFeatures(const IndexMeta &meta)
      : CoherentIndexFeatures(meta) {}
  void reserve(size_t count) {
    if (!element_size() || count > SIZE_MAX / element_size())
      throw std::bad_alloc();
    rows_.reserve(count * element_size());
  }
  void emplace(const void *data) {
    const auto *row = static_cast<const uint8_t *>(data);
    rows_.insert(rows_.end(), row, row + element_size());
    mount(rows_.data(), rows_.size());
  }
  void replace(size_t i, const void *data) {
    std::memcpy(rows_.data() + i * element_size(), data, element_size());
  }

 private:
  ailego::BudgetedVector<uint8_t> rows_;
};

// Recursively release temporary row-pointer vectors and their capacity before
// mounted features are released or the trained centroid tree is published.
void ClearTreeSimilars(IndexCluster::CentroidList &cents) {
  for (auto &centroid : cents) {
    std::vector<const void *>().swap(*centroid.mutable_similars());
    if (!centroid.subitems().empty()) {
      ClearTreeSimilars(*centroid.mutable_subitems());
    }
  }
}
}  // namespace

const std::string StratifiedClusterTrainer::SEP_TOKEN = "*";
const std::string StratifiedClusterTrainer::DEFAULT_CLUSTER_CLASS =
    "OptKmeansCluster";

int StratifiedClusterTrainer::init_params(const ailego::Params &params) {
  sample_count_ = 0u;
  sample_ratio_ = 0.0f;
  thread_count_ = 0u;
  cluster_auto_tuning_ = false;
  suggest_centriod_cnt_ = 0u;
  class_name_.clear();
  cluster_class_.clear();
  centroid_num_vec_.clear();
  cluster_params_.clear();

  params.get(STRATIFIED_TRAINER_SAMPLE_COUNT, &sample_count_);
  params.get(STRATIFIED_TRAINER_SAMPLE_RATIO, &sample_ratio_);
  params.get(STRATIFIED_TRAINER_THREAD_COUNT, &thread_count_);
  cluster_auto_tuning_ = params.get_as_bool(STRATIFIED_TRAINER_AUTOAUNE);

  std::string centroids_num =
      params.get_as_string(STRATIFIED_TRAINER_CLUSTER_COUNT);
  if (!centroids_num.empty()) {
    ailego::StringHelper::Split(centroids_num, SEP_TOKEN, &centroid_num_vec_);
    for (size_t i = 0; i < centroid_num_vec_.size(); ++i) {
      if (centroid_num_vec_[i] == 0) {
        LOG_ERROR("Invalid centroid num %s", centroids_num.c_str());
        return IndexError_InvalidArgument;
      }
    }
  } else {
    LOG_ERROR("No centroids_num configed.");
    return IndexError_InvalidArgument;
  }

  size_t level_cnt = centroid_num_vec_.size();
  for (size_t i = 1; i <= level_cnt; ++i) {
    std::string level_params_key =
        STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    ailego::Params level_params;
    params.get(level_params_key, &level_params);
    cluster_params_.push_back(level_params);
  }

  std::string cluster_class(DEFAULT_CLUSTER_CLASS);
  params.get(STRATIFIED_TRAINER_CLASS_NAME, &cluster_class);
  ailego::StringHelper::Split(cluster_class, SEP_TOKEN, &cluster_class_);
  if (cluster_class_.size() == 1) {
    // repeat the cluster class to level_cnt
    for (size_t i = 1; i < level_cnt; ++i) {
      cluster_class_.push_back(cluster_class_[0]);
    }
  } else if (cluster_class_.size() != level_cnt) {
    LOG_ERROR("Cluster class should be equal to level count");
    return IndexError_InvalidArgument;
  }
  return 0;
}

int StratifiedClusterTrainer::init(const IndexMeta &index_meta,
                                   const ailego::Params &params) {
  // Invalidate any previous configuration's published model before installing
  // a new configuration so a failed train() cannot publish stale centroids
  // under the new metadata.
  cluster_ = nullptr;
  IndexCluster::CentroidList().swap(centroids_);
  centroid_memory_ = {};
  stats_.set_trained_count(0u);
  stats_.set_discarded_count(0u);
  stats_.set_trained_costtime(0u);

  int err = init_params(params);
  if (err != 0) {
    LOG_ERROR("init params failed, errno:%d,%s", err, IndexError::What(err));
    return err;
  }

  meta_ = index_meta;
  ailego::Params cluster_params;
  if (centroid_num_vec_.size() == 0) {
    LOG_ERROR("invalid centroid num");
    return IndexError_InvalidArgument;
  } else if (centroid_num_vec_.size() == 1) {
    // one level clustering
    class_name_ = cluster_class_[0];
    cluster_params = cluster_params_[0];
    suggest_centriod_cnt_ = centroid_num_vec_[0];
  } else if (centroid_num_vec_.size() == 2) {
    // cluster level > 1
    class_name_ = "StratifiedCluster";
    int level_cnt = centroid_num_vec_.size();
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_CLASS,
                       cluster_class_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_CLASS,
                       cluster_class_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_COUNT,
                       centroid_num_vec_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_COUNT,
                       centroid_num_vec_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_FIRST_PARAMS,
                       cluster_params_[level_cnt - 2]);
    cluster_params.set(STRATIFIED_CLUSTER_SECOND_PARAMS,
                       cluster_params_[level_cnt - 1]);
    cluster_params.set(STRATIFIED_CLUSTER_AUTO_TUNING, cluster_auto_tuning_);
    suggest_centriod_cnt_ =
        centroid_num_vec_[level_cnt - 1] * centroid_num_vec_[level_cnt - 2];
  } else {
    LOG_ERROR("Unsupported more than 2 level clustering.");
    return IndexError_Unsupported;
  }

  cluster_ = IndexFactory::CreateCluster(class_name_);
  if (!cluster_) {
    LOG_ERROR("Failed to create cluster[%s]", class_name_.c_str());
    return IndexError_InvalidArgument;
  }
  int result = cluster_->init(meta_, cluster_params);
  if (result != 0) {
    LOG_ERROR("Failed to initialize of cluster[%s], error: %d, %s",
              class_name_.c_str(), result, IndexError::What(result));
    return result;
  }
  if (suggest_centriod_cnt_ > 0) {
    cluster_->suggest(suggest_centriod_cnt_);
  }

  return 0;
}

int StratifiedClusterTrainer::cleanup() {
  cluster_ = nullptr;
  IndexCluster::CentroidList().swap(centroids_);
  centroid_memory_ = {};
  meta_.clear();
  sample_count_ = 0u;
  sample_ratio_ = 0.0f;
  thread_count_ = 0u;
  cluster_auto_tuning_ = false;
  suggest_centriod_cnt_ = 0u;
  class_name_.clear();
  cluster_class_.clear();
  centroid_num_vec_.clear();
  cluster_params_.clear();
  stats_.set_trained_count(0u);
  stats_.set_discarded_count(0u);
  stats_.set_trained_costtime(0u);
  return 0;
}

int StratifiedClusterTrainer::train(IndexThreads::Pointer threads,
                                    IndexHolder::Pointer holder) try {
  ailego::ElapsedTime timer;
  if (!holder) {
    return IndexError_InvalidArgument;
  }
  if (!holder->is_matched(meta_)) {
    return IndexError_Mismatch;
  }
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  const size_t holder_count = holder->count();
  const bool has_known_count = holder_count != static_cast<size_t>(-1);
  if (!std::isfinite(sample_ratio_) || sample_ratio_ < 0.0f ||
      (!has_known_count && sample_ratio_ > 0.0f)) {
    return IndexError_InvalidArgument;
  }
  size_t train_sample_count = sample_count_;
  if (has_known_count && sample_ratio_ > 0.0f) {
    size_t ratio_sample_count = holder_count;
    if (sample_ratio_ < 1.0f) {
      const float requested = sample_ratio_ * holder_count;
      // Preserve the existing sampling calculation, but clamp before converting
      // to an integer: rounded counts and ratios above one must not overflow.
      if (requested < static_cast<float>(holder_count)) {
        ratio_sample_count = static_cast<size_t>(requested);
      }
    }
    train_sample_count = std::max(train_sample_count, ratio_sample_count);
  }

  // Input belongs to the first level. An explicit child-only budget must
  // not change how the parent acquires its rows.
  const bool budgeted = ailego::MemoryLimitPool::get_instance().capacity() &&
                        !cluster_params_.empty() &&
                        UsesClusterBudget(cluster_params_.front());
  auto *streaming_cluster = dynamic_cast<HolderCluster *>(cluster_.get());
  if (budgeted && streaming_cluster && train_sample_count &&
      train_sample_count < holder_count) {
    auto sample = std::make_shared<ClusterSample>();
    int ret = sample->collect(
        std::move(holder), train_sample_count,
        cluster_params_.front().get_as_string(CLUSTER_TRAINING_STORAGE_PATH),
        cluster_params_.front().get_as_string(CLUSTER_DEFAULT_STORAGE_PATH));
    if (ret != 0) return ret;
    holder = std::move(sample);
    train_sample_count = 0;
  }
  ailego::MemoryReservation candidate_memory;
  IndexCluster::CentroidList candidate;
  size_t trained_count = holder->count();
  int result = IndexError_NotImplemented;
  // Reservoir sampling preserves every row in input order when its capacity
  // covers the known corpus. Such a request is full training, too.
  if (trained_count != SIZE_MAX &&
      (train_sample_count == 0 || train_sample_count >= trained_count)) {
    if (streaming_cluster) {
      // A previous fallback train may still have features mounted. They are
      // not needed by a new one-shot train and must not overlap its matrix.
      result = cluster_->reset();
      if (result != 0) {
        return result;
      }
      result = streaming_cluster->cluster_holder(threads, holder, candidate,
                                                 candidate_memory);
      if (result == 0) {
        LOG_INFO("Trained directly from holder, HolderCount=%lu",
                 trained_count);
      }
    }
  }

  // Only an unsupported capability may fall back. Real read/validation errors
  // must propagate, rather than retrying an already consumed holder.
  if (result == IndexError_NotImplemented) {
    IndexHolder::Iterator::Pointer iter;
    if (int ret = CreateHolderIterator(holder.get(), &iter)) return ret;
    IndexFeatures::Pointer features;
    auto collect = [&](auto rows, size_t capacity) -> int {
      if (capacity != SIZE_MAX) rows->reserve(capacity);
      for (; iter->is_valid(); iter->next()) {
        if (int status = iter->status()) return status;
        const void *data = iter->data();
        if (int status = iter->status()) return status;
        if (!data) return IndexError_ReadData;
        rows->emplace(data);
      }
      features = std::move(rows);
      return iter->status();
    };
    auto materialize = [&](auto *tag) -> int {
      using Rows = std::remove_pointer_t<decltype(tag)>;
      if (train_sample_count) {
        return collect(std::make_shared<SampleIndexFeatures<Rows>>(
                           meta_, train_sample_count),
                       std::min(train_sample_count, holder->count()));
      }
      return collect(std::make_shared<Rows>(meta_), holder->count());
    };
    result = budgeted
                 ? materialize(static_cast<TrainingFeatures *>(nullptr))
                 : materialize(static_cast<CompactIndexFeatures *>(nullptr));
    if (result) return result;
    iter.reset();

    // A requested sample may exceed the corpus, and an iterator's size may be
    // unknown until it has been consumed. Report the actual training input.
    trained_count = features->count();
    holder.reset();
    result = cluster_->mount(features);
    if (result != 0) {
      LOG_ERROR("Failed to mount features of cluster[%s], error: %d, %s",
                class_name_.c_str(), result, IndexError::What(result));
      return result;
    }
    candidate.clear();
    if (auto *workspace = dynamic_cast<WorkspaceCluster *>(cluster_.get())) {
      AILEGO_DEFER([&] {
        ClearTreeSimilars(candidate);
        if (budgeted) cluster_->reset();
      });
      result = workspace->cluster_with_workspace(std::move(threads), candidate,
                                                 candidate_memory);
    } else {
      result = cluster_->cluster(std::move(threads), candidate);
    }
  }

  holder.reset();
  if (result != 0) {
    LOG_ERROR("Failed to cluster features of cluster[%s], error: %d, %s",
              class_name_.c_str(), result, IndexError::What(result));
    return result;
  }

  // check build result
  std::vector<size_t> level_size;
  std::function<void(const IndexCluster::CentroidList &, size_t)>
      cal_centroid_cnt =
          [&cal_centroid_cnt, &level_size](
              const IndexCluster::CentroidList &cents, size_t level) {
            if (level > level_size.size()) {
              level_size.resize(level);
            }
            level_size[level - 1] += cents.size();
            for (const auto &it : cents) {
              if (!it.subitems().empty()) {
                cal_centroid_cnt(it.subitems(), level + 1);
              }
            }
          };
  cal_centroid_cnt(candidate, 1);

  size_t centroids_num = level_size[level_size.size() - 1];
  if (centroids_num > suggest_centriod_cnt_) {
    LOG_WARN(
        "Built centroid(%zd level) count[%zd] bigger than expected "
        "count[%d]",
        level_size.size(), centroids_num, suggest_centriod_cnt_);
  } else {
    LOG_INFO("Built centroid(%zd level) count[%zd], expected count[%d]",
             level_size.size(), centroids_num, suggest_centriod_cnt_);
  }

  // Only the tree is serialized. Drop borrowed row pointers across all levels
  // before publication so no dangling pointers or uncharged buffers escape.
  ClearTreeSimilars(candidate);
  centroids_.swap(candidate);
  centroid_memory_.swap(candidate_memory);
  stats_.set_trained_count(trained_count);
  stats_.set_discarded_count(0);
  stats_.set_trained_costtime(timer.milli_seconds());

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int StratifiedClusterTrainer::load(IndexStorage::Pointer cntr) {
  if (!cntr) {
    LOG_ERROR("IndexStorage is nullptr.");
    return IndexError_InvalidArgument;
  }
  std::shared_ptr<MemoryIndexBundle> bundle =
      std::make_shared<MemoryIndexBundle>();
  if (!bundle) {
    LOG_ERROR("New MemoryInndexBundle failed.");
    return IndexError_NoMemory;
  }

  auto results = cntr->get_all();
  for (auto &it : results) {
    IndexStorage::Segment::Pointer &seg = it.second;
    if (!seg) {
      LOG_ERROR("Get Segment %s failed.", it.first.c_str());
      return IndexError_InvalidArgument;
    }
    size_t data_size = seg->data_size();
    IndexStorage::MemoryBlock data;
    size_t actual_size = seg->read(0, data, data_size);
    if (actual_size != data_size) {
      LOG_ERROR("Read data failed expect %zu, actual %zu.", data_size,
                actual_size);
      return IndexError_ReadData;
    }
    bundle->set(it.first, data.data(), data_size);
  }

  IndexMeta loaded_meta;
  int result = IndexHelper::DeserializeFromStorage(cntr.get(), &loaded_meta);
  if (result != 0) {
    LOG_ERROR("Failed to deserialize meta from container");
    return result;
  }

  IndexCluster::CentroidList loaded_centroids;
  result = IndexCluster::Deserialize(loaded_meta, std::move(bundle),
                                     &loaded_centroids);
  if (result != 0) {
    LOG_ERROR("Failed to deserialize index: %d", result);
    return result;
  }
  meta_ = std::move(loaded_meta);
  centroids_ = std::move(loaded_centroids);
  centroid_memory_ = {};
  stats_.set_trained_count(0u);
  stats_.set_discarded_count(0u);
  stats_.set_trained_costtime(0u);
  return 0;
}

int StratifiedClusterTrainer::dump(const IndexDumper::Pointer &dumper) {
  const IndexMeta saved_meta = StripTrainingWorkspace(meta_);
  IndexBundle::Pointer bundle;
  int result = IndexCluster::Serialize(saved_meta, centroids_, &bundle);
  if (result != 0) {
    LOG_ERROR("IndexCluster Serialize failed with ret %d.", result);
    return result;
  }

  result = IndexHelper::SerializeToDumper(saved_meta, dumper.get());
  if (result != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return result;
  }

  for (const auto &it : bundle->all()) {
    size_t data_size = it.second.size();
    result = dumper->append(it.first, data_size, 0, 0);
    if (result != 0) {
      LOG_ERROR("Dumper append meta %s %zu failed.", it.first.c_str(),
                data_size);
      return IndexError_PackIndex;
    }
    size_t actual_size = dumper->write(it.second.buffer(), data_size);
    if (actual_size != data_size) {
      LOG_ERROR("Dumper segment %s expect %zu, actual %zu.", it.first.c_str(),
                data_size, actual_size);
      return IndexError_PackIndex;
    }
  }
  return 0;
}

const IndexMeta &StratifiedClusterTrainer::meta() const {
  return meta_;
}

const IndexTrainer::Stats &StratifiedClusterTrainer::stats() const {
  return stats_;
}

IndexBundle::Pointer StratifiedClusterTrainer::indexes() const {
  IndexBundle::Pointer bundle;
  IndexCluster::Serialize(meta_, centroids_, &bundle);
  return bundle;
}

//! Register Cluster Trainer in Factory
INDEX_FACTORY_REGISTER_TRAINER(StratifiedClusterTrainer);

}  // namespace core
}  // namespace zvec
