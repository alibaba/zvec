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
#include "ivf_builder.h"
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/utility/string_helper.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/cluster/stratified_cluster_trainer.h"
#include "algorithm/cluster/workspace_cluster.h"
#include "turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h"
#include "turbo/quantizer/common/pq_training.h"
#include "turbo/quantizer/quantizer.h"
#include "utility/budgeted_input_policy.h"
#include "utility/pq_scratch.h"
#include "ivf_dumper.h"

namespace zvec {
namespace core {

/*! IndexHolder support filtered by vector labels
 */
class LabelFilteredIndexHolder : public IndexHolder,
                                 public BudgetedInputPolicy {
 public:
  using ReadId =
      std::function<int(size_t, uint32_t *, IVFBuildRecords::ReadWindow *)>;
  /*! Index Holder Iterator
   */
  class Iterator : public IndexHolder::Iterator {
   public:
    //! Index Holder Iterator Pointer
    typedef std::unique_ptr<Iterator> Pointer;

    //! Constructor
    Iterator(const IVFBuilder::RandomAccessIndexHolder::Pointer &holder,
             size_t count, ReadId read)
        : holder_(holder), count_(count), read_(std::move(read)) {}

    //! Destructor
    ~Iterator() override = default;

    const void *data() const override {
      return is_valid() ? data_ : nullptr;
    }

    bool is_valid() const override {
      if (status_ != 0 || index_ >= count_) return false;
      if (!data_) {
        status_ = read_(index_, &id_, &labels_);
        if (status_ == 0)
          status_ = holder_->read_element(id_, &buffer_, &data_);
      }
      return status_ == 0;
    }

    int status() const override {
      return status_;
    }

    uint64_t key() const override {
      return is_valid() ? id_ : 0;
    }

    void next() override {
      ++index_;
      data_ = nullptr;
    }

   private:
    mutable const void *data_{nullptr};
    mutable uint32_t id_{0};
    const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{nullptr};
    size_t count_{0};
    ReadId read_;
    size_t index_{0};
    mutable IVFBuildRecords::ReadWindow labels_;
    mutable ailego::BudgetedMappedBuffer buffer_;
    mutable int status_{0};
  };

  //! Constructor
  LabelFilteredIndexHolder(
      const IVFBuilder::RandomAccessIndexHolder::Pointer &holder, size_t count,
      ReadId read)
      : holder_(holder), count_(count), read_(std::move(read)) {}

  bool budget_workspace() const override {
    return holder_->budget_workspace();
  }

  //! Retrieve count of elements in holder (-1 indicates unknown)
  size_t count() const override {
    return count_;
  }

  //! Retrieve dimension
  size_t dimension() const override {
    return holder_->dimension();
  }

  //! Retrieve type information
  IndexMeta::DataType data_type() const override {
    return holder_->data_type();
  }

  //! Retrieve element size in bytes
  size_t element_size() const override {
    return holder_->element_size();
  }

  //! Retrieve if it can multi-pass
  bool multipass() const override {
    return true;
  }

  //! Create a new iterator
  IndexHolder::Iterator::Pointer create_iterator() override {
    return IndexHolder::Iterator::Pointer(
        new LabelFilteredIndexHolder::Iterator(holder_, count_, read_));
  }

 private:
  //! Members
  const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{};
  size_t count_{0};
  ReadId read_;
};

static bool KeepSnapshotResident(size_t bytes, size_t pending_bytes,
                                 size_t dump_workspace) {
  if (bytes > TemporaryBufferStorage::EstimatedOverheadBytes(bytes))
    return false;

  const auto &pool = ailego::MemoryLimitPool::get_instance();
  size_t room = pool.capacity();
  if (!room) return true;

  // Count reclaimable pages and cache entries as potential headroom. Actual
  // allocations still go through pool admission, including pin and RSS checks.
  const auto external = pool.external_used();
  const auto fixed = external - std::min(external, pool.evictable_cache_used());
  room -= std::min(room, pool.metadata_used());
  room -= std::min(room, fixed);
  // If even the writer's fixed metadata cannot fit, try the resident path.
  // Otherwise the writer can retire before dump, unlike a resident copy.
  const auto writer =
      ailego::VecBufferPool::metadata_bytes_for_page_count(1, true, true);
  if (room <= writer) return true;
  room -= std::min(room, dump_workspace);
  room -= std::min(room, pending_bytes);
  return bytes <= room;
}

int IVFBuilder::RandomAccessIndexHolder::prepare_snapshot(
    const std::string &prefix, size_t count, size_t dump_workspace) {
  const size_t bytes = element_size();
  if (bytes == 0 || lifetime_ || this->count() != 0)
    return IndexError_InvalidArgument;
  if (bytes > SIZE_MAX - sizeof(uint64_t) ||
      count > SIZE_MAX / (bytes + sizeof(uint64_t)))
    return IndexError_Overflow;
  // The copied rows and keys survive both label assignment and dump.
  const size_t payload = count * (bytes + sizeof(uint64_t));
  // Only single-run label and key tables stay resident on this paged path.
  // For larger tables dump_workspace already covers the minimum buffered
  // merge page and key batch. Extra I/O windows are admitted at use time.
  using Record = IVFBuildRecords::Record;
  const size_t pending_bytes =
      count <= IVFBuildRecords::kRunSize
          ? 2 * ailego::BudgetedAllocator<Record>::charge_bytes(count)
          : 0;
  if (KeepSnapshotResident(payload, pending_bytes, dump_workspace))
    return reserve(count, true);
  const int ret = TemporaryBufferStorage::CreateWithDefault(prefix, "ivf-input",
                                                            payload, &storage_);
  if (ret == 0) capacity_ = count;
  return ret;
}

int IVFBuilder::RandomAccessIndexHolder::read_element(
    size_t id, ailego::BudgetedMappedBuffer *buffer, const void **data) const {
  if (id >= count()) return IndexError_OutOfRange;
  if (!storage_) {
    *data = element(id);
    return 0;
  }
  if (buffer->resize(element_size()) != 0) return IndexError_NoMemory;
  const int ret =
      storage_->read(id * element_size(), buffer->data(), element_size());
  if (ret == 0) *data = buffer->data();
  return ret;
}

int IVFBuilder::RandomAccessIndexHolder::read_key(size_t id,
                                                  uint64_t *out) const {
  if (id >= count()) return IndexError_OutOfRange;
  if (storage_)
    return storage_->read(capacity_ * element_size() + id * sizeof(*out), out,
                          sizeof(*out));
  *out = key(id);
  return 0;
}

IVFBuilder::IVFBuilder() = default;

IVFBuilder::~IVFBuilder() {
  this->cleanup();
}

int IVFBuilder::init(const IndexMeta &meta, const ailego::Params &params) {
  LOG_INFO("Begin IVFBuilder::init!");

  if (state_ != INIT) {
    LOG_ERROR("IVFBuilder state wrong. state=%d", state_);
    return IndexError_Logic;
  }

  meta_ = meta;
  converted_meta_ = meta;
  quantized_meta_ = meta;
  // Clear the converter/reformer params for external transforms
  converted_meta_.set_reformer(std::string(), 0, ailego::Params());
  converted_meta_.set_converter(std::string(), 0, ailego::Params());
  quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
  quantized_meta_.set_converter(std::string(), 0, ailego::Params());
  params_ = params;
  requested_budget_workspace_ = params.get_as_bool(CLUSTER_BUDGET_WORKSPACE);
  if (params.has(PARAM_IVF_BUILDER_PAGED_BUILD))
    paged_build_override_ = params.get_as_bool(PARAM_IVF_BUILDER_PAGED_BUILD);
  default_storage_path_ = params.get_as_string(CLUSTER_DEFAULT_STORAGE_PATH);
  params_.erase(CLUSTER_DEFAULT_STORAGE_PATH);
  params_.erase(PARAM_IVF_BUILDER_PAGED_BUILD);
  training_storage_path_ = params.get_as_string(CLUSTER_TRAINING_STORAGE_PATH);
  params_.erase(CLUSTER_TRAINING_STORAGE_PATH);
  params_.erase(CLUSTER_BUDGET_WORKSPACE);

  if (!IndexFactory::HasMetric(meta_.metric_name())) {
    LOG_ERROR("Metric %s not exist", meta_.metric_name().c_str());
    return IndexError_NoExist;
  }

  int ret = parse_centroids_num(params);
  ivf_check_with_msg(ret, "Failed to parse centroids, ret=%d", ret);

  ret = parse_clustering_params(params);
  ivf_check_with_msg(ret, "Failed to parse clustering params, ret=%d", ret);

  ret = parse_general_params(params);
  ivf_check_with_msg(ret, "Failed to parse general params, ret=%d", ret);

  LOG_INFO("End IVFBuilder::init!");

  LOG_DEBUG(
      "Converter=%s Quantizer=%s Optimizer=%s "
      "OptimizerQuantizer=%s QuantizeByCentroid=%u StoreFeatures=%u "
      "ClusterClass=%s TrainSamplesCount=%u TrainSampleRatio=%f "
      "BlockVectorCount=%u",
      params.get_as_string(PARAM_IVF_BUILDER_CONVERTER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_QUANTIZER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_CLASS).c_str(),
      params.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS).c_str(),
      params.get_as_bool(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID),
      params.get_as_bool(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES),
      params.get_as_string(PARAM_IVF_BUILDER_CLUSTER_CLASS).c_str(),
      params.get_as_uint32(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT),
      params.get_as_float(PARAM_IVF_BUILDER_TRAIN_SAMPLE_RATIO),
      block_vector_count_);

  state_ = INITED;
  return 0;
}

int IVFBuilder::init(const IndexMeta &meta, const ailego::Params &params,
                     const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (!quantizer) {
    return this->init(meta, params);
  }
  if (state_ != INIT) {
    LOG_ERROR("IVFBuilder state wrong. state=%d", state_);
    return IndexError_Logic;
  }
  if (meta.major_order() == IndexMeta::MO_COLUMN ||
      quantizer->meta().major_order() == IndexMeta::MO_COLUMN) {
    LOG_ERROR("Turbo IVF postings require row major order");
    return IndexError_Unsupported;
  }
  if (params.has(PARAM_IVF_BUILDER_QUANTIZER_CLASS) ||
      params.has(PARAM_IVF_BUILDER_QUANTIZER_PARAMS) ||
      params.get_as_bool(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID)) {
    LOG_ERROR("Turbo IVF cannot combine legacy posting quantizers");
    return IndexError_Unsupported;
  }

  // The descriptor is required to reconstruct the quantizer when loading.
  IndexMeta raw_meta = meta;
  if (raw_meta.quantizer_name().empty()) {
    raw_meta.set_quantizer(quantizer->meta().quantizer_name(),
                           quantizer->meta().quantizer_revision(),
                           quantizer->meta().quantizer_params());
  }
  if (raw_meta.quantizer_name().empty()) {
    LOG_ERROR("Turbo IVF requires a quantizer descriptor in index metadata");
    return IndexError_InvalidArgument;
  }

  bool matched_input =
      (meta.data_type() == IndexMeta::DT_FP32 &&
       quantizer->input_data_type() == turbo::DataType::kFp32) ||
      (meta.data_type() == IndexMeta::DT_FP16 &&
       quantizer->input_data_type() == turbo::DataType::kFp16);
  if (!matched_input || quantizer->dim() <= 0 ||
      meta.dimension() != static_cast<uint32_t>(quantizer->dim()) ||
      meta.extra_meta_size() != 0 ||
      meta.metric_name() != quantizer->meta().metric_name() ||
      quantizer->quantized_datapoint_vector_length() == 0 ||
      quantizer->meta().element_size() !=
          quantizer->quantized_datapoint_vector_length()) {
    LOG_ERROR("Turbo quantizer does not match IVF input metadata");
    return IndexError_Mismatch;
  }

  turbo_quantizer_ = quantizer;
  ailego::Params posting_params = params;
  if (dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get())) {
    posting_params.set(PARAM_IVF_BUILDER_BLOCK_VECTOR_COUNT, uint32_t{32});
    posting_params.set(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES, true);
  }
  int ret = this->init(raw_meta, posting_params);
  if (ret != 0) {
    turbo_quantizer_.reset();
    return ret;
  }
  quantized_meta_ = quantizer->meta();
  quantized_meta_.set_quantizer(meta_.quantizer_name(),
                                meta_.quantizer_revision(),
                                meta_.quantizer_params());
  quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
  quantized_meta_.set_converter(std::string(), 0, ailego::Params());
  quantized_meta_.set_major_order(IndexMeta::MO_ROW);
  return 0;
}

int IVFBuilder::cleanup() {
  LOG_INFO("Begin IVFBuilder::cleanup");

  state_ = INIT;
  stats_.clear_attributes();
  stats_.set_built_costtime(0u);
  stats_.set_built_count(0u);
  stats_.set_discarded_count(0u);
  stats_.set_dumped_costtime(0u);
  stats_.set_dumped_count(0u);
  stats_.set_trained_costtime(0u);
  stats_.set_trained_count(0u);

  centroid_num_vec_.clear();
  cluster_class_.clear();
  converter_class_.clear();
  cluster_params_.clear();
  requested_budget_workspace_ = false;
  paged_build_override_.reset();
  default_storage_path_.clear();
  training_storage_path_.clear();

  clear_build_data();
  centroid_index_.reset();
  searcher_centroid_index_.reset();
  converted_meta_.clear();
  converter_.reset();
  quantized_meta_.clear();
  turbo_quantizer_.reset();

  thread_count_ = 0;
  sample_count_ = 0;
  cluster_auto_tuning_ = false;
  store_original_features_ = false;
  quantize_by_centroid_ = false;
  block_vector_count_ = kDefaultBlockCount;

  LOG_INFO("End IVFBuilder::cleanup");

  return 0;
}

int IVFBuilder::train(IndexThreads::Pointer threads,
                      IndexHolder::Pointer holder) try {
  LOG_INFO("Begin IVFBuilder::train with holder");
  if (state_ != INITED) {
    LOG_ERROR("IVFBuilder train failed, wrong state=%d", state_);
    return IndexError_Runtime;
  }

  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }
  ailego::ElapsedTime timer;
  if (!holder || holder->count() == 0) {
    LOG_ERROR("Input holder is nullptr or empty while train index");
    return IndexError_InvalidArgument;
  }
  if (!holder->is_matched(meta_)) {
    LOG_ERROR("Input holder doesn't match index meta while train index");
    return IndexError_Mismatch;
  }

  // Capture the input policy before conversion can replace the holder. Keep
  // it local to this attempt so retries can use a different input backend.
  const bool budgeted = should_budget_attempt(holder.get());
  IndexConverter::Pointer candidate_converter;
  IndexMeta candidate_meta = converted_meta_;
  if (converter_) {
    ailego::Params converter_params;
    params_.get(PARAM_IVF_BUILDER_CONVERTER_PARAMS, &converter_params);
    int converter_ret = 0;
    candidate_converter = CreateAndInitConverter(
        meta_, converter_class_, converter_params, &converter_ret);
    ivf_assert(candidate_converter,
               converter_ret != 0 ? converter_ret : IndexError_NoMemory);
    int ret = IndexConverter::TrainAndTransform(candidate_converter,
                                                std::move(holder));
    ivf_check_with_msg(ret, "Failed to train or transform by converter %s",
                       candidate_converter->name().c_str());
    candidate_meta = candidate_converter->meta();
    holder = candidate_converter->result();
  }
  if (turbo_quantizer_) {
    candidate_meta.set_quantizer(std::string(), 0, ailego::Params());
  }

  ailego::Params train_params;
  int ret = prepare_trainer_params(train_params, budgeted);
  ivf_check_with_msg(ret, "Failed to prepare trainer params, ret=%d", ret);

  IndexTrainer::Pointer trainer =
      IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ivf_assert_with_msg(trainer, IndexError_NoExist, "Failed to create trainer");

  ret = trainer->init(candidate_meta, train_params);
  ivf_check_with_msg(ret, "Trainer init failed with ret %d", ret);

  ret = trainer->train(std::move(threads), std::move(holder));
  ivf_check_with_msg(ret, "Trainer train failed with ret %d", ret);

  IndexConverter::Pointer previous_converter = converter_;
  IndexMeta previous_meta = converted_meta_;
  if (candidate_converter) {
    converter_ = std::move(candidate_converter);
  }
  converted_meta_ = std::move(candidate_meta);
  AILEGO_DEFER([&] {
    if (state_ != TRAINED) {
      converter_ = std::move(previous_converter);
      converted_meta_ = std::move(previous_meta);
    }
  });

  ret = train_centroids(trainer, budgeted);
  ivf_check_error_code(ret);

  stats_.set_trained_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::train with holder");

  state_ = TRAINED;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::train(const IndexTrainer::Pointer &trainer) {
  return train_centroids(trainer, should_budget_attempt(nullptr));
}

int IVFBuilder::train_centroids(const IndexTrainer::Pointer &trainer,
                                bool budget_attempt) try {
  LOG_DEBUG("Begin IVFBuilder::train by trainer");
  ailego::ElapsedTime timer;

  if (state_ != INITED) {
    LOG_ERROR("IVFBuilder train failed, wrong state=%d", state_);
    return IndexError_Runtime;
  }

  if (!trainer) {
    LOG_ERROR("Input trainer is nullptr while train index");
    return IndexError_InvalidArgument;
  }

  // The trainer stays alive throughout both synchronous builds. Borrow its
  // charged tree directly instead of round-tripping through a second bundle.
  auto *trained = dynamic_cast<const StratifiedClusterTrainer *>(trainer.get());
  const bool budgeted = trained && trained->budgeted();
  IndexCluster::CentroidList decoded;
  if (!budgeted) {
    int status = IndexCluster::Deserialize(trainer->meta(), trainer->indexes(),
                                           &decoded);
    ivf_check_with_msg(status, "Failed to deserialize index");
  }
  const auto &centroids = budgeted ? trained->centroids() : decoded;
  if (centroids.empty()) return IndexError_InvalidArgument;
  for (const auto &item : centroids)
    if (!item.is_matched(trainer->meta())) return IndexError_Mismatch;

  IndexConverter::Pointer previous_converter = converter_;
  IndexMeta previous_meta = converted_meta_;
  AILEGO_DEFER([&] {
    if (state_ != TRAINED) {
      converter_ = std::move(previous_converter);
      converted_meta_ = std::move(previous_meta);
    }
  });

  const IndexMeta &meta = trainer->meta();
  if (meta.data_type() != converted_meta_.data_type() ||
      meta.metric_name().compare(converted_meta_.metric_name()) != 0 ||
      meta.element_size() != converted_meta_.element_size()) {
    if (meta.converter_name() != converter_class_) {
      LOG_ERROR("Input trainer doesn't match index meta while train index");
      return IndexError_Mismatch;
    }
    //! Create converter from trainer params
    LOG_INFO("Train IVFBuilder by trainer with converter");
    int converter_ret = 0;
    converter_ = CreateAndInitConverter(
        meta_, meta.converter_name(), meta.converter_params(), &converter_ret);
    ivf_assert(converter_,
               converter_ret != 0 ? converter_ret : IndexError_Runtime);
    converted_meta_ = meta;
  }

  if (turbo_quantizer_) {
    converted_meta_.set_quantizer(std::string(), 0, ailego::Params());
  }
  auto centroid_index = std::make_shared<IVFCentroidIndex>();
  if (!centroid_index) {
    return IndexError_NoMemory;
  }
  const IndexMeta centroid_meta = StripTrainingWorkspace(converted_meta_);
  int ret = centroid_index->init(centroid_meta, params_);
  ivf_check_error_code(ret);

  const bool charge_centroids = budgeted || budget_attempt;
  const auto &path = build_path(charge_centroids);
  ret = centroid_index->build(centroids, charge_centroids, path);
  ivf_check_with_msg(ret, "Failed to build centroid index");

  IVFCentroidIndex::Pointer searcher_centroid_index;
  if (params_.has(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS)) {
    //! Quantize the centroids for searcher
    searcher_centroid_index = std::make_shared<IVFCentroidIndex>();
    if (!searcher_centroid_index) {
      return IndexError_NoMemory;
    }
    ailego::Params params;
    params_.get(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_PARAMS, &params);
    searcher_centroid_index->set_quantizer(
        params_.get_as_string(PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS),
        params);
    ret = searcher_centroid_index->init(centroid_meta, params_);
    ivf_check_error_code(ret);

    ret = searcher_centroid_index->build(centroids, charge_centroids, path);
    ivf_check_with_msg(ret, "Failed to build centroid index");
  }

  centroid_index_ = std::move(centroid_index);
  searcher_centroid_index_ = std::move(searcher_centroid_index);
  stats_.set_trained_costtime(timer.milli_seconds());

  LOG_DEBUG("End IVFBuilder::train by trainer");

  state_ = TRAINED;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

bool IVFBuilder::should_budget_attempt(const IndexHolder *holder) const {
  if (!training_storage_path_.empty()) return true;
  return (requested_budget_workspace_ || ShouldBudgetWorkspace(holder)) &&
         ailego::MemoryLimitPool::get_instance().capacity() != 0;
}

const std::string &IVFBuilder::build_path(bool budgeted) const {
  static const std::string resident;
  if (!budgeted ||
      !paged_build_override_.value_or(!training_storage_path_.empty()))
    return resident;
  return training_storage_path_.empty() ? default_storage_path_
                                        : training_storage_path_;
}

void IVFBuilder::clear_build_data() {
  budget_workspace_ = false;
  labels_.clear();
  label_records_ = IVFBuildRecords();
  decltype(label_offsets_)().swap(label_offsets_);
  decltype(quantizers_)().swap(quantizers_);
  quantizer_memory_.retain_at_most(0);
  source_reader_.reset();
  source_holder_.reset();
  stable_source_holder_.reset();
  holder_.reset();
  read_buffer_.clear();
  err_code_ = 0;
}

int IVFBuilder::build(IndexThreads::Pointer threads,
                      IndexHolder::Pointer holder) try {
  LOG_INFO("Begin IVFBuilder::build!");

  if (state_ != TRAINED) {
    LOG_ERROR("Train the index first before build");
    return IndexError_Runtime;
  }

  ailego::ElapsedTime timer;
  if (!holder || holder->count() == 0) {
    LOG_ERROR("Input holder is nullptr or empty while building index");
    return IndexError_InvalidArgument;
  }

  if (!holder->is_matched(meta_)) {
    LOG_ERROR("Input holder doesn't match index meta while building index");
    return IndexError_Mismatch;
  }
  if (holder->count() > std::numeric_limits<uint32_t>::max()) {
    return IndexError_Mismatch;
  }
  if (!threads) {
    threads = std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  clear_build_data();
  budget_workspace_ = should_budget_attempt(holder.get());
  turbo::PqModel *early_model = nullptr;
  AILEGO_DEFER([&]() {
    if (state_ != BUILT) {
      // A build retry retrains PQ. A dump retry needs the completed model.
      if (early_model && early_model->trained())
        early_model->clear_trained_model();
      if (budget_workspace_ && converter_ && holder_) holder_->release_rows();
      clear_build_data();
    }
  });
  const auto &path = build_path(budget_workspace_);

  const size_t lists = centroid_index_->centroids_count();

  // Borrow only a holder with explicit ordinal-read semantics. Sequential
  // iterator pointers may be transient, so merely retaining them is unsafe.
  int ordinal_ret = IndexError_NotImplemented;
  auto *ordinal_holder = dynamic_cast<OrdinalAccessHolder *>(holder.get());
  // BP centroid transforms preserve ordinal order. Keep the original input
  // for encoding and use the transformed view only for assignment.
  const bool paged = !path.empty();
  const bool preserves_order = converter_class_ == kMipsConverterName ||
                               converter_class_ == "CosineFp32Converter" ||
                               converter_class_ == "CosineHalfFloatConverter";
  if (ordinal_holder && (!converter_ || (paged && preserves_order)) &&
      params_.get_as_string(PARAM_IVF_BUILDER_QUANTIZER_CLASS).empty() &&
      holder->count() <= std::numeric_limits<uint32_t>::max()) {
    ordinal_ret = ordinal_holder->create_ordinal_reader(&source_reader_);
    if (ordinal_ret != 0 && ordinal_ret != IndexError_NotImplemented) {
      return ordinal_ret;
    }
    if (ordinal_ret == 0) {
      if (!source_reader_) {
        return IndexError_Runtime;
      }
      source_holder_ = holder;
    }
  }

  IndexHolder::Pointer converted_holder = source_holder_;
  if (!source_holder_) {
    std::shared_ptr<const void> lifetime;
    auto *stable = dynamic_cast<StableVectorHolder *>(holder.get());
    int ret = stable ? stable->retain_stable_data(&lifetime)
                     : IndexError_NotImplemented;
    if (ret == 0) {
      if (!lifetime) return IndexError_Runtime;
      LOG_INFO(
          "Using stable source vectors for IVF: count=%zu, saved_bytes=%zu",
          holder->count(), holder->count() * meta_.element_size());
    } else if (ret != IndexError_NotImplemented) {
      return ret;
    }
    const bool borrows_source = (lifetime != nullptr);
    const bool budget_borrowed =
        borrows_source && stable != nullptr && stable->budget_borrowed_tables();
    const bool budget_source_samples = ShouldBudgetWorkspace(holder.get());
    holder_ = std::make_shared<RandomAccessIndexHolder>(
        meta_, std::move(lifetime), budget_borrowed, budget_source_samples);
    if (!holder_) {
      return IndexError_NoMemory;
    }
    if (!borrows_source && paged) {
      // A resident snapshot can return rows directly.
      const size_t dump_workspace = IVFDumper::estimate_dump_workspace(
          holder->count(), lists, block_vector_count_, quantized_meta_);
      const size_t offsets =
          ailego::BudgetedAllocator<size_t>::charge_bytes(lists + 1);
      if (offsets > SIZE_MAX - dump_workspace) return IndexError_Overflow;
      ret = holder_->prepare_snapshot(path, holder->count(),
                                      dump_workspace + offsets);
      if (ret != 0) return ret;
    } else {
      ret = holder_->reserve(holder->count(), budget_workspace_);
      if (ret != 0) return ret;
    }
    IndexHolder::Iterator::Pointer iter;
    if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
        iter_ret != 0) {
      return iter_ret;
    }
    for (; iter->is_valid(); iter->next()) {
      if (iter->status() != 0) return iter->status();
      if (holder_->count() >= holder->count()) return IndexError_Mismatch;
      const uint64_t key = iter->key();
      if (iter->status() != 0) {
        return iter->status();
      }
      const void *data = iter->data();
      if (iter->status() != 0) {
        return iter->status();
      }
      if (!data) {
        return IndexError_ReadData;
      }
      if (const int emplace_ret = holder_->emplace(key, data);
          emplace_ret != 0) {
        return emplace_ret;
      }
    }
    if (iter->status() != 0) {
      return iter->status();
    }
    if (holder_->count() != holder->count()) return IndexError_Mismatch;
    ret = holder_->seal();
    if (ret != 0) return ret;
    if (borrows_source) {
      stable_source_holder_ = holder;
    }
    converted_holder = holder_;
  }

  holder.reset();
  if (converter_) {
    int ret = converter_->transform(converted_holder);
    ivf_check_with_msg(ret, "Failed to transform by converter %s",
                       converter_->name().c_str());
    converted_holder = converter_->result();
  }

  if (!converted_holder) return IndexError_Runtime;
  if (converted_holder->count() !=
      (source_holder_ ? source_holder_->count() : holder_->count()))
    return IndexError_Mismatch;

  // Train a fresh PQ model before allocating labels. A supplied codebook
  // must survive label failures, so defer its replacement until after sorting.
  if (paged && turbo_quantizer_)
    early_model = turbo::PqTraining::UntrainedModel(*turbo_quantizer_);
  if (early_model) {
    const int ret = this->prepare_quantizer(threads.get(), budget_workspace_);
    ivf_check_error_code(ret);
  }

  if (budget_workspace_) {
    const size_t rows = converted_holder->count();
    label_offsets_.assign(lists + 1, 0);
    const int status = label_records_.init(rows, path);
    if (status != 0) return status;
  } else {
    labels_.resize(centroid_index_->centroids_count());
  }
  int ret = this->build_label_index(threads.get(), converted_holder);
  ivf_check_with_msg(ret, "Failed to build index for %s",
                     IndexError::What(ret));

  if (budget_workspace_) {
    ret = label_records_.sort();
    ivf_check_error_code(ret);
    std::partial_sum(label_offsets_.begin(), label_offsets_.end(),
                     label_offsets_.begin());
  } else if (source_reader_) {
    // Label workers finish out of order. Restore ordinal order within each
    // bucket so dump opens each source at most once per bucket, rather than
    // bouncing between providers for individual vectors.
    for (auto &label : labels_) {
      std::sort(label.begin(), label.end());
    }
  }

  if (!early_model) {
    ret = this->prepare_quantizer(threads.get(), budget_workspace_);
    ivf_check_error_code(ret);
  }

  stats_.set_built_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::build");

  state_ = BUILT;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::dump(const IndexDumper::Pointer &dumper) {
  return dump(dumper, nullptr);
}

int IVFBuilder::dump(const IndexDumper::Pointer &dumper,
                     const std::string *output_path) try {
  LOG_INFO("Begin IVFBuilder::dump");

  if (state_ != BUILT) {
    LOG_ERROR("Build the index before dump QC Index");
    return IndexError_Runtime;
  }

  ailego::ElapsedTime timer;
  int ret = this->dump_index(dumper, output_path);
  ivf_check_with_msg(ret, "Failed to dump index with ret=%d", ret);

  // the fitting function for the follow points: 1000000(0.02) 10000000(0.01)
  // 50000000(0.005) 100000000(0.001)
  float scan_ratio = -0.004 * std::log(stats_.built_count()) + 0.0751;
  scan_ratio = std::max(scan_ratio, 0.0001f);

  // Set Searcher Params
  ailego::Params params;
  params.set(PARAM_IVF_SEARCHER_SCAN_RATIO, scan_ratio);
  meta_.set_searcher("IVFSearcher", 0, std::move(params));
  // Keep live options for nested IVF training and retries. Only the copy
  // published with the index should lose build-local workspace settings.
  IndexMeta saved_meta = meta_;
  saved_meta.set_builder("IVFBuilder", 0, params_);
  saved_meta = StripTrainingWorkspace(std::move(saved_meta));

  ret = IndexHelper::SerializeToDumper(saved_meta, dumper.get());
  if (ret != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return ret;
  }

  stats_.set_discarded_count(stats_.built_count() - stats_.dumped_count());
  stats_.set_dumped_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::dump");

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::check_and_update_major_order(IndexMeta &meta) {
  const std::string &metric_name = meta.metric_name();
  auto metric = IndexFactory::CreateMetric(metric_name);
  if (!metric) {
    LOG_ERROR("CreateMetric %s failed", metric_name.c_str());
    return IndexError_InvalidArgument;
  }
  int ret = metric->init(meta, meta.metric_params());
  ivf_check_with_msg(ret, "IndexMetric %s init failed", metric_name.c_str());

  bool support_column_major = true;
  for (size_t m = 32; m != 0; m /= 2) {
    for (size_t n = m; n != 0; n /= 2) {
      if (metric->distance_matrix(m, n) == nullptr) {
        support_column_major = false;
        break;
      }
    }
    if (!support_column_major) {
      break;
    }
  }
  support_column_major &=
      meta.element_size() % IndexMeta::AlignSizeof(meta.data_type()) == 0;

  if (meta.major_order() == IndexMeta::MO_UNDEFINED) {
    if (support_column_major && meta.dimension() <= 512) {
      meta.set_major_order(IndexMeta::MO_COLUMN);
    } else {
      meta.set_major_order(IndexMeta::MO_ROW);
    }
  } else {
    if (!support_column_major && meta.major_order() == IndexMeta::MO_COLUMN) {
      LOG_WARN(
          "Index Metric %s Unsupported "
          "Column Major Order",
          metric_name.c_str());
      return IndexError_Unsupported;
    }
  }

  if (block_vector_count_ * quantized_meta_.element_size() % 32 != 0) {
    LOG_ERROR(
        "block_vector_count * quantized_element_size not align with 32 bytes.");
    return IndexError_InvalidArgument;
  }

  return 0;
}

static constexpr size_t kMaxClusterLevels = 2;

int IVFBuilder::parse_centroids_num(const ailego::Params &params) {
  std::string centroids_num =
      params.get_as_string(PARAM_IVF_BUILDER_CENTROID_COUNT);
  if (centroids_num.empty()) {
    LOG_ERROR("Param %s is required", PARAM_IVF_BUILDER_CENTROID_COUNT.c_str());
    return IndexError_InvalidArgument;
  }

  std::vector<std::string> centroid_str_vec;
  ailego::StringHelper::Split(centroids_num, CENTROID_SEPERATOR,
                              &centroid_str_vec);
  size_t level_cnt = centroid_str_vec.size();
  if ((level_cnt <= 0) || (level_cnt > kMaxClusterLevels)) {
    LOG_ERROR("Centroids level count must be [1,2]");
    return IndexError_InvalidArgument;
  }

  for (size_t idx = 0; idx < level_cnt; ++idx) {
    uint32_t centroid_cnt = 0;
    if (!ailego::StringHelper::ToUint32(centroid_str_vec[idx], &centroid_cnt)) {
      LOG_ERROR("Invalid centroids count %s", centroid_str_vec[idx].c_str());
      return IndexError_InvalidArgument;
    }
    centroid_num_vec_.push_back(centroid_cnt);
  }

  return 0;
}

int IVFBuilder::parse_clustering_params(const ailego::Params &params) {
  params.get(PARAM_IVF_BUILDER_CLUSTER_AUTO_TUNING, &cluster_auto_tuning_);

  cluster_class_ = params.get_as_string(PARAM_IVF_BUILDER_CLUSTER_CLASS);
  if (cluster_class_.empty()) {
    // OptKmeansCluster does not support custom metric
    cluster_class_ = (meta_.metric_name() == kMipsMetricName ||
                      (turbo_quantizer_ && meta_.metric_name() == "Cosine"))
                         ? "KmeansCluster"
                         : "OptKmeansCluster";
    LOG_INFO("Using [%s] as default cluster class", cluster_class_.c_str());
  }
  for (size_t i = 1; i <= centroid_num_vec_.size(); ++i) {
    const std::string level_params_key =
        PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    auto &level = cluster_params_.emplace_back();
    params.get(level_params_key, &level);
  }

  return 0;
}

int IVFBuilder::parse_general_params(const ailego::Params &params) {
  thread_count_ = params.get_as_uint32(PARAM_IVF_BUILDER_THREAD_COUNT);
  sample_count_ = params.get_as_uint32(PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT);
  sample_ratio_ = params.get_as_float(PARAM_IVF_BUILDER_TRAIN_SAMPLE_RATIO);

  params.get(PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID, &quantize_by_centroid_);
  params.get(PARAM_IVF_BUILDER_STORE_ORIGINAL_FEATURES,
             &store_original_features_);

  //! Prepare Converter for training
  if (meta_.metric_name() == kIPMetricName) {
    converter_class_ = kMipsConverterName;
  } else if (turbo_quantizer_ && meta_.metric_name() == "Cosine") {
    // The centroid metric expects normalized components followed by the
    // original norm. Posting quantization still receives the raw holder.
    converter_class_ = meta_.data_type() == IndexMeta::DT_FP16
                           ? "CosineHalfFloatConverter"
                           : "CosineFp32Converter";
  }
  params.get(PARAM_IVF_BUILDER_CONVERTER_CLASS, &converter_class_);
  if (!converter_class_.empty()) {
    ailego::Params converter_params;
    params_.get(PARAM_IVF_BUILDER_CONVERTER_PARAMS, &converter_params);
    int converter_ret = 0;
    converter_ = CreateAndInitConverter(meta_, converter_class_,
                                        converter_params, &converter_ret);
    ivf_assert(converter_,
               converter_ret != 0 ? converter_ret : IndexError_NoExist);
    if (turbo_quantizer_ && meta_.metric_name() == "Cosine") {
      // Validate externally supplied trainers against the centroid layout,
      // rather than accepting a trainer fitted to unnormalized raw vectors.
      converted_meta_ = converter_->meta();
      converted_meta_.set_quantizer(std::string(), 0, ailego::Params());
    }
  }

  params_.get(PARAM_IVF_BUILDER_BLOCK_VECTOR_COUNT, &block_vector_count_);
  if (block_vector_count_ == 0) {
    block_vector_count_ = kDefaultBlockCount;
  }
  if (block_vector_count_ > kDefaultBlockCount ||
      block_vector_count_ & (block_vector_count_ - 1)) {
    LOG_ERROR("block_vector_count only can be [1|2|4|8|16|32].");
    return IndexError_InvalidArgument;
  }
  if (!turbo_quantizer_ &&
      block_vector_count_ * meta_.element_size() % 32 != 0) {
    LOG_ERROR("block_vector_count * element_size not align with 32 bytes.");
    return IndexError_InvalidArgument;
  }
  return 0;
}

int IVFBuilder::prepare_trainer_params(ailego::Params &params, bool budgeted) {
  params.set(STRATIFIED_TRAINER_SAMPLE_COUNT, sample_count_);
  params.set(STRATIFIED_TRAINER_SAMPLE_RATIO, sample_ratio_);
  params.set(STRATIFIED_TRAINER_THREAD_COUNT, thread_count_);
  params.set(STRATIFIED_TRAINER_AUTOAUNE, cluster_auto_tuning_);
  if (centroid_num_vec_.empty()) {
    LOG_ERROR("Centroids no specified.");
    return IndexError_InvalidArgument;
  }
  std::string cluster_count = std::to_string(centroid_num_vec_[0]);
  if (centroid_num_vec_.size() > 1) {
    cluster_count +=
        (CENTROID_SEPERATOR + std::to_string(centroid_num_vec_[1]));
  }
  params.set(STRATIFIED_TRAINER_CLUSTER_COUNT, cluster_count);

  for (size_t i = 1; i <= cluster_params_.size(); ++i) {
    std::string level_params_key =
        STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + std::to_string(i);
    auto level = cluster_params_[i - 1];
    if (budgeted && !level.has(CLUSTER_BUDGET_WORKSPACE))
      level.set(CLUSTER_BUDGET_WORKSPACE, true);
    if (budgeted && level.get_as_bool(CLUSTER_BUDGET_WORKSPACE) &&
        !level.has(CLUSTER_TRAINING_STORAGE_PATH) &&
        !level.has(CLUSTER_DEFAULT_STORAGE_PATH)) {
      if (!training_storage_path_.empty())
        level.set(CLUSTER_TRAINING_STORAGE_PATH, training_storage_path_);
      else if (!default_storage_path_.empty())
        level.set(CLUSTER_DEFAULT_STORAGE_PATH, default_storage_path_);
    }
    params.set(level_params_key, std::move(level));
  }
  params.set(STRATIFIED_TRAINER_CLASS_NAME, cluster_class_);

  return 0;
}

void IVFBuilder::label(const char *vectors, size_t element_size,
                       uint32_t first_id, size_t count,
                       IVFBuildRecords::Record *output) try {
  if (err_code_.load() != 0) return;
  std::array<uint32_t, kBatchSize> centroids;
  int ret = IndexError_Unsupported;
  if (budget_workspace_ && count > 1) {
    ret = centroid_index_->search_nearest_centroids(
        vectors, element_size, static_cast<uint32_t>(count), centroids.data());
  }
  if (ret == IndexError_Unsupported || ret == IndexError_NotImplemented ||
      ret == IndexError_NoMemory) {
    IndexSearcher::Context::Pointer context;
    for (size_t i = 0; i < count; ++i) {
      if (err_code_.load() != 0) return;
      ret = centroid_index_->search_nearest_centroid(
          vectors + i * element_size, element_size, context, &centroids[i]);
      if (ret != 0) break;
    }
  }
  if (ret != 0) {
    record_error(ret);
    return;
  }
  std::array<IVFBuildRecords::Record, kBatchSize> records;
  for (size_t i = 0; i < count; ++i) {
    if (centroids[i] >= centroid_index_->centroids_count()) {
      record_error(IndexError_InvalidFormat);
      return;
    }
    records[i] = {centroids[i], first_id + static_cast<uint32_t>(i)};
  }
  if (output) {
    std::copy_n(records.data(), count, output);
  } else if (budget_workspace_) {
    ret = label_records_.write(first_id, records.data(), count);
    if (ret != 0) {
      record_error(ret);
      return;
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (size_t i = 0; i < count; ++i) {
    const auto &row = records[i];
    if (budget_workspace_)
      ++label_offsets_[row.key + 1];
    else
      labels_[row.key].push_back(row.id);
  }
} catch (const std::bad_alloc &) {
  record_error(IndexError_NoMemory);
}

int IVFBuilder::build_label_index(IndexThreads *threads,
                                  const IndexHolder::Pointer &holder) {
  IndexHolder::Iterator::Pointer iter;
  if (const int iter_ret = CreateHolderIterator(holder.get(), &iter);
      iter_ret != 0) {
    LOG_ERROR("Create iterator for holder failed, ret=%d", iter_ret);
    return iter_ret;
  }

  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  // Keep the backing alive until every submitted task has joined, including
  // iterator errors and allocation failures while submitting a batch.
  ailego::BudgetedMappedBuffer workspace;
  std::vector<char> memory;
  size_t id = 0UL;
  AILEGO_DEFER([&]() {
    task_group->wait_finish();
    stats_.set_built_count(id);
    LOG_INFO("Finished building, total=%zu", id);
  });

  size_t elem_size = holder->element_size();
  if (elem_size == 0) {
    return IndexError_InvalidArgument;
  }
  // Bound copied vectors by bytes, including queued and running batches.
  // A single vector larger than the budget is still allowed to make progress.
  size_t window_size = std::min(
      holder->count(), std::max<size_t>(1, kLabelMemoryBudget / elem_size));
  char *vectors = nullptr;
  IVFBuildRecords::Record *output = nullptr;
  if (budget_workspace_) {
    // The iterator reads its first row lazily. Leave half the available
    // budget for input pages, row buffers and centroid search.
    auto &pool = ailego::MemoryLimitPool::get_instance();
    const size_t available = pool.capacity() ? pool.available() : SIZE_MAX;
    size_t limit = available / 2;
    window_size = std::min(window_size, IVFBuildRecords::kRunSize);
    if (const auto charge = centroid_index_->label_task_bytes(kBatchSize)) {
      // Bound batches between joins when the workers' combined scan buffers
      // would exceed the budget. Always allow one task to make progress.
      const size_t budget = std::min(kLabelMemoryBudget, limit / 2);
      const size_t tasks = std::max<size_t>(1, budget / charge);
      if (tasks < threads->count())
        window_size = std::min(window_size, tasks * kBatchSize);
      limit = std::min(limit, available - std::min(available, charge));
    }
    // Fall back to synchronous assignment if even one copy is too large.
    while (window_size > 0) {
      // Workers write disjoint slots. Flush one contiguous range after
      // joining, including a partial final window.
      const size_t output_bytes =
          label_records_.spilled()
              ? window_size * sizeof(IVFBuildRecords::Record)
              : 0;
      const size_t bytes = output_bytes + window_size * elem_size;
      if (pool.workspace_buffer_charge(bytes) <= limit &&
          workspace.try_resize(bytes)) {
        if (output_bytes)
          output =
              reinterpret_cast<IVFBuildRecords::Record *>(workspace.data());
        vectors = workspace.data() + output_bytes;
        break;
      }
      window_size /= 2;
    }
  } else {
    memory.resize(window_size * elem_size);
    vectors = memory.data();
  }
  size_t window_count = 0;
  size_t batch_start = 0;
  for (; iter && iter->is_valid(); iter->next()) {
    if (int ret = err_code_.load()) return ret;
    if (id >= holder->count() || id >= std::numeric_limits<uint32_t>::max()) {
      return IndexError_Mismatch;
    }
    const void *data = iter->data();
    if (iter->status() != 0) {
      return iter->status();
    }
    if (!data) {
      return IndexError_Runtime;
    }
    if (!vectors) {
      label(static_cast<const char *>(data), elem_size,
            static_cast<uint32_t>(id++), 1, nullptr);
      continue;
    }
    // Iterator data may be transient. Copy into a single reusable mapping
    // instead of allocating and freeing a heap string for every vector.
    std::memcpy(vectors + window_count * elem_size, data, elem_size);
    id++;
    ++window_count;
    const size_t batch_count = window_count - batch_start;
    if (batch_count == kBatchSize || window_count == window_size ||
        id == holder->count()) {
      auto task = ailego::Closure::New(
          this, &IVFBuilder::label, vectors + batch_start * elem_size,
          elem_size, static_cast<uint32_t>(id - batch_count), batch_count,
          output ? output + batch_start : nullptr);
      task_group->submit(std::move(task));
      batch_start = window_count;
    }
    if (window_count == window_size || id == holder->count()) {
      task_group->wait_finish();
      if (int ret = err_code_.load()) return ret;
      if (output) {
        const int ret =
            label_records_.write(id - window_count, output, window_count);
        if (ret != 0) return ret;
      }
      window_count = 0;
      batch_start = 0;
    }
    if (!(id & 0xFFFFF)) {
      LOG_INFO("Current built count:%zu", id);
    }
  }
  if (iter && iter->status() != 0) {
    return iter->status();
  }
  if (id != holder->count()) {
    return IndexError_Mismatch;
  }
  task_group->wait_finish();

  return err_code_;
}

size_t IVFBuilder::label_count(size_t centroid) const {
  return budget_workspace_
             ? label_offsets_[centroid + 1] - label_offsets_[centroid]
             : labels_[centroid].size();
}

int IVFBuilder::read_label(size_t centroid, size_t index, uint32_t *id,
                           IVFBuildRecords::ReadWindow *window) const {
  if (!id || centroid >= centroid_index_->centroids_count() ||
      index >= label_count(centroid))
    return IndexError_OutOfRange;
  if (!budget_workspace_) {
    *id = labels_[centroid][index];
    return 0;
  }
  IVFBuildRecords::Record record;
  int ret =
      label_records_.read(label_offsets_[centroid] + index, &record, 1, window);
  if (ret != 0) return ret;
  if (record.key != centroid) return IndexError_InvalidFormat;
  *id = record.id;
  return 0;
}

IndexHolder::Pointer IVFBuilder::label_holder(size_t centroid) const {
  return std::make_shared<LabelFilteredIndexHolder>(
      holder_, label_count(centroid),
      [this, centroid](size_t index, uint32_t *id,
                       IVFBuildRecords::ReadWindow *window) {
        return read_label(centroid, index, id, window);
      });
}

int IVFBuilder::validate_borrowed_source(bool check_layout) const {
  if (!stable_source_holder_) {
    return 0;
  }
  if (auto *stable =
          dynamic_cast<StableVectorHolder *>(stable_source_holder_.get())) {
    return stable->validate_stable_data(check_layout);
  }
  return 0;
}

int IVFBuilder::read_vector(size_t id, uint64_t *key, const void **data,
                            bool original_only) {
  if (source_reader_) {
    return source_reader_->read(id, key, data);
  }
  if (const int valid_ret = validate_borrowed_source(/*check_layout=*/false);
      valid_ret != 0) {
    return valid_ret;
  }
  // The posting pass already read the separate key column in scratch storage.
  if (!original_only || !holder_->has_buffered_storage()) {
    if (const int ret = holder_->read_key(id, key); ret != 0) return ret;
  }
  return holder_->read_element(id, &read_buffer_, data);
}

int IVFBuilder::dump_index(const IndexDumper::Pointer &dumper,
                           const std::string *output_path) try {
  auto release_read_buffers = [&]() {
    read_buffer_.clear();
    if (source_reader_) {
      source_reader_->reset();
    }
  };
  AILEGO_DEFER([&]() { release_read_buffers(); });
  if (!source_reader_ && source_holder_) {
    auto *ordinal_holder =
        dynamic_cast<OrdinalAccessHolder *>(source_holder_.get());
    if (!ordinal_holder) {
      return IndexError_Runtime;
    }
    const int reader_ret =
        ordinal_holder->create_ordinal_reader(&source_reader_);
    if (reader_ret != 0) {
      return reader_ret;
    }
    if (!source_reader_) {
      return IndexError_Runtime;
    }
  }
  if (const int valid_ret = validate_borrowed_source(/*check_layout=*/true);
      valid_ret != 0) {
    return valid_ret;
  }
  int ret = 0;
  if (!turbo_quantizer_) {
    ret = check_and_update_major_order(quantized_meta_);
    ivf_check_error_code(ret);
  }

  IndexMeta posting_meta = StripTrainingWorkspace(quantized_meta_);
  posting_meta.mutable_attributes()->erase(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE);
  if (turbo_quantizer_) {
    posting_meta.mutable_attributes()->set(IVF_TURBO_FORMAT_VERSION_ATTRIBUTE,
                                           kIVFTurboFormatVersion);
  }
  IVFDumper::Pointer ivf_dumper = std::make_shared<IVFDumper>(
      posting_meta, dumper, centroid_index_->centroids_count(),
      block_vector_count_, turbo_quantizer_, budget_workspace_,
      stats_.built_count());
  if (!ivf_dumper) {
    LOG_ERROR("Alloc IVFDumper failed");
    return IndexError_NoMemory;
  }

  const auto &path = build_path(budget_workspace_);
  ret = ivf_dumper->reserve_keys(stats_.built_count(), path);
  ivf_check_error_code(ret);

  // A second pass over the same posting order avoids retaining a second
  // full ordinal array just to write the original vectors.
  const size_t lists = centroid_index_->centroids_count();
  bool reduced_windows = false;
  auto visit_rows = [&](auto consume, bool original_only = false) -> int {
    // Adjacent lists can share a physical block. Keep it for the entire pass.
    IVFBuildRecords::ReadWindow window;
    window.read_ahead = !reduced_windows;
    std::array<IVFBuildRecords::Record, 128> batch;
    for (size_t i = 0; i < lists; ++i) {
      const size_t count = label_count(i);
      for (size_t j = 0; j < count; ++j) {
        uint32_t id;
        if (budget_workspace_) {
          const size_t slot = j % batch.size();
          if (slot == 0) {
            const int status =
                label_records_.read(label_offsets_[i] + j, batch.data(),
                                    std::min(batch.size(), count - j), &window);
            if (status != 0) return status;
          }
          if (batch[slot].key != i) return IndexError_InvalidFormat;
          id = batch[slot].id;
        } else {
          id = labels_[i][j];
        }
        uint64_t key = 0;
        const void *data = nullptr;
        int status = read_vector(id, &key, &data, original_only);
        if (status == IndexError_NoMemory && !reduced_windows) {
          // No output for this row yet. Retry the same ordinal only after
          // returning actual workspace, and stay small through both passes.
          bool released = false;
          if (int err = ivf_dumper->release_key_window(&released)) return err;
          if (!label_records_.release_read_ahead(window) && !released)
            return status;
          reduced_windows = true;
          status = read_vector(id, &key, &data, original_only);
        }
        if (status != 0) return status;
        status = consume(i, key, data);
        if (status != 0) return status;
      }
    }
    return 0;
  };

  // Legacy converters can change iteration order. Retain the actual emitted
  // ordinals for this case only.
  ailego::ConditionalBudgetedVector<uint32_t> dumped_ids{
      ailego::ConditionalBudgetedAllocator<uint32_t>(budget_workspace_)};
  TemporaryBufferStorage::Pointer id_file;
  auto create_for_overwrite = [&]() -> int {
    if (!output_path) return 0;
    // FileDumper::create truncates in place. Acquire the actual dump buffers
    // first so a rejected reservation leaves the previous index intact.
    ivf_dumper->prepare_overwrite(stats_.built_count(), quantizers_.size());
    return dumper->create(*output_path);
  };
  if (quantizers_.empty()) {
    ailego::ConditionalBudgetedVector<char> code{
        ailego::ConditionalBudgetedAllocator<char>(budget_workspace_)};
    if (turbo_quantizer_) {
      code.resize(turbo_quantizer_->quantized_datapoint_vector_length());
    }
    auto dump_rows = [&](auto encode) -> int {
      const int status = create_for_overwrite();
      if (status != 0) return status;
      return visit_rows([&](size_t list, uint64_t key, const void *data) {
        if (turbo_quantizer_) {
          encode(data, code.data());
          data = code.data();
        }
        return ivf_dumper->dump_inverted_vector(list, key, data);
      });
    };
    auto *pq = turbo_quantizer_.get();
    if (auto *pq8 = dynamic_cast<turbo::PqInt8Quantizer *>(pq))
      ret = dump_rows(turbo::PqRowEncoder(*pq8));
    else if (auto *pq4 = dynamic_cast<turbo::PqInt4Quantizer *>(pq))
      ret = dump_rows(turbo::PqRowEncoder(*pq4));
    else if (auto *fast = dynamic_cast<turbo::PqFastQuantizer *>(pq))
      ret = dump_rows(turbo::PqRowEncoder(*fast));
    else
      ret = dump_rows([&](const void *data, void *out) {
        turbo_quantizer_->quantize_data(data, out);
      });
    ivf_check_error_code(ret);
  } else {
    if (store_original_features_) {
      if (!path.empty()) {
        if (stats_.built_count() > SIZE_MAX / sizeof(uint32_t))
          return IndexError_Overflow;
        ret = TemporaryBufferStorage::CreateWithDefault(
            path, "ivf-ids", stats_.built_count() * sizeof(uint32_t), &id_file);
        ivf_check_error_code(ret);
      } else {
        dumped_ids.reserve(stats_.built_count());
      }
    }
    ret = create_for_overwrite();
    ivf_check_error_code(ret);
    for (size_t i = 0; i < lists; ++i) {
      auto holder = label_holder(i);
      if (!holder) {
        return IndexError_NoMemory;
      }
      auto quantizer = quantize_by_centroid_ ? quantizers_[i] : quantizers_[0];
      ret = quantizer->transform(holder);
      ivf_check_error_code(ret);

      IndexHolder::Iterator::Pointer iter;
      ret = CreateHolderIterator(quantizer->result().get(), &iter);
      ivf_check_error_code(ret);
      for (; iter->is_valid(); iter->next()) {
        if (const int valid_ret =
                validate_borrowed_source(/*check_layout=*/false);
            valid_ret != 0) {
          return valid_ret;
        }
        uint32_t id = iter->key();
        if (iter->status() != 0) {
          return iter->status();
        }
        const void *data = iter->data();
        if (iter->status() != 0) {
          return iter->status();
        }
        if (!data) {
          return IndexError_ReadData;
        }
        if (id_file) {
          ret = id_file->write(ivf_dumper->dumped_count() * sizeof(id), &id,
                               sizeof(id));
          ivf_check_error_code(ret);
        } else if (store_original_features_) {
          dumped_ids.push_back(id);
        }
        uint64_t key = 0;
        ret = holder_->read_key(id, &key);
        ivf_check_error_code(ret);
        ret = ivf_dumper->dump_inverted_vector(i, key, data);
        ivf_check_error_code(ret);
      }
      if (iter->status() != 0) {
        return iter->status();
      }
    }
  }

  if (ivf_dumper->dumped_count() != stats_.built_count())
    return IndexError_Mismatch;
  // The posting block owns its rows now. Unpin the last input page before
  // allocating the key batch. A second pass can reuse the ordinal mapping.
  if (!path.empty()) release_read_buffers();
  ret = ivf_dumper->dump_inverted_vector_finished();
  ivf_check_error_code(ret);

  ret = ivf_dumper->dump_quantizer_params(quantizers_);
  ivf_check_error_code(ret);

  if (turbo_quantizer_) {
    ret = ivf_dumper->dump_turbo_quantizer(turbo_quantizer_);
    ivf_check_error_code(ret);
  }

  auto centroid_index =
      searcher_centroid_index_ ? searcher_centroid_index_ : centroid_index_;
  if (centroid_index->data()) {
    ret = ivf_dumper->dump_centroid_index(centroid_index->data(),
                                          centroid_index->size());
  } else {
    ret = ivf_dumper->dump_centroid_index(
        centroid_index->size(), [&](size_t offset, void *out, size_t bytes) {
          return centroid_index->read_dump(offset, out, bytes);
        });
  }
  ivf_check_with_msg(ret, "Failed to dump CentroidIndex");

  if (store_original_features_ && quantizers_.empty()) {
    ret = visit_rows(
        [&](size_t, uint64_t, const void *data) {
          return ivf_dumper->dump_original_vector(data, meta_.element_size());
        },
        /*original_only=*/true);
    ivf_check_error_code(ret);
  } else if (store_original_features_) {
    for (size_t i = 0; i < ivf_dumper->dumped_count(); ++i) {
      uint32_t id;
      if (id_file) {
        ret = id_file->read(i * sizeof(id), &id, sizeof(id));
        ivf_check_error_code(ret);
      } else {
        id = dumped_ids[i];
      }
      uint64_t key = 0;
      const void *data = nullptr;
      ret = read_vector(id, &key, &data, /*original_only=*/true);
      ivf_check_error_code(ret);
      ret = ivf_dumper->dump_original_vector(data, meta_.element_size());
      ivf_check_error_code(ret);
    }
  }

  stats_.set_dumped_count(ivf_dumper->dumped_count());

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::prepare_quantizer(IndexThreads *threads, bool budgeted) {
  if (turbo_quantizer_) {
    if (turbo_quantizer_->require_train()) {
      auto input = source_holder_ ? source_holder_ : holder_;
      int ret;
      if (turbo_quantizer_->type() == turbo::QuantizeType::kPQ ||
          turbo_quantizer_->type() == turbo::QuantizeType::kPQFast) {
        ret = turbo::PqTraining::TrainForBuild(
            *turbo_quantizer_, std::move(input), thread_count_,
            budgeted ? ailego::AllocationBudget::kWorkspace
                     : ailego::AllocationBudget::kHeap,
            CreatePqScratch);
      } else {
        ret = turbo_quantizer_->train(std::move(input), thread_count_);
      }
      ivf_check_with_msg(ret, "Failed to train Turbo IVF posting quantizer");
    }
    quantized_meta_ = turbo_quantizer_->meta();
    if (quantized_meta_.element_size() !=
        turbo_quantizer_->quantized_datapoint_vector_length()) {
      LOG_ERROR("Turbo IVF posting metadata does not match encoded length");
      return IndexError_Mismatch;
    }
    quantized_meta_.set_quantizer(meta_.quantizer_name(),
                                  meta_.quantizer_revision(),
                                  meta_.quantizer_params());
    quantized_meta_.set_reformer(std::string(), 0, ailego::Params());
    quantized_meta_.set_converter(std::string(), 0, ailego::Params());
    quantized_meta_.set_major_order(IndexMeta::MO_ROW);
    return 0;
  }

  std::string quantizer_name;
  params_.get(PARAM_IVF_BUILDER_QUANTIZER_CLASS, &quantizer_name);
  if (quantizer_name.empty()) {
    return 0;
  }

  //! Prepare Quantizers for inverted index
  ailego::Params quantizer_params;
  params_.get(PARAM_IVF_BUILDER_QUANTIZER_PARAMS, &quantizer_params);
  if (((quantizer_name != kInt8QuantizerName &&
        quantizer_name != kInt4QuantizerName) ||
       meta_.metric_name() != kIPMetricName) &&
      quantize_by_centroid_) {
    LOG_WARN("%s is supported in InnerProduct only",
             PARAM_IVF_BUILDER_QUANTIZE_BY_CENTROID.c_str());
    quantize_by_centroid_ = false;
  }
  if (quantizer_name == kInt4QuantizerName && meta_.dimension() & 0x1) {
    LOG_ERROR("Unsupport quantizer=%s for dim=%u", kInt4QuantizerName,
              meta_.dimension());
    return IndexError_Unsupported;
  }

  int ret = 0;
  auto create_and_init_quantizer = [&]() {
    auto quantizer = IndexFactory::CreateConverter(quantizer_name);
    if (!quantizer) {
      LOG_ERROR("Failed to create converter %s", quantizer_name.c_str());
      ret = IndexError_NoExist;
      return IndexConverter::Pointer();
    }
    ret = quantizer->init(meta_, quantizer_params);
    if (ret != 0) {
      LOG_ERROR("Failed to initialize converter %s for %s",
                quantizer_name.c_str(), IndexError::What(ret));
      return IndexConverter::Pointer();
    }
    return quantizer;
  };
  if (budget_workspace_) {
    ailego::ReserveVectorCapacity(
        quantizers_, quantizer_memory_,
        quantize_by_centroid_ ? centroid_index_->centroids_count() : 1);
  }
  for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
    quantizers_.emplace_back(create_and_init_quantizer());
    ivf_check_error_code(ret);
    if (!quantize_by_centroid_) {
      break;
    }
  }

  //! Train the quantizers
  auto train_data = [&](size_t i) {
    try {
      IndexHolder::Pointer holder = holder_;
      size_t idx = 0;
      if (quantize_by_centroid_) {
        holder = label_holder(i);
        if (!holder) {
          record_error(IndexError_NoMemory);
          return;
        }
        idx = i;
      }
      if (holder->count() == 0) {
        return;
      }
      const int status = quantizers_[idx]->train(holder);
      if (status != 0) {
        record_error(status);
        LOG_ERROR("Failed to train converter %s for %s", quantizer_name.c_str(),
                  IndexError::What(status));
      }
    } catch (const std::bad_alloc &) {
      record_error(IndexError_NoMemory);
    }
  };

  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  AILEGO_DEFER([&] { task_group->wait_finish(); });
  for (size_t i = 0; i < quantizers_.size(); ++i) {
    if (int status = err_code_.load()) return status;
    task_group->submit(ailego::Closure::New(train_data, i));
  }

  task_group->wait_finish();
  if (int status = err_code_.load()) return status;
  if (quantizers_.size() > 0) {
    quantized_meta_ = quantizers_[0]->meta();
  }

  return 0;
}

INDEX_FACTORY_REGISTER_BUILDER(IVFBuilder);

}  // namespace core
}  // namespace zvec
