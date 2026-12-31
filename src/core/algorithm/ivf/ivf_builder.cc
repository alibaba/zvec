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
#include <limits>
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

namespace {
// Expose residuals in source order so PQ sampling, including workspace-backed
// training, sees the same rows without materializing a second vector dataset.
class ResidualHolder final : public IndexHolder,
                             public SequentialIteratorHolder {
 public:
  using Centers = ailego::ConditionalBudgetedVector<float>;

  ResidualHolder(IndexHolder::Pointer source, Centers &centers, bool budgeted)
      : source_(std::move(source)),
        centers_(centers),
        lists_(source_->count(),
               ailego::ConditionalBudgetedAllocator<uint32_t>(budgeted)) {}

  // Recompute the mean over the actual postings. Coarse training may have
  // used a sample, a different dataset or quantized routing centroids.
  int init(const std::vector<std::vector<uint32_t>> &labels) {
    const size_t dim = dimension();
    if (!dim || labels.size() > centers_.max_size() / dim)
      return IndexError_InvalidArgument;
    // A large common offset can swamp the variation within a list in FP32.
    // Charge the temporary sums to the same budget as the final FP32 centers.
    ailego::ConditionalBudgetedVector<double> sums{
        ailego::ConditionalBudgetedAllocator<double>(centers_.get_allocator())};
    if (labels.size() > sums.max_size() / dim) return IndexError_Overflow;
    sums.resize(labels.size() * dim);
    size_t assigned = 0;
    for (size_t list = 0; list < labels.size(); ++list) {
      for (auto id : labels[list]) {
        if (id >= count()) return IndexError_Mismatch;
        lists_[id] = static_cast<uint32_t>(list);
        ++assigned;
      }
    }
    if (assigned != count()) return IndexError_Mismatch;
    IndexHolder::Iterator::Pointer it;
    int ret = CreateHolderIterator(source_.get(), &it);
    ivf_check_error_code(ret);
    size_t row = 0;
    for (; it->is_valid(); it->next(), ++row) {
      if (it->status() != 0) return it->status();
      if (row >= count()) return IndexError_Mismatch;
      const auto *data = static_cast<const float *>(it->data());
      if (it->status() != 0) return it->status();
      if (!data) return IndexError_ReadData;
      auto *center = sums.data() + lists_[row] * dim;
      for (size_t j = 0; j < dim; ++j) center[j] += data[j];
    }
    if (it->status() != 0) return it->status();
    if (row != count()) return IndexError_Mismatch;
    it.reset();
    centers_.resize(sums.size());
    for (size_t list = 0; list < labels.size(); ++list) {
      if (labels[list].empty()) continue;
      auto *center = centers_.data() + list * dim;
      const auto *sum = sums.data() + list * dim;
      const double n = static_cast<double>(labels[list].size());
      for (size_t j = 0; j < dim; ++j)
        center[j] = static_cast<float>(sum[j] / n);
    }
    return 0;
  }

  size_t count() const override {
    return source_->count();
  }
  size_t dimension() const override {
    return source_->dimension();
  }
  size_t element_size() const override {
    return source_->element_size();
  }
  IndexMeta::DataType data_type() const override {
    return source_->data_type();
  }
  bool multipass() const override {
    return source_->multipass();
  }

  class Iterator final : public IndexHolder::Iterator {
   public:
    Iterator(const ResidualHolder &holder, IndexHolder::Iterator::Pointer it)
        : holder_(holder),
          it_(std::move(it)),
          row_(holder.dimension(), holder.centers_.get_allocator()) {}
    bool is_valid() const override {
      return it_->is_valid();
    }
    int status() const override {
      return it_->status();
    }
    uint64_t key() const override {
      return it_->key();
    }
    void next() override {
      it_->next();
      ++id_;
    }
    const void *data() const override {
      const auto *data = static_cast<const float *>(it_->data());
      if (it_->status() != 0 || !data || id_ >= holder_.count()) return nullptr;
      const auto *center =
          holder_.centers_.data() + holder_.lists_[id_] * row_.size();
      for (size_t j = 0; j < row_.size(); ++j) row_[j] = data[j] - center[j];
      return row_.data();
    }

   private:
    const ResidualHolder &holder_;
    IndexHolder::Iterator::Pointer it_;
    mutable Centers row_;
    size_t id_{0};
  };

  IndexHolder::Iterator::Pointer create_iterator() override {
    IndexHolder::Iterator::Pointer it;
    if (create_sequential_iterator(&it) != 0) return nullptr;
    return it;
  }

  int create_sequential_iterator(IndexHolder::Iterator::Pointer *out) override
      try {
    if (!out) return IndexError_InvalidArgument;
    IndexHolder::Iterator::Pointer it;
    int ret = CreateHolderIterator(source_.get(), &it);
    ivf_check_error_code(ret);
    *out = std::make_unique<Iterator>(*this, std::move(it));
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

 private:
  IndexHolder::Pointer source_;
  Centers &centers_;
  ailego::ConditionalBudgetedVector<uint32_t> lists_;
};
}  // namespace

/*! IndexHolder support filtered by vector labels
 */
class LabelFilteredIndexHolder : public IndexHolder {
 public:
  /*! Index Holder Iterator
   */
  class Iterator : public IndexHolder::Iterator {
   public:
    //! Index Holder Iterator Pointer
    typedef std::unique_ptr<Iterator> Pointer;

    //! Constructor
    Iterator(const IVFBuilder::RandomAccessIndexHolder::Pointer &holder,
             const std::vector<uint32_t> *elems)
        : holder_(holder), elems_(elems) {}

    //! Destructor
    ~Iterator() override = default;

    //! Retrieve pointer of data
    const void *data() const override {
      return holder_->element((*elems_)[index_]);
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      return index_ < elems_->size();
    }

    //! Retrieve primary key
    uint64_t key() const override {
      return (*elems_)[index_];
    }

    //! Next iterator
    void next() override {
      ++index_;
    }

   private:
    //! Members
    const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{nullptr};
    const std::vector<uint32_t> *elems_{nullptr};
    size_t index_{0};
  };

  //! Constructor
  LabelFilteredIndexHolder(
      const IVFBuilder::RandomAccessIndexHolder::Pointer &holder,
      const std::vector<uint32_t> &items)
      : holder_(holder), elems_(&items) {}

  //! Retrieve count of elements in holder (-1 indicates unknown)
  size_t count() const override {
    return elems_->size();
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
        new LabelFilteredIndexHolder::Iterator(holder_, elems_));
  }

 private:
  //! Members
  const IVFBuilder::RandomAccessIndexHolder::Pointer holder_{};
  const std::vector<uint32_t> *elems_{};
};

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

  labels_.clear();
  residual_centers_ = decltype(residual_centers_){};
  centroid_index_.reset();
  searcher_centroid_index_.reset();
  holder_.reset();
  source_reader_.reset();
  source_holder_.reset();
  stable_source_holder_.reset();
  converted_meta_.clear();
  converter_.reset();
  quantized_meta_.clear();
  quantizers_.clear();
  turbo_quantizer_.reset();

  error_ = false;
  err_code_ = 0;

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
  const bool budgeted = ShouldBudgetWorkspace(holder.get()) &&
                        ailego::MemoryLimitPool::get_instance().capacity() != 0;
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

  ret = this->train(trainer);
  ivf_check_error_code(ret);

  stats_.set_trained_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::train with holder");

  state_ = TRAINED;
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int IVFBuilder::train(const IndexTrainer::Pointer &trainer) try {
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

  ret = centroid_index->build(centroids, budgeted);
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

    ret = searcher_centroid_index->build(centroids, budgeted);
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

int IVFBuilder::build(IndexThreads::Pointer threads,
                      IndexHolder::Pointer holder) {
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

  holder_.reset();
  source_reader_.reset();
  source_holder_.reset();
  stable_source_holder_.reset();
  labels_.clear();
  residual_centers_ = decltype(residual_centers_){};
  quantizers_.clear();
  error_ = false;
  err_code_ = 0;
  AILEGO_DEFER([&]() {
    if (state_ != BUILT) {
      holder_.reset();
      source_reader_.reset();
      source_holder_.reset();
      stable_source_holder_.reset();
    }
  });

  // Adapting the input for ordinal access can lose its storage policy.
  const bool budgeted = ShouldBudgetWorkspace(holder.get());

  // Borrow only a holder with explicit ordinal-read semantics. Sequential
  // iterator pointers may be transient, so merely retaining them is unsafe.
  int ordinal_ret = IndexError_NotImplemented;
  auto *ordinal_holder = dynamic_cast<OrdinalAccessHolder *>(holder.get());
  if (ordinal_holder && !converter_ &&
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
    holder_ = std::make_shared<RandomAccessIndexHolder>(
        meta_, std::move(lifetime), budget_borrowed);
    if (!holder_) {
      return IndexError_NoMemory;
    }
    if (holder->count() > 0) {
      if (const int reserve_ret = holder_->reserve(holder->count());
          reserve_ret != 0) {
        return reserve_ret;
      }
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
    if (borrows_source) {
      stable_source_holder_ = holder;
    }
    converted_holder = holder_;
  }

  holder.reset();
  if (converter_) {
    int ret = converter_->transform(holder_);
    ivf_check_with_msg(ret, "Failed to transform by converter %s",
                       converter_->name().c_str());
    converted_holder = converter_->result();
  }

  labels_.resize(centroid_index_->centroids_count());
  int ret = this->build_label_index(threads.get(), converted_holder);
  ivf_check_with_msg(ret, "Failed to build index for %s",
                     IndexError::What(ret));

  if (source_reader_) {
    // Label workers finish out of order. Restore ordinal order within each
    // bucket so dump opens each source at most once per bucket, rather than
    // bouncing between providers for individual vectors.
    for (auto &label : labels_) {
      std::sort(label.begin(), label.end());
    }
  }

  try {
    ret = this->prepare_quantizer(threads.get(), budgeted);
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  ivf_check_error_code(ret);

  stats_.set_built_costtime(timer.milli_seconds());

  LOG_INFO("End IVFBuilder::build");

  state_ = BUILT;
  return 0;
}

int IVFBuilder::dump(const IndexDumper::Pointer &dumper) {
  LOG_INFO("Begin IVFBuilder::dump");

  if (state_ != BUILT) {
    LOG_ERROR("Build the index before dump QC Index");
    return IndexError_Runtime;
  }

  ailego::ElapsedTime timer;
  int ret = this->dump_index(dumper);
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
    params.set(level_params_key, std::move(level));
  }
  params.set(STRATIFIED_TRAINER_CLASS_NAME, cluster_class_);

  return 0;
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
  const size_t window_size =
      std::max<size_t>(1, kLabelMemoryBudget / elem_size);
  size_t window_count = 0;
  std::shared_ptr<VectorList> vectors = std::make_shared<VectorList>();
  ivf_assert(vectors, IndexError_NoMemory);
  vectors->reserve(std::min(kBatchSize, window_size));
  for (; iter && iter->is_valid(); iter->next()) {
    ivf_assert(!error_, err_code_);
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
    vectors->emplace_back(data, elem_size, id);
    id++;
    ++window_count;
    if (vectors->size() == kBatchSize || window_count == window_size ||
        id == holder->count()) {
      auto task = ailego::Closure ::New(const_cast<IVFBuilder *>(this),
                                        &IVFBuilder::label, vectors);
      task_group->submit(std::move(task));
      vectors = std::make_shared<VectorList>();
      ivf_assert(vectors, IndexError_NoMemory);
      vectors->reserve(std::min(kBatchSize, window_size));
    }
    if (window_count == window_size) {
      task_group->wait_finish();
      window_count = 0;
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

int IVFBuilder::read_vector(size_t id, uint64_t *key, const void **data) {
  if (source_reader_) {
    return source_reader_->read(id, key, data);
  }
  if (const int valid_ret = validate_borrowed_source(/*check_layout=*/false);
      valid_ret != 0) {
    return valid_ret;
  }
  *key = holder_->key(id);
  *data = holder_->element(id);
  return 0;
}

int IVFBuilder::dump_index(const IndexDumper::Pointer &dumper) try {
  AILEGO_DEFER([&]() {
    if (source_reader_) {
      source_reader_->reset();
    }
  });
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
                                           residual_centers_.empty()
                                               ? kIVFTurboFormatVersion
                                               : kIVFResidualPqFormatVersion);
  }
  IVFDumper::Pointer ivf_dumper = std::make_shared<IVFDumper>(
      posting_meta, dumper, centroid_index_->centroids_count(),
      block_vector_count_, turbo_quantizer_);
  if (!ivf_dumper) {
    LOG_ERROR("Alloc IVFDumper failed");
    return IndexError_NoMemory;
  }

  //! Dump inverted vectors
  std::vector<uint32_t> dumped_ids;
  std::function<void(uint32_t)> record_dumped_id = [&](uint32_t) {};
  if (store_original_features_) {
    dumped_ids.reserve(stats_.built_count());
    record_dumped_id = [&](uint32_t id) { dumped_ids.emplace_back(id); };
  }
  if (turbo_quantizer_) {
    ailego::ConditionalBudgetedString code(
        turbo_quantizer_->quantized_datapoint_vector_length(), '\0',
        ailego::ConditionalBudgetedAllocator<char>(
            turbo_quantizer_->memory_policy()));
    const size_t dim = residual_centers_.empty() ? 0 : meta_.dimension();
    ailego::ConditionalBudgetedVector<float> residual(
        dim, residual_centers_.get_allocator());
    for (size_t i = 0; i < labels_.size(); ++i) {
      for (auto id : labels_[i]) {
        uint64_t key = 0;
        const void *data = nullptr;
        ret = read_vector(id, &key, &data);
        ivf_check_error_code(ret);
        if (dim) {
          const auto *vector = static_cast<const float *>(data);
          const auto *center = residual_centers_.data() + i * dim;
          for (size_t j = 0; j < dim; ++j) residual[j] = vector[j] - center[j];
          data = residual.data();
        }
        turbo_quantizer_->quantize_data(data, &code[0]);
        record_dumped_id(id);
        ret = ivf_dumper->dump_inverted_vector(i, key, code.data());
        ivf_check_error_code(ret);
      }
    }
  } else if (quantizers_.size() == 0) {
    //! No quantizer for inverted vectors
    for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
      ailego_assert_with(i < labels_.size(), "Index Overflow");
      for (size_t j = 0; j < labels_[i].size(); ++j) {
        auto id = labels_[i][j];
        record_dumped_id(id);
        uint64_t key = 0;
        const void *data = nullptr;
        ret = read_vector(id, &key, &data);
        ivf_check_error_code(ret);
        ret = ivf_dumper->dump_inverted_vector(i, key, data);
        ivf_check_error_code(ret);
      }
    }
  } else {
    for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
      ailego_assert_with(i < labels_.size(), "Index Overflow");
      auto holder =
          std::make_shared<LabelFilteredIndexHolder>(holder_, labels_[i]);
      if (!holder) {
        return IndexError_NoMemory;
      }
      auto quantizer = quantize_by_centroid_ ? quantizers_[i] : quantizers_[0];
      ret = quantizer->transform(holder);
      ivf_check_error_code(ret);

      auto iter = quantizer->result()->create_iterator();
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
        record_dumped_id(id);
        ret = ivf_dumper->dump_inverted_vector(i, holder_->key(id), data);
        ivf_check_error_code(ret);
      }
      if (iter->status() != 0) {
        return iter->status();
      }
    }
  }

  ret = ivf_dumper->dump_inverted_vector_finished();
  ivf_check_error_code(ret);

  ret = ivf_dumper->dump_quantizer_params(quantizers_);
  ivf_check_error_code(ret);

  if (turbo_quantizer_) {
    if (!residual_centers_.empty()) {
      ret = ivf_dumper->dump_residual_centers(
          residual_centers_.data(), residual_centers_.size() * sizeof(float));
      ivf_check_error_code(ret);
    }
    ret = ivf_dumper->dump_turbo_quantizer(turbo_quantizer_);
    ivf_check_error_code(ret);
  }

  auto centroid_index =
      searcher_centroid_index_ ? searcher_centroid_index_ : centroid_index_;
  ret = ivf_dumper->dump_centroid_index(centroid_index->data(),
                                        centroid_index->size());
  ivf_check_with_msg(ret, "Failed to dump CentroidIndex");

  if (store_original_features_) {
    for (size_t i = 0; i < dumped_ids.size(); ++i) {
      uint64_t key = 0;
      const void *data = nullptr;
      ret = read_vector(dumped_ids[i], &key, &data);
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
        // Older readers cannot interpret residual postings. Only an explicit
        // build option may upgrade a multi-list index to format v2.
        if (meta_.quantizer_params().get_as_bool("use_residual") &&
            turbo_quantizer_->type() == turbo::QuantizeType::kPQ &&
            turbo_quantizer_->meta().data_type() == IndexMeta::DT_INT4 &&
            meta_.data_type() == IndexMeta::DT_FP32 &&
            meta_.metric_name() == "SquaredEuclidean" && labels_.size() > 1) {
          residual_centers_ = decltype(residual_centers_)(
              ailego::ConditionalBudgetedAllocator<float>(budgeted));
          auto residual = std::make_shared<ResidualHolder>(
              input, residual_centers_, budgeted);
          ret = residual->init(labels_);
          ivf_check_error_code(ret);
          input = std::move(residual);
        }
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
  for (size_t i = 0; i < centroid_index_->centroids_count(); ++i) {
    quantizers_.emplace_back(create_and_init_quantizer());
    ivf_check_error_code(ret);
    if (!quantize_by_centroid_) {
      break;
    }
  }

  //! Train the quantizers
  auto train_data = [&](size_t i) {
    IndexHolder::Pointer holder = holder_;
    size_t idx = 0;
    if (quantize_by_centroid_) {
      holder = std::make_shared<LabelFilteredIndexHolder>(holder_, labels_[i]);
      if (!holder && !error_.exchange(true)) {
        err_code_ = IndexError_NoMemory;
        return;
      }
      idx = i;
    }
    if (holder->count() == 0) {
      return;
    }
    ret = quantizers_[idx]->train(holder);
    if (ret != 0) {
      LOG_ERROR("Failed to train converter %s for %s", quantizer_name.c_str(),
                IndexError::What(ret));
      if (!error_.exchange(true)) {
        err_code_ = IndexError_Runtime;
      }
    }
  };

  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  for (size_t i = 0; i < quantizers_.size(); ++i) {
    if (error_) {
      task_group->wait_finish();
      return err_code_;
    }
    task_group->submit(ailego::Closure ::New(train_data, i));
  }

  task_group->wait_finish();
  if (quantizers_.size() > 0) {
    quantized_meta_ = quantizers_[0]->meta();
  }

  return 0;
}

INDEX_FACTORY_REGISTER_BUILDER(IVFBuilder);

}  // namespace core
}  // namespace zvec
