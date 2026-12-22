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
#include <memory>
#include <string>
#include <ailego/pattern/defer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/interface/index.h>
#include "algorithm/hnsw/hnsw_bulk_builder.h"
#include "algorithm/hnsw/hnsw_context.h"
#include "algorithm/hnsw/hnsw_params.h"
#include "algorithm/hnsw/hnsw_streamer.h"
#include "algorithm/hnsw/hnsw_streamer_entity.h"
#include "algorithm/hnsw_sparse/hnsw_sparse_params.h"

namespace zvec::core_interface {

namespace {

// Construct the public source adapter at the interface boundary. The builder
// owns the retained vectors and the graph only borrows this view while
// building.
class HnswBuildVectorSource final : public core::VectorSource {
 public:
  explicit HnswBuildVectorSource(const core::HnswBulkBuilder &builder)
      : builder_(builder) {}

  const void *get_vector(uint32_t id) const override {
    return builder_.get_vector(id);
  }

 private:
  const core::HnswBulkBuilder &builder_;
};

const char *ResolveTurboQuantizerName(const QuantizerParam &quantizer_param,
                                      const HNSWIndexParam &hnsw_param) {
  // Turbo quantizers currently consume FP32 inputs and own dense, in-index
  // vector storage. External-vector HNSW is also supported: its source stays
  // in the FP32 input layout and the streamer quantizes source vectors only
  // for distance calculation.
  if (hnsw_param.is_sparse || hnsw_param.data_type != DataType::DT_FP32 ||
      hnsw_param.metric_type == MetricType::kMIPSL2sq) {
    return nullptr;
  }

  // An original-vector provider is a separate build space. Turbo can keep
  // that path in FP32 as long as the provider exposes plain FP32 vectors and
  // uses a metric supported by Fp32Quantizer. Other provider layouts retain
  // the legacy metric pipeline.
  if (hnsw_param.provider) {
    const auto &provider_meta = hnsw_param.provider_meta;
    const auto &provider_metric = provider_meta.metric_name();
    const bool supported_provider_metric =
        provider_metric.empty() || provider_metric == "SquaredEuclidean" ||
        provider_metric == "Cosine" || provider_metric == "InnerProduct";
    if (provider_meta.data_type() != core::IndexMeta::DT_FP32 ||
        provider_meta.dimension() !=
            static_cast<uint32_t>(hnsw_param.dimension) ||
        provider_meta.element_size() !=
            static_cast<size_t>(hnsw_param.dimension) * sizeof(float) ||
        !supported_provider_metric) {
      return nullptr;
    }
  }

  // Rotation is still implemented by the legacy integer converters.
  if (quantizer_param.enable_rotate) {
    return nullptr;
  }

  switch (quantizer_param.type) {
    case QuantizerType::kNone:
      return "Fp32Quantizer";
    case QuantizerType::kFP16:
      return "Fp16Quantizer";
    case QuantizerType::kInt8:
      return "Int8Quantizer";
    case QuantizerType::kInt4:
      return "Int4Quantizer";
    default:
      return nullptr;
  }
}

}  // namespace

int HNSWIndex::open(const std::string &file_path,
                    StorageOptions storage_options) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (storage_options.type != StorageOptions::StorageType::kMMAP &&
      storage_options.type != StorageOptions::StorageType::kBufferPool) {
    LOG_ERROR("Unsupported storage type");
    return core::IndexError_Unsupported;
  }
  std::shared_ptr<std::atomic<bool>> next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }
  const StorageOptions saved_storage_options = storage_options_;
  if (!is_open_) {
    std::string next_file_path(file_path);
    if (storage_) {
      use_legacy_pipeline_ = false;
      const int ret = prepare_reopen(param_);
      if (ret != 0) return ret;
    }
    storage_options_ = storage_options;
    int ret = Index::open_with_session(file_path, storage_options,
                                       std::move(next_session));
    if (ret == 0) {
      file_path_ = std::move(next_file_path);
    } else {
      storage_options_ = saved_storage_options;
    }
    return ret;
  }
  if (const int flush_ret = flush_if_reopening_same_file(file_path);
      flush_ret != 0) {
    return flush_ret;
  }

  // Copy allocating config/path before moving live handles out so any
  // allocation failure leaves the active reader untouched.
  const HNSWIndexParam configured(param_);
  std::string next_file_path(file_path);

  // Isolate candidate pipeline objects when reopening a live reader so a failed
  // open() at storage, streamer, reformer, or context setup leaves the old
  // reader and its open session intact.
  auto saved_storage = std::move(storage_);
  auto saved_streamer = std::move(streamer_);
  auto saved_reformer = std::move(reformer_);
  auto saved_converter = std::move(converter_);
  auto saved_metric = std::move(metric_);
  auto saved_turbo_quantizer = std::move(turbo_quantizer_);
  auto saved_proxima_params = std::move(proxima_index_params_);
  auto saved_proxima_meta = std::move(proxima_index_meta_);
  auto saved_input_meta = input_vector_meta_;
  auto saved_streamer_meta = streamer_vector_meta_;
  const bool saved_pending_quantizer_training = pending_quantizer_training_;
  const size_t saved_context_index = context_index_;
  const bool saved_use_legacy_pipeline = use_legacy_pipeline_;
  const bool saved_is_open = is_open_;
  const bool saved_is_read_only = is_read_only_;
  const bool saved_is_trained = is_trained_;
  bool committed = false;
  AILEGO_DEFER([&] {
    if (committed) return;
    storage_ = std::move(saved_storage);
    streamer_ = std::move(saved_streamer);
    reformer_ = std::move(saved_reformer);
    converter_ = std::move(saved_converter);
    metric_ = std::move(saved_metric);
    turbo_quantizer_ = std::move(saved_turbo_quantizer);
    proxima_index_params_ = std::move(saved_proxima_params);
    proxima_index_meta_ = std::move(saved_proxima_meta);
    input_vector_meta_ = saved_input_meta;
    streamer_vector_meta_ = saved_streamer_meta;
    pending_quantizer_training_ = saved_pending_quantizer_training;
    context_index_ = saved_context_index;
    use_legacy_pipeline_ = saved_use_legacy_pipeline;
    is_open_ = saved_is_open;
    is_read_only_ = saved_is_read_only;
    is_trained_ = saved_is_trained;
    storage_options_ = saved_storage_options;
  });

  is_open_ = false;
  use_legacy_pipeline_ = false;
  int ret = reset_build_pipeline(configured);
  if (ret != 0) {
    return ret;
  }
  storage_options_ = storage_options;
  ret = Index::open_with_session(file_path, storage_options,
                                 std::move(next_session));
  if (ret != 0) {
    return ret;
  }
  committed = true;
  file_path_ = std::move(next_file_path);
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int HNSWIndex::merge(const std::vector<Index::Pointer> &indexes,
                     const IndexFilter &filter, const MergeOptions &options) {
  // Reusing an existing graph is an append operation. Only an unpublished,
  // empty mmap target can replace its temporary graph with a packed index.
  if (!is_open_ || is_read_only_ || indexes.empty() || param_.use_id_map ||
      is_sparse_ || !storage_options_.create_new ||
      storage_options_.type != StorageOptions::StorageType::kMMAP ||
      param_.use_external_vector || param_.provider ||
      param_.use_contiguous_memory || !turbo_quantizer_ ||
      proxima_index_meta_.quantizer_name() != "Fp32Quantizer") {
    return Index::merge(indexes, filter, options);
  }

  auto target_provider = create_index_provider();
  if (!target_provider) return core::IndexError_Runtime;
  const bool target_is_empty = target_provider->slot_count() == 0;
  target_provider.reset();
  if (!target_is_empty) return Index::merge(indexes, filter, options);
  if (options.write_concurrency == 0 ||
      (options.pool && options.pool->count() == 0) ||
      std::any_of(indexes.begin(), indexes.end(), [this](const auto &source) {
        return !source || source.get() == this;
      })) {
    return core::IndexError_InvalidArgument;
  }

  const int source_status = validate_merge_sources(indexes);
  if (source_status != 0) return source_status;
  core::HnswBulkBuilder builder(proxima_index_meta_, proxima_index_params_,
                                turbo_quantizer_, streamer_vector_meta_,
                                options.stop_flag);
  for (const auto &index : indexes) {
    auto source = index->index_searcher();
    if (!source) return core::IndexError_NoReady;
    const auto &meta = source->meta();
    // Borrow encoded records only when they mean exactly the same thing to
    // both indexes, including cosine's normalized values and norm tail.
    if (meta.quantizer_name() != "Fp32Quantizer" ||
        meta.quantizer_revision() != proxima_index_meta_.quantizer_revision() ||
        meta.data_type() != proxima_index_meta_.data_type() ||
        meta.dimension() != proxima_index_meta_.dimension() ||
        meta.element_size() != proxima_index_meta_.element_size() ||
        meta.metric_name() != proxima_index_meta_.metric_name() ||
        meta.meta_type() != core::IndexMeta::MT_DENSE) {
      return Index::merge(indexes, filter, options);
    }
    auto provider = index->create_index_provider();
    // The packed builder reassigns dense IDs and drops NULL gaps; nullable
    // sources must keep physical slot == document ID via the reducer path.
    if (!provider || provider->slot_count() != provider->count()) {
      return Index::merge(indexes, filter, options);
    }
    int ret = builder.add_source(std::move(provider));
    if (ret == core::IndexError_NotImplemented) {
      return Index::merge(indexes, filter, options);
    }
    if (ret != 0) return ret;
  }

  int ret = builder.prepare(filter);
  if (ret != 0) return ret;
  if (builder.empty()) {
    is_trained_ = true;
    return 0;
  }
  HnswBuildVectorSource source(builder);
  ret = builder.build(file_path_, source, options.write_concurrency,
                      options.pool);
  if (ret != 0) return ret;

  ret = close();
  if (ret != 0) return ret;
  // The target is still unpublished and empty. Remove it before renaming so
  // replacement also works on platforms whose rename cannot overwrite files.
  if (!ailego::File::Delete(file_path_)) return core::IndexError_WriteData;
  if (!ailego::File::Rename(builder.packed_path(), file_path_)) {
    return core::IndexError_WriteData;
  }
  auto reopen_options = storage_options_;
  reopen_options.create_new = false;
  ret = open(file_path_, reopen_options);
  if (ret == 0) is_trained_ = true;
  return ret;
}

int HNSWIndex::prepare_streamer_open(const StorageOptions &options) {
  const bool create_if_missing = storage_options_.create_new;
  storage_options_ = options;
  if (options.create_new) return 0;

  core::IndexMeta persisted_meta;
  const int meta_status = core::IndexHelper::DeserializeFromStorage(
      storage_.get(), &persisted_meta);
  if (meta_status == core::IndexError_NoExist) {
    int ret = open_empty_builder(storage_);
    if (ret == core::IndexError_NoExist) {
      return pending_quantizer_training_ && !create_if_missing
                 ? core::IndexError_InvalidFormat
                 : 0;
    }
    if (ret != 0) return ret;
    const auto &meta = empty_builder_->meta();
    const auto &name = meta.quantizer_name();
    const bool pq = name == "PqInt4Quantizer" || name == "PqInt8Quantizer";
    if (is_sparse_ || param_.use_external_vector || param_.provider || !pq)
      return core::IndexError_Mismatch;
    auto quantizer = core::IndexFactory::CreateQuantizer(name);
    if (!quantizer) return core::IndexError_NoExist;
    ret = quantizer->init(meta, meta.quantizer_params());
    if (ret != 0) return ret;
    converter_.reset();
    reformer_.reset();
    metric_.reset();
    turbo_quantizer_ = std::move(quantizer);
    proxima_index_meta_ = turbo_quantizer_->meta();
    pending_quantizer_training_ = true;
    is_trained_ = true;
    return 0;
  }
  if (meta_status != 0) return meta_status;
  if (persisted_meta.quantizer_name().empty()) {
    if (pending_quantizer_training_) return core::IndexError_InvalidFormat;
    if (!turbo_quantizer_) {
      return 0;
    }
    // Reuse normal initialization for old indexes, without selecting Turbo
    // again.
    turbo_quantizer_.reset();
    streamer_.reset();
    converter_.reset();
    reformer_.reset();
    metric_.reset();
    proxima_index_meta_.clear();
    use_legacy_pipeline_ = true;
    return Index::init(param_);
  }
  // The persisted descriptor decides the search pipeline, including when a
  // caller reopens an index with a different quantizer configuration: a
  // trained quantizer (e.g. PQ) is restored from its serialized state, and
  // the streamer is re-initialized on the persisted code layout.
  bool matches_config = false;
  if (turbo_quantizer_) {
    const core::IndexMeta &config_meta = turbo_quantizer_->meta();
    matches_config =
        !turbo_quantizer_->require_train() &&
        proxima_index_meta_.quantizer_name() ==
            persisted_meta.quantizer_name() &&
        config_meta.data_type() == persisted_meta.data_type() &&
        config_meta.dimension() == persisted_meta.dimension() &&
        config_meta.element_size() == persisted_meta.element_size();
  }
  if (matches_config) {
    return 0;
  }

  std::shared_ptr<zvec::turbo::Quantizer> restored;
  int ret =
      core::HnswStreamer::RestoreQuantizer(storage_, persisted_meta, &restored);
  if (ret != 0) {
    LOG_ERROR("Failed to restore turbo quantizer %s, ret=%d",
              persisted_meta.quantizer_name().c_str(), ret);
    return ret;
  }
  if (!restored) {
    LOG_ERROR("Restored turbo quantizer %s is null",
              persisted_meta.quantizer_name().c_str());
    return core::IndexError_Runtime;
  }

  pending_quantizer_training_ = false;
  turbo_quantizer_ = restored;
  converter_.reset();
  reformer_.reset();
  metric_.reset();
  proxima_index_meta_ = persisted_meta;
  streamer_vector_meta_.set_meta(
      persisted_meta.data_type(), persisted_meta.dimension(),
      static_cast<uint32_t>(turbo_quantizer_->type()),
      persisted_meta.extra_meta_size());
  streamer_vector_meta_.set_meta_type(persisted_meta.meta_type());
  LOG_INFO("Restored turbo quantizer %s from the persisted index meta",
           persisted_meta.quantizer_name().c_str());
  ret = streamer_->init(proxima_index_meta_, proxima_index_params_,
                        turbo_quantizer_);
  if (ret != 0) {
    LOG_ERROR("Failed to re-init streamer with restored turbo quantizer %s",
              persisted_meta.quantizer_name().c_str());
    return ret;
  }
  return 0;
}

int HNSWIndex::create_and_init_converter_reformer(
    const QuantizerParam &quantizer_param, const BaseIndexParam &index_param) {
  const auto &hnsw_param = dynamic_cast<const HNSWIndexParam &>(index_param);
  if (quantizer_param.type == QuantizerType::kPQ) {
    if (hnsw_param.is_sparse || hnsw_param.data_type != DataType::DT_FP32 ||
        (hnsw_param.metric_type != MetricType::kL2sq &&
         hnsw_param.metric_type != MetricType::kInnerProduct &&
         hnsw_param.metric_type != MetricType::kCosine) ||
        hnsw_param.use_external_vector || hnsw_param.provider) {
      return core::IndexError_Unsupported;
    }
    int ret =
        init_pq_quantizer(quantizer_param, index_param, &turbo_quantizer_);
    if (ret != 0) return ret;
    pending_quantizer_training_ = true;
    proxima_index_meta_ = turbo_quantizer_->meta();
    streamer_vector_meta_.set_meta(
        proxima_index_meta_.data_type(), proxima_index_meta_.dimension(),
        static_cast<uint32_t>(turbo_quantizer_->type()),
        proxima_index_meta_.extra_meta_size());
    return 0;
  }
  const char *quantizer_name =
      use_legacy_pipeline_
          ? nullptr
          : ResolveTurboQuantizerName(quantizer_param, hnsw_param);
  if (quantizer_name != nullptr) {
    turbo_quantizer_ = core::IndexFactory::CreateQuantizer(quantizer_name);
    if (!turbo_quantizer_) {
      LOG_ERROR("Failed to create turbo quantizer %s", quantizer_name);
      return core::IndexError_Runtime;
    }
    if (turbo_quantizer_->init(proxima_index_meta_, ailego::Params{}) != 0) {
      LOG_ERROR("Failed to init turbo quantizer %s", quantizer_name);
      turbo_quantizer_.reset();
      return core::IndexError_Runtime;
    }

    proxima_index_meta_ = turbo_quantizer_->meta();
    proxima_index_meta_.set_quantizer(quantizer_name, 0, ailego::Params{});
    streamer_vector_meta_.set_meta(
        proxima_index_meta_.data_type(), proxima_index_meta_.dimension(),
        static_cast<uint32_t>(turbo_quantizer_->type()),
        proxima_index_meta_.extra_meta_size());
    streamer_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());
    return core::IndexError_Success;
  }
  return Index::create_and_init_converter_reformer(quantizer_param,
                                                   index_param);
}

std::string HNSWIndex::storage_mode() const {
  if (!streamer_) {
    return "";
  }
  auto *hnsw_streamer = dynamic_cast<core::HnswStreamer *>(streamer_.get());
  if (!hnsw_streamer) {
    // e.g. sparse branch uses HnswSparseStreamer which is a different type
    return "";
  }
  switch (hnsw_streamer->storage_mode()) {
    case core::HnswStorageMode::kMmap:
      return "mmap";
    case core::HnswStorageMode::kBufferPool:
      return "buffer_pool";
    case core::HnswStorageMode::kContiguous:
      return "contiguous";
    case core::HnswStorageMode::kExternal:
      return "external";
  }
  return "";
}

int HNSWIndex::add_with_source(const VectorData &vector_data,
                               const uint32_t doc_id,
                               const core::VectorSource &src) {
  if (std::holds_alternative<NullVector>(vector_data.vector))
    return Index::add(vector_data, doc_id);

  auto &context = acquire_context();
  if (!context) {
    LOG_ERROR("Failed to acquire context for AddWithSource");
    return core::IndexError_Runtime;
  }
  if (auto *ctx = dynamic_cast<core::HnswContext *>(context.get())) {
    ctx->set_vector_source(&src);
    if (std::holds_alternative<DenseVector>(vector_data.vector)) {
      ctx->set_external_build_query(
          std::get<DenseVector>(vector_data.vector).data);
    }
  }
  AILEGO_DEFER([&]() {
    auto *ctx = dynamic_cast<core::HnswContext *>(context.get());
    if (ctx && ctx->vector_source() == &src) {
      ctx->set_vector_source(nullptr);
      ctx->set_external_build_query(nullptr);
    }
  });
  return Index::add(vector_data, doc_id);
}

int HNSWIndex::search_with_source(
    const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
    const core::VectorSource &src, SearchResult *result) {
  auto &context = acquire_context();
  if (!context) {
    LOG_ERROR("Failed to acquire context for SearchWithSource");
    return core::IndexError_Runtime;
  }
  if (auto *ctx = dynamic_cast<core::HnswContext *>(context.get())) {
    ctx->set_vector_source(&src);
  }
  return Index::search(query, search_param, result);
}

int HNSWIndex::create_and_init_streamer(const BaseIndexParam &param) {
  param_ = dynamic_cast<const HNSWIndexParam &>(param);

  // valid
  param_.ef_construction = std::max(1, std::min(2048, param_.ef_construction));
  param_.m = std::max(5, std::min(1024, param_.m));

  if (is_sparse_) {
    // the original vector provider is only supported by the dense streamer
    if (ailego_unlikely(param_.provider != nullptr)) {
      LOG_ERROR("Provider is not supported by sparse HNSW index");
      return core::IndexError_Unsupported;
    }
    proxima_index_params_.set(core::PARAM_HNSW_SPARSE_STREAMER_USE_ID_MAP,
                              param_.use_id_map);
    proxima_index_params_.set(core::PARAM_HNSW_SPARSE_STREAMER_EFCONSTRUCTION,
                              param_.ef_construction);
    proxima_index_params_.set(
        core::PARAM_HNSW_SPARSE_STREAMER_MAX_NEIGHBOR_COUNT, param_.m);

    // TODO: add_vector_with_id & fetch_by_id don't rely on this param
    proxima_index_params_.set(
        core::PARAM_HNSW_SPARSE_STREAMER_GET_VECTOR_ENABLE, true);

    // TODO: use index params'  default query param here
    proxima_index_params_.set(core::PARAM_HNSW_SPARSE_STREAMER_EF,
                              kDefaultHnswEfSearch);
    streamer_ = core::IndexFactory::CreateStreamer("HnswSparseStreamer");

  } else {
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_EFCONSTRUCTION,
                              param_.ef_construction);
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_MAX_NEIGHBOR_COUNT,
                              param_.m);

    // TODO: add_vector_with_id & fetch_by_id don't rely on this param
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_GET_VECTOR_ENABLE,
                              true);

    // TODO: use index params' default query param here
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_EF,
                              kDefaultHnswEfSearch);
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_USE_ID_MAP,
                              param_.use_id_map);
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_USE_CONTIGUOUS_MEMORY,
                              param_.use_contiguous_memory);
    proxima_index_params_.set(core::PARAM_HNSW_STREAMER_USE_EXTERNAL_VECTOR,
                              param_.use_external_vector);
    streamer_ = core::IndexFactory::CreateStreamer("HnswStreamer");
    // build graph from the original vectors of provider when it is set
    if (param_.provider && streamer_) {
      int ret = streamer_->set_provider(param_.provider, param_.provider_meta);
      if (ailego_unlikely(ret != 0)) {
        LOG_ERROR("Failed to set provider to streamer, ret=%d", ret);
        return ret;
      }
    }
  }

  if (ailego_unlikely(!streamer_)) {
    LOG_ERROR("Failed to create streamer");
    return core::IndexError_Runtime;
  }
  int ret = turbo_quantizer_ != nullptr && !is_sparse_
                ? streamer_->init(proxima_index_meta_, proxima_index_params_,
                                  turbo_quantizer_)
                : streamer_->init(proxima_index_meta_, proxima_index_params_);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Failed to init streamer");
    return core::IndexError_Runtime;
  }
  return 0;
}


int HNSWIndex::_prepare_for_search(
    const VectorData & /*vector_data*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  const auto &hnsw_search_param =
      std::dynamic_pointer_cast<HNSWQueryParam>(search_param);

  if (ailego_unlikely(!hnsw_search_param)) {
    LOG_ERROR("Invalid search param type, expected HNSWQueryParam");
    return core::IndexError_InvalidArgument;
  }

  if (0 >= hnsw_search_param->ef_search ||
      hnsw_search_param->ef_search > 2048) {
    LOG_ERROR(
        "ef_search must be greater than 0 and less than or equal to 2048.");
    return core::IndexError_Runtime;
  }

  // A slot-only query validates its parameters without a graph context.
  if (!context) return 0;

  // Set group state first so set_topk() derives the effective candidate count.
  _set_group_by_on_context(search_param, context);

  context->set_topk(hnsw_search_param->topk);
  context->set_fetch_vector(hnsw_search_param->fetch_vector);
  if (hnsw_search_param->filter && hnsw_search_param->filter->is_valid()) {
    context->set_filter(*hnsw_search_param->filter);
  } else {
    context->reset_filter();
  }
  if (hnsw_search_param->radius > 0.0f) {
    float threshold = hnsw_search_param->radius;
    if (turbo_quantizer_ != nullptr &&
        turbo_quantizer_->support_score_normalization()) {
      turbo_quantizer_->denormalize_score(&threshold);
    }
    context->set_threshold(threshold);
  }
  ailego::Params params;
  const int real_search_ef =
      std::max(1u, std::min(2048u, hnsw_search_param->ef_search));
  if (is_sparse_) {
    params.set(core::PARAM_HNSW_SPARSE_STREAMER_EF, real_search_ef);
  } else {
    params.set(core::PARAM_HNSW_STREAMER_EF, real_search_ef);
    const uint32_t real_search_po =
        std::min(256u, hnsw_search_param->prefetch_offset);
    params.set(core::PARAM_HNSW_STREAMER_PO, real_search_po);
    const uint32_t real_search_pl =
        std::min(256u, hnsw_search_param->prefetch_lines);
    params.set(core::PARAM_HNSW_STREAMER_PL, real_search_pl);
  }
  context->update(params);

  return 0;
}

int HNSWIndex::_get_coarse_search_topk(
    const BaseIndexQueryParam::Pointer &search_param) {
  if (search_param->refiner_param->scale_factor_ != 0) {
    return Index::_get_coarse_search_topk(search_param);
  }

  const auto &hnsw_search_param =
      std::dynamic_pointer_cast<HNSWQueryParam>(search_param);
  return std::max(search_param->topk, hnsw_search_param->ef_search);
}

}  // namespace zvec::core_interface
