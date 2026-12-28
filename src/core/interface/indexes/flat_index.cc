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

#include <memory>
#include <string>
#include <ailego/pattern/defer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/interface/index.h>
#include "algorithm/flat/flat_index_format.h"
#include "algorithm/flat/flat_streamer_context.h"
#include "algorithm/flat/flat_utility.h"

namespace zvec::core_interface {

namespace {

struct FlatSourceScope {
  core::IndexContext::Pointer &context;
  ~FlatSourceScope() {
    if (context) context->reset();
  }
};

//! Read the IndexMeta persisted in the flat linear meta segment without
//! initializing a streamer. Returns non-zero when the storage or segment
//! cannot be read (e.g. the index file does not exist yet).
int ReadPersistedFlatIndexMeta(const std::string &file_path,
                               const StorageOptions &storage_options,
                               core::IndexMeta *out) {
  const char *storage_name = nullptr;
  switch (storage_options.type) {
    case StorageOptions::StorageType::kMMAP:
      storage_name = "MMapFileReadStorage";
      break;
    case StorageOptions::StorageType::kBufferPool:
      storage_name = "BufferStorage";
      break;
    default:
      return core::IndexError_Unsupported;
  }
  auto storage = core::IndexFactory::CreateStorage(storage_name);
  if (!storage || storage->init(ailego::Params{}) != 0 ||
      storage->open(file_path, false) != 0) {
    return core::IndexError_Runtime;
  }
  int ret = core::IndexError_InvalidFormat;
  do {
    auto segment = storage->get(core::FLAT_LINEAR_META_SEG_ID);
    if (!segment || segment->data_size() < sizeof(core::StreamerLinearMeta)) {
      break;
    }
    core::IndexStorage::MemoryBlock data_block;
    if (segment->read(0, data_block, segment->data_size()) !=
        segment->data_size()) {
      break;
    }
    const auto *mt =
        reinterpret_cast<const core::StreamerLinearMeta *>(data_block.data());
    if (mt->header.index_meta_size == 0 ||
        mt->header.index_meta_size + sizeof(*mt) > segment->data_size()) {
      break;
    }
    if (!out->deserialize(mt->index_meta_data(), mt->header.index_meta_size)) {
      break;
    }
    ret = core::IndexError_Success;
  } while (false);
  storage->close();
  return ret;
}

//! Pick the turbo quantizer matching the requested flat configuration, or
//! an empty string when only the legacy converter/metric pipeline can
//! express it. Turbo quantizers cover dense row-major FP32 input without
//! rotation; each quantizer additionally supports a fixed metric set.
std::string SelectTurboQuantizerName(const QuantizerParam &quantizer_param,
                                     const FlatIndexParam &flat_param) {
  if (flat_param.is_sparse || quantizer_param.enable_rotate ||
      flat_param.data_type != DataType::DT_FP32 ||
      flat_param.major_order == IndexMeta::MO_COLUMN) {
    return {};
  }
  const auto metric = flat_param.metric_type;
  const bool l2_or_cosine =
      metric == MetricType::kL2sq || metric == MetricType::kCosine;
  // The turbo raw IP kernels return the negated dot product (distance
  // convention); the fp32/fp16 quantizers surface the caller-facing score
  // through normalize_score(), so InnerProduct rides the turbo path there.
  // The affine int8/int4 quantizers stay L2/Cosine only.
  const bool l2_cosine_or_ip =
      l2_or_cosine || metric == MetricType::kInnerProduct;

  const auto storage_type = flat_param.storage_data_type;
  if (storage_type == DataType::DT_UNDEFINED ||
      storage_type == flat_param.data_type) {
    switch (quantizer_param.type) {
      case QuantizerType::kNone:
        // Raw FP32 records on the turbo Fp32Quantizer (identity transform
        // with SIMD batch distance kernels).
        return l2_cosine_or_ip ? "Fp32Quantizer" : "";
      case QuantizerType::kFP16:
        return l2_cosine_or_ip ? "Fp16Quantizer" : "";
      case QuantizerType::kInt8:
        // Per-record affine int8 + SIMD batch distance kernels.
        return l2_or_cosine ? "Int8Quantizer" : "";
      case QuantizerType::kInt4:
        return l2_or_cosine ? "Int4Quantizer" : "";
      default:
        // Uniform/RaBitQ/PQ style quantizers stay on the legacy pipeline.
        return {};
    }
  }
  if (storage_type == DataType::DT_FP16 &&
      quantizer_param.type == QuantizerType::kNone) {
    return l2_cosine_or_ip ? "Fp16Quantizer" : "";
  }
  return {};
}

ailego::Params MakeTurboQuantizerParams(const QuantizerParam &quantizer_param,
                                        const FlatIndexParam &flat_param) {
  ailego::Params params;
  if (quantizer_param.type == QuantizerType::kNone &&
      flat_param.storage_data_type != DataType::DT_UNDEFINED &&
      flat_param.storage_data_type != flat_param.data_type) {
    params.set(turbo::QUANTIZER_STORAGE_DATA_TYPE,
               static_cast<int32_t>(flat_param.storage_data_type));
  }
  return params;
}

}  // namespace

int FlatIndex::bind_vector_source(const core::VectorSource &source,
                                  core::IndexContext::Pointer &context) {
  if (!param_.use_external_vector) return core::IndexError_Unsupported;
  auto *ctx = dynamic_cast<core::FlatStreamerContext<32> *>(context.get());
  auto *streamer = dynamic_cast<core::FlatStreamer<32> *>(streamer_.get());
  if (!ctx || !streamer) return core::IndexError_Cast;
  if (ctx->magic() != streamer->magic()) ctx->reset(streamer);
  ctx->set_vector_source(&source);
  return 0;
}

int FlatIndex::add_with_source(const VectorData &vector, uint32_t doc_id,
                               const core::VectorSource &source) {
  if (!is_open_) return core::IndexError_NoReady;
  if (is_read_only_) return core::IndexError_Runtime;
  const auto *dense = std::get_if<DenseVector>(&vector.vector);
  if (!dense || !dense->data) return core::IndexError_InvalidArgument;
  auto &context = acquire_context();
  if (!context) return core::IndexError_Runtime;
  FlatSourceScope scope{context};
  int ret = bind_vector_source(source, context);
  if (ret != 0) return ret;
  // External Flat stores only IDs. Its raw FP32 layout needs no conversion.
  return streamer_->add_with_id_impl(doc_id, dense->data, input_vector_meta_,
                                     context);
}

int FlatIndex::search_with_source(
    const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
    const core::VectorSource &source, SearchResult *result) {
  if (!is_open_) return core::IndexError_NoReady;
  if (!search_param || !result) return core::IndexError_InvalidArgument;
  *result = SearchResult{};
  auto &context = acquire_context();
  if (!context) return core::IndexError_Runtime;
  FlatSourceScope scope{context};
  int ret = bind_vector_source(source, context);
  return ret == 0 ? Index::search(query, search_param, result) : ret;
}

int FlatIndex::open(const std::string &file_path,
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
  if (const int flush_ret = flush_if_reopening_same_file(file_path);
      flush_ret != 0) {
    return flush_ret;
  }
  std::shared_ptr<std::atomic<bool>> next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }

  // Copy all allocating metadata before moving storage_ or any live handle so
  // an allocation failure leaves the active reader completely intact.
  ailego::Params saved_proxima_params(proxima_index_params_);
  core::IndexMeta saved_proxima_meta(proxima_index_meta_);
  const FlatIndexParam configured(param_);

  // Isolate candidate pipeline objects when reopening a live reader so any
  // failure in quantizer/streamer/storage/reformer setup leaves the existing
  // reader and open session intact.
  auto saved_storage = std::move(storage_);
  auto saved_streamer = streamer_;
  auto saved_reformer = reformer_;
  auto saved_converter = converter_;
  auto saved_metric = metric_;
  auto saved_turbo_quantizer = turbo_quantizer_;
  auto saved_input_meta = input_vector_meta_;
  auto saved_streamer_meta = streamer_vector_meta_;
  const bool saved_pending_quantizer_training = pending_quantizer_training_;
  const size_t saved_context_index = context_index_;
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
    is_open_ = saved_is_open;
    is_read_only_ = saved_is_read_only;
    is_trained_ = saved_is_trained;
  });

  if (saved_is_open) {
    is_open_ = false;
    int ret = reset_build_pipeline(configured);
    if (ret != 0) {
      return ret;
    }
  }
  // Restore the persisted encoding while keeping the configured structural
  // meta for the streamer's open-time compatibility checks.
  if (turbo_quantizer_ != nullptr) {
    core::IndexMeta persisted_meta;
    const bool has_persisted_meta =
        !storage_options.create_new &&
        ReadPersistedFlatIndexMeta(file_path, storage_options,
                                   &persisted_meta) == 0;
    if (has_persisted_meta && persisted_meta.quantizer_name().empty()) {
      LOG_INFO(
          "Persisted flat index %s uses a legacy layout, falling back to the "
          "converter pipeline",
          file_path.c_str());
      int ret = fallback_to_legacy_pipeline();
      if (ret != 0) {
        return ret;
      }
    } else {
      const std::string quantizer_name = proxima_index_meta_.quantizer_name();
      ailego::Params quantizer_params = MakeTurboQuantizerParams(
          param_.quantizer_param ? *param_.quantizer_param : QuantizerParam{},
          param_);
      if (has_persisted_meta &&
          persisted_meta.quantizer_name() == quantizer_name) {
        // Keep the persisted encoding for queries and subsequent inserts.
        // New files use configured parameters, even if this object previously
        // opened an older file with a different storage precision.
        quantizer_params = persisted_meta.quantizer_params();
      }
      int ret =
          create_and_init_turbo_quantizer(quantizer_name, quantizer_params);
      if (ret != 0) {
        return ret;
      }
      ret = create_and_init_streamer(param_);
      if (ret != 0) {
        return ret;
      }
    }
  }
  int ret = Index::open_with_session(file_path, storage_options,
                                     std::move(next_session));
  if (ret != 0) {
    return ret;
  }
  committed = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int FlatIndex::fallback_to_legacy_pipeline() {
  turbo_quantizer_.reset();
  streamer_.reset();

  // Redo the Index::init() setup down the legacy branch.
  proxima_index_meta_.clear();
  proxima_index_meta_.set_meta(param_.data_type, param_.dimension);
  proxima_index_meta_.set_meta_type(is_sparse_
                                        ? core::IndexMeta::MetaType::MT_SPARSE
                                        : core::IndexMeta::MetaType::MT_DENSE);
  input_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                              proxima_index_meta_.dimension());
  input_vector_meta_.set_meta_type(proxima_index_meta_.meta_type());
  streamer_vector_meta_ = input_vector_meta_;

  if (parse_metric_name(param_) != 0) {
    LOG_ERROR("Failed to parse metric name");
    return core::IndexError_Runtime;
  }
  const auto quantizer_param = param_.quantizer_param
                                   ? param_.quantizer_param
                                   : std::make_shared<QuantizerParam>();
  if (create_and_init_legacy_converter_reformer(*quantizer_param, param_) !=
      0) {
    LOG_ERROR("Failed to create and init legacy converter");
    return core::IndexError_Runtime;
  }
  if (create_and_init_metric(param_) != 0) {
    LOG_ERROR("Failed to create and init metric");
    return core::IndexError_Runtime;
  }
  if (create_and_init_streamer(param_) != 0) {
    LOG_ERROR("Failed to create and init streamer");
    return core::IndexError_Runtime;
  }
  return core::IndexError_Success;
}

int FlatIndex::create_and_init_converter_reformer(
    const QuantizerParam &quantizer_param, const BaseIndexParam &index_param) {
  const auto &flat_param = dynamic_cast<const FlatIndexParam &>(index_param);
  if (flat_param.use_external_vector &&
      (flat_param.is_sparse || flat_param.data_type != DataType::DT_FP32 ||
       flat_param.dimension <= 0 || flat_param.dimension > MAX_DIMENSION ||
       (flat_param.metric_type != MetricType::kL2sq &&
        flat_param.metric_type != MetricType::kInnerProduct) ||
       flat_param.major_order == IndexMeta::MO_COLUMN ||
       flat_param.use_contiguous_memory || quantizer_param.enable_rotate ||
       quantizer_param.type != QuantizerType::kNone ||
       flat_param.preprocess_param.type != PreprocessorType::kNone ||
       (flat_param.storage_data_type != DataType::DT_UNDEFINED &&
        flat_param.storage_data_type != DataType::DT_FP32))) {
    LOG_ERROR("External Flat requires raw row-major FP32 L2/IP vectors");
    return core::IndexError_Unsupported;
  }

  // Prefer the turbo quantizer path (quantized records + SIMD batch distance
  // kernels funneled through the streamer entity) whenever a turbo quantizer
  // can express the configuration; only the remaining combinations fall
  // through to the legacy converter/metric pipeline.
  const std::string quantizer_name =
      SelectTurboQuantizerName(quantizer_param, flat_param);
  if (!quantizer_name.empty()) {
    return create_and_init_turbo_quantizer(
        quantizer_name, MakeTurboQuantizerParams(quantizer_param, flat_param));
  }
  return create_and_init_legacy_converter_reformer(quantizer_param,
                                                   index_param);
}

int FlatIndex::create_and_init_turbo_quantizer(const std::string &name,
                                               const ailego::Params &params) {
  auto quantizer = core::IndexFactory::CreateQuantizer(name);
  if (!quantizer) {
    LOG_ERROR("Failed to create turbo %s", name.c_str());
    return core::IndexError_Runtime;
  }
  auto meta = proxima_index_meta_;
  meta.set_quantizer(name, 0, params);
  if (quantizer->init(meta, params) != 0) {
    LOG_ERROR("Failed to init turbo %s", name.c_str());
    return core::IndexError_Runtime;
  }
  // The quantizer and persisted segment describe the same encoding options.
  turbo_quantizer_ = std::move(quantizer);
  proxima_index_meta_ = turbo_quantizer_->meta();
  streamer_vector_meta_.set_meta(proxima_index_meta_.data_type(),
                                 proxima_index_meta_.dimension());
  streamer_vector_meta_.set_extra_meta_size(
      proxima_index_meta_.extra_meta_size());
  return core::IndexError_Success;
}

int FlatIndex::create_and_init_legacy_converter_reformer(
    const QuantizerParam &quantizer_param, const BaseIndexParam &index_param) {
  const auto &flat_param = dynamic_cast<const FlatIndexParam &>(index_param);
  const auto storage_type = flat_param.storage_data_type;
  if (storage_type == DataType::DT_UNDEFINED ||
      storage_type == flat_param.data_type) {
    return Index::create_and_init_converter_reformer(quantizer_param,
                                                     index_param);
  }

  if (flat_param.is_sparse || flat_param.data_type != DataType::DT_FP32 ||
      quantizer_param.type != QuantizerType::kNone) {
    LOG_ERROR(
        "Flat storage_data_type requires dense FP32 input without another "
        "quantizer");
    return core::IndexError_Unsupported;
  }

  if (storage_type == DataType::DT_FP16) {
    if (flat_param.metric_type == MetricType::kCosine) {
      return init_converter_reformer("CosineRawFp16Converter");
    }
    return init_converter_reformer("HalfFloatConverter");
  }

  if (storage_type == DataType::DT_UINT8 &&
      flat_param.metric_type == MetricType::kL2sq) {
    return init_converter_reformer("RawUint8Converter");
  }

  LOG_ERROR("Unsupported Flat storage data type %d for metric %d",
            static_cast<int>(storage_type),
            static_cast<int>(flat_param.metric_type));
  return core::IndexError_Unsupported;
}

int FlatIndex::create_and_init_streamer(const BaseIndexParam &param) {
  param_ = dynamic_cast<const FlatIndexParam &>(param);

  proxima_index_params_.set(core::PARAM_FLAT_COLUMN_MAJOR_ORDER,
                            param_.major_order == IndexMeta::MO_COLUMN);
  proxima_index_params_.set(core::PARAM_FLAT_USE_ID_MAP, param_.use_id_map);
  proxima_index_params_.set(core::PARAM_FLAT_USE_EXTERNAL_VECTOR,
                            param_.use_external_vector);
  proxima_index_params_.set(core::PARAM_FLAT_USE_CONTIGUOUS_MEMORY,
                            param_.use_contiguous_memory);
  if (is_sparse_) {
    streamer_ = core::IndexFactory::CreateStreamer("FlatSparseStreamer");
  } else {
    streamer_ = core::IndexFactory::CreateStreamer("FlatStreamer");
  }

  if (ailego_unlikely(!streamer_)) {
    LOG_ERROR("Failed to create streamer");
    return core::IndexError_Runtime;
  }
  if (turbo_quantizer_ != nullptr && !is_sparse_) {
    if (ailego_unlikely(streamer_->init(proxima_index_meta_,
                                        proxima_index_params_,
                                        turbo_quantizer_) != 0)) {
      LOG_ERROR("Failed to init streamer with turbo quantizer");
      return core::IndexError_Runtime;
    }
    return 0;
  }
  if (ailego_unlikely(
          streamer_->init(proxima_index_meta_, proxima_index_params_) != 0)) {
    LOG_ERROR("Failed to init streamer");
    return core::IndexError_Runtime;
  }
  return 0;
}

int FlatIndex::_validate_search_param(
    const BaseIndexQueryParam::Pointer &search_param) const {
  auto flat_search_param =
      std::dynamic_pointer_cast<FlatQueryParam>(search_param);
  if (ailego_unlikely(!flat_search_param)) {
    LOG_ERROR("Invalid search param type, expected FlatQueryParam");
    return core::IndexError_InvalidArgument;
  }
  if (param_.use_external_vector &&
      (flat_search_param->group_by_param || search_param->refiner_param)) {
    return core::IndexError_Unsupported;
  }
  return 0;
}

int FlatIndex::_prepare_for_search(
    const VectorData & /*vector_data*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  if (const int ret = _validate_search_param(search_param); ret != 0) {
    return ret;
  }
  auto flat_search_param =
      std::static_pointer_cast<FlatQueryParam>(search_param);

  context->set_topk(flat_search_param->topk);
  context->set_fetch_vector(flat_search_param->fetch_vector);
  if (flat_search_param->filter && flat_search_param->filter->is_valid()) {
    context->set_filter(*flat_search_param->filter);
  } else {
    context->reset_filter();
  }
  if (flat_search_param->radius > 0.0f) {
    context->set_threshold(flat_search_param->radius);
  } else {
    context->reset_threshold();
  }
  _set_group_by_on_context(search_param, context);

  return 0;
}

}  // namespace zvec::core_interface
