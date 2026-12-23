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
#include <memory>
#include <new>
#include <string>
#include <ailego/pattern/defer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/interface/index.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/ivf/ivf_builder.h"
#include "algorithm/ivf/ivf_index_provider.h"
#include "algorithm/ivf/ivf_params.h"
#include "algorithm/ivf/ivf_streamer.h"
#include "utility/chunk_read_storage.h"
#include "utility/ordinal_access_holder.h"
#include "utility/utility_params.h"
#include "buffered_input.h"
#include "holder_builder.h"
#include "staged_index_publish.h"

namespace zvec::core_interface {

int IVFIndex::create_and_init_converter_reformer(
    const QuantizerParam &param, const BaseIndexParam &index_param) {
  ivf_quantizer_.reset();
  // Clustering and centroid selection use the input vectors. Only the
  // inverted lists are encoded, after their centroid assignments are known.
  if (index_param.is_sparse ||
      (param.enable_rotate && param.type != QuantizerType::kPQ) ||
      index_param.data_type != DataType::DT_FP32 ||
      (index_param.metric_type != MetricType::kL2sq &&
       index_param.metric_type != MetricType::kInnerProduct &&
       index_param.metric_type != MetricType::kCosine)) {
    return Index::create_and_init_converter_reformer(param, index_param);
  }
  const char *name = nullptr;
  ailego::Params quantizer_params;
  switch (param.type) {
    case QuantizerType::kPQ:
      return init_pq_quantizer(param, index_param, &ivf_quantizer_);
    case QuantizerType::kNone:
      name = "Fp32Quantizer";
      break;
    case QuantizerType::kFP16:
      name = "Fp16Quantizer";
      break;
    case QuantizerType::kInt8:
      name = "Int8Quantizer";
      break;
    case QuantizerType::kInt4:
      name = "Int4Quantizer";
      break;
    default:
      return Index::create_and_init_converter_reformer(param, index_param);
  }
  proxima_index_meta_.set_quantizer(name, 0, quantizer_params);
  ivf_quantizer_ = core::IndexFactory::CreateQuantizer(name);
  if (!ivf_quantizer_) {
    return core::IndexError_NoExist;
  }
  return ivf_quantizer_->init(proxima_index_meta_, quantizer_params);
}

int IVFIndex::create_and_init_streamer(const BaseIndexParam &param) {
  if (is_sparse_) {
    LOG_ERROR("IVF Index not support sparse vector");
    return core::IndexError_InvalidArgument;
  }

  param_ = dynamic_cast<const IVFIndexParam &>(param);
  param_.nlist = std::max(1, std::min(1024, param_.nlist));
  param_.niters = std::max(1, std::min(1024, param_.niters));

  proxima_index_params_.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT,
                            param_.nlist);
  ailego::Params cluster_params;
  cluster_params.set(core::KMEANS_CLUSTER_MAX_ITERATIONS, param_.niters);
  cluster_params.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, param_.niters);
  // Forward n_iters to the first-level IVF clusterer.
  proxima_index_params_.set(
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
      cluster_params);

  // TODO: add_vector_with_id & fetch_by_id don't rely on this param
  builder_ = core::IndexFactory::CreateBuilder("IVFBuilder");
  streamer_ = core::IndexFactory::CreateStreamer("IVFStreamer");

  if (ailego_unlikely(!builder_)) {
    LOG_ERROR("Failed to create builder");
    return core::IndexError_Runtime;
  }
  if (ailego_unlikely(!streamer_)) {
    LOG_ERROR("Failed to create streamer");
    return core::IndexError_Runtime;
  }
  IndexMeta real_meta;
  if (converter_) {
    real_meta = converter_->meta();
  } else {
    real_meta = proxima_index_meta_;
  }
  if (ailego_unlikely(builder_->init(real_meta, proxima_index_params_,
                                     ivf_quantizer_) != 0)) {
    LOG_ERROR("Failed to init builder");
    return core::IndexError_Runtime;
  }
  if (ailego_unlikely(streamer_->init(real_meta, proxima_index_params_) != 0)) {
    LOG_ERROR("Failed to init streamer");
    return core::IndexError_Runtime;
  }
  // Only the builder owns the training model. Readers load the published one.
  ivf_quantizer_.reset();
  return 0;
}

int IVFIndex::load_streamer(const core::IndexStorage::Pointer &storage) {
  IndexMeta persisted;
  int ret =
      core::IndexHelper::DeserializeFromStorage(storage.get(), &persisted);
  if (ret != 0) return ret;

  // Prepare a read pipeline without disturbing a build that may be retried.
  IVFIndex loaded;
  loaded.streamer_vector_meta_ = input_vector_meta_;
  if (persisted.quantizer_name().empty()) {
    if (proxima_index_meta_.quantizer_name().empty()) {
      // A legacy builder can supply a trained converter and reformer.
      loaded.proxima_index_meta_ = proxima_index_meta_;
      loaded.streamer_vector_meta_ = streamer_vector_meta_;
      loaded.converter_ = converter_;
      loaded.reformer_ = reformer_;
      // Loading a candidate must leave the current decoder unchanged.
      if (is_open_ && reformer_ && storage != storage_) {
        loaded.reformer_ =
            core::IndexFactory::CreateReformer(reformer_->name());
        if (!loaded.reformer_) return core::IndexError_NoExist;
        ret = loaded.reformer_->init(proxima_index_meta_.reformer_params());
        if (ret != 0) return ret;
      }
    } else {
      loaded.proxima_index_meta_.set_meta(param_.data_type, param_.dimension);
      ret = loaded.parse_metric_name(param_);
      if (ret != 0) return ret;
      const QuantizerParam fallback;
      const auto &quantizer =
          param_.quantizer_param ? *param_.quantizer_param : fallback;
      ret = loaded.Index::create_and_init_converter_reformer(quantizer, param_);
      if (ret != 0) return ret;
    }
    if (persisted.data_type() != loaded.proxima_index_meta_.data_type() ||
        persisted.dimension() != loaded.proxima_index_meta_.dimension() ||
        persisted.metric_name() != loaded.proxima_index_meta_.metric_name()) {
      return core::IndexError_Mismatch;
    }
  } else {
    if (persisted.data_type() != input_vector_meta_.data_type() ||
        persisted.dimension() != input_vector_meta_.dimension() ||
        persisted.metric_name() != get_metric_name(param_.metric_type, false)) {
      return core::IndexError_Mismatch;
    }
    loaded.proxima_index_meta_ = persisted;
  }
  ret = loaded.create_and_init_metric(param_);
  if (ret != 0) return ret;
  auto streamer = core::IndexFactory::CreateStreamer("IVFStreamer");
  if (!streamer) return core::IndexError_NoExist;
  ret = streamer->init(persisted, proxima_index_params_);
  if (ret != 0) return ret;
  ret = streamer->open(storage);
  if (ret != 0) return ret;
  if (loaded.reformer_) {
    ret = loaded.reformer_->load(storage);
    if (ret != 0) return ret;
  }
  // Idle contexts retain cloned posting segments and any PQ codebook.
  // Keep them with the reader so close() can release them across threads.
  const auto &quantizer =
      std::static_pointer_cast<core::IVFStreamer>(streamer)->quantizer();
  const bool budgeted_quantizer =
      quantizer &&
      quantizer->memory_policy() == ailego::AllocationBudget::kWorkspace;
  reset_query_contexts(storage->name() == "ChunkReadStorage" ||
                       budgeted_quantizer);
  streamer_ = std::move(streamer);
  proxima_index_meta_ = std::move(loaded.proxima_index_meta_);
  streamer_vector_meta_ = loaded.streamer_vector_meta_;
  converter_ = std::move(loaded.converter_);
  reformer_ = std::move(loaded.reformer_);
  metric_ = std::move(loaded.metric_);
  // A dump already replaced the trained builder before reopening its output.
  if (storage != storage_) builder_.reset();
  return 0;
}

int IVFIndex::open(const std::string &file_path,
                   StorageOptions storage_options) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  ailego::Params storage_params;
  const char *name;
  switch (storage_options.type) {
    case StorageOptions::StorageType::kMMAP:
      name = "MMapFileReadStorage";
      break;
    case StorageOptions::StorageType::kBufferPool: {
      if (!ailego::MemoryLimitPool::get_instance().capacity()) {
        // Without a configured pool keep the existing bypass-only reader.
        name = "BufferReadStorage";
        storage_params.set(core::BUFFER_READ_STORAGE_WARMUP_MODE,
                           core::BUFFER_READ_STORAGE_WARMUP_NONE);
        break;
      }
      name = "ChunkReadStorage";
      // Train/dump and reopen share this reader for immutable IVF postings.
      // Size its cache and execution slots at open against the shared budget.
      storage_params.set(core::CHUNK_READ_STORAGE_ADAPTIVE, true);
      storage_params.set(core::CHUNK_READ_STORAGE_MAX_READ_BYTES,
                         size_t{1UL << 20});
      storage_params.set(core::CHUNK_READ_STORAGE_WORKSPACE_COUNT, size_t{64});
      const size_t shared_budget =
          ailego::MemoryLimitPool::get_instance().capacity();
      size_t prefetch_depth = 12;
      size_t prefetch_bytes =
          std::min<size_t>(768UL << 20, shared_budget / 4 * 3);
      proxima_index_params_.get(core::CHUNK_READ_STORAGE_PREFETCH_DEPTH,
                                &prefetch_depth);
      proxima_index_params_.get(core::CHUNK_READ_STORAGE_PREFETCH_BYTES,
                                &prefetch_bytes);
      storage_params.set(core::CHUNK_READ_STORAGE_PREFETCH_DEPTH,
                         prefetch_depth);
      storage_params.set(core::CHUNK_READ_STORAGE_PREFETCH_BYTES,
                         prefetch_bytes);
      break;
    }
    default:
      return core::IndexError_Unsupported;
  }
  if (is_open_ &&
      (!is_trained_ || buffered_input_ || storage_options.create_new)) {
    return core::IndexError_NoReady;
  }
  std::shared_ptr<std::atomic<bool>> next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }
  auto storage = core::IndexFactory::CreateStorage(name);
  if (!storage) return core::IndexError_NoExist;
  int ret = storage->init(storage_params);
  if (ret != 0) return ret;
  std::string next_path(file_path);
  ret = restore_build_pipeline(param_);
  if (ret != 0) return ret;
  std::shared_ptr<BufferedInput> input;
  const bool target_uses_buffer_pool =
      storage_options.type == StorageOptions::StorageType::kBufferPool;
  bool budget_doc_cache = false;
  if (!storage_options.create_new) {
    ret = storage->open(next_path, false);
    if (ret != 0) {
      LOG_ERROR("Failed to open storage, path: %s, err: %s", file_path.c_str(),
                core::IndexError::What(ret));
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
    ret = load_streamer(storage);
    if (ret != 0) return ret;
    is_trained_ = true;
  } else {
    if (target_uses_buffer_pool &&
        ailego::MemoryLimitPool::get_instance().capacity() != 0) {
      if (!TargetPathExistsForOverwrite(next_path)) {
        input = std::make_shared<BufferedInput>(input_vector_meta_,
                                                next_path + ".input");
      } else {
        budget_doc_cache = true;
      }
    }
    if (!builder_ || is_trained_) {
      // Keep the current reader available until the new build is initialized.
      IVFIndex fresh;
      ret = fresh.init(param_);
      if (ret != 0) return ret;
      reset_query_contexts(false);
      builder_ = std::move(fresh.builder_);
      streamer_ = std::move(fresh.streamer_);
      converter_ = std::move(fresh.converter_);
      reformer_ = std::move(fresh.reformer_);
      metric_ = std::move(fresh.metric_);
      proxima_index_meta_ = std::move(fresh.proxima_index_meta_);
      proxima_index_params_ = std::move(fresh.proxima_index_params_);
      streamer_vector_meta_ = fresh.streamer_vector_meta_;
    }
    build_stage_ = BuildStage::kCollecting;
    is_trained_ = false;
  }
  storage_ = std::move(storage);
  buffered_input_ = std::move(input);
  release_build_input();
  doc_cache_ = DocCache(DocCache::allocator_type{budget_doc_cache});
  file_path_ = std::move(next_path);
  is_read_only_ = storage_options.read_only;
  commit_open_session(std::move(next_session));
  is_open_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFIndex::generate_holder() {
  if (!buffered_input_) {
    return BuildMultiPassHolder(param_.data_type, param_.dimension, doc_cache_,
                                converter_, &holder_,
                                doc_cache_.get_allocator().enabled());
  }
  int ret = buffered_input_->prepare();
  if (ret != 0) return ret;
  core::IndexHolder::Pointer input = buffered_input_;
  if (converter_) {
    ret = core::IndexConverter::TrainAndTransform(converter_, input);
    if (const int status = buffered_input_->status(); status != 0)
      return status;
    if (ret != 0) return ret;
    input = converter_->result();
    if (!input) return core::IndexError_Runtime;
  }
  holder_ = std::move(input);
  return 0;
}

int IVFIndex::add(const VectorData &vector, uint32_t doc_id) try {
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (is_trained_ || build_stage_ != BuildStage::kCollecting) {
    LOG_ERROR("this IVF index is trained or has a pending build");
    return core::IndexError_Runtime;
  }
  if (!std::holds_alternative<DenseVector>(vector.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector.vector);
  if (!dense_vector.data) return core::IndexError_InvalidArgument;
  std::lock_guard<std::mutex> lock(mutex_);
  if (buffered_input_) return buffered_input_->add(doc_id, dense_vector.data);
  return AddToDocCache(doc_cache_, doc_cache_count_, doc_id, dense_vector.data,
                       input_vector_meta_.element_size());
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

bool IVFIndex::allow_deferred_dump_reads() const {
  return !TargetPathExistsForOverwrite(file_path_);
}

int IVFIndex::train() try {
  if (is_trained_) {
    return 0;
  }
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (buffered_input_) buffered_input_->reset_status();
  if (build_stage_ == BuildStage::kCollecting) {
    if (!builder_ || core::IsBufferPoolStorage(storage_)) {
      const int ret = reset_builder();
      if (ret != 0) return ret;
    }
    int ret = generate_holder();
    if (ret != 0) {
      return ret;
    }
    ret = builder_->train(holder_);
    if (const int status = buffered_input_ ? buffered_input_->status() : 0;
        status != 0) {
      // A trainer can accept a partial pass. Rebuild on retry with every row.
      builder_.reset();
      return status;
    }
    if (ret != 0) {
      return ret;
    }
    build_stage_ = BuildStage::kTrained;
  }
  if (build_stage_ == BuildStage::kTrained) {
    int ret = builder_->build(holder_);
    if (const int status = buffered_input_ ? buffered_input_->status() : 0;
        status != 0) {
      builder_.reset();
      build_stage_ = BuildStage::kCollecting;
      return status;
    }
    if (ret != 0) {
      return ret;
    }
    build_stage_ = BuildStage::kBuilt;
  }
  return dump_and_open();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFIndex::reset_builder() {
  auto next_builder = core::IndexFactory::CreateBuilder("IVFBuilder");
  if (!next_builder) {
    return core::IndexError_NoExist;
  }
  const auto &meta = converter_ ? converter_->meta() : proxima_index_meta_;
  turbo::Quantizer::Pointer quantizer;
  if (!meta.quantizer_name().empty()) {
    quantizer = core::IndexFactory::CreateQuantizer(meta.quantizer_name());
    if (!quantizer) return core::IndexError_NoExist;
    int ret = quantizer->configure(meta, meta.quantizer_params());
    if (ret != 0) return ret;
  }
  ailego::Params params = proxima_index_params_;
  if (core::IsBufferPoolStorage(storage_) &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0) {
    params.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    // Training scratch dies before publication. A paged build can still
    // need its files after FileDumper truncates an existing target.
    if (!file_path_.empty())
      params.set(core::CLUSTER_DEFAULT_STORAGE_PATH, file_path_ + ".train");
    params.set(core::PARAM_IVF_BUILDER_PAGED_BUILD,
               !TargetPathExistsForOverwrite(file_path_));
  }
  int ret = next_builder->init(meta, params, quantizer);
  if (ret != 0) {
    return ret;
  }
  builder_ = std::move(next_builder);
  return 0;
}

int IVFIndex::dump_and_open() {
  if (build_stage_ == BuildStage::kBuilt) {
    auto *ivf = dynamic_cast<core::IVFBuilder *>(builder_.get());
    const bool overwrite = ivf && ivf->budgeted_overwrite();
    auto write_contents =
        [&](const core::IndexDumper::Pointer &dumper) -> int {
          int dump_ret = overwrite ? ivf->dump(dumper, &file_path_)
                                   : builder_->dump(dumper);
          if (const int status =
                  buffered_input_ ? buffered_input_->status() : 0;
              status != 0) {
            return status;
          }
          if (dump_ret != 0) {
            return dump_ret;
          }
          // Dump converter state (e.g., rotator for INT8+rotate) to dumper
          if (converter_ && converter_->dump(dumper) != 0) {
            LOG_ERROR("Failed to dump converter, path: %s", file_path_.c_str());
            return core::IndexError_Runtime;
          }
          return 0;
        };
    int ret = overwrite ? WithFileDumper(write_contents)
                        : PublishDumpedIndex(file_path_, write_contents);
    if (ret != 0) {
      core::ReleaseBuilderDeferredDumpCache(builder_.get());
      return ret;
    }

    // The new index is now published on disk. Advance to kDumped and release
    // the build state and build input ownership chain before opening the
    // published output so buffer-pool cache admission sees the freed budget.
    dumped_doc_count_ = static_cast<uint32_t>(builder_->stats().dumped_count());
    build_stage_ = BuildStage::kDumped;
    builder_.reset();
    streamer_.reset();
    converter_.reset();
    holder_.reset();
    buffered_input_.reset();
    release_build_input();
  } else if (build_stage_ != BuildStage::kDumped) {
    return core::IndexError_NoReady;
  }

  AILEGO_DEFER([&]() {
    if (!is_trained_) {
      if (streamer_) streamer_->close();
      storage_->close();
    }
  });
  int ret = storage_->open(file_path_, false);
  if (ret != 0) {
    LOG_ERROR("Failed to open storage, path: %s, err: %s", file_path_.c_str(),
              core::IndexError::What(ret));
    return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
  }
  ret = load_streamer(storage_);
  if (ret != 0) return ret;
  is_trained_ = true;
  dumped_doc_count_.reset();
  return 0;
}

int IVFIndex::_dense_fetch(const uint32_t doc_id,
                           VectorDataBuffer *vector_data_buffer) try {
  if (is_trained_) {
    const auto &streamer = static_cast<const core::IVFStreamer &>(*streamer_);
    const size_t input_size = input_vector_meta_.element_size();
    // Legacy postings can be narrower than the input even without a Turbo
    // quantizer. The provider knows whether original vectors were stored.
    if (streamer.quantizer() ||
        (!reformer_ && streamer.posting_meta().element_size() != input_size)) {
      auto provider = streamer.create_provider();
      if (!provider) return core::IndexError_NoReady;
      core::IndexStorage::MemoryBlock vector;
      int ret = provider->get_vector(doc_id, vector);
      if (ret != 0) return ret;
      DenseVectorBuffer buffer;
      const auto *bytes = static_cast<const char *>(vector.data());
      if (provider->element_size() == input_size) {
        buffer.data.assign(bytes, input_size);
      } else if (provider->data_type() == IndexMeta::DT_FP16 &&
                 input_vector_meta_.data_type() == IndexMeta::DT_FP32 &&
                 provider->dimension() == input_vector_meta_.dimension()) {
        buffer.data.resize(input_size);
        for (size_t i = 0; i < input_vector_meta_.dimension(); ++i) {
          uint16_t half;
          std::memcpy(&half, bytes + i * sizeof(half), sizeof(half));
          const float value = ailego::FloatHelper::ToFP32(half);
          std::memcpy(&buffer.data[i * sizeof(value)], &value, sizeof(value));
        }
      } else {
        return core::IndexError_Mismatch;
      }
      vector_data_buffer->vector_buffer = std::move(buffer);
      return 0;
    }
    return Index::_dense_fetch(doc_id, vector_data_buffer);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    if (build_stage_ == BuildStage::kDumped) {
      return core::IndexError_NoReady;
    }
    if (buffered_input_) {
      DenseVectorBuffer result;
      const int ret = buffered_input_->fetch(doc_id, &result.data);
      if (ret == 0) vector_data_buffer->vector_buffer = std::move(result);
      return ret;
    }
    // A failed merge has no cached input; sparse doc IDs also leave holes.
    if (doc_id >= doc_cache_.size()) {
      return core::IndexError_OutOfRange;
    }
    if (doc_cache_[doc_id].first == kInvalidKey) {
      return core::IndexError_NoExist;
    }
    DenseVectorBuffer dense_vector_buffer;
    const auto &cached = doc_cache_[doc_id].second;
    dense_vector_buffer.data.assign(cached.data(), cached.size());
    vector_data_buffer->vector_buffer = std::move(dense_vector_buffer);
    return 0;
  }
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFIndex::_collect_dense_result(
    const VectorData &query, const core::IndexQueryMeta &query_meta,
    const BaseIndexQueryParam::Pointer &search_param, SearchResult *result,
    core::IndexContext::Pointer &context) {
  // Legacy indexes may have a quantizer descriptor but no Turbo codes.
  const auto &streamer = static_cast<const core::IVFStreamer &>(*streamer_);
  const bool fetch_vector = context->fetch_vector();
  if (!streamer.quantizer() || !fetch_vector) {
    const int ret = Index::_collect_dense_result(query, query_meta,
                                                 search_param, result, context);
    if (ret == 0 && !fetch_vector) {
      result->reverted_vector_list_.clear();
    }
    return ret;
  }
  // Keep the charged hit payload local until every vector has been decoded.
  SearchResult pending;
  int ret = Index::_collect_dense_result(query, query_meta, search_param,
                                         &pending, context);
  if (ret != 0) return ret;
  // topk_to_result already fetched each posting or original feature.
  const auto &entity =
      static_cast<const core::IVFSearcherContext &>(*context).entity();
  const size_t bytes = input_vector_meta_.element_size();
  ailego::BudgetedStringWorkspace vector;
  pending.reverted_vector_list_.reserve(pending.doc_list_.size());
  for (const auto &doc : pending.doc_list_) {
    ret = core::IVFIndexProvider::CopyVector(entity, doc.vector(), bytes,
                                             &vector);
    if (ret != 0) return ret;
    if (vector.value.size() < bytes) return core::IndexError_InvalidFormat;
    pending.reverted_vector_list_.emplace_back(vector.value.data(), bytes);
  }
  *result = std::move(pending);
  return 0;
}

int IVFIndex::_prepare_for_search(
    const VectorData & /*query*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  const auto &ivf_search_param =
      std::dynamic_pointer_cast<IVFQueryParam>(search_param);

  if (!ivf_search_param) {
    LOG_ERROR("Invalid search param type, expected IVFQueryParam");
    return core::IndexError_InvalidArgument;
  }

  if (search_param->group_by_param && search_param->group_by_param->group_by) {
    LOG_ERROR("group_by search is not supported for IVF index");
    return core::IndexError_Unsupported;
  }

  context->reset_threshold();
  context->set_topk(ivf_search_param->topk);
  context->set_fetch_vector(ivf_search_param->fetch_vector);
  if (ivf_search_param->filter && ivf_search_param->filter->is_valid()) {
    context->set_filter(*ivf_search_param->filter);
  } else {
    context->reset_filter();
  }
  if (ivf_search_param->radius > 0.0f) {
    float threshold = ivf_search_param->radius;
    if (metric_ && metric_->support_normalize()) {
      metric_->denormalize(&threshold);
    }
    context->set_threshold(threshold);
  }

  ailego::Params params;
  // Zero explicitly restores scan_ratio instead of retaining a previous query.
  params.set(core::PARAM_IVF_SEARCHER_NPROBE,
             static_cast<uint32_t>(std::max(0, ivf_search_param->nprobe)));
  return context->update(params);
}

int IVFIndex::merge(const std::vector<Index::Pointer> &indexes,
                    const IndexFilter &filter,
                    const MergeOptions &options) try {
  if (indexes.empty()) {
    return 0;
  }
  if (is_trained_ || build_stage_ == BuildStage::kDumped) {
    // Dumping to a loaded or already-published index would overwrite its file
    // or drop its released build converter. Rebuilding requires a separate
    // target index.
    LOG_ERROR(
        "Cannot merge into a trained or published IVF index; use a new target");
    return core::IndexError_Unsupported;
  }
  // A new merge (including a retry) rebuilds from its explicit inputs. Keep any
  // previously built output intact if the replacement merge fails before build
  // completes.
  auto previous_builder = std::move(builder_);
  const auto previous_stage = build_stage_;
  bool committed = false;
  AILEGO_DEFER([&] {
    if (!committed) {
      builder_ = std::move(previous_builder);
      build_stage_ = previous_stage;
    }
  });
  int ret = reset_builder();
  if (ret != 0) {
    return ret;
  }
  build_stage_ = BuildStage::kCollecting;
  int pre_ret = Index::merge(indexes, filter, options);
  if (pre_ret != 0) {
    return pre_ret;
  }
  committed = true;
  previous_builder.reset();
  build_stage_ = BuildStage::kBuilt;
  holder_.reset();
  if (buffered_input_) buffered_input_->reset_status();
  // Index::merge marks the reduce phase complete. IVF is not usable until
  // dump/open finishes; train() may resume that phase if it fails.
  is_trained_ = false;
  return dump_and_open();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}
}  // namespace zvec::core_interface
