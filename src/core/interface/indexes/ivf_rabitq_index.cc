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
#include <mutex>
#include <new>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/interface/index.h>
#include "algorithm/hnsw_rabitq/rabitq_params.h"
#include "zvec/ailego/io/file.h"
#include "zvec/core/framework/index_error.h"
#include "buffered_input.h"
#include "holder_builder.h"
#include "staged_index_publish.h"

#if RABITQ_SUPPORTED
#include "algorithm/hnsw_rabitq/hnsw_rabitq_params.h"
#include "algorithm/ivf/ivf_params.h"
#include "algorithm/ivf_rabitq/ivf_rabitq_params.h"
#include "algorithm/ivf_rabitq/ivf_rabitq_streamer.h"
#include "utility/document_slot_mapping.h"
#endif

namespace zvec::core_interface {

uint32_t IVFRabitqIndex::get_slot_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!is_open_) return 0;
  if (is_trained_ || dumped_counts_ || buffered_input_)
    return Index::get_slot_count();
  return doc_cache_.size();
}

uint32_t IVFRabitqIndex::get_vector_count() const {
  if (!is_open_) return 0;
  if (is_trained_ || dumped_counts_ || buffered_input_)
    return Index::get_vector_count();
  return doc_cache_count_.load(std::memory_order_acquire);
}

int IVFRabitqIndex::create_and_init_streamer(const BaseIndexParam &param) {
#if !RABITQ_SUPPORTED
  (void)param;
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  param_ = dynamic_cast<const IVFRabitqIndexParam &>(param);

  if (is_sparse_) {
    LOG_ERROR("Sparse index is not supported for IVF RaBitQ");
    return core::IndexError_Runtime;
  }

  if (param_.nlist <= 0) {
    LOG_ERROR("nlist must be greater than 0, got %d", param_.nlist);
    return core::IndexError_InvalidArgument;
  }
  if (param_.sample_count < 0) {
    LOG_ERROR("sample_count must be greater than or equal to 0, got %d",
              param_.sample_count);
    return core::IndexError_InvalidArgument;
  }

  if (param.dimension < core::kMinRabitqDimSize ||
      param.dimension > core::kMaxRabitqDimSize) {
    LOG_ERROR("Unsupported dimension: %d, must be in [%d, %d]", param.dimension,
              core::kMinRabitqDimSize, core::kMaxRabitqDimSize);
    return core::IndexError_Unsupported;
  }

  proxima_index_params_.set(core::PARAM_IVF_SEARCHER_DOCUMENT_IDS, true);
  proxima_index_params_.set(core::PARAM_IVF_RABITQ_NLIST, param_.nlist);
  proxima_index_params_.set(core::PARAM_RABITQ_TOTAL_BITS, param_.total_bits);
  proxima_index_params_.set(core::PARAM_RABITQ_SAMPLE_COUNT,
                            param_.sample_count);
  // Pass original dimension so builder can ignore extra dim from converter
  proxima_index_params_.set(core::PARAM_RABITQ_GENERAL_DIMENSION,
                            input_vector_meta_.dimension());

  // Create builder (for train/build/dump)
  builder_ = core::IndexFactory::CreateBuilder("IvfRabitqBuilder");
  if (ailego_unlikely(!builder_)) {
    LOG_ERROR("Failed to create IvfRabitqBuilder");
    return core::IndexError_Runtime;
  }
  if (ailego_unlikely(
          builder_->init(proxima_index_meta_, proxima_index_params_) != 0)) {
    LOG_ERROR("Failed to init IvfRabitqBuilder");
    return core::IndexError_Runtime;
  }

  // Create streamer (for search)
  auto streamer = std::make_shared<core::IvfRabitqStreamer>();
  streamer_ = streamer;
  if (ailego_unlikely(!streamer_)) {
    LOG_ERROR("Failed to create IvfRabitqStreamer");
    return core::IndexError_Runtime;
  }
  if (ailego_unlikely(
          streamer_->init(proxima_index_meta_, proxima_index_params_) != 0)) {
    LOG_ERROR("Failed to init IvfRabitqStreamer");
    return core::IndexError_Runtime;
  }
  return 0;
#endif  // RABITQ_SUPPORTED
}

int IVFRabitqIndex::open(const std::string &file_path,
                         StorageOptions storage_options) try {
#if !RABITQ_SUPPORTED
  (void)file_path;
  (void)storage_options;
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (is_open_ &&
      (!is_trained_ || buffered_input_ || storage_options.create_new)) {
    return core::IndexError_NoReady;
  }
  std::shared_ptr<std::atomic<bool> > next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }
  if (const int ret = restore_build_pipeline(param_); ret != 0) return ret;
  if (storage_options.create_new && !builder_) {
    const IVFRabitqIndexParam configured(param_);
    const int ret = reset_build_pipeline(configured);
    if (ret != 0) return ret;
  }
  const bool buffered =
      storage_options.type == StorageOptions::StorageType::kBufferPool &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  // The dedicated reader holds contiguous posting spans. Storage mode
  // selects the build input; keep the existing mapped output reader.
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  if (!storage) return core::IndexError_NoExist;
  int ret = storage->init(ailego::Params{});
  if (ret != 0) return ret;

  std::string next_path(file_path);
  std::shared_ptr<core::IvfRabitqStreamer> next_streamer;
  std::shared_ptr<BufferedInput> input;
  if (!storage_options.create_new) {
    ret = storage->open(next_path, false);
    if (ret != 0) return ret;
    ret = open_empty_builder(storage);
    if (ret == core::IndexError_NoExist) {
      next_streamer = std::make_shared<core::IvfRabitqStreamer>();
      ret = next_streamer->init(proxima_index_meta_, proxima_index_params_);
      if (ret != 0) return ret;
      ret = next_streamer->open(storage);
      if (ret != 0) {
        next_streamer->close();
        return ret;
      }
      empty_builder_.reset();
    } else if (ret != 0) {
      return ret;
    }
  } else {
    if (buffered) {
      input = std::make_shared<BufferedInput>(input_vector_meta_,
                                              next_path + ".input");
    }
  }
  if (!storage_options.create_new) {
    if (next_streamer) streamer_ = std::move(next_streamer);
    is_trained_ = true;
  } else {
    build_stage_ = BuildStage::kCollecting;
    empty_builder_.reset();
    is_trained_ = false;
  }
  uses_external_keys_ = !storage_options.create_new &&
                        storage->has(core::kLegacyExternalKeySlots);
  storage_ = std::move(storage);
  release_build_input();
  buffered_input_ = std::move(input);
  file_path_ = std::move(next_path);
  is_read_only_ = storage_options.read_only;
  commit_open_session(std::move(next_session));
  is_open_ = true;
  return 0;
#endif  // RABITQ_SUPPORTED
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFRabitqIndex::generate_holder() {
#if !RABITQ_SUPPORTED
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  if (!buffered_input_) {
    return BuildMultiPassHolder(param_.data_type, param_.dimension, doc_cache_,
                                converter_, &holder_);
  }
  int ret = buffered_input_->prepare();
  if (ret != 0) return ret;
  core::IndexHolder::Pointer input = buffered_input_;
  if (converter_ && input->count() != 0) {
    ret = core::IndexConverter::TrainAndTransform(converter_, input);
    if (const int status = buffered_input_->status(); status != 0)
      return status;
    if (ret != 0) return ret;
    input = converter_->result();
    if (!input) return core::IndexError_Runtime;
    input->set_slot_count(buffered_input_->slot_count());
  }
  holder_ = std::move(input);
  return 0;
#endif  // RABITQ_SUPPORTED
}

int IVFRabitqIndex::add(const VectorData &vector, uint32_t doc_id) try {
#if !RABITQ_SUPPORTED
  (void)vector;
  (void)doc_id;
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (is_trained_ || build_stage_ != BuildStage::kCollecting) {
    LOG_ERROR("this IVF RaBitQ index is trained or has a pending build");
    return core::IndexError_Runtime;
  }
  const auto *dense = std::get_if<DenseVector>(&vector.vector);
  const bool is_null = std::holds_alternative<NullVector>(vector.vector);
  if (!is_null && (!dense || !dense->data))
    return core::IndexError_InvalidArgument;
  const void *data = dense ? dense->data : nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  if (buffered_input_) return buffered_input_->add(doc_id, data);
  return AddToDocCache(doc_cache_, doc_cache_count_, doc_id, data,
                       input_vector_meta_.element_size());
#endif  // RABITQ_SUPPORTED
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFRabitqIndex::reset_builder() {
  auto builder = core::IndexFactory::CreateBuilder("IvfRabitqBuilder");
  if (!builder) return core::IndexError_NoExist;
  const int ret = builder->init(proxima_index_meta_, proxima_index_params_);
  if (ret != 0) return ret;
  builder_ = std::move(builder);
  return 0;
}

int IVFRabitqIndex::train() try {
#if !RABITQ_SUPPORTED
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  if (is_trained_) return 0;
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (buffered_input_) buffered_input_->reset_status();
  if (build_stage_ == BuildStage::kCollecting) {
    if (!builder_) {
      const int ret = reset_builder();
      if (ret != 0) return ret;
    }
    int ret = generate_holder();
    if (ret != 0) return ret;
    if (holder_->count() == 0 && holder_->slot_count() != 0)
      return persist_empty_builder(holder_->slot_count());
    ret = builder_->train(holder_);
    if (const int status = buffered_input_ ? buffered_input_->status() : 0;
        status != 0) {
      builder_.reset();
      return status;
    }
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kTrained;
  }

  if (build_stage_ == BuildStage::kTrained) {
    const int ret = builder_->build(holder_);
    if (const int status = buffered_input_ ? buffered_input_->status() : 0;
        status != 0) {
      builder_.reset();
      build_stage_ = BuildStage::kCollecting;
      return status;
    }
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kBuilt;
    // The builder owns the packed output once build completes. Keep the
    // input count and lifecycle until the file is published or abandoned.
    holder_.reset();
    converter_.reset();
  }

  if (build_stage_ == BuildStage::kBuilt) {
    int ret = PublishDumpedIndex(file_path_,
                                 [&](const core::IndexDumper::Pointer &dumper) {
                                   return builder_->dump(dumper);
                                 });
    if (ret != 0) return ret;
    dumped_counts_ =
        DumpedCounts{static_cast<uint32_t>(builder_->slot_count()),
                     static_cast<uint32_t>(builder_->stats().dumped_count())};
    builder_.reset();
    buffered_input_.reset();
    release_build_input();
    build_stage_ = BuildStage::kDumped;
  }

  if (!streamer_) return core::IndexError_NoReady;
  int ret = storage_->open(file_path_, false);
  if (ret != 0) return ret;
  ret = streamer_->open(storage_);
  if (ret != 0) {
    streamer_->close();
    storage_->close();
    return ret;
  }
  is_trained_ = true;
  dumped_counts_.reset();
  return 0;
#endif  // RABITQ_SUPPORTED
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFRabitqIndex::merge(const std::vector<Index::Pointer> &indexes,
                          const IndexFilter &filter,
                          const MergeOptions &options) try {
#if !RABITQ_SUPPORTED
  (void)indexes;
  (void)filter;
  (void)options;
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  if (indexes.empty()) return 0;
  if (is_trained_ || build_stage_ == BuildStage::kDumped)
    return core::IndexError_Unsupported;
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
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
  if (ret != 0) return ret;
  build_stage_ = BuildStage::kCollecting;
  ret = Index::merge(indexes, filter, options);
  if (ret != 0) return ret;
  committed = true;
  previous_builder.reset();
  if (empty_builder_) return 0;
  is_trained_ = false;
  build_stage_ = BuildStage::kBuilt;
  holder_.reset();
  return train();
#endif  // RABITQ_SUPPORTED
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int IVFRabitqIndex::_dense_fetch(const uint32_t doc_id,
                                 VectorDataBuffer *vector_data_buffer) {
  (void)doc_id;
  (void)vector_data_buffer;
  LOG_ERROR("Fetch is not supported for IVF RaBitQ index");
  return core::IndexError_Unsupported;
}

int IVFRabitqIndex::_prepare_for_search(
    const VectorData & /*vector_data*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
#if !RABITQ_SUPPORTED
  (void)search_param;
  (void)context;
  LOG_ERROR("%s", core::kRabitqUnsupportedPlatform);
  return core::IndexError_Unsupported;
#else
  const auto &ivf_rabitq_param =
      std::dynamic_pointer_cast<IVFRabitqQueryParam>(search_param);

  if (!ivf_rabitq_param) {
    LOG_ERROR("Invalid search param type, expected IVFRabitqQueryParam");
    return core::IndexError_InvalidArgument;
  }
  if (ivf_rabitq_param->nprobe == 0) {
    LOG_ERROR("nprobe must be greater than 0");
    return core::IndexError_InvalidArgument;
  }
  if (empty_builder_) return 0;
  _set_group_by_on_context(search_param, context);
  context->set_topk(search_param->topk);
  context->set_fetch_vector(false);
  if (search_param->filter) {
    context->set_filter(*search_param->filter);
  }
  if (search_param->radius > 0.0f) {
    context->set_threshold(search_param->radius);
  }
  ailego::Params params;
  params.set(core::PARAM_IVF_RABITQ_NPROBE, ivf_rabitq_param->nprobe);
  return context->update(params);
#endif  // RABITQ_SUPPORTED
}

}  // namespace zvec::core_interface
