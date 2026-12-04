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
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/interface/index.h>
#if DISKANN_SUPPORTED
#include "algorithm/diskann/diskann_builder.h"
#include "algorithm/diskann/diskann_params.h"
#include "utility/utility_params.h"
#include "buffered_input.h"
#include "holder_builder.h"
#endif

namespace zvec::core_interface {

#if !DISKANN_SUPPORTED

int DiskAnnIndex::create_and_init_streamer(const BaseIndexParam &param) {
  (void)param;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::open(const std::string &file_path,
                       StorageOptions storage_options) {
  (void)file_path;
  (void)storage_options;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::generate_holder() {
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::add(const VectorData &vector, uint32_t doc_id) {
  (void)vector;
  (void)doc_id;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::train() {
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::_dense_fetch(const uint32_t doc_id,
                               VectorDataBuffer *vector_data_buffer) {
  (void)doc_id;
  (void)vector_data_buffer;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::_prepare_for_search(
    const VectorData &query, const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  (void)query;
  (void)search_param;
  (void)context;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

int DiskAnnIndex::merge(const std::vector<Index::Pointer> &indexes,
                        const IndexFilter &filter,
                        const MergeOptions &options) {
  (void)indexes;
  (void)filter;
  (void)options;
  LOG_ERROR("DiskAnn is not supported on this platform");
  return core::IndexError_Unsupported;
}

#else

int DiskAnnIndex::create_and_init_streamer(const BaseIndexParam &param) {
  if (is_sparse_) {
    LOG_ERROR("Failed to create streamer. Sparse is not Supported.");
    return core::IndexError_Unsupported;
  }

  param_ = dynamic_cast<const DiskAnnIndexParam &>(param);
  param_.max_degree = std::min(100, param_.max_degree);
  param_.list_size = std::min(100, param_.list_size);
  param_.pq_chunk_num = std::min(1024, param_.pq_chunk_num);
  proxima_index_params_.set(core::PARAM_DISKANN_BUILDER_MAX_DEGREE,
                            param_.max_degree);
  proxima_index_params_.set(core::PARAM_DISKANN_BUILDER_LIST_SIZE,
                            param_.list_size);
  proxima_index_params_.set(core::PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM,
                            param_.pq_chunk_num);
#if RABITQ_SUPPORTED
  if (param_.quantizer_param &&
      param_.quantizer_param->type == QuantizerType::kRabitq) {
    if (param_.data_type != DataType::DT_FP32 ||
        param_.quantizer_param->enable_rotate ||
        (param_.metric_type != MetricType::kL2sq &&
         param_.metric_type != MetricType::kInnerProduct &&
         param_.metric_type != MetricType::kCosine))
      return core::IndexError_Unsupported;
    const auto *settings = dynamic_cast<const RabitqQuantizerParam *>(
        param_.quantizer_param.get());
    proxima_index_params_.set(core::PARAM_DISKANN_BUILDER_QUANTIZER_CLASS,
                              "RabitqQuantizer");
    proxima_index_params_.set(
        core::PARAM_DISKANN_BUILDER_QUANTIZER_PARAMS,
        (settings ? *settings : RabitqQuantizerParam{}).to_params());
  }
#endif
  builder_ = core::IndexFactory::CreateBuilder("DiskAnnBuilder");
  streamer_ = core::IndexFactory::CreateStreamer("DiskAnnStreamer");

  if (ailego_unlikely(!builder_ || !streamer_)) {
    LOG_ERROR(
        "Failed to create DiskAnnBuilder/DiskAnnStreamer: DiskAnn factory "
        "entries are not registered. This usually means the DiskAnn shared "
        "module could not be located next to the hosting binary.");
    return core::IndexError_Runtime;
  }

  IndexMeta real_meta;
  if (converter_) {
    real_meta = converter_->meta();
  } else {
    real_meta = proxima_index_meta_;
  }

  const int builder_ret = builder_->init(real_meta, proxima_index_params_);
  const int streamer_ret = streamer_->init(real_meta, proxima_index_params_);
  if (ailego_unlikely(builder_ret != 0 || streamer_ret != 0)) {
    LOG_ERROR(
        "Failed to init builder or streamer, builder_ret: %d, "
        "streamer_ret: %d",
        builder_ret, streamer_ret);
    return core::IndexError_Runtime;
  }

  return 0;
}

int DiskAnnIndex::open(const std::string &file_path,
                       StorageOptions storage_options) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
#if !RABITQ_SUPPORTED
  if (storage_options.create_new && param_.quantizer_param &&
      param_.quantizer_param->type == QuantizerType::kRabitq) {
    return core::IndexError_Unsupported;
  }
#endif
  if (is_open_) return core::IndexError_NoReady;
  if (const int ret = restore_merge_source(param_); ret != 0) return ret;
  if (storage_ && streamer_) {
    const auto &meta = converter_ ? converter_->meta() : proxima_index_meta_;
    // A completed build releases its converter. A new database needs the
    // original input conversion and fresh builder/streamer state again.
    const int ret = storage_options.create_new
                        ? reset_build_pipeline(param_)
                        : streamer_->init(meta, proxima_index_params_);
    if (ret != 0) return ret;
  }
  core::IndexStorage::Pointer storage;
  ailego::Params storage_params;
  file_path_ = file_path;
  is_read_only_ = storage_options.read_only;
  switch (storage_options.type) {
    case StorageOptions::StorageType::kMMAP: {
      storage_params.set(core::FILE_READ_STORAGE_PROCESS_RSS_SCRATCH, true);
      storage = core::IndexFactory::CreateStorage("FileReadStorage");
      if (storage == nullptr) {
        LOG_ERROR("Failed to create FileReadStorage");
        return core::IndexError_Runtime;
      }
      int ret = storage->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init FileReadStorage, path: %s, err: %s",
                  file_path_.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    case StorageOptions::StorageType::kBufferPool: {
      storage_params.set(core::BUFFER_READ_STORAGE_WARMUP_MODE,
                         core::BUFFER_READ_STORAGE_WARMUP_AUTO);
      storage_params.set(core::BUFFER_READ_STORAGE_PROCESS_RSS_SCRATCH, true);
      storage = core::IndexFactory::CreateStorage("BufferReadStorage");
      if (storage == nullptr) {
        LOG_ERROR("Failed to create BufferReadStorage");
        return core::IndexError_Runtime;
      }
      int ret = storage->init(storage_params);
      if (ret != 0) {
        LOG_ERROR("Failed to init BufferReadStorage, path: %s, err: %s",
                  file_path_.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    default: {
      LOG_ERROR("Unsupported storage type");
      return core::IndexError_Unsupported;
    }
  }

  if (!storage_options.create_new) {
    int ret = storage->open(file_path_, false);
    if (ret != 0) {
      LOG_ERROR("Failed to open storage, path: %s, err: %s", file_path_.c_str(),
                core::IndexError::What(ret));
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
    if (!streamer_) return core::IndexError_Runtime;
    ret = streamer_->open(storage);
    if (ret != 0) {
      LOG_ERROR("Failed to open streamer, path: %s", file_path_.c_str());
      if (ret == core::IndexError_Unsupported ||
          ret == core::IndexError_Mismatch)
        return ret;
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
  }
  std::shared_ptr<BufferedInput> input;
  if (storage_options.create_new &&
      storage_options.type == StorageOptions::StorageType::kBufferPool &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0) {
    input = std::make_shared<BufferedInput>(input_vector_meta_,
                                            file_path_ + ".input");
  }
  storage_ = std::move(storage);
  is_trained_ = !storage_options.create_new;
  build_stage_ = BuildStage::kCollecting;
  holder_.reset();
  buffered_input_ = std::move(input);
  decltype(doc_cache_)().swap(doc_cache_);
  is_open_ = true;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int DiskAnnIndex::generate_holder() {
  if (buffered_input_) {
    const int prepared = buffered_input_->prepare();
    if (prepared != 0) return prepared;
    core::IndexHolder::Pointer input = buffered_input_;
    if (converter_) {
      const int ret =
          core::IndexConverter::TrainAndTransform(converter_, input);
      const int read_status = buffered_input_->status();
      if (read_status != 0) return read_status;
      if (ret != 0) return ret;
      input = converter_->result();
      if (!input) return core::IndexError_Runtime;
    }
    holder_ = std::move(input);
    return 0;
  }
  return BuildMultiPassHolder(param_.data_type, param_.dimension, doc_cache_,
                              converter_, &holder_);
}

int DiskAnnIndex::add(const VectorData &vector, uint32_t doc_id) try {
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (is_trained_ || build_stage_ != BuildStage::kCollecting) {
    LOG_ERROR("this diskann index is trained or has a pending build");
    return core::IndexError_Runtime;
  }
  if (!std::holds_alternative<DenseVector>(vector.vector)) {
    LOG_ERROR("Invalid vector data");
    return core::IndexError_Runtime;
  }
  const DenseVector &dense_vector = std::get<DenseVector>(vector.vector);
  if (!dense_vector.data) return core::IndexError_InvalidArgument;
  if (buffered_input_) {
    std::lock_guard<std::mutex> lock(mutex_);
    return buffered_input_->add(doc_id, dense_vector.data);
  }
  std::string out_vector_buffer(
      static_cast<const char *>(dense_vector.data),
      input_vector_meta_.dimension() * input_vector_meta_.unit_size());

  std::lock_guard<std::mutex> lock(mutex_);
  if (doc_cache_.size() <= doc_id) {
    doc_cache_.resize(static_cast<size_t>(doc_id) + 1,
                      std::make_pair(kInvalidKey, std::string{}));
  }
  doc_cache_[doc_id] = std::make_pair(doc_id, std::move(out_vector_buffer));
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int DiskAnnIndex::train() try {
  if (is_trained_) return 0;
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  if (buffered_input_) buffered_input_->reset_status();
  if (build_stage_ == BuildStage::kCollecting) {
    int ret = reset_builder();
    if (ret != 0) return ret;
    ret = generate_holder();
    if (ret != 0) return ret;
    ret = builder_->train(holder_);
    const int read_status = buffered_input_ ? buffered_input_->status() : 0;
    if (read_status != 0) return read_status;
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kTrained;
  }
  if (build_stage_ == BuildStage::kTrained) {
    const int ret = builder_->build(holder_);
    const int read_status = buffered_input_ ? buffered_input_->status() : 0;
    if (ret != 0 || read_status != 0) {
      // A partial graph cannot be resumed. Recreate it on the next attempt
      // from the retained input cache.
      build_stage_ = BuildStage::kCollecting;
      return read_status != 0 ? read_status : ret;
    }
    build_stage_ = BuildStage::kBuilt;
  }
  return dump_and_open();
} catch (const std::bad_alloc &) {
  if (build_stage_ == BuildStage::kTrained)
    build_stage_ = BuildStage::kCollecting;
  return core::IndexError_NoMemory;
}

int DiskAnnIndex::reset_builder() {
  auto next = core::IndexFactory::CreateBuilder("DiskAnnBuilder");
  if (!next) return core::IndexError_NoExist;
  int ret = next->init(converter_ ? converter_->meta() : proxima_index_meta_,
                       proxima_index_params_);
  if (ret != 0) return ret;
  builder_ = std::move(next);
  return 0;
}

int DiskAnnIndex::dump_and_open() {
  if (build_stage_ == BuildStage::kBuilt) {
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    if (!dumper) return core::IndexError_NoExist;
    int ret = dumper->create(file_path_);
    if (ret != 0) return ret;
    AILEGO_DEFER([&]() {
      if (dumper) dumper->close();
    });
    ret = builder_->dump(dumper);
    const int read_status = buffered_input_ ? buffered_input_->status() : 0;
    if (read_status != 0) return read_status;
    if (ret != 0) return ret;
    if (converter_) {
      ret = converter_->dump(dumper);
      if (ret != 0) return ret;
    }
    ret = dumper->close();
    if (ret != 0) return ret;
    dumper.reset();
    ret = reset_builder();
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kDumped;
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
  if (ret != 0) return ret;
  if (!streamer_) return core::IndexError_NoReady;
  ret = streamer_->open(storage_);
  if (ret != 0) return ret;
  if (reformer_) {
    ret = reformer_->load(storage_);
    if (ret != 0) return ret;
  }
  is_trained_ = true;
  converter_.reset();
  holder_.reset();
  buffered_input_.reset();
  decltype(doc_cache_)().swap(doc_cache_);
  return 0;
}

int DiskAnnIndex::_dense_fetch(const uint32_t doc_id,
                               VectorDataBuffer *vector_data_buffer) try {
  if (is_trained_) {
    return Index::_dense_fetch(doc_id, vector_data_buffer);
  } else {
    std::lock_guard<std::mutex> lock(mutex_);
    if (buffered_input_) {
      DenseVectorBuffer result;
      const int ret = buffered_input_->fetch(doc_id, &result.data);
      if (ret == 0) vector_data_buffer->vector_buffer = std::move(result);
      return ret;
    }
    if (doc_id >= doc_cache_.size()) return core::IndexError_OutOfRange;
    if (doc_cache_[doc_id].first == kInvalidKey)
      return core::IndexError_NoExist;
    DenseVectorBuffer dense_vector_buffer;
    std::string &out_vector_buffer = dense_vector_buffer.data;
    out_vector_buffer = doc_cache_[doc_id].second;
    vector_data_buffer->vector_buffer = std::move(dense_vector_buffer);
    return 0;
  }
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

int DiskAnnIndex::_prepare_for_search(
    const VectorData & /*query*/,
    const BaseIndexQueryParam::Pointer &search_param,
    core::IndexContext::Pointer &context) {
  const auto &diskann_search_param =
      std::dynamic_pointer_cast<DiskAnnQueryParam>(search_param);
  if (diskann_search_param == nullptr) {
    LOG_ERROR("Invalid search param: expected DiskAnnQueryParam");
    return core::IndexError_InvalidArgument;
  }

  if (search_param->group_by_param && search_param->group_by_param->group_by) {
    LOG_ERROR("group_by search is not supported for DiskAnn index");
    return core::IndexError_Unsupported;
  }

  context->set_topk(diskann_search_param->topk);
  context->set_fetch_vector(diskann_search_param->fetch_vector);
  if (diskann_search_param->filter) {
    context->set_filter(*diskann_search_param->filter);
  } else {
    context->reset_filter();
  }
  if (diskann_search_param->radius > 0.0f) {
    context->set_threshold(diskann_search_param->radius);
  } else {
    context->reset_threshold();
  }

  // Propagate the query-time beam-search list size into the context. Must be
  // at least topk to keep enough candidates for a correct result.
  ailego::Params params;
  params.set(
      core::PARAM_DISKANN_SEARCHER_LIST_SIZE,
      std::max(diskann_search_param->topk, diskann_search_param->list_size));
  context->update(params);

  return 0;
}

int DiskAnnIndex::merge(const std::vector<Index::Pointer> &indexes,
                        const IndexFilter &filter,
                        const MergeOptions &options) try {
  if (indexes.empty()) return 0;
  if (is_trained_) return core::IndexError_Unsupported;
  int ret = reset_builder();
  if (ret != 0) return ret;
  build_stage_ = BuildStage::kCollecting;
  ret = Index::merge(indexes, filter, options);
  if (ret != 0) return ret;
  build_stage_ = BuildStage::kBuilt;
  holder_.reset();
  // The merge reads its supplied sources. Retain accepted direct input
  // until publication succeeds, but ignore its previous read status.
  if (buffered_input_) buffered_input_->reset_status();
  is_trained_ = false;
  bool retry_ready = false;
  AILEGO_DEFER([&]() {
    if (!retry_ready && build_stage_ == BuildStage::kBuilt) {
      build_stage_ = BuildStage::kMergeFailed;
      builder_.reset();
    }
  });
  const int dump_status = dump_and_open();
  if (build_stage_ != BuildStage::kBuilt) return dump_status;
  auto &builder = static_cast<core::DiskAnnBuilder &>(*builder_);
  std::shared_ptr<BufferedInput> input;
  ret = BufferedInput::CopyForRetry(*builder.merge_input(), file_path_, &input);
  if (ret == 0) {
    builder.replace_merge_input(std::move(input));
    retry_ready = true;
  } else {
    LOG_ERROR("Failed to retain DiskANN merge input, ret=%d", ret);
  }
  return dump_status;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

#endif  // DISKANN_SUPPORTED

}  // namespace zvec::core_interface
