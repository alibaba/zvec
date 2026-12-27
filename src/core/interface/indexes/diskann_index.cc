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
#include "utility/ordinal_access_holder.h"
#include "utility/utility_params.h"
#include "buffered_input.h"
#include "holder_builder.h"
#include "staged_index_publish.h"
#endif

namespace zvec::core_interface {

#if !DISKANN_SUPPORTED

bool DiskAnnIndex::allow_deferred_dump_reads() const {
  return true;
}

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

// Retry once without the optional page table only if loading actually
// exhausts memory. Query workspaces are charged when they are allocated.
int DiskAnnIndex::open_stream(const core::IndexStorage::Pointer &storage,
                              const std::string &path) {
  if (!streamer_) return core::IndexError_Runtime;
  int ret = streamer_->open(storage);
  if (ret != core::IndexError_NoMemory || !storage->vec_buffer_pool() ||
      !storage->vec_buffer_pool()->cache_enabled())
    return ret;

  streamer_->close();
  storage->close();
  ailego::Params params;
  params.set(core::BUFFER_READ_STORAGE_FORCE_BYPASS, true);
  ret = storage->init(params);
  if (ret == 0) ret = storage->open(path, false);
  if (ret == 0) ret = streamer_->open(storage);
  return ret;
}

int DiskAnnIndex::open(const std::string &file_path,
                       StorageOptions storage_options) try {
  if (storage_options.read_only && storage_options.create_new) {
    LOG_ERROR("Cannot create storage for a read-only index");
    return core::IndexError_Runtime;
  }
  if (is_open_) return core::IndexError_NoReady;
  if (storage_options.type != StorageOptions::StorageType::kMMAP &&
      storage_options.type != StorageOptions::StorageType::kBufferPool) {
    LOG_ERROR("Unsupported storage type");
    return core::IndexError_Unsupported;
  }
  std::shared_ptr<std::atomic<bool> > next_session;
  if (const int session_ret = allocate_open_session(&next_session);
      session_ret != 0) {
    return session_ret;
  }
  std::string next_path(file_path);
  bool restored = false;
  if (const int ret = restore_build_pipeline(param_, &restored); ret != 0)
    return ret;
  if (!restored && storage_ && streamer_) {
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
                  next_path.c_str(), core::IndexError::What(ret));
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
                  next_path.c_str(), core::IndexError::What(ret));
        return ret;
      }
      break;
    }
    default: {
      LOG_ERROR("Unsupported storage type");
      return core::IndexError_Unsupported;
    }
  }

  std::shared_ptr<BufferedInput> input;
  bool budget_doc_cache = false;
  if (!storage_options.create_new) {
    int ret = storage->open(next_path, false);
    if (ret != 0) {
      LOG_ERROR("Failed to open storage, path: %s, err: %s", next_path.c_str(),
                core::IndexError::What(ret));
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
    ret = open_stream(storage, next_path);
    if (ret != 0) {
      LOG_ERROR("Failed to open streamer, path: %s", next_path.c_str());
      return ret == core::IndexError_NoMemory ? ret : core::IndexError_Runtime;
    }
  } else {
    if (storage_options.type == StorageOptions::StorageType::kBufferPool &&
        ailego::MemoryLimitPool::get_instance().capacity() != 0) {
      if (!TargetPathExistsForOverwrite(next_path)) {
        input = std::make_shared<BufferedInput>(input_vector_meta_,
                                                next_path + ".input");
      } else {
        budget_doc_cache = true;
      }
      auto params = proxima_index_params_;
      params.set(core::PARAM_DISKANN_BUILDER_BUFFERED_BUILD, true);
      params.set(core::PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH,
                 next_path + ".build");
      proxima_index_params_ = std::move(params);
    }
  }
  // An existing stream is already loaded. Commit the session without
  // allocating.
  storage_ = std::move(storage);
  file_path_ = std::move(next_path);
  is_read_only_ = storage_options.read_only;
  is_trained_ = !storage_options.create_new;
  build_stage_ = BuildStage::kCollecting;
  holder_.reset();
  buffered_input_ = std::move(input);
  release_build_input();
  doc_cache_ = DocCache(DocCache::allocator_type{budget_doc_cache});
  commit_open_session(std::move(next_session));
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
                              converter_, &holder_,
                              doc_cache_.get_allocator().enabled());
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
  const size_t vec_bytes =
      input_vector_meta_.dimension() * input_vector_meta_.unit_size();
  std::lock_guard<std::mutex> lock(mutex_);
  return AddToDocCache(doc_cache_, doc_cache_count_, doc_id, dense_vector.data,
                       vec_bytes);
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

bool DiskAnnIndex::allow_deferred_dump_reads() const {
  return !TargetPathExistsForOverwrite(file_path_);
}

int DiskAnnIndex::train() try {
  if (is_trained_) return 0;
  if (!is_open_ || is_read_only_) return core::IndexError_NoReady;
  // Only a complete graph can retry publication. On an earlier failure keep
  // the original input, but release the partial graph and its budget now.
  AILEGO_DEFER([&] {
    if (build_stage_ == BuildStage::kTrained)
      build_stage_ = BuildStage::kCollecting;
    if (build_stage_ == BuildStage::kCollecting &&
        proxima_index_params_.has(core::PARAM_DISKANN_BUILDER_BUFFERED_BUILD)) {
      builder_.reset();
      holder_.reset();
    }
  });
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
    if (read_status != 0) return read_status;
    if (ret != 0) return ret;
    build_stage_ = BuildStage::kBuilt;
  }
  return dump_and_open();
} catch (const std::bad_alloc &) {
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
    int ret = PublishDumpedIndex(
        file_path_, [&](const core::IndexDumper::Pointer &dumper) -> int {
          int dump_ret = builder_->dump(dumper);
          const int read_status =
              buffered_input_ ? buffered_input_->status() : 0;
          if (read_status != 0) return read_status;
          if (dump_ret != 0) return dump_ret;
          if (converter_) {
            dump_ret = converter_->dump(dumper);
            if (dump_ret != 0) return dump_ret;
          }
          return 0;
        });
    if (ret != 0) return ret;
    // The new index is now published on disk. Advance to kDumped and release
    // the build state and build input ownership chain before opening the
    // published output so buffer-pool cache admission sees the freed budget.
    dumped_doc_count_ = static_cast<uint32_t>(builder_->stats().dumped_count());
    build_stage_ = BuildStage::kDumped;
    builder_.reset();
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
  if (ret != 0) return ret;
  if (!streamer_) return core::IndexError_NoReady;
  ret = open_stream(storage_, file_path_);
  if (ret != 0) return ret;
  if (reformer_) {
    ret = reformer_->load(storage_);
    if (ret != 0) return ret;
  }
  is_trained_ = true;
  dumped_doc_count_.reset();
  return 0;
}

int DiskAnnIndex::_dense_fetch(const uint32_t doc_id,
                               VectorDataBuffer *vector_data_buffer) try {
  if (is_trained_) {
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
    if (doc_id >= doc_cache_.size()) return core::IndexError_OutOfRange;
    if (doc_cache_[doc_id].first == kInvalidKey)
      return core::IndexError_NoExist;
    DenseVectorBuffer dense_vector_buffer;
    const auto &cached = doc_cache_[doc_id].second;
    dense_vector_buffer.data.assign(cached.data(), cached.size());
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
  if (is_trained_ || build_stage_ == BuildStage::kDumped) {
    return core::IndexError_Unsupported;
  }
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
  // A source may be closed or updated before a failed publication is retried.
  // Reuse the rows already staged for graph construction during merge dump.
  if (auto *diskann = dynamic_cast<core::DiskAnnBuilder *>(builder_.get())) {
    diskann->retain_merge_graph_input();
  }
  ret = Index::merge(indexes, filter, options);
  if (ret != 0) return ret;
  committed = true;
  previous_builder.reset();
  build_stage_ = BuildStage::kBuilt;
  holder_.reset();
  // The merge reads its supplied sources. Retain accepted direct input
  // until publication succeeds, but ignore its previous read status.
  if (buffered_input_) buffered_input_->reset_status();
  is_trained_ = false;
  return dump_and_open();
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

#endif  // DISKANN_SUPPORTED

}  // namespace zvec::core_interface
