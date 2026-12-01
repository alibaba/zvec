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
#include "mixed_streamer_reducer.h"
#include <cstring>
#include <limits>
#include <ailego/pattern/defer.h>
#include <turbo/quantizer/quantizer.h>
#include <utility/sparse_utility.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/ailego/utility/time_helper.h>
#include <zvec/core/framework/index_context.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_holder.h>
#include "mixed_reducer/merged_provider_index_holder.h"
#include "mixed_reducer/mixed_reducer_params.h"

namespace zvec {
namespace core {

namespace {

template <IndexMeta::DataType DT, typename T>
int MaterializeMergedInput(const MergedProviderIndexHolder::Pointer &source,
                           IndexHolder::Pointer *output) try {
  // Legacy builders need stable pointers until dump. Admit the snapshot
  // before copying it, and keep the allowance alive with the retained holder.
  struct Owner {
    ailego::MemoryReservation memory;
    std::shared_ptr<MultiPassIndexHolder<DT>> snapshot;
  };
  auto owner = std::make_shared<Owner>();
  constexpr size_t overhead = 2 * sizeof(ailego::NumericalVector<T>) + 64;
  if (source->element_size() > std::numeric_limits<size_t>::max() - overhead)
    return IndexError_Overflow;
  owner->memory.add_array(source->count(), source->element_size() + overhead);
  auto snapshot =
      std::make_shared<MultiPassIndexHolder<DT>>(source->dimension());
  snapshot->reserve(source->count());
  auto iter = source->create_iterator();
  if (!iter) {
    return source->status() != 0 ? source->status() : IndexError_Runtime;
  }
  for (; iter->is_valid(); iter->next()) {
    const void *data = iter->data();
    if (iter->status() != 0) {
      return iter->status();
    }
    if (source->status() != 0) {
      return source->status();
    }
    if (!data) {
      return IndexError_ReadData;
    }
    ailego::NumericalVector<T> vector(source->dimension());
    std::memcpy(vector.data(), data, source->element_size());
    const uint64_t key = iter->key();
    if (iter->status() != 0) {
      return iter->status();
    }
    if (!snapshot->emplace(key, std::move(vector))) {
      return IndexError_Mismatch;
    }
  }
  if (iter->status() != 0) {
    return iter->status();
  }
  if (source->status() != 0) {
    return source->status();
  }
  if (snapshot->count() != source->count()) {
    return IndexError_Mismatch;
  }
  owner->snapshot = snapshot;
  *output = IndexHolder::Pointer(std::move(owner), snapshot.get());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace

int MixedStreamerReducer::init(const ailego::Params &params) {
  enable_pk_rewrite_ =
      params.get_as_bool(PARAM_MIXED_STREAMER_REDUCER_ENABLE_PK_REWRITE);
  params.get(PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS,
             &num_of_add_threads_);
  if (num_of_add_threads_ <= 0) {
    LOG_ERROR("Wrong parameter. %s must be set greater than 0.",
              PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS.c_str());
    return IndexError_InvalidArgument;
  }

  params_ = params;

  state_ = STATE_INITED;
  return 0;
}

int MixedStreamerReducer::cleanup() {
  streamers_.clear();
  source_streamers_reformers_.clear();
  merged_holder_.reset();
  if (target_streamer_) {
    target_streamer_->cleanup();
  }

  if (target_builder_) {
    target_builder_->cleanup();
  }

  stats_.clear_attributes();
  state_ = STATE_UNINITED;
  return 0;
}

int MixedStreamerReducer::set_target_streamer_wiht_info(
    const IndexBuilder::Pointer builder, const IndexStreamer::Pointer streamer,
    const IndexConverter::Pointer converter,
    const IndexReformer::Pointer reformer,
    const IndexQueryMeta &original_query_meta,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (state_ != STATE_INITED) {
    LOG_ERROR("Set target streamer after init");
    return IndexError_Uninitialized;
  }

  target_builder_ = builder;
  target_streamer_ = streamer;
  target_builder_converter_ = converter;
  target_streamer_reformer_ = reformer;
  target_streamer_quantizer_ = quantizer;
  original_query_meta_ = original_query_meta;

  is_sparse_ =
      target_streamer_->meta().meta_type() == IndexMeta::MetaType::MT_SPARSE;

  state_ = STATE_STREAMER_SET;
  return 0;
}

int MixedStreamerReducer::feed_streamer_with_reformer(
    IndexStreamer::Pointer streamer, const IndexReformer::Pointer reformer,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (!(state_ == STATE_STREAMER_SET || state_ == STATE_FEED)) {
    LOG_ERROR("Set target streamer or feed before feed");
    return IndexError_Uninitialized;
  }

  if (!streamer) {
    LOG_ERROR("Streamer nullptr");
    return IndexError_InvalidArgument;
  }

  auto check_datatype = [&](const IndexMeta & /*target_meta*/,
                            const IndexMeta &source_meta) -> bool {
    if (target_builder_ && !is_sparse_) {
      // Builders consume decoded vectors. Legacy and Turbo postings can
      // describe different stored types for the same original input type.
      // Validate each decoded record against original_query_meta_ in read_vec.
      return true;
    }
    if (!streamers_.empty()) {
      auto &last_meta = streamers_.back()->meta();
      // Quantizer-encoded sources are dequantized to the original format
      // before the target re-encodes them, so their stored layout may
      // legitimately differ from another source's.
      if (!last_meta.quantizer_name().empty() ||
          !source_meta.quantizer_name().empty()) {
        return true;
      }
      return last_meta.data_type() == source_meta.data_type() &&
             last_meta.dimension() == source_meta.dimension() &&
             last_meta.unit_size() == source_meta.unit_size();
    }
    // TODO: check target meta
    return true;
  };

  auto check_other = [&](const IndexMeta &target_meta,
                         const IndexMeta &source_meta) -> bool {
    return target_meta.meta_type() == source_meta.meta_type();
    // when create a new index, there is a case that ip_flat merged into l2_hnsw
    // target_meta.metric_name() == source_meta.metric_name();
  };

  if (!(check_datatype(target_streamer_->meta(), streamer->meta()) &&
        check_other(target_streamer_->meta(), streamer->meta()))) {
    LOG_ERROR("Streamer meta mismatch");
    return IndexError_InvalidArgument;
  }

  if (streamers_.empty()) {
    is_target_and_source_same_reformer_ =
        target_streamer_->meta().reformer_name() ==
            streamer->meta().reformer_name() &&
        target_streamer_->meta().quantizer_name() ==
            streamer->meta().quantizer_name();
  }

  streamers_.push_back(streamer);
  source_streamers_reformers_.push_back(reformer);
  source_streamers_quantizers_.push_back(quantizer);

  state_ = STATE_FEED;
  return 0;
}

int MixedStreamerReducer::reduce(const IndexFilter &filter) try {
  if (state_ != STATE_FEED) {
    LOG_ERROR("Feed streamers first");
    return IndexError_Uninitialized;
  }
  if (thread_pool_ == nullptr) {
    LOG_ERROR("Thread pool is not set");
    return IndexError_Uninitialized;
  }

  ailego::ElapsedTime timer;

  if (target_builder_ != nullptr) {
    if (is_sparse_) {
      LOG_ERROR("Builder-backed sparse merge is not supported");
      return IndexError_Unsupported;
    }
    int ret = this->reduce_with_builder(filter);
    if (ret != 0) {
      LOG_ERROR("Failed to build target index, ret=%d", ret);
      return ret;
    }
    stats_.set_reduced_costtime(timer.seconds());
    state_ = STATE_REDUCE;
    LOG_INFO("End provider-backed reduce. cost time: [%zu]s",
             (size_t)timer.seconds());
    return 0;
  }

  ailego::BudgetedVector<int> add_results(num_of_add_threads_, -1);
  auto add_group = thread_pool_->make_group();

  ailego::BudgetedVector<int> read_results(streamers_.size(), -1);
  // TODO: use id instead of key
  // When merging into a non-empty target (e.g. reusing one input as base),
  // append new docs after the existing ones instead of overwriting from 0.
  uint32_t id_offset = 0;
  uint32_t next_id = 0;
  if (target_builder_ == nullptr) {
    if (is_sparse_) {
      int ret = target_streamer_->get_sparse_doc_count(&next_id);
      if (ret != 0) return ret;
    } else {
      auto provider = target_streamer_->create_provider();
      if (provider) next_id = provider->count();
    }
  }

  {
    AILEGO_DEFER([&] {
      mt_list_.done();
      sparse_mt_list_.done();
      add_group->wait_finish();
      mt_list_.reset();
      sparse_mt_list_.reset();
    });
    if (is_sparse_) {
      for (size_t i = 0; i < num_of_add_threads_; i++) {
        add_group->submit(ailego::Closure::New(
            this, &MixedStreamerReducer::add_sparse_vec, &add_results[i]));
      }

      for (size_t i = 0; i < streamers_.size(); i++) {
        // due to filter, producing can't be parallel
        auto provider = streamers_[i]->create_sparse_provider();
        if (!provider) {
          read_results[i] = IndexError_Runtime;
          break;
        }
        read_results[i] =
            read_sparse_vec(i, provider, filter, id_offset, &next_id);
        if (read_results[i] != 0) break;
        id_offset += provider->count();
      }
    } else {
      for (size_t i = 0; i < num_of_add_threads_; i++) {
        add_group->submit(ailego::Closure::New(
            this, &MixedStreamerReducer::add_vec, &add_results[i]));
        // add_vec(&add_results[i]);
      }

      for (size_t i = 0; i < streamers_.size(); i++) {
        auto provider = streamers_[i]->create_provider();
        if (!provider) {
          LOG_ERROR("Failed to create source provider, index=%zu", i);
          read_results[i] = IndexError_Runtime;
          break;
        }
        read_results[i] = read_vec(i, provider, filter, id_offset, &next_id);
        if (read_results[i] != 0) {
          break;
        }
        id_offset += provider->count();
      }
    }
  }

  if (std::find(add_results.begin(), add_results.end(), IndexError_NoMemory) !=
      add_results.end()) {
    return IndexError_NoMemory;
  }
  if (std::find(add_results.begin(), add_results.end(), IndexError_Canceled) !=
      add_results.end())
    return IndexError_Canceled;
  const auto read_error = std::find_if(read_results.begin(), read_results.end(),
                                       [](int item) { return item != 0; });
  if (read_error != read_results.end()) {
    LOG_ERROR("Get vector from entities failed");
    return *read_error;
  }

  if (std::any_of(add_results.begin(), add_results.end(),
                  [](int result) { return result != 0; })) {
    LOG_ERROR("add vector failed");
    return IndexError_Runtime;
  }

  stats_.set_reduced_costtime(timer.seconds());
  state_ = STATE_REDUCE;

  LOG_INFO("End brute force reduce. cost time: [%zu]s",
           (size_t)timer.seconds());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MixedStreamerReducer::dump(const IndexDumper::Pointer &dumper) {
  LOG_INFO("Begin brute force reducer dump");

  if (state_ != STATE_REDUCE) {
    LOG_WARN("Reduce first before dump");
    return IndexError_NoReady;
  }

  ailego::ElapsedTime timer;
  int ret = 0;
  if (target_builder_ != nullptr) {
    ret = target_builder_->dump(dumper);
  } else {
    ret = target_streamer_->dump(dumper);
  }
  if (ret == 0 && merged_holder_ && merged_holder_->status() != 0) {
    ret = merged_holder_->status();
  }
  if (ret == IndexError_NotImplemented) {
    LOG_WARN("Dump index not implemented");
  } else if (ret < 0) {
    LOG_ERROR("Failed to dump in streamer");
  }

  return ret;
}

int MixedStreamerReducer::read_vec(size_t source_streamer_index,
                                   const IndexProvider::Pointer &provider,
                                   const IndexFilter &filter,
                                   const uint32_t id_offset,
                                   uint32_t *next_id) try {
  const auto &streamer = streamers_[source_streamer_index];
  const auto &reformer = source_streamers_reformers_[source_streamer_index];
  const auto &quantizer = source_streamers_quantizers_[source_streamer_index];
  const IndexQueryMeta source_streamer_query_meta{streamer->meta().data_type(),
                                                  streamer->meta().dimension()};

  bool need_revert = (target_streamer_->meta().reformer_name() !=
                          streamer->meta().reformer_name() &&
                      reformer != nullptr);
  if (target_builder_ && reformer) {
    need_revert = true;
  }

  // Whether the bytes handed to add_vec are still in the original input
  // format and must be re-encoded (quantized/converted) by the target.
  // True for reverted legacy vectors, dequantized turbo vectors and plain
  // sources whose stored format already is the original one; false for raw
  // copies from a source whose stored layout matches the target.
  bool need_encode = need_revert || reformer == nullptr;
  if (quantizer != nullptr) {
    // Quantizer-encoded records can be copied raw only into an identical
    // target layout, including the metric: INT4 IP and L2 tails have the
    // same size but different meanings. Otherwise (or when a builder consumes
    // original vectors), dequantize back to the original format.
    const auto &source_meta = streamer->meta();
    const auto &target_meta = target_streamer_->meta();
    // A trained RaBitQ model still owns the rotation and centroids for its
    // codes.
    const bool same_layout =
        target_builder_ == nullptr && !quantizer->require_train() &&
        !quantizer->requires_original_vectors() &&
        turbo::QuantizerStorageDataTypeMatches(target_meta, source_meta) &&
        target_meta.quantizer_name() == source_meta.quantizer_name() &&
        target_meta.metric_name() == source_meta.metric_name() &&
        target_meta.data_type() == source_meta.data_type() &&
        target_meta.dimension() == source_meta.dimension() &&
        target_meta.unit_size() == source_meta.unit_size() &&
        target_meta.extra_meta_size() == source_meta.extra_meta_size();
    need_encode = !same_layout;
  }

  if (!provider) {
    LOG_ERROR("Source provider is null, index=%zu", source_streamer_index);
    return IndexError_Runtime;
  }
  IndexProvider::Iterator::Pointer iterator = provider->create_iterator();
  if (!iterator) {
    LOG_ERROR("Failed to create source provider iterator, index=%zu",
              source_streamer_index);
    return IndexError_Runtime;
  }

  const auto originals =
      !target_builder_ && target_streamer_quantizer_ &&
              target_streamer_quantizer_->requires_original_vectors()
          ? target_streamer_->original_provider()
          : nullptr;
  while (iterator->is_valid()) {
    if (iterator->status() != 0) {
      return iterator->status();
    }
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("read_vec cancelled.");
      return IndexError_Canceled;
    }
    const uint64_t key = iterator->key();
    if (iterator->status() != 0) {
      return iterator->status();
    }
    if (filter(key + (uint64_t)id_offset)) {
      (*stats_.mutable_filtered_count())++;
      iterator->next();
      continue;
    }

    // The build provider is keyed by the rewritten ID, including on append.
    IndexStorage::MemoryBlock original_block;
    const void *vector_data;
    if (originals) {
      int ret = originals->get_vector(*next_id, original_block);
      if (ret != 0) return ret;
      vector_data = original_block.data();
    } else {
      vector_data = iterator->data();
      if (iterator->status() != 0) return iterator->status();
    }
    if (!vector_data) {
      LOG_ERROR("Failed to read source vector, index=%zu key=%zu",
                source_streamer_index, static_cast<size_t>(iterator->key()));
      return IndexError_ReadData;
    }

    ailego::BudgetedVector<uint8_t> bytes;
    bool needs_convert = false;
    if (originals) {
      const auto *raw = static_cast<const uint8_t *>(vector_data);
      bytes.assign(raw, raw + originals->element_size());
      needs_convert = true;
    } else if (quantizer != nullptr && need_encode) {
      ailego::BudgetedStringWorkspace original_vector;
      original_vector.reserve(std::max<size_t>(
          original_query_meta_.element_size(),
          size_t{source_streamer_query_meta.dimension()} * sizeof(float)));
      const int ret = quantizer->dequantize(
          vector_data, source_streamer_query_meta, &original_vector.value);
      if (ret != 0) return ret;
      bytes.assign(original_vector.value.begin(), original_vector.value.end());
      needs_convert = true;
    } else if (need_revert) {
      ailego::BudgetedStringWorkspace new_vector;
      new_vector.reserve(original_query_meta_.element_size());
      const int ret = reformer->revert(vector_data, source_streamer_query_meta,
                                       &new_vector.value);
      if (ret != 0) return ret;
      bytes.assign(new_vector.value.begin(), new_vector.value.end());
      needs_convert = true;
    } else {
      // TODO: eliminate the copy
      bytes.resize(provider->element_size());
      memcpy(bytes.data(), vector_data, bytes.size());
      needs_convert = need_encode;
    }

    if (target_builder_ &&
        (bytes.size() != original_query_meta_.element_size() ||
         (!need_revert &&
          (provider->data_type() != original_query_meta_.data_type() ||
           provider->dimension() != original_query_meta_.dimension())))) {
      LOG_ERROR("Decoded source vector does not match the builder input");
      return IndexError_Mismatch;
    }

    // TODO: use id instead of key
    if (!mt_list_.produce(
            VectorItem((*next_id)++, std::move(bytes), needs_convert))) {
      LOG_ERROR("Produce vector to queue failed. key[%lu]",
                (size_t)iterator->key());
      return IndexError_Runtime;
    }
    iterator->next();
  }
  return iterator->status();
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

void MixedStreamerReducer::add_vec(int *result) try {
  AILEGO_DEFER([&] { mt_list_.done(); });
  ailego::ElapsedTime timer;
  IndexStreamer::Context::Pointer target_streamer_context;
  int context_status =
      target_streamer_->create_context_with_status(target_streamer_context);
  if (context_status != 0) {
    *result = context_status;
    return;
  }
  auto target_streamer_query_meta = IndexQueryMeta{
      IndexMeta::MetaType::MT_DENSE, target_streamer_->meta().data_type(),
      target_streamer_->meta().dimension()};
  // Quantizer-encoded layouts append an extra meta tail per record
  // (e.g. turbo Int8Quantizer); without it the element size would not match
  // the streamer meta and every add would be rejected.
  target_streamer_query_meta.set_extra_meta_size(
      target_streamer_->meta().extra_meta_size());

  VectorItem vector_item;
  ailego::BudgetedStringWorkspace new_vector;
  while (mt_list_.consume(&vector_item)) {
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("add_vec cancelled.");
      *result = IndexError_Canceled;
      return;
    }

    const void *vector = vector_item.vec_.data();
    IndexQueryMeta add_meta = target_streamer_query_meta;

    if (vector_item.needs_convert_) {
      new_vector.value.clear();
      // Bytes are still in the original input format; re-encode them into
      // the target layout. A target without quantizer or reformer stores
      // the original format directly, so no encoding is needed.
      if (target_streamer_quantizer_ != nullptr) {
        IndexQueryMeta quantized_meta;
        if (target_streamer_quantizer_->requires_original_vectors()) {
          new_vector.reserve(
              target_streamer_quantizer_->quantized_datapoint_vector_length());
          const int ret = target_streamer_quantizer_->quantize_datapoint(
              vector, original_query_meta_, &new_vector.value, &quantized_meta);
          if (ret != 0) {
            LOG_ERROR("Failed to quantize vector. pkey[%zu]",
                      (size_t)vector_item.pkey_);
            *result = ret;
            return;
          }
        } else {
          const size_t bytes =
              target_streamer_quantizer_->quantized_datapoint_vector_length();
          new_vector.reserve(bytes);
          new_vector.value.resize(bytes);
          target_streamer_quantizer_->quantize_data(vector,
                                                    new_vector.value.data());
          quantized_meta.set_meta(
              target_streamer_query_meta.data_type(),
              target_streamer_query_meta.dimension(),
              static_cast<uint32_t>(target_streamer_quantizer_->type()),
              target_streamer_query_meta.extra_meta_size());
        }
        vector = new_vector.value.data();
        add_meta = quantized_meta;
      } else if (target_streamer_reformer_ != nullptr) {
        IndexQueryMeta new_meta;
        new_vector.reserve(target_streamer_->meta().element_size());
        const int ret = target_streamer_reformer_->convert(
            vector, original_query_meta_, &new_vector.value, &new_meta);
        if (ret != 0) {
          *result = ret;
          return;
        }
        vector = new_vector.value.data();
      }
    }

    // TODO: use id instead of key
    int ret = target_streamer_->add_with_id_impl(
        (uint32_t)vector_item.pkey_, vector, add_meta, target_streamer_context);
    if (ret != 0) {
      LOG_ERROR("Insert target streamer failed. ret[%d] reason[%s] pkey[%zu]",
                ret, IndexError::What(ret), (size_t)vector_item.pkey_);
      *result = ret;
      return;
    }
  }

  *result = 0;
  LOG_DEBUG("add_vec. cost time: [%zu]s", (size_t)timer.seconds());
  return;
} catch (const std::bad_alloc &) {
  *result = IndexError_NoMemory;
}

void MixedStreamerReducer::add_sparse_vec(int *result) try {
  AILEGO_DEFER([&] { sparse_mt_list_.done(); });
  ailego::ElapsedTime timer;
  IndexStreamer::Context::Pointer target_streamer_context;
  int context_status =
      target_streamer_->create_context_with_status(target_streamer_context);
  if (context_status != 0) {
    *result = context_status;
    return;
  }
  auto target_streamer_query_meta = IndexQueryMeta{
      IndexMeta::MetaType::MT_SPARSE,
      target_streamer_->meta().data_type(),
  };

  auto need_convert = !is_target_and_source_same_reformer_ &&
                      target_streamer_reformer_ != nullptr;

  SparseVectorItem sparse_vector_item;
  ailego::BudgetedStringWorkspace converted;
  while (sparse_mt_list_.consume(&sparse_vector_item)) {
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("add_sparse_vec cancelled.");
      *result = IndexError_Canceled;
      return;
    }
    auto sparse_count = sparse_vector_item.sparse_indices_.size();
    auto indices = sparse_vector_item.sparse_indices_.data();
    auto values = sparse_vector_item.sparse_values_.data.data();

    if (need_convert) {
      IndexQueryMeta new_meta;
      converted.value.clear();
      converted.reserve(sparse_count * target_streamer_->meta().unit_size());
      const int ret = target_streamer_reformer_->convert(
          sparse_count, indices, values, original_query_meta_, &converted.value,
          &new_meta);
      if (ret != 0) {
        *result = ret;
        return;
      }
      values = converted.value.data();
      target_streamer_query_meta = new_meta;
    }

    // TODO: use id instead of key
    int ret = target_streamer_->add_with_id_impl(
        (uint32_t)sparse_vector_item.pkey_, sparse_count, indices, values,
        target_streamer_query_meta, target_streamer_context);
    if (ret != 0) {
      LOG_ERROR("Insert target streamer failed. ret[%d] reason[%s] pkey[%zu]",
                ret, IndexError::What(ret), (size_t)sparse_vector_item.pkey_);
      *result = ret;
      return;
    }
  }

  *result = 0;
  LOG_DEBUG("add_sparse_vec. cost time: [%zu]s", (size_t)timer.seconds());
  return;
} catch (const std::bad_alloc &) {
  *result = IndexError_NoMemory;
}


int MixedStreamerReducer::read_sparse_vec(
    size_t source_streamer_index,
    const IndexStreamer::SparseProvider::Pointer &provider,
    const IndexFilter &filter, uint32_t id_offset, uint32_t *next_id) try {
  const auto &streamer = streamers_[source_streamer_index];
  const auto &reformer = source_streamers_reformers_[source_streamer_index];
  const bool need_revert =
      !is_target_and_source_same_reformer_ && reformer != nullptr;

  auto iterator = provider->create_iterator();
  if (!iterator) return IndexError_Runtime;

  while (iterator->is_valid()) {
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("read_sparse_vec cancelled.");
      return IndexError_Canceled;
    }
    const uint64_t key = iterator->key();
    if (iterator->status() != 0) return iterator->status();
    if (filter(key + id_offset)) {
      (*stats_.mutable_filtered_count())++;
      iterator->next();
      continue;
    }

    const size_t sparse_count = iterator->sparse_count();
    ailego::BudgetedVector<uint32_t> sparse_indices(sparse_count);
    ailego::BudgetedStringBuffer sparse_values;
    if (need_revert) {
      sparse_values.reserve(sparse_count * original_query_meta_.unit_size());
      const int ret = reformer->revert(
          sparse_count, iterator->sparse_indices(), iterator->sparse_data(),
          {IndexMeta::MetaType::MT_SPARSE, streamer->meta().data_type()},
          &sparse_values.data);
      if (ret != 0) return ret;
    } else {
      const size_t bytes = sparse_count * streamer->meta().unit_size();
      sparse_values.reserve(bytes);
      sparse_values.data.assign(
          static_cast<const char *>(iterator->sparse_data()), bytes);
    }

    // TODO: eliminate the copy
    memcpy(sparse_indices.data(), iterator->sparse_indices(),
           sparse_indices.size() * sizeof(uint32_t));

    // TODO: use id instead of key
    if (!sparse_mt_list_.produce(SparseVectorItem((*next_id)++,
                                                  std::move(sparse_indices),
                                                  std::move(sparse_values)))) {
      LOG_ERROR("Produce vector to queue failed. key[%lu]",
                static_cast<size_t>(key));
      return IndexError_Runtime;
    }
    iterator->next();
  }
  return iterator->status();
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MixedStreamerReducer::reduce_with_builder(const IndexFilter &filter) try {
  ailego::MemoryReservation source_memory;
  source_memory.add_array(streamers_.size(),
                          sizeof(MergedProviderIndexHolder::Source));
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.reserve(streamers_.size());
  bool has_nonflat_source = false;

  for (size_t i = 0; i < streamers_.size(); ++i) {
    MergedProviderIndexHolder::Source source;
    source.owner = streamers_[i];
    // Flat providers already expose row-wise vectors. An additional snapshot
    // gives them no posting-read benefit and would retain another page table
    // alongside the builder's mandatory scratch under the same fixed budget.
    const auto &name = streamers_[i]->name();
    has_nonflat_source |= name != "FlatStreamer" && name != "FlatStreamer16" &&
                          name != "FlatStreamer32" && name != "LinearStreamer";
    source.reformer = source_streamers_reformers_[i];
    source.quantizer = source_streamers_quantizers_[i];
    const auto &meta = streamers_[i]->meta();
    source.provider_meta = IndexQueryMeta{
        meta.meta_type(),
        meta.data_type(),
        meta.unit_size(),
        meta.dimension(),
        source.quantizer ? static_cast<uint32_t>(source.quantizer->type()) : 0,
        meta.extra_meta_size()};
    // Builders consume original vectors, not encoded records. Plain FP32
    // quantization is an identity transform; keep its zero-copy ordinal path.
    // Cosine normalization and FP16/INT8/INT4 storage must be decoded first.
    source.need_revert =
        source.quantizer
            ? source.quantizer->type() != turbo::QuantizeType::kFp32 ||
                  meta.extra_meta_size() != 0
            : source.reformer != nullptr;
    sources.emplace_back(std::move(source));
  }

  auto holder = std::make_shared<MergedProviderIndexHolder>(
      original_query_meta_, std::move(sources), std::move(source_memory),
      params_.get_as_bool(PARAM_MIXED_STREAMER_REDUCER_SPOOL_VECTORS) &&
          has_nonflat_source &&
          ailego::MemoryLimitPool::get_instance().capacity() != 0 &&
          (target_builder_->name() == "IVFBuilder" ||
           target_builder_->name() == "DiskAnnBuilder" ||
           target_builder_->name() == "IvfRabitqBuilder"));
  int ret = holder->init(filter, stop_flag_);
  if (ret != 0) {
    LOG_ERROR("Failed to initialize merged provider holder, ret=%d", ret);
    return ret;
  }

  stats_.set_filtered_count(holder->filtered_count());
  merged_holder_ = holder;

  AILEGO_DEFER([&]() { holder->set_stop_flag(nullptr); });
  IndexHolder::Pointer target_holder = holder;
  // IVF and DiskAnn propagate source read failures during dump. IVF RaBitQ
  // consumes its input during train/build, checking every read, and dumps
  // only its owned paged output. None needs a full in-memory input snapshot.
  // Other builders retain an owned multipass snapshot, as before, so their
  // dump paths never depend on a source provider or its deferred error state.
  if (target_builder_->name() != "IVFBuilder" &&
      target_builder_->name() != "DiskAnnBuilder" &&
      target_builder_->name() != "IvfRabitqBuilder") {
    switch (holder->data_type()) {
      case IndexMeta::DataType::DT_FP32:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_FP32, float>(
            holder, &target_holder);
        break;
      case IndexMeta::DataType::DT_FP16:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_FP16,
                                     ailego::Float16>(holder, &target_holder);
        break;
      case IndexMeta::DataType::DT_INT8:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_INT8, int8_t>(
            holder, &target_holder);
        break;
      default:
        ret = IndexError_Unsupported;
        break;
    }
    if (ret != 0) {
      return ret;
    }
  }
  return this->index_build(std::move(target_holder));
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MixedStreamerReducer::index_build(IndexHolder::Pointer target_holder) {
  auto threads =
      std::make_shared<BorrowedSingleQueueIndexThreads>(*thread_pool_);
  if (target_builder_converter_) {
    int ret = core::IndexConverter::TrainAndTransform(target_builder_converter_,
                                                      target_holder, threads);
    if (ret != 0) {
      LOG_ERROR("Failed to convert target holder, ret=%d", ret);
      return merged_holder_ && merged_holder_->status() != 0
                 ? merged_holder_->status()
                 : ret;
    }
    target_holder = target_builder_converter_->result();
    if (!target_holder) {
      LOG_ERROR("Target builder converter returned a null holder");
      return core::IndexError_Runtime;
    }
  }
  int ret = target_builder_->train(threads, target_holder);
  if (merged_holder_ && merged_holder_->status() != 0) {
    return merged_holder_->status();
  }
  if (ret != 0) {
    LOG_ERROR("Failed to train target builder, ret=%d", ret);
    return ret;
  }
  ret = target_builder_->build(std::move(threads), target_holder);
  if (merged_holder_ && merged_holder_->status() != 0) {
    return merged_holder_->status();
  }
  if (ret != 0) {
    LOG_ERROR("Failed to build target index, ret=%d", ret);
    return ret;
  }
  return 0;
}

INDEX_FACTORY_REGISTER_STREAMER_REDUCER_ALIAS(MixedStreamerReducer,
                                              MixedStreamerReducer);

}  // namespace core
}  // namespace zvec
