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
#include <new>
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
#include "utility/stable_vector_holder.h"

namespace zvec {
namespace core {

namespace {

bool CanCopyReformedVectors(const IndexMeta &source, const IndexMeta &target) {
  const auto &name = source.reformer_name();
  // Uniform scales and storage-backed rotations can differ between indexes.
  // Only these encodings are defined entirely by the stored layout.
  const bool stateless =
      name == "HalfFloatReformer" || name == "HalfFloatSparseReformer" ||
      name == "RawUint8Reformer" || name == "CosineNormalizeReformer" ||
      name == "CosineFp32Reformer" || name == "CosineFp16Reformer" ||
      name == "CosineHalfFloatReformer" || name == "CosineRawFp16Reformer";
  return stateless && name == target.reformer_name() &&
         source.reformer_revision() == target.reformer_revision() &&
         source.reformer_params().empty() && target.reformer_params().empty() &&
         source.meta_type() == target.meta_type() &&
         source.data_type() == target.data_type() &&
         source.dimension() == target.dimension() &&
         source.unit_size() == target.unit_size() &&
         source.extra_meta_size() == target.extra_meta_size();
}
struct SnapshotMemoryOwner {
  ailego::MemoryReservation memory_;
};

// Budgeted owned multi-pass snapshot for builders that must not read external
// sources during dump() (e.g. overwriting an existing target file). Inherits
// SnapshotMemoryOwner first so memory_ is released only after features_ is
// freed, and implements StableVectorHolder so IVFBuilder borrows vectors
// without a second copy.
template <IndexMeta::DataType DT>
class BudgetedStableMultiPassHolder
    : private SnapshotMemoryOwner,
      public MultiPassIndexHolder<DT>,
      public StableVectorHolder,
      public std::enable_shared_from_this<BudgetedStableMultiPassHolder<DT>> {
 public:
  using MultiPassIndexHolder<DT>::MultiPassIndexHolder;

  void reserve_budgeted(size_t count, size_t element_size) {
    const size_t entry_bytes =
        sizeof(typename decltype(this->features_)::value_type);
    const size_t per_row = entry_bytes + element_size;
    if (count > 0 && per_row > std::numeric_limits<size_t>::max() / count) {
      throw std::bad_alloc();
    }
    budget_memory_ = true;
    memory_.add_for_allocation(count * per_row, [&] { this->reserve(count); });
  }

  bool budget_borrowed_tables() const override {
    return budget_memory_;
  }

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return IndexError_InvalidArgument;
    auto owner = this->weak_from_this().lock();
    if (!owner) return IndexError_NoReady;
    *lifetime = std::move(owner);
    return 0;
  }

 private:
  bool budget_memory_{false};
};

template <IndexMeta::DataType DT, typename T>
int MaterializeMergedInput(const MergedProviderIndexHolder::Pointer &source,
                           bool budget_memory, IndexHolder::Pointer *output) {
  auto snapshot =
      std::make_shared<BudgetedStableMultiPassHolder<DT>>(source->dimension());
  if (budget_memory) {
    snapshot->reserve_budgeted(source->count(), source->element_size());
  } else {
    snapshot->reserve(source->count());
  }
  IndexHolder::Iterator::Pointer iter;
  if (const int iter_ret = CreateHolderIterator(source.get(), &iter);
      iter_ret != 0) {
    return iter_ret;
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
  *output = std::move(snapshot);
  return 0;
}

}  // namespace

int MixedStreamerReducer::init(const ailego::Params &params) {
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
  last_layout_source_.reset();
  streamers_.clear();
  source_streamers_reformers_.clear();
  source_streamers_quantizers_.clear();
  source_streamers_sessions_.clear();
  merged_holder_.reset();
  document_output_base_.reset();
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
  return feed_streamer_with_reformer_session(std::move(streamer), reformer,
                                             quantizer, nullptr);
}

int MixedStreamerReducer::feed_streamer_with_reformer_session(
    IndexStreamer::Pointer streamer, const IndexReformer::Pointer &reformer,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer,
    const std::shared_ptr<const std::atomic<bool>> &session_active) {
  return feed_streamer(std::move(streamer), reformer, quantizer, session_active,
                       false);
}

int MixedStreamerReducer::feed_streamer(
    IndexStreamer::Pointer streamer, const IndexReformer::Pointer &reformer,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer,
    const std::shared_ptr<const std::atomic<bool>> &session_active,
    bool slots_only) {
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
      // The merged holder checks the decoded vector layout.
      return true;
    }
    if (!slots_only && last_layout_source_) {
      const auto &last_meta = last_layout_source_->meta();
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

  if (!slots_only) last_layout_source_ = streamer;
  streamers_.push_back(streamer);
  source_streamers_reformers_.push_back(reformer);
  source_streamers_quantizers_.push_back(quantizer);
  source_streamers_sessions_.push_back(session_active);

  state_ = STATE_FEED;
  return 0;
}

int MixedStreamerReducer::reduce(const IndexFilter &filter) {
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

  std::vector<int> add_results(num_of_add_threads_, -1);
  auto add_group = thread_pool_->make_group();

  std::vector<int> read_results(streamers_.size(), -1);
  // TODO: use id instead of key
  // When merging into a non-empty target (e.g. reusing one input as base),
  // append new docs after the existing ones instead of overwriting from 0.
  uint64_t id_offset = 0;
  uint32_t next_id = 0;
  if (is_sparse_) {
    if (auto target = target_streamer_->create_sparse_provider())
      next_id = target->slot_count();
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
      id_offset += provider->slot_count();
    }

    sparse_mt_list_.done();
  } else {
    if (auto target = target_streamer_->create_provider())
      next_id = target->slot_count();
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
      id_offset += provider->slot_count();
    }

    mt_list_.done();
  }
  add_group->wait_finish();

  auto check_results = [](const std::vector<int> &results) -> bool {
    return std::all_of(std::begin(results), std::end(results),
                       [](int item) { return item == 0; });
  };

  const auto read_error = std::find_if(read_results.begin(), read_results.end(),
                                       [](int item) { return item != 0; });
  if (read_error != read_results.end()) {
    LOG_ERROR("Get vector from entities failed");
    return *read_error;
  }

  if (!check_results(add_results)) {
    LOG_ERROR("add vector failed");
    return IndexError_Runtime;
  }

  // A NULL tail has no add() call to grow the target's slot range.
  size_t slots = 0;
  if (is_sparse_) {
    auto provider = target_streamer_->create_sparse_provider();
    if (!provider) return IndexError_Runtime;
    slots = provider->slot_count();
  } else {
    auto provider = target_streamer_->create_provider();
    if (!provider) return IndexError_Runtime;
    slots = provider->slot_count();
  }
  if (slots < next_id) {
    const int ret = target_streamer_->reserve_slots(next_id);
    if (ret != 0) return ret;
  }
  stats_.set_reduced_costtime(timer.seconds());
  state_ = STATE_REDUCE;

  LOG_INFO("End brute force reduce. cost time: [%zu]s",
           (size_t)timer.seconds());
  return 0;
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
                                   const uint64_t id_offset,
                                   uint32_t *next_id) {
  const auto &streamer = streamers_[source_streamer_index];
  const auto &reformer = source_streamers_reformers_[source_streamer_index];
  const auto &quantizer = source_streamers_quantizers_[source_streamer_index];
  const IndexQueryMeta source_streamer_query_meta{streamer->meta().data_type(),
                                                  streamer->meta().dimension()};

  const bool need_revert =
      reformer &&
      !CanCopyReformedVectors(streamer->meta(), target_streamer_->meta());

  // Whether the bytes handed to add_vec are still in the original input
  // format and must be re-encoded (quantized/converted) by the target.
  // True for reverted legacy vectors, dequantized turbo vectors and plain
  // sources whose stored format already is the original one; false for raw
  // copies from a source whose stored layout matches the target.
  bool need_encode = need_revert || reformer == nullptr;
  if (quantizer != nullptr) {
    // Quantizer-encoded records can be copied raw only into an identical
    // target layout, including the metric: INT4 IP and L2 tails have the
    // same size but different meanings. Otherwise dequantize to the original
    // format.
    const auto &source_meta = streamer->meta();
    const auto &target_meta = target_streamer_->meta();
    const bool same_layout =
        target_builder_ == nullptr && !quantizer->require_train() &&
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
  IndexProvider::Iterator::Pointer iterator = provider->create_slot_iterator();
  if (!iterator) {
    LOG_ERROR("Failed to create source provider iterator, index=%zu",
              source_streamer_index);
    return IndexError_Runtime;
  }

  size_t ordinal = 0;
  while (iterator->is_valid()) {
    if (iterator->status() != 0) {
      return iterator->status();
    }
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("read_vec cancelled.");
      return 0;
    }
    const uint64_t key = iterator->key();
    if (iterator->status() != 0) {
      return iterator->status();
    }
    const auto document_id = key == UINT64_MAX ? ordinal : key;
    if (document_id > UINT64_MAX - id_offset) return IndexError_Overflow;
    const bool excluded =
        merged_holder_ ? !merged_holder_->keep(source_streamer_index, ordinal)
                       : filter(document_id + id_offset);
    ++ordinal;
    if (excluded) {
      (*stats_.mutable_filtered_count())++;
      iterator->next();
      continue;
    }
    if (*next_id == UINT32_MAX) return IndexError_Overflow;
    const uint32_t output_id = (*next_id)++;
    if (key == UINT64_MAX) {
      iterator->next();
      continue;
    }

    const void *vector_data = iterator->data();
    if (iterator->status() != 0) {
      return iterator->status();
    }
    if (!vector_data) {
      LOG_ERROR("Failed to read source vector, index=%zu key=%zu",
                source_streamer_index, static_cast<size_t>(iterator->key()));
      return IndexError_ReadData;
    }

    std::vector<uint8_t> bytes;
    bool needs_convert = false;
    if (quantizer != nullptr && need_encode) {
      std::string original_vector;
      if (quantizer->dequantize(vector_data, source_streamer_query_meta,
                                &original_vector) != 0) {
        LOG_ERROR("Failed to dequantize the vector, index=%zu key=%zu",
                  source_streamer_index, static_cast<size_t>(iterator->key()));
        return IndexError_Runtime;
      }
      bytes.resize(original_vector.size());
      memcpy(bytes.data(), original_vector.data(), bytes.size());
      needs_convert = true;
    } else if (need_revert) {
      std::string new_vector;
      if (reformer->revert(vector_data, source_streamer_query_meta,
                           &new_vector) != 0) {
        LOG_ERROR("Failed to revert the vector");
        return IndexError_Runtime;
      }
      bytes.resize(new_vector.size());
      memcpy(bytes.data(), new_vector.data(), bytes.size());
      needs_convert = true;
    } else {
      // TODO: eliminate the copy
      bytes.resize(provider->element_size());
      memcpy(bytes.data(), vector_data, bytes.size());
      needs_convert = need_encode;
    }

    if (!mt_list_.produce(
            VectorItem(output_id, std::move(bytes), needs_convert))) {
      LOG_ERROR("Produce vector to queue failed. key[%lu]",
                (size_t)iterator->key());
      return IndexError_Runtime;
    }
    iterator->next();
  }
  if (iterator->status() != 0) return iterator->status();
  return ordinal == provider->slot_count() ? 0 : IndexError_Mismatch;
}

void MixedStreamerReducer::add_vec(int *result) {
  ailego::ElapsedTime timer;
  auto target_streamer_context = target_streamer_->create_context();
  auto target_streamer_query_meta = IndexQueryMeta{
      IndexMeta::MetaType::MT_DENSE, target_streamer_->meta().data_type(),
      target_streamer_->meta().dimension()};
  // Quantizer-encoded layouts append an extra meta tail per record
  // (e.g. turbo Int8Quantizer); without it the element size would not match
  // the streamer meta and every add would be rejected.
  target_streamer_query_meta.set_extra_meta_size(
      target_streamer_->meta().extra_meta_size());

  AILEGO_DEFER([&]() {
    // make producer quit
    mt_list_.done();
  });

  VectorItem vector_item;
  while (mt_list_.consume(&vector_item)) {
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("add_vec cancelled.");
      return;
    }

    const void *vector = vector_item.vec_.data();
    std::string new_vector;
    IndexQueryMeta add_meta = target_streamer_query_meta;

    if (vector_item.needs_convert_) {
      // Bytes are still in the original input format; re-encode them into
      // the target layout. A target without quantizer or reformer stores
      // the original format directly, so no encoding is needed.
      if (target_streamer_quantizer_ != nullptr) {
        new_vector.resize(
            target_streamer_quantizer_->quantized_datapoint_vector_length());
        target_streamer_quantizer_->quantize_data(vector, new_vector.data());
        vector = new_vector.data();
        add_meta.set_meta(
            target_streamer_query_meta.data_type(),
            target_streamer_query_meta.dimension(),
            static_cast<uint32_t>(target_streamer_quantizer_->type()),
            target_streamer_query_meta.extra_meta_size());
      } else if (target_streamer_reformer_ != nullptr) {
        IndexQueryMeta new_meta;
        if (target_streamer_reformer_->convert(vector, original_query_meta_,
                                               &new_vector, &new_meta) != 0) {
          LOG_ERROR("Failed to transform vector");
          *result = IndexError_Runtime;
          return;
        }
        vector = new_vector.data();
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
}

void MixedStreamerReducer::add_sparse_vec(int *result) {
  ailego::ElapsedTime timer;
  auto target_streamer_context = target_streamer_->create_context();
  auto target_streamer_query_meta = IndexQueryMeta{
      IndexMeta::MetaType::MT_SPARSE,
      target_streamer_->meta().data_type(),
  };

  AILEGO_DEFER([&]() {
    // make producer quit
    sparse_mt_list_.done();
  });

  SparseVectorItem sparse_vector_item;
  while (sparse_mt_list_.consume(&sparse_vector_item)) {
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("add_sparse_vec cancelled.");
      return;
    }
    auto sparse_count = sparse_vector_item.sparse_indices_.size();
    auto indices = sparse_vector_item.sparse_indices_.data();
    auto values = sparse_vector_item.sparse_values_.data();

    std::string converted_sparse_values_buffer;
    auto add_meta = target_streamer_query_meta;
    if (sparse_vector_item.needs_convert_) {
      IndexQueryMeta new_meta;
      if (target_streamer_reformer_->convert(
              sparse_count, indices, values, original_query_meta_,
              &converted_sparse_values_buffer, &new_meta) != 0) {
        LOG_ERROR("Failed to transform vector");
        *result = IndexError_Runtime;
        return;
      }
      values = converted_sparse_values_buffer.data();
      add_meta = new_meta;
    }

    // TODO: use id instead of key
    int ret = target_streamer_->add_with_id_impl(
        (uint32_t)sparse_vector_item.pkey_, sparse_count, indices, values,
        add_meta, target_streamer_context);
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
}


int MixedStreamerReducer::read_sparse_vec(
    size_t source_streamer_index, const IndexSparseProvider::Pointer &provider,
    const IndexFilter &filter, const uint64_t id_offset, uint32_t *next_id) {
  const auto &streamer = streamers_[source_streamer_index];
  const auto &reformer = source_streamers_reformers_[source_streamer_index];
  const bool need_revert =
      reformer &&
      !CanCopyReformedVectors(streamer->meta(), target_streamer_->meta());
  const bool need_convert =
      target_streamer_reformer_ && (!reformer || need_revert);

  if (!provider) return IndexError_Runtime;
  IndexStreamer::SparseProvider::Iterator::Pointer iterator =
      provider->create_slot_iterator();
  if (!iterator) return IndexError_Runtime;

  size_t ordinal = 0;
  while (iterator->is_valid()) {
    if (iterator->status() != 0) return iterator->status();
    if (stop_flag_ != nullptr && stop_flag_->load(std::memory_order_relaxed)) {
      LOG_DEBUG("read_sparse_vec cancelled.");
      return 0;
    }
    const auto key = iterator->key();
    if (iterator->status() != 0) return iterator->status();
    const auto document_id = key == UINT64_MAX ? ordinal : key;
    if (document_id > UINT64_MAX - id_offset) return IndexError_Overflow;
    ++ordinal;
    if (filter(document_id + id_offset)) {
      (*stats_.mutable_filtered_count())++;
      iterator->next();
      continue;
    }
    if (*next_id == UINT32_MAX) return IndexError_Overflow;
    const uint32_t output_id = (*next_id)++;
    if (key == UINT64_MAX) {
      iterator->next();
      continue;
    }

    const auto sparse_count = iterator->sparse_count();
    if (iterator->status() != 0) return iterator->status();
    const auto *indices = sparse_count ? iterator->sparse_indices() : nullptr;
    if (iterator->status() != 0) return iterator->status();
    const auto *values = sparse_count ? iterator->sparse_data() : nullptr;
    if (iterator->status() != 0) return iterator->status();
    if (sparse_count && (!indices || !values)) return IndexError_ReadData;

    std::vector<uint32_t> sparse_indices;
    if (sparse_count) sparse_indices.assign(indices, indices + sparse_count);
    std::string sparse_values;
    if (need_revert) {
      if (reformer->revert(sparse_count, indices, values,
                           {
                               IndexMeta::MetaType::MT_SPARSE,
                               streamer->meta().data_type(),
                           },
                           &sparse_values) != 0) {
        LOG_ERROR("Failed to revert the sparse vector");
        return IndexError_Runtime;
      }
    } else if (sparse_count) {
      sparse_values.assign(static_cast<const char *>(values),
                           sparse_count * streamer->meta().unit_size());
    }

    // TODO: use id instead of key
    if (!sparse_mt_list_.produce(
            SparseVectorItem(output_id, std::move(sparse_indices),
                             std::move(sparse_values), need_convert))) {
      LOG_ERROR("Produce vector to queue failed. key[%lu]",
                (size_t)iterator->key());
      return IndexError_Runtime;
    }
    iterator->next();
  }
  if (iterator->status() != 0) return iterator->status();
  return ordinal == provider->slot_count() ? 0 : IndexError_Mismatch;
}

bool MixedStreamerReducer::reads_during_dump() const {
  return (!params_.has(
              PARAM_MIXED_STREAMER_REDUCER_ALLOW_DEFERRED_DUMP_READS) ||
          params_.get_as_bool(
              PARAM_MIXED_STREAMER_REDUCER_ALLOW_DEFERRED_DUMP_READS)) &&
         (target_builder_->name() == "IVFBuilder" ||
          target_builder_->name() == "DiskAnnBuilder");
}

int MixedStreamerReducer::plan_builder_merge(const IndexFilter &filter) try {
  if (merged_holder_) return 0;
  const bool budget_build_input =
      (!params_.has(PARAM_MIXED_STREAMER_REDUCER_BUDGET_BUILD_INPUT) ||
       params_.get_as_bool(PARAM_MIXED_STREAMER_REDUCER_BUDGET_BUILD_INPUT)) &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  const bool prefer_ordinal_input =
      reads_during_dump() &&
      params_.get_as_bool(PARAM_MIXED_STREAMER_REDUCER_PREFER_ORDINAL_INPUT) &&
      ailego::MemoryLimitPool::get_instance().capacity() != 0;
  ailego::MemoryReservation source_memory;
  if (budget_build_input) {
    source_memory.add_array(streamers_.size(),
                            sizeof(MergedProviderIndexHolder::Source));
  }
  std::vector<MergedProviderIndexHolder::Source> sources;
  sources.reserve(streamers_.size());

  for (size_t i = 0; i < streamers_.size(); ++i) {
    MergedProviderIndexHolder::Source source;
    source.owner = streamers_[i];
    source.reformer = source_streamers_reformers_[i];
    source.quantizer = source_streamers_quantizers_[i];
    source.session_active = source_streamers_sessions_[i];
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
      prefer_ordinal_input, budget_build_input, document_output_base_);
  int ret = holder->init(filter, stop_flag_);
  if (ret == 0) merged_holder_ = std::move(holder);
  return ret;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MixedStreamerReducer::reduce_with_builder(const IndexFilter &filter) try {
  int ret = plan_builder_merge(filter);
  if (ret != 0) return ret;
  const auto holder = merged_holder_;
  stats_.set_filtered_count(holder->filtered_count());

  AILEGO_DEFER([&]() { holder->set_stop_flag(nullptr); });
  IndexHolder::Pointer target_holder = holder;
  // IVF and DiskAnn propagate source read failures during dump.
  // Other builders retain an owned multipass snapshot, as before, so their
  // dump paths never depend on a source provider or its deferred error state.
  if (!reads_during_dump()) {
    const bool budget_materialized_input =
        params_.get_as_bool(
            PARAM_MIXED_STREAMER_REDUCER_BUDGET_MATERIALIZED_INPUT) &&
        ailego::MemoryLimitPool::get_instance().capacity() != 0;
    switch (holder->data_type()) {
      case IndexMeta::DataType::DT_FP32:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_FP32, float>(
            holder, budget_materialized_input, &target_holder);
        break;
      case IndexMeta::DataType::DT_FP16:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_FP16,
                                     ailego::Float16>(
            holder, budget_materialized_input, &target_holder);
        break;
      case IndexMeta::DataType::DT_INT8:
        ret = MaterializeMergedInput<IndexMeta::DataType::DT_INT8, int8_t>(
            holder, budget_materialized_input, &target_holder);
        break;
      default:
        ret = IndexError_Unsupported;
        break;
    }
    if (ret != 0) {
      return ret;
    }
    // Owned snapshot no longer references source providers.
    merged_holder_.reset();
  }
  target_holder->set_slot_count(holder->slot_count());
  return this->index_build(std::move(target_holder));
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int MixedStreamerReducer::index_build(IndexHolder::Pointer target_holder) {
  auto threads =
      std::make_shared<BorrowedSingleQueueIndexThreads>(*thread_pool_);
  const auto slot_count = target_holder->slot_count();
  if (target_builder_converter_) {
    int ret = core::IndexConverter::TrainAndTransform(target_builder_converter_,
                                                      target_holder, threads);
    if (merged_holder_ && merged_holder_->status() != 0) {
      return merged_holder_->status();
    }
    if (ret != 0) {
      LOG_ERROR("Failed to convert target holder, ret=%d", ret);
      return ret;
    }
    target_holder = target_builder_converter_->result();
    if (!target_holder) {
      LOG_ERROR("Target builder converter returned a null holder");
      return core::IndexError_Runtime;
    }
  }
  target_holder->set_slot_count(slot_count);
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
