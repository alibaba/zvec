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
#include "flat_searcher.h"
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_searcher.h>
#include "flat_distance_matrix.h"
#include "flat_searcher_context.h"
#include "flat_searcher_provider.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

template <size_t BATCH_SIZE>
IndexProvider::Pointer FlatSearcher<BATCH_SIZE>::create_provider() const {
  std::lock_guard<std::mutex> lock(mapping_mutex_);

  if (mapping_.empty()) {
    auto mapping_segment = container_->get(FLAT_SEGMENT_MAPPING_SEG_ID);
    if (!mapping_segment) {
      LOG_ERROR("Failed to fetch segment %s",
                FLAT_SEGMENT_MAPPING_SEG_ID.c_str());
      return nullptr;
    }

    if (mapping_segment->data_size() % sizeof(uint32_t) != 0) {
      LOG_ERROR("Invalid data size %zu of mapping segment",
                mapping_segment->data_size());
      return nullptr;
    }

    size_t mapping_count = mapping_segment->data_size() / sizeof(uint32_t);
    if (mapping_count * meta_.element_size() !=
        features_segment_->data_size()) {
      LOG_ERROR("Invalid data size %zd of mapping segment",
                features_segment_->data_size());
      return nullptr;
    }

    mapping_.resize(mapping_count);
    if (mapping_count && mapping_segment->fetch(0, mapping_.data(),
                                                mapping_segment->data_size()) !=
                             mapping_segment->data_size()) {
      LOG_ERROR("Failed to read data (%zu bytes) from mapping segment",
                mapping_segment->data_size());
      mapping_.clear();
      return nullptr;
    }
  }
  return IndexProvider::Pointer(new (std::nothrow)
                                    FlatSearcherProvider<BATCH_SIZE>(this));
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::load(IndexStorage::Pointer cntr,
                                   IndexMetric::Pointer measure) {
  ailego::ElapsedTime stamp;
  if (!cntr) {
    return IndexError_InvalidArgument;
  }

  int error_code = IndexHelper::DeserializeFromStorage(cntr.get(), &meta_);
  if (error_code != 0) {
    LOG_ERROR(
        "Failed to deserialize index meta from container %s, error=%d, %s",
        cntr->name().c_str(), error_code, IndexError::What(error_code));
    return error_code;
  }

  column_major_order_ = (meta_.major_order() == IndexMeta::MO_COLUMN);

  legacy_quantizer_layout_ = false;
  distance_matrix_ = {};
  if (quantizer_) {
    const auto &quantizer_meta = quantizer_->meta();
    const bool floating = quantizer_meta.data_type() == IndexMeta::DT_FP32 ||
                          quantizer_meta.data_type() == IndexMeta::DT_FP16;
    // IVF distance quantizers operate on already converted centroid records.
    // Legacy cosine records include the norm tail in dimension(), while Turbo
    // describes the same bytes as extra metadata.
    legacy_quantizer_layout_ = floating && meta_.quantizer_name().empty() &&
                               quantizer_meta.quantizer_name().empty();
    if (column_major_order_ && !legacy_quantizer_layout_) {
      LOG_ERROR("Quantizer distance does not support column index.");
      return IndexError_Unsupported;
    }
    // Flat requires the same physical record layout for data and queries.
    if (quantizer_->quantized_query_vector_length() !=
        quantizer_->quantized_datapoint_vector_length()) {
      LOG_ERROR("Quantizer query layout does not support flat index.");
      return IndexError_Unsupported;
    }
    const bool same_dimensions =
        meta_.dimension() == quantizer_meta.dimension() &&
        meta_.extra_meta_size() == quantizer_meta.extra_meta_size();
    const bool legacy_cosine_dimensions =
        legacy_quantizer_layout_ && meta_.metric_name() == "Cosine" &&
        meta_.extra_meta_size() == 0 &&
        quantizer_meta.extra_meta_size() == sizeof(float) &&
        meta_.dimension() == quantizer_meta.dimension() +
                                 sizeof(float) / quantizer_meta.unit_size();
    if (meta_.meta_type() != IndexMeta::MT_DENSE ||
        meta_.meta_type() != quantizer_meta.meta_type() ||
        meta_.data_type() != quantizer_meta.data_type() ||
        (!same_dimensions && !legacy_cosine_dimensions) ||
        meta_.unit_size() != quantizer_meta.unit_size() ||
        meta_.element_size() != quantizer_meta.element_size() ||
        meta_.element_size() !=
            quantizer_->quantized_datapoint_vector_length() ||
        meta_.metric_name() != quantizer_meta.metric_name()) {
      LOG_ERROR("The quantizer is unmatched with index meta from container.");
      return IndexError_Mismatch;
    }
    if (legacy_quantizer_layout_) {
      distance_matrix_.initialize(quantizer_);
    }
    measure_.reset();
  } else {
    if (!measure) {
      error_code = InitializeMetric(meta_, &measure_);
      if (error_code != 0) {
        LOG_ERROR("Failed to initialize index measure %s, error=%d, %s",
                  meta_.metric_name().c_str(), error_code,
                  IndexError::What(error_code));
        return error_code;
      }
      if (measure_->query_metric()) {
        measure_ = measure_->query_metric();
      }
    } else {
      if (!measure->is_matched(meta_)) {
        LOG_ERROR(
            "The index measure is unmatched with index meta from container.");
        return IndexError_Mismatch;
      }
      measure_ = std::move(measure);
    }
    distance_matrix_.initialize(*measure_);

    if (column_major_order_) {
      if (!distance_matrix_.is_valid()) {
        LOG_ERROR("Lack of distance functions to support column index.");
        return IndexError_Unsupported;
      }
    } else {
      if (!distance_matrix_.is_valid(1, 1)) {
        LOG_ERROR("Lack of distance functions to support row index.");
        return IndexError_Unsupported;
      }
    }
  }

  auto keys_segment = cntr->get(FLAT_SEGMENT_KEYS_SEG_ID);
  if (!keys_segment) {
    LOG_ERROR("Failed to fetch segment %s", FLAT_SEGMENT_KEYS_SEG_ID.c_str());
    return IndexError_NoExist;
  }
  features_segment_ = cntr->get(FLAT_SEGMENT_FEATURES_SEG_ID);
  if (!features_segment_) {
    LOG_ERROR("Failed to fetch segment %s", FLAT_SEGMENT_KEYS_SEG_ID.c_str());
    return IndexError_NoExist;
  }

  if (keys_segment->data_size() % sizeof(uint64_t) != 0) {
    LOG_ERROR("Invalid data size %zu of keys segment",
              keys_segment->data_size());
    return IndexError_InvalidLength;
  }

  size_t keys_count = keys_segment->data_size() / sizeof(uint64_t);
  if (keys_count * meta_.element_size() != features_segment_->data_size()) {
    LOG_ERROR("Invalid data size %zd of features segment",
              features_segment_->data_size());
    return IndexError_Mismatch;
  }

  slot_positions_.clear();
  if (auto slots = cntr->get(FLAT_SEGMENT_SLOTS_SEG_ID)) {
    if (keys_count >= UINT32_MAX ||
        slots->data_size() != (keys_count + 1) * sizeof(uint32_t))
      return IndexError_InvalidFormat;
    slot_positions_.resize(keys_count + 1);
    if (slots->fetch(0, slot_positions_.data(), slots->data_size()) !=
        slots->data_size())
      return slots->read_error();
    if (slot_positions_.back() <= keys_count ||
        std::adjacent_find(slot_positions_.begin(), slot_positions_.end(),
                           std::greater_equal<uint32_t>()) !=
            slot_positions_.end())
      return IndexError_InvalidFormat;
  } else if (cntr->has(FLAT_SEGMENT_SLOTS_SEG_ID)) {
    return IndexError_ReadData;
  }

  keys_block_.reset();
  if (keys_count &&
      (keys_segment->read(0, keys_block_, keys_segment->data_size()) !=
           keys_segment->data_size() ||
       !keys_block_.data())) {
    LOG_ERROR("Failed to read data (%zu bytes) from keys segment",
              keys_segment->data_size());
    return IndexError_ReadData;
  }
  keys_ = static_cast<const uint64_t *>(keys_block_.data());

  size_t live_count = 0;
  key_id_mapping_.clear();
  for (size_t i = 0; i < keys_count; i++) {
    // Older dumps stored a feature row for every empty slot.
    if (keys_[i] == kInvalidKey) continue;
    ++live_count;
    key_id_mapping_[keys_[i]] = i;
  }

  container_ = cntr;
  magic_ = IndexContext::GenerateMagic();
  feature_count_ = keys_count;
  stats_.set_loaded_count(live_count);
  stats_.set_loaded_costtime(stamp.milli_seconds());
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::check_query_meta(
    const IndexQueryMeta &qmeta) const {
  if (legacy_quantizer_layout_) {
    if (qmeta.meta_type() != meta_.meta_type() ||
        qmeta.data_type() != meta_.data_type() ||
        qmeta.dimension() != meta_.dimension() ||
        qmeta.unit_size() != meta_.unit_size() ||
        qmeta.extra_meta_size() != meta_.extra_meta_size() ||
        qmeta.element_size() != quantizer_->quantized_query_vector_length()) {
      LOG_ERROR("The query meta is unmatched with stored centroid records.");
      return IndexError_Mismatch;
    }
  } else if (quantizer_) {
    const auto &quantizer_meta = quantizer_->meta();
    if (qmeta.meta_type() != quantizer_meta.meta_type() ||
        qmeta.data_type() != quantizer_meta.data_type() ||
        qmeta.dimension() != quantizer_meta.dimension() ||
        qmeta.unit_size() != quantizer_meta.unit_size() ||
        qmeta.quantize_type() != static_cast<uint32_t>(quantizer_->type()) ||
        qmeta.extra_meta_size() != quantizer_meta.extra_meta_size() ||
        qmeta.element_size() != quantizer_->quantized_query_vector_length()) {
      LOG_ERROR("The query meta is unmatched with the quantizer.");
      return IndexError_Mismatch;
    }
  } else {
    ailego_assert(measure_->is_matched(meta_, qmeta));
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::search_impl(const void *query,
                                          const IndexQueryMeta &qmeta,
                                          Context::Pointer &context) const {
  if (!container_) return IndexError_NoReady;
  ailego_assert(query && !!context);
  int error_code = this->check_query_meta(qmeta);
  if (error_code != 0) {
    return error_code;
  }

  FlatSearcherContext<BATCH_SIZE> *bf_context =
      dynamic_cast<FlatSearcherContext<BATCH_SIZE> *>(context.get());
  if (!bf_context) {
    LOG_ERROR("Invalid brute-force searcher context");
    return IndexError_InvalidArgument;
  }

  if (bf_context->magic() != magic_) {
    bf_context->reset(this);
  }
  if (!bf_context->threshold_is_valid()) return IndexError_NoReady;
  if (bf_context->group_by_search()) {
    return bf_context->group_by_search_impl(query, qmeta, 1);
  } else {
    return (column_major_order_ ? bf_context->search_column(query, qmeta)
                                : bf_context->search_row(query, qmeta));
  }
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::search_impl(const void *query,
                                          const IndexQueryMeta &qmeta,
                                          uint32_t count,
                                          Context::Pointer &context) const {
  if (!container_) return IndexError_NoReady;
  ailego_assert(query && count && !!context);
  int error_code = this->check_query_meta(qmeta);
  if (error_code != 0) {
    return error_code;
  }

  FlatSearcherContext<BATCH_SIZE> *bf_context =
      dynamic_cast<FlatSearcherContext<BATCH_SIZE> *>(context.get());
  if (!bf_context) {
    LOG_ERROR("Invalid brute-force searcher context");
    return IndexError_InvalidArgument;
  }

  if (bf_context->magic() != magic_) {
    bf_context->reset(this);
  }

  if (!bf_context->threshold_is_valid()) return IndexError_NoReady;

  if (bf_context->group_by_search()) {
    return bf_context->group_by_search_impl(query, qmeta, count);
  } else {
    return (column_major_order_ ? bf_context->search_column(query, qmeta, count)
                                : bf_context->search_row(query, qmeta, count));
  }
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::search_bf_by_p_keys_impl(
    const void *query, const std::vector<std::vector<uint64_t>> &p_keys,
    const IndexQueryMeta &qmeta, uint32_t count,
    Context::Pointer &context) const {
  if (!container_) return IndexError_NoReady;
  ailego_assert(query && count && !!context);
  int error_code = this->check_query_meta(qmeta);
  if (error_code != 0) {
    return error_code;
  }

  if (ailego_unlikely(p_keys.size() != count)) {
    LOG_ERROR("The size of p_keys is not equal to count");
    return IndexError_InvalidArgument;
  }

  FlatSearcherContext<BATCH_SIZE> *bf_context =
      dynamic_cast<FlatSearcherContext<BATCH_SIZE> *>(context.get());
  if (!bf_context) {
    LOG_ERROR("Invalid brute-force searcher context");
    return IndexError_InvalidArgument;
  }

  if (bf_context->magic() != magic_) {
    bf_context->reset(this);
  }

  if (!bf_context->threshold_is_valid()) return IndexError_NoReady;

  return bf_context->search_bf_by_p_keys_impl(query, p_keys, qmeta, count);
}

template <size_t BATCH_SIZE>
IndexSearcher::Context::Pointer FlatSearcher<BATCH_SIZE>::create_context()
    const {
  if (!container_) return nullptr;
  return IndexSearcher::Context::Pointer(
      new FlatSearcherContext<BATCH_SIZE>(this));
}

INDEX_FACTORY_REGISTER_SEARCHER_ALIAS(LinearSearcher, FlatSearcher<32>);
INDEX_FACTORY_REGISTER_SEARCHER_ALIAS(FlatSearcher, FlatSearcher<32>);
INDEX_FACTORY_REGISTER_SEARCHER_ALIAS(FlatSearcher16, FlatSearcher<16>);
INDEX_FACTORY_REGISTER_SEARCHER_ALIAS(FlatSearcher32, FlatSearcher<32>);
}  // namespace core
}  // namespace zvec
