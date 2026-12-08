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
#include <algorithm>
#include <array>
#include <cstring>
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
  return create_flat_provider();
}

template <size_t BATCH_SIZE>
std::shared_ptr<FlatSearcherProvider<BATCH_SIZE>>
FlatSearcher<BATCH_SIZE>::create_flat_provider() const {
  if (!container_ || !meta_.element_size()) return nullptr;

  const auto mapping_segment = container_->get(FLAT_SEGMENT_MAPPING_SEG_ID);
  if (!mapping_segment) {
    LOG_ERROR("Failed to fetch segment %s",
              FLAT_SEGMENT_MAPPING_SEG_ID.c_str());
    return nullptr;
  }
  // Providers resolve keys through key_id_mapping_ or the persisted sorted
  // mapping segment. Verify the stored segment shape here.
  const size_t mapping_bytes = mapping_segment->data_size();
  if (mapping_bytes % sizeof(uint32_t) != 0 ||
      mapping_bytes / sizeof(uint32_t) !=
          features_segment_->data_size() / meta_.element_size()) {
    LOG_ERROR("Invalid data size %zu of mapping segment", mapping_bytes);
    return nullptr;
  }
  auto features = this->clone_features_segment();
  if (!features) return nullptr;
  return std::shared_ptr<FlatSearcherProvider<BATCH_SIZE>>(
      new (std::nothrow)
          FlatSearcherProvider<BATCH_SIZE>(this, std::move(features)));
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::load(IndexStorage::Pointer cntr,
                                   IndexMetric::Pointer measure) try {
  ailego::ElapsedTime stamp;
  if (!cntr) {
    return IndexError_InvalidArgument;
  }

  IndexMeta meta;
  int error_code = IndexHelper::DeserializeFromStorage(cntr.get(), &meta);
  if (error_code != 0) {
    LOG_ERROR(
        "Failed to deserialize index meta from container %s, error=%d, %s",
        cntr->name().c_str(), error_code, IndexError::What(error_code));
    return error_code;
  }

  const bool column_major_order = meta.major_order() == IndexMeta::MO_COLUMN;

  bool legacy_quantizer_layout = false;
  FlatDistanceMatrix<BATCH_SIZE> distance_matrix;
  if (quantizer_) {
    const auto &quantizer_meta = quantizer_->meta();
    const bool floating = quantizer_meta.data_type() == IndexMeta::DT_FP32 ||
                          quantizer_meta.data_type() == IndexMeta::DT_FP16;
    // IVF distance quantizers operate on already converted centroid records.
    // Legacy cosine records include the norm tail in dimension(), while Turbo
    // describes the same bytes as extra metadata.
    legacy_quantizer_layout = floating && meta.quantizer_name().empty() &&
                              quantizer_meta.quantizer_name().empty();
    if (column_major_order && !legacy_quantizer_layout) {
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
        meta.dimension() == quantizer_meta.dimension() &&
        meta.extra_meta_size() == quantizer_meta.extra_meta_size();
    const bool legacy_cosine_dimensions =
        legacy_quantizer_layout && meta.metric_name() == "Cosine" &&
        meta.extra_meta_size() == 0 &&
        quantizer_meta.extra_meta_size() == sizeof(float) &&
        meta.dimension() == quantizer_meta.dimension() +
                                sizeof(float) / quantizer_meta.unit_size();
    if (meta.meta_type() != IndexMeta::MT_DENSE ||
        meta.meta_type() != quantizer_meta.meta_type() ||
        meta.data_type() != quantizer_meta.data_type() ||
        (!same_dimensions && !legacy_cosine_dimensions) ||
        meta.unit_size() != quantizer_meta.unit_size() ||
        meta.element_size() != quantizer_meta.element_size() ||
        meta.element_size() !=
            quantizer_->quantized_datapoint_vector_length() ||
        meta.metric_name() != quantizer_meta.metric_name()) {
      LOG_ERROR("The quantizer is unmatched with index meta from container.");
      return IndexError_Mismatch;
    }
    if (legacy_quantizer_layout) {
      distance_matrix.initialize(quantizer_);
    }
    measure.reset();
  } else {
    if (!measure) {
      error_code = InitializeMetric(meta, &measure);
      if (error_code != 0) {
        LOG_ERROR("Failed to initialize index measure %s, error=%d, %s",
                  meta.metric_name().c_str(), error_code,
                  IndexError::What(error_code));
        return error_code;
      }
      if (measure->query_metric()) {
        measure = measure->query_metric();
      }
    } else if (!measure->is_matched(meta)) {
      LOG_ERROR(
          "The index measure is unmatched with index meta from container.");
      return IndexError_Mismatch;
    }
    distance_matrix.initialize(*measure);

    if (column_major_order) {
      if (!distance_matrix.is_valid()) {
        LOG_ERROR("Lack of distance functions to support column index.");
        return IndexError_Unsupported;
      }
    } else {
      if (!distance_matrix.is_valid(1, 1)) {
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
  auto features_segment = cntr->get(FLAT_SEGMENT_FEATURES_SEG_ID);
  if (!features_segment) {
    LOG_ERROR("Failed to fetch segment %s",
              FLAT_SEGMENT_FEATURES_SEG_ID.c_str());
    return IndexError_NoExist;
  }

  const size_t keys_size = keys_segment->data_size();
  if (keys_size % sizeof(uint64_t) != 0) {
    LOG_ERROR("Invalid data size %zu of keys segment", keys_size);
    return IndexError_InvalidLength;
  }

  const size_t keys_count = keys_size / sizeof(uint64_t);
  if (keys_count > kInvalidNodeId) return IndexError_InvalidFormat;
  const size_t feature_size = meta.element_size();
  const size_t features_size = features_segment->data_size();
  if (!feature_size || features_size % feature_size != 0 ||
      features_size / feature_size != keys_count) {
    LOG_ERROR("Invalid data size %zd of features segment",
              features_segment->data_size());
    return IndexError_Mismatch;
  }

  IndexStorage::MemoryBlock keys_block;
  if (keys_size && !cntr->vec_buffer_pool()) {
    if (keys_segment->read(0, keys_block, keys_size) != keys_size) {
      LOG_ERROR("Failed to read data (%zu bytes) from keys segment", keys_size);
      return keys_segment->read_error();
    }
    if (!keys_block.data()) return IndexError_ReadData;
  }

  auto mapping_segment = cntr->get(FLAT_SEGMENT_MAPPING_SEG_ID);
  if (!mapping_segment ||
      mapping_segment->data_size() != keys_count * sizeof(uint32_t)) {
    mapping_segment.reset();
  }

  bool use_id_map = true;
  params_.get(PARAM_FLAT_USE_ID_MAP, &use_id_map);
  std::shared_ptr<KeyIdMap> key_id_mapping;
  if (use_id_map && keys_count) {
    key_id_mapping =
        std::allocate_shared<KeyIdMap>(ailego::BudgetedAllocator<KeyIdMap>{});
    key_id_mapping->reserve(keys_count);

    // Release key reads before inserting into the budgeted map.
    std::array<key_t, 512> key_chunk;
    const auto *mapped_keys = static_cast<const char *>(keys_block.data());
    for (size_t first = 0; first < keys_count;) {
      const size_t count = std::min(keys_count - first, key_chunk.size());
      const size_t offset = first * sizeof(key_t);
      const char *chunk;
      if (mapped_keys) {
        chunk = mapped_keys + offset;
      } else {
        const size_t bytes = count * sizeof(key_t);
        if (keys_segment->fetch(offset, key_chunk.data(), bytes) != bytes) {
          return keys_segment->read_error();
        }
        chunk = reinterpret_cast<const char *>(key_chunk.data());
      }
      for (size_t i = 0; i < count; ++i) {
        key_t key;
        std::memcpy(&key, chunk + i * sizeof(key), sizeof(key));
        key_id_mapping->insert_or_assign(key,
                                         static_cast<node_id_t>(first + i));
      }
      first += count;
    }
  }

  meta_ = std::move(meta);
  column_major_order_ = column_major_order;
  legacy_quantizer_layout_ = legacy_quantizer_layout;
  distance_matrix_ = std::move(distance_matrix);
  measure_ = std::move(measure);
  features_segment_ = std::move(features_segment);
  keys_segment_ = std::move(keys_segment);
  keys_block_ = std::move(keys_block);
  mapping_segment_ = std::move(mapping_segment);
  key_id_mapping_ = std::move(key_id_mapping);
  monotonic_keys_state_.store(0, std::memory_order_relaxed);
  container_ = std::move(cntr);
  magic_ = IndexContext::GenerateMagic();
  stats_.set_loaded_count(keys_count);
  stats_.set_loaded_costtime(stamp.milli_seconds());
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::read_key(size_t index, key_t &key) const {
  return read_keys(index, &key, 1);
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::read_keys(size_t first_index, key_t *keys,
                                        size_t count) const {
  if (count == 0) return 0;
  if (!keys) return IndexError_InvalidArgument;
  const size_t total = key_count();
  if (!keys_segment_ || first_index > total || count > total - first_index) {
    return IndexError_OutOfRange;
  }
  const size_t offset = first_index * sizeof(key_t);
  const size_t bytes = count * sizeof(key_t);
  if (const auto *mapped = static_cast<const char *>(keys_block_.data())) {
    std::memcpy(keys, mapped + offset, bytes);
    return 0;
  }
  if (keys_segment_->fetch(offset, keys, bytes) != bytes) {
    return keys_segment_->read_error();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::read_mapping(size_t index, uint32_t &id) const {
  return read_mappings(index, &id, 1);
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::read_mappings(size_t first_index, uint32_t *ids,
                                            size_t count) const {
  if (count == 0) return 0;
  if (!ids) return IndexError_InvalidArgument;
  if (!mapping_segment_) return IndexError_OutOfRange;
  const size_t total = mapping_segment_->data_size() / sizeof(uint32_t);
  if (first_index > total || count > total - first_index) {
    return IndexError_OutOfRange;
  }
  const size_t offset = first_index * sizeof(uint32_t);
  const size_t bytes = count * sizeof(uint32_t);
  if (const auto *mapping = mapping_segment_->base_data()) {
    std::memcpy(ids, mapping + offset, bytes);
    return 0;
  }
  if (mapping_segment_->fetch(offset, ids, bytes) != bytes) {
    return mapping_segment_->read_error();
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::check_keys_strictly_monotonic(
    bool *strictly_monotonic) const {
  if (!strictly_monotonic) return IndexError_InvalidArgument;
  const uint8_t cached = monotonic_keys_state_.load(std::memory_order_relaxed);
  if (cached != 0) {
    *strictly_monotonic = (cached == 1);
    return 0;
  }
  const size_t total = key_count();
  if (total <= 1) {
    monotonic_keys_state_.store(1, std::memory_order_relaxed);
    *strictly_monotonic = true;
    return 0;
  }
  bool inc = true;
  bool dec = true;
  key_t prev = 0;
  bool has_prev = false;
  std::array<key_t, 512> chunk{};
  for (size_t pos = 0; pos < total;) {
    const size_t batch = std::min(chunk.size(), total - pos);
    const int ret = read_keys(pos, chunk.data(), batch);
    if (ret != 0) return ret;
    for (size_t i = 0; i < batch; ++i) {
      const key_t cur = chunk[i];
      if (has_prev) {
        if (cur <= prev) inc = false;
        if (cur >= prev) dec = false;
        if (!inc && !dec) {
          monotonic_keys_state_.store(2, std::memory_order_relaxed);
          *strictly_monotonic = false;
          return 0;
        }
      }
      prev = cur;
      has_prev = true;
    }
    pos += batch;
  }
  const bool mono = inc || dec;
  monotonic_keys_state_.store(mono ? 1 : 2, std::memory_order_relaxed);
  *strictly_monotonic = mono;
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::resolve_duplicate_last_row(
    key_t key, size_t start_pos, node_id_t *best) const {
  if (!best) return IndexError_InvalidArgument;
  const size_t count = key_count();
  size_t upper_lo = start_pos;
  size_t upper_hi = count;
  while (upper_lo < upper_hi) {
    const size_t mid = upper_lo + (upper_hi - upper_lo) / 2;
    uint32_t mid_id = 0;
    int ret = read_mapping(mid, mid_id);
    if (ret != 0) return ret;
    key_t mid_key = 0;
    ret = read_key(mid_id, mid_key);
    if (ret != 0) return ret;
    if (mid_key <= key) {
      upper_lo = mid + 1;
    } else {
      upper_hi = mid;
    }
  }
  std::array<uint32_t, 512> id_chunk{};
  for (size_t pos = start_pos; pos < upper_lo;) {
    const size_t batch = std::min(id_chunk.size(), upper_lo - pos);
    const int ret = read_mappings(pos, id_chunk.data(), batch);
    if (ret != 0) return ret;
    for (size_t i = 0; i < batch; ++i) {
      if (id_chunk[i] > *best) *best = id_chunk[i];
    }
    pos += batch;
  }
  return 0;
}

template <size_t BATCH_SIZE>
int FlatSearcher<BATCH_SIZE>::lookup_id(key_t key, node_id_t *out) const {
  if (!out) return IndexError_InvalidArgument;
  *out = kInvalidNodeId;
  if (key_id_mapping_) {
    const auto it = key_id_mapping_->find(key);
    if (it == key_id_mapping_->end()) return IndexError_NoExist;
    *out = it->second;
    return 0;
  }
  if (!keys_segment_) return IndexError_NoReady;
  const size_t count = keys_segment_->data_size() / sizeof(key_t);
  if (count == 0) return IndexError_NoExist;
  if (!mapping_segment_) return IndexError_NoReady;

  size_t lo = 0;
  size_t hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    uint32_t row_id = 0;
    int ret = read_mapping(mid, row_id);
    if (ret != 0) return ret;
    key_t mid_key = 0;
    ret = read_key(row_id, mid_key);
    if (ret != 0) return ret;
    if (mid_key < key) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo == count) return IndexError_NoExist;

  uint32_t row_id = 0;
  int ret = read_mapping(lo, row_id);
  if (ret != 0) return ret;
  key_t found_key = 0;
  ret = read_key(row_id, found_key);
  if (ret != 0) return ret;
  if (found_key != key) return IndexError_NoExist;

  // Match key_id_mapping_->insert_or_assign: return the largest row id if
  // duplicate keys exist in the sorted mapping.
  node_id_t best = row_id;
  if (lo + 1 < count) {
    uint32_t next_id = 0;
    ret = read_mapping(lo + 1, next_id);
    if (ret != 0) return ret;
    key_t next_key = 0;
    ret = read_key(next_id, next_key);
    if (ret != 0) return ret;
    if (next_key == key) {
      if (next_id > best) best = next_id;
      ret = resolve_duplicate_last_row(key, lo + 2, &best);
      if (ret != 0) return ret;
    }
  }
  *out = best;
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
  return bf_context->run_search(1, [&] {
    if (bf_context->group_by_search()) {
      return bf_context->group_by_search_impl(query, qmeta, 1);
    }
    return column_major_order_ ? bf_context->search_column(query, qmeta)
                               : bf_context->search_row(query, qmeta);
  });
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

  return bf_context->run_search(count, [&] {
    if (bf_context->group_by_search()) {
      return bf_context->group_by_search_impl(query, qmeta, count);
    }
    return column_major_order_ ? bf_context->search_column(query, qmeta, count)
                               : bf_context->search_row(query, qmeta, count);
  });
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

  return bf_context->run_search(count, [&] {
    return bf_context->search_bf_by_p_keys_impl(query, p_keys, qmeta, count);
  });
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
