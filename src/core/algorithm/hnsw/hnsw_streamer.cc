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
#include "hnsw_streamer.h"
#include <iostream>
#include <ailego/internal/cpu_features.h>
#include <ailego/pattern/defer.h>
#include <ailego/utility/memory_helper.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include <turbo/quantizer/quantizer.h>
#include "utility/sparse_utility.h"
#include "utility/streamer_key_mode.h"
#include "hnsw_algorithm.h"
#include "hnsw_context.h"
#include "hnsw_dist_calculator.h"
#include "hnsw_index_provider.h"

namespace zvec {
namespace core {

namespace {

using TurboQuantizer = zvec::turbo::Quantizer;

// Adapt Turbo's typed operations to the callbacks used by graph traversal.
template <auto Distance, auto BatchDistance>
void BindTurboDistances(TurboQuantizer::Pointer quantizer,
                        IndexMetric::MatrixDistance &distance,
                        IndexMetric::MatrixBatchDistance &batch_distance) {
  distance = [quantizer](const void *lhs, const void *rhs, size_t, float *out) {
    *out = ((*quantizer).*Distance)(lhs, rhs);
  };
  batch_distance = [quantizer](const void **vectors, const void *query,
                               size_t count, size_t, float *out,
                               const void **) {
    ((*quantizer).*BatchDistance)(vectors, static_cast<int>(count), query, out);
  };
}

const std::string HNSW_TURBO_QUANTIZER_SEG_ID = "hnsw.turbo_quantizer";

}  // namespace

int HnswStreamer::RestoreQuantizer(
    const IndexStorage::Pointer &storage, const IndexMeta &quantized_meta,
    std::shared_ptr<zvec::turbo::Quantizer> *out_quantizer) {
  if (!storage || out_quantizer == nullptr ||
      quantized_meta.quantizer_name().empty()) {
    return IndexError_NoExist;
  }
  std::shared_ptr<zvec::turbo::Quantizer> quantizer =
      *out_quantizer
          ? *out_quantizer
          : IndexFactory::CreateQuantizer(quantized_meta.quantizer_name());
  if (!quantizer) {
    LOG_ERROR("Failed to create turbo quantizer %s",
              quantized_meta.quantizer_name().c_str());
    return IndexError_NoExist;
  }

  // The quantized meta records the raw input layout next to the quantizer
  // params, so init() can rebuild the code layout before the state is
  // deserialized on top.
  const ailego::Params &params = quantized_meta.quantizer_params();
  int64_t input_dim = 0;
  int64_t input_type = IndexMeta::DataType::DT_FP32;
  if (!params.get("input_dimension", &input_dim) || input_dim <= 0) {
    LOG_ERROR("Quantizer %s misses the recorded input dimension",
              quantized_meta.quantizer_name().c_str());
    return IndexError_InvalidFormat;
  }
  params.get("input_data_type", &input_type);
  IndexMeta raw_meta;
  raw_meta.set_meta(static_cast<IndexMeta::DataType>(input_type),
                    static_cast<uint32_t>(input_dim));
  raw_meta.set_metric(quantized_meta.metric_name(), 0,
                      quantized_meta.metric_params());
  int ret = quantizer->init(raw_meta, params);
  if (ret != 0) {
    LOG_ERROR("Failed to init turbo quantizer %s, ret=%d",
              quantized_meta.quantizer_name().c_str(), ret);
    return ret;
  }

  // Keep the existing RaBitQ segment name so persisted indexes remain readable.
  auto segment = storage->get(quantizer->requires_original_vectors()
                                  ? "hnsw.quantizer"
                                  : HNSW_TURBO_QUANTIZER_SEG_ID);
  if ((quantizer->requires_original_vectors() || quantizer->require_train()) &&
      (!segment || !segment->data_size())) {
    LOG_ERROR("Missing trained HNSW quantizer state");
    return IndexError_InvalidFormat;
  }
  if (segment && segment->data_size()) {
    IndexStorage::MemoryBlock block;
    const size_t size = segment->data_size();
    if (segment->read(0, block, size) != size) {
      return IndexError_ReadData;
    }
    if ((quantizer->requires_original_vectors() || segment->data_crc()) &&
        ailego::Crc32c::Hash(block.data(), size, 0) != segment->data_crc()) {
      return IndexError_InvalidChecksum;
    }
    ret = quantizer->deserialize(block.data(), size);
    if (ret != 0) return ret;
    if (quantizer->requires_original_vectors() && quantizer->require_train())
      return IndexError_NoReady;
  }
  // Deserialization may change the layout; validate the restored state.
  const IndexMeta &rebuilt = quantizer->meta();
  if (rebuilt.data_type() != quantized_meta.data_type() ||
      rebuilt.dimension() != quantized_meta.dimension() ||
      rebuilt.element_size() != quantized_meta.element_size() ||
      rebuilt.extra_meta_size() != quantized_meta.extra_meta_size() ||
      quantizer->quantized_datapoint_vector_length() !=
          quantized_meta.element_size() ||
      quantizer->dim() != input_dim) {
    return IndexError_Mismatch;
  }

  *out_quantizer = quantizer;
  return 0;
}

HnswStreamer::HnswStreamer() = default;

HnswStreamer::~HnswStreamer() {
  if (state_ == STATE_INITED || state_ == STATE_OPENED) {
    this->cleanup();
  }
}

void HnswStreamer::merge_trained_meta(const IndexMeta &trained_meta) {
  if (!trained_meta.reformer_name().empty()) {
    meta_.set_reformer(trained_meta.reformer_name(),
                       trained_meta.reformer_revision(),
                       trained_meta.reformer_params());
  }
  if (!trained_meta.converter_name().empty()) {
    meta_.set_converter(trained_meta.converter_name(),
                        trained_meta.converter_revision(),
                        trained_meta.converter_params());
  }
}

int HnswStreamer::check_params(const void *query, const IndexQueryMeta &qmeta,
                               bool search) const {
  if (ailego_unlikely(!query)) {
    LOG_ERROR("null query");
    return IndexError_InvalidArgument;
  }
  if (quantizer_ && quantizer_->requires_original_vectors() &&
      quantizer_->require_train())
    return IndexError_NoReady;
  if (!search && quantizer_ && quantizer_->requires_original_vectors() &&
      !provider_) {
    LOG_ERROR(
        "This quantizer requires an original-vector provider for graph "
        "construction");
    return IndexError_Unsupported;
  }
  if (search && quantizer_ && quantizer_->requires_original_vectors()) {
    const auto expected = quantizer_->quantized_query_meta();
    return qmeta.dimension() == expected.dimension() &&
                   qmeta.data_type() == expected.data_type() &&
                   qmeta.element_size() == expected.element_size()
               ? 0
               : IndexError_Mismatch;
  }
  if (ailego_unlikely(qmeta.dimension() != meta_.dimension() ||
                      qmeta.data_type() != meta_.data_type() ||
                      qmeta.element_size() != meta_.element_size())) {
    // A query prepared by the active turbo quantizer may keep the
    // quantizer's raw input layout instead of the stored code layout
    // (e.g. a PQ lookup table); identify it by the quantizer stamp.
    const bool quantizer_query =
        search && quantizer_ != nullptr && quantizer_->dim() > 0 &&
        qmeta.data_type() == IndexMeta::DT_FP32 &&
        qmeta.quantize_type() == static_cast<uint32_t>(quantizer_->type()) &&
        qmeta.dimension() == static_cast<uint32_t>(quantizer_->dim());
    if (ailego_unlikely(!quantizer_query)) {
      LOG_ERROR("Unsupported query meta");
      return IndexError_Mismatch;
    }
  }
  return 0;
}

int HnswStreamer::init(const IndexMeta &imeta, const ailego::Params &params) {
  quantizer_.reset();
  meta_ = imeta;
  use_id_map_ =
      SetStreamerKeyMode(&meta_, "HnswStreamer", HnswEntity::kRevision, params,
                         PARAM_HNSW_STREAMER_USE_ID_MAP);

  params.get(PARAM_HNSW_STREAMER_MAX_INDEX_SIZE, &max_index_size_);

  params.get(PARAM_HNSW_STREAMER_MAX_NEIGHBOR_COUNT, &upper_max_neighbor_cnt_);
  float multiplier = HnswEntity::kDefaultL0MaxNeighborCntMultiplier;
  params.get(PARAM_HNSW_STREAMER_L0_MAX_NEIGHBOR_COUNT_MULTIPLIER, &multiplier);
  l0_max_neighbor_cnt_ = multiplier * upper_max_neighbor_cnt_;

  multiplier = HnswEntity::kDefaultNeighborPruneMultiplier;
  params.get(PARAM_HNSW_STREAMER_NEIGHBOR_PRUNE_MULTIPLIER, &multiplier);
  size_t prune_cnt = multiplier * upper_max_neighbor_cnt_;
  scaling_factor_ = upper_max_neighbor_cnt_;
  params.get(PARAM_HNSW_STREAMER_SCALING_FACTOR, &scaling_factor_);

  params.get(PARAM_HNSW_STREAMER_DOCS_HARD_LIMIT, &docs_hard_limit_);
  params.get(PARAM_HNSW_STREAMER_EF, &ef_);
  params.get(PARAM_HNSW_STREAMER_PO, &po_);
  params.get(PARAM_HNSW_STREAMER_PL, &pl_);
  params.get(PARAM_HNSW_STREAMER_EFCONSTRUCTION, &ef_construction_);
  params.get(PARAM_HNSW_STREAMER_VISIT_BLOOMFILTER_ENABLE, &bf_enabled_);
  params.get(PARAM_HNSW_STREAMER_VISIT_BLOOMFILTER_NEGATIVE_PROB,
             &bf_negative_prob_);
  params.get(PARAM_HNSW_STREAMER_BRUTE_FORCE_THRESHOLD, &bruteforce_threshold_);
  params.get(PARAM_HNSW_STREAMER_MAX_SCAN_RATIO, &max_scan_ratio_);
  params.get(PARAM_HNSW_STREAMER_MAX_SCAN_LIMIT, &max_scan_limit_);
  params.get(PARAM_HNSW_STREAMER_MIN_SCAN_LIMIT, &min_scan_limit_);
  params.get(PARAM_HNSW_STREAMER_CHECK_CRC_ENABLE, &check_crc_enabled_);
  params.get(PARAM_HNSW_STREAMER_CHUNK_SIZE, &chunk_size_);
  params.get(PARAM_HNSW_STREAMER_FILTER_SAME_KEY, &filter_same_key_);
  params.get(PARAM_HNSW_STREAMER_GET_VECTOR_ENABLE, &get_vector_enabled_);
  params.get(PARAM_HNSW_STREAMER_MIN_NEIGHBOR_COUNT, &min_neighbor_cnt_);
  params.get(PARAM_HNSW_STREAMER_FORCE_PADDING_RESULT_ENABLE,
             &force_padding_topk_enabled_);
  params.get(PARAM_HNSW_STREAMER_USE_CONTIGUOUS_MEMORY,
             &use_contiguous_memory_);
  params.get(PARAM_HNSW_STREAMER_USE_EXTERNAL_VECTOR, &use_external_vector_);

  params.get(PARAM_HNSW_STREAMER_DOCS_SOFT_LIMIT, &docs_soft_limit_);
  if (docs_soft_limit_ > 0 && docs_soft_limit_ > docs_hard_limit_) {
    LOG_ERROR("[%s] must be >= [%s]",
              PARAM_HNSW_STREAMER_DOCS_HARD_LIMIT.c_str(),
              PARAM_HNSW_STREAMER_DOCS_SOFT_LIMIT.c_str());
    return IndexError_InvalidArgument;
  } else if (docs_soft_limit_ == 0UL) {
    docs_soft_limit_ =
        docs_hard_limit_ * HnswEntity::kDefaultDocsSoftLimitRatio;
  }

  if (ef_ == 0U) {
    ef_ = HnswEntity::kDefaultEf;
  }
  if (ef_construction_ == 0U) {
    ef_construction_ = HnswEntity::kDefaultEfConstruction;
  }
  if (upper_max_neighbor_cnt_ == 0U) {
    upper_max_neighbor_cnt_ = HnswEntity::kDefaultUpperMaxNeighborCnt;
  }
  if (upper_max_neighbor_cnt_ > HnswEntity::kMaxNeighborCnt) {
    LOG_ERROR("[%s] must be in range (0,%d)",
              PARAM_HNSW_STREAMER_MAX_NEIGHBOR_COUNT.c_str(),
              HnswEntity::kMaxNeighborCnt);
    return IndexError_InvalidArgument;
  }
  if (l0_max_neighbor_cnt_ == 0U) {
    l0_max_neighbor_cnt_ = HnswEntity::kDefaultL0MaxNeighborCnt;
  }
  if (l0_max_neighbor_cnt_ > HnswEntity::kMaxNeighborCnt) {
    LOG_ERROR("MaxL0NeighborCnt must be in range (0,%d)",
              HnswEntity::kMaxNeighborCnt);
    return IndexError_InvalidArgument;
  }
  if (min_neighbor_cnt_ > upper_max_neighbor_cnt_) {
    LOG_ERROR("[%s]-[%u] must be <= [%s]-[%u]",
              PARAM_HNSW_STREAMER_MIN_NEIGHBOR_COUNT.c_str(), min_neighbor_cnt_,
              PARAM_HNSW_STREAMER_MAX_NEIGHBOR_COUNT.c_str(),
              upper_max_neighbor_cnt_);
    return IndexError_InvalidArgument;
  }

  if (bf_negative_prob_ <= 0.0f || bf_negative_prob_ >= 1.0f) {
    LOG_ERROR("[%s] must be in range (0,1)",
              PARAM_HNSW_STREAMER_VISIT_BLOOMFILTER_NEGATIVE_PROB.c_str());
    return IndexError_InvalidArgument;
  }

  if (scaling_factor_ == 0U) {
    scaling_factor_ = HnswEntity::kDefaultScalingFactor;
  }
  if (scaling_factor_ < 5 || scaling_factor_ > 1000) {
    LOG_ERROR("[%s] must be in range [5,1000]",
              PARAM_HNSW_STREAMER_SCALING_FACTOR.c_str());
    return IndexError_InvalidArgument;
  }

  if (max_scan_ratio_ <= 0.0f || max_scan_ratio_ > 1.0f) {
    LOG_ERROR("[%s] must be in range (0.0f,1.0f]",
              PARAM_HNSW_STREAMER_MAX_SCAN_RATIO.c_str());
    return IndexError_InvalidArgument;
  }

  if (max_scan_limit_ < min_scan_limit_) {
    LOG_ERROR("[%s] must be >= [%s]",
              PARAM_HNSW_STREAMER_MAX_SCAN_LIMIT.c_str(),
              PARAM_HNSW_STREAMER_MIN_SCAN_LIMIT.c_str());
    return IndexError_InvalidArgument;
  }

  if (prune_cnt == 0UL) {
    prune_cnt = upper_max_neighbor_cnt_;
  }
  prune_cnt_ = prune_cnt;
  if (chunk_size_ == 0UL) {
    chunk_size_ = HnswEntity::kDefaultChunkSize;
  }
  if (chunk_size_ > HnswEntity::kMaxChunkSize) {
    LOG_ERROR("[%s] must be < %zu", PARAM_HNSW_STREAMER_CHUNK_SIZE.c_str(),
              HnswEntity::kMaxChunkSize);
    return IndexError_InvalidArgument;
  }

  LOG_DEBUG(
      "Init params: maxIndexSize=%zu docsHardLimit=%zu docsSoftLimit=%zu "
      "efConstruction=%u ef=%u upperMaxNeighborCnt=%u l0MaxNeighborCnt=%u "
      "scalingFactor=%u maxScanRatio=%.3f minScanLimit=%zu maxScanLimit=%zu "
      "bfEnabled=%d bruteFoceThreshold=%zu bfNegativeProbability=%.5f "
      "checkCrcEnabled=%d pruneSize=%u vectorSize=%u chunkSize=%zu "
      "filterSameKey=%u getVectorEnabled=%u minNeighborCount=%u "
      "forcePadding=%u ",
      max_index_size_, docs_hard_limit_, docs_soft_limit_, ef_construction_,
      ef_, upper_max_neighbor_cnt_, l0_max_neighbor_cnt_, scaling_factor_,
      max_scan_ratio_, min_scan_limit_, max_scan_limit_, bf_enabled_,
      bruteforce_threshold_, bf_negative_prob_, check_crc_enabled_, prune_cnt_,
      meta_.element_size(), chunk_size_, filter_same_key_, get_vector_enabled_,
      min_neighbor_cnt_, force_padding_topk_enabled_);

  state_ = STATE_INITED;

  return 0;
}

int HnswStreamer::init(
    const IndexMeta &imeta, const ailego::Params &params,
    const std::shared_ptr<zvec::turbo::Quantizer> &quantizer) {
  if (!quantizer) {
    return this->init(imeta, params);
  }

  if (quantizer->requires_original_vectors() &&
      !valid_original_provider(quantizer->dim())) {
    LOG_ERROR("Invalid original-vector provider for quantizer");
    return IndexError_InvalidArgument;
  }

  if (dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get()) ||
      (quantizer->require_train() && imeta.quantizer_name().empty())) {
    return IndexError_Unsupported;
  }
  IndexMeta meta = imeta;
  auto qparams = meta.quantizer_params();
  qparams.set("input_dimension", static_cast<int64_t>(quantizer->dim()));
  qparams.set("input_data_type",
              static_cast<int64_t>(quantizer->input_data_type() ==
                                           turbo::DataType::kFp16
                                       ? IndexMeta::DT_FP16
                                       : IndexMeta::DT_FP32));
  meta.set_quantizer(meta.quantizer_name(), meta.quantizer_revision(), qparams);
  int ret = this->init(meta, params);
  if (ret == 0 && quantizer->requires_original_vectors() &&
      use_external_vector_) {
    LOG_ERROR("This quantizer requires in-index vector storage");
    ret = IndexError_Unsupported;
  }
  if (ret == 0) quantizer_ = quantizer;
  return ret;
}

int HnswStreamer::cleanup() {
  if (state_ == STATE_OPENED) {
    const int ret = this->close();
    if (ret != 0) return ret;
  }

  LOG_INFO("HnswStreamer cleanup");

  meta_.clear();
  metric_.reset();
  quantizer_.reset();
  add_distance_ = {};
  add_batch_distance_ = {};
  search_distance_ = {};
  search_batch_distance_ = {};
  stats_.clear();
  provider_.reset();
  provider_meta_.clear();
  provider_metric_.reset();
  provider_quantizer_.reset();
  if (entity_) {
    entity_->cleanup();
  }

  if (alg_) {
    alg_->cleanup();
  }

  max_index_size_ = 0UL;
  docs_hard_limit_ = HnswEntity::kDefaultDocsHardLimit;
  docs_soft_limit_ = 0UL;
  upper_max_neighbor_cnt_ = HnswEntity::kDefaultUpperMaxNeighborCnt;
  l0_max_neighbor_cnt_ = HnswEntity::kDefaultL0MaxNeighborCnt;
  ef_ = HnswEntity::kDefaultEf;
  ef_construction_ = HnswEntity::kDefaultEfConstruction;
  bf_enabled_ = false;
  scaling_factor_ = HnswEntity::kDefaultScalingFactor;
  bruteforce_threshold_ = HnswEntity::kDefaultBruteForceThreshold;
  max_scan_limit_ = HnswEntity::kDefaultMaxScanLimit;
  min_scan_limit_ = HnswEntity::kDefaultMinScanLimit;
  chunk_size_ = HnswEntity::kDefaultChunkSize;
  bf_negative_prob_ = HnswEntity::kDefaultBFNegativeProbability;
  max_scan_ratio_ = HnswEntity::kDefaultScanRatio;
  state_ = STATE_INIT;
  build_vector_source_ = nullptr;
  check_crc_enabled_ = false;
  filter_same_key_ = false;
  get_vector_enabled_ = false;

  return 0;
}

int HnswStreamer::setup_entity() {
  entity_->set_use_key_info_map(use_id_map_);
  entity_->set_ef_construction(ef_construction_);
  entity_->set_upper_neighbor_cnt(upper_max_neighbor_cnt_);
  entity_->set_l0_neighbor_cnt(l0_max_neighbor_cnt_);
  entity_->set_scaling_factor(scaling_factor_);
  entity_->set_prune_cnt(prune_cnt_);
  // For external-vector entities the per-node vector prefix is removed; set
  // vector_size to 0 so all inherited offset computations (key / neighbors /
  // node_size) are correct and add_vector writes no vector bytes. The distance
  // dimension is taken from meta.dimension(), not from vector_size().
  entity_->set_vector_size(
      use_external_vector_ || build_vector_source_ ? 0 : meta_.element_size());
  entity_->set_packed_vector_size(build_vector_source_ ? meta_.element_size()
                                                       : 0);
  entity_->set_chunk_size(chunk_size_);
  entity_->set_filter_same_key(filter_same_key_);
  entity_->set_get_vector(get_vector_enabled_);
  entity_->set_min_neighbor_cnt(min_neighbor_cnt_);
  entity_->set_docs_hard_limit(docs_hard_limit_);

  int ret = entity_->init(docs_hard_limit_);
  if (ret != 0) {
    LOG_ERROR("Hnsw entity init failed for %s", IndexError::What(ret));
  }
  return ret;
}

bool HnswStreamer::valid_original_provider(int dimension) const {
  return !provider_ ||
         (provider_meta_.data_type() == IndexMeta::DT_FP32 &&
          provider_meta_.dimension() == static_cast<uint32_t>(dimension) &&
          provider_meta_.element_size() ==
              static_cast<size_t>(dimension) * sizeof(float));
}

int HnswStreamer::create_quantizer_segment(
    const IndexStorage::Pointer &storage) {
  const bool original_vectors = quantizer_->requires_original_vectors();
  if (!original_vectors && !quantizer_->require_train()) return 0;
  if (original_vectors && quantizer_->require_train()) {
    if (!provider_ || provider_->count() == 0) {
      LOG_ERROR(
          "Training this quantizer requires a non-empty original-vector "
          "provider before creating HNSW");
      return IndexError_NoReady;
    }
    const int ret = quantizer_->train(provider_);
    if (ret != 0) return ret;
    if (quantizer_->require_train()) return IndexError_NoReady;
  }
  std::string state;
  int ret = quantizer_->serialize(&state);
  if (ret != 0) return ret;
  if (state.empty()) return IndexError_InvalidFormat;
  const std::string segment_id =
      original_vectors ? "hnsw.quantizer" : HNSW_TURBO_QUANTIZER_SEG_ID;
  const size_t capacity =
      original_vectors ? state.size() : (state.size() + 31u) & ~size_t(31u);
  ret = storage->append(segment_id, capacity);
  if (ret != 0) return ret;
  auto segment = storage->get(segment_id);
  if (!segment ||
      segment->write(0, state.data(), state.size()) != state.size() ||
      segment->resize(state.size()) != state.size())
    return IndexError_WriteData;
  segment->update_data_crc(ailego::Crc32c::Hash(state.data(), state.size(), 0));
  return 0;
}

int HnswStreamer::open(IndexStorage::Pointer stg) {
  return open(std::move(stg), false);
}

int HnswStreamer::open_with_borrowed_vectors(IndexStorage::Pointer storage,
                                             const VectorSource *source) {
  if (state_ != STATE_INITED || !storage || !source || use_external_vector_ ||
      provider_ || storage->name() != "MMapFileStorage") {
    return IndexError_InvalidArgument;
  }
  build_vector_source_ = source;
  return open(std::move(storage));
}

size_t HnswStreamer::packed_segment_count() const {
  if (state_ != STATE_OPENED || !build_vector_source_) return 0;
  // IndexVersion and IndexMeta precede the entity's packed chunks.
  return 2 + entity_->packed_chunk_count();
}

int HnswStreamer::dump_with_vectors(const IndexDumper::Pointer &dumper) {
  if (state_ != STATE_OPENED || !build_vector_source_) {
    return IndexError_NoReady;
  }
  exclusive_operations_.fetch_add(1, std::memory_order_acq_rel);
  AILEGO_DEFER(
      [&] { exclusive_operations_.fetch_sub(1, std::memory_order_release); });
  std::lock_guard<ailego::SharedMutex> lock(shared_mutex_);
  const int neighbor_status = flush_neighbor_updates();
  if (neighbor_status != 0) return neighbor_status;
  int ret = IndexHelper::SerializeToDumper(meta_, dumper.get());
  return ret != 0 ? ret
                  : entity_->dump_with_vectors(dumper, *build_vector_source_,
                                               meta_.element_size());
}

int HnswStreamer::open(IndexStorage::Pointer stg, bool read_only) {
  LOG_INFO("HnswStreamer open");

  if (ailego_unlikely(state_ != STATE_INITED)) {
    LOG_ERROR("Open storage failed, init streamer first!");
    return IndexError_NoReady;
  }

  IndexMeta index_meta;
  bool new_index;
  const int meta_error =
      ReadStreamerMeta(stg.get(), PARAM_HNSW_STREAMER_USE_ID_MAP, use_id_map_,
                       &index_meta, &new_index);
  if (meta_error != 0) return meta_error;

  // Create entity based on storage type
  switch (stg->memory_block_type()) {
    case IndexStorage::MemoryBlock::MBT_BUFFERPOOL: {
      entity_ = std::make_unique<HnswBufferPoolStreamerEntity>(stats_);
      break;
    }
    default: {
      if (use_external_vector_ || build_vector_source_) {
        entity_ = std::make_unique<HnswExternalStreamerEntity>(stats_);
      } else if (use_contiguous_memory_ &&
                 stg->name() == "MMapFileReadStorage") {
        // Writable appends would leave cloned contexts using stale contiguous
        // snapshots.
        entity_ = std::make_unique<HnswContiguousStreamerEntity>(stats_);
      } else {
        entity_ = std::make_unique<HnswMmapStreamerEntity>(stats_);
      }
      break;
    }
  }
  int ret = setup_entity();
  if (ret != 0) {
    return ret;
  }

  // The entity takes ownership of the storage handle; keep a reference for
  // the quantizer state restore below.
  IndexStorage::Pointer stg_ref = stg;
  ret = entity_->open(std::move(stg), max_index_size_, check_crc_enabled_);
  if (ret != 0) {
    return ret;
  }
  if (new_index) {
    // Once IndexMeta exists, reopen uses the native graph. Materialize its
    // previously committed NULL prefix before publishing that metadata.
    uint32_t initial_slots = 0;
    if (meta_.streamer_params().get(PARAM_HNSW_STREAMER_INITIAL_EMPTY_SLOTS,
                                    &initial_slots) &&
        initial_slots != 0) {
      ret = entity_->add_vector_with_id(0, initial_slots - 1, nullptr);
      if (ret != 0) return ret;
    }
    if (!quantizer_ && !meta_.quantizer_name().empty()) {
      ret = RestoreQuantizer(stg_ref, meta_, &quantizer_);
      if (ret != 0) return ret;
    }
    if (quantizer_) {
      ret = create_quantizer_segment(stg_ref);
      if (ret != 0) return ret;
    }
    // Set IndexMeta for the new index
    ret = entity_->set_index_meta(meta_);
    if (ret != 0) {
      LOG_ERROR("Failed to set index meta for %s", IndexError::What(ret));
      return ret;
    }
  } else {
    if (index_meta.dimension() != meta_.dimension() ||
        index_meta.element_size() != meta_.element_size() ||
        index_meta.metric_name() != meta_.metric_name() ||
        index_meta.data_type() != meta_.data_type() ||
        index_meta.quantizer_name() != meta_.quantizer_name()) {
      LOG_ERROR("IndexMeta mismatch from the previous in index");
      return IndexError_Mismatch;
    }
    if (!index_meta.quantizer_name().empty()) {
      meta_.set_quantizer(index_meta.quantizer_name(),
                          index_meta.quantizer_revision(),
                          index_meta.quantizer_params());
      if (!quantizer_ || quantizer_->require_train() ||
          quantizer_->requires_original_vectors()) {
        ret = RestoreQuantizer(stg_ref, meta_, &quantizer_);
        if (ret != 0) return ret;
      }
    }
    // The IndexMetric Params may be updated like MipsSquaredEuclidean
    auto metric_params = index_meta.metric_params();
    metric_params.merge(meta_.metric_params());
    meta_.set_metric(index_meta.metric_name(), 0, metric_params);

    // Restore converter/reformer from the persisted meta
    if (!index_meta.reformer_name().empty()) {
      meta_.set_reformer(index_meta.reformer_name(),
                         index_meta.reformer_revision(),
                         index_meta.reformer_params());
    }
    if (!index_meta.converter_name().empty()) {
      meta_.set_converter(index_meta.converter_name(),
                          index_meta.converter_revision(),
                          index_meta.converter_params());
    }
  }

  if (!new_index && quantizer_ && quantizer_->requires_original_vectors() &&
      (use_external_vector_ || !valid_original_provider(quantizer_->dim()))) {
    return IndexError_Mismatch;
  }

  auto valid_vector_layout = [](size_t vector_size, size_t extra_values_size) {
    return extra_values_size == 0 || extra_values_size < vector_size;
  };

  if (quantizer_) {
    if (dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer_.get())) {
      return IndexError_Unsupported;
    }
    // Read-only queries use ADC; the centroid-pair SDC table is only needed
    // for graph construction. Prepare it before admitting concurrent inserts.
    if (!read_only) {
      ret = quantizer_->prepare_build();
      if (ret != 0) return ret;
    }
    if (use_external_vector_) {
      // External records and build queries are raw; search queries are encoded.
      BindTurboDistances<&TurboQuantizer::calc_distance_input_input,
                         &TurboQuantizer::calc_distance_input_input_batch>(
          quantizer_, add_distance_, add_batch_distance_);
      BindTurboDistances<&TurboQuantizer::calc_distance_input_query,
                         &TurboQuantizer::calc_distance_input_query_batch>(
          quantizer_, search_distance_, search_batch_distance_);
    } else {
      BindTurboDistances<&TurboQuantizer::calc_distance_dp_dp,
                         &TurboQuantizer::calc_distance_dp_dp_batch>(
          quantizer_, add_distance_, add_batch_distance_);
      BindTurboDistances<&TurboQuantizer::calc_distance_dp_query,
                         &TurboQuantizer::calc_distance_dp_query_batch>(
          quantizer_, search_distance_, search_batch_distance_);
    }
  } else {
    metric_ = IndexFactory::CreateMetric(meta_.metric_name());
    if (!metric_) {
      LOG_ERROR("Failed to create metric %s", meta_.metric_name().c_str());
      return IndexError_NoExist;
    }
    ret = metric_->init(meta_, meta_.metric_params());
    if (ret != 0) {
      LOG_ERROR("Failed to init metric, ret=%d", ret);
      return ret;
    }

    if (!metric_->distance() || !metric_->batch_distance()) {
      LOG_ERROR("Invalid metric distance");
      return IndexError_InvalidArgument;
    }

    add_distance_ = metric_->distance();
    add_batch_distance_ = metric_->batch_distance();

    const size_t stored_vector_size = meta_.element_size();
    const size_t stored_extra_values_size =
        metric_->extra_values_size_per_vector();
    if (!valid_vector_layout(stored_vector_size, stored_extra_values_size)) {
      LOG_ERROR("Invalid HNSW vector layout, vector_size=%zu extra_size=%zu",
                stored_vector_size, stored_extra_values_size);
      return IndexError_InvalidArgument;
    }

    search_distance_ = add_distance_;
    search_batch_distance_ = add_batch_distance_;

    const auto query_metric = metric_->query_metric();
    if (query_metric && query_metric->distance() &&
        query_metric->batch_distance()) {
      const size_t query_extra_values_size =
          query_metric->extra_values_size_per_vector();
      if (query_extra_values_size != stored_extra_values_size) {
        LOG_ERROR(
            "HNSW query metric layout mismatch, stored_extra_size=%zu "
            "query_extra_size=%zu",
            stored_extra_values_size, query_extra_values_size);
        return IndexError_InvalidArgument;
      }
      search_distance_ = query_metric->distance();
      search_batch_distance_ = query_metric->batch_distance();
    }
  }

  //! Create a dedicated build distance path for original-vector providers.
  //! Plain FP32 providers use Turbo in their original vector space. Check
  //! the layout here as core callers can bypass the interface's selection;
  //! other providers keep their dtype-compatible legacy build metric.
  provider_metric_.reset();
  provider_quantizer_.reset();
  if (provider_) {
    const bool use_index_metric = provider_meta_.metric_name().empty();
    const std::string &provider_metric_name =
        use_index_metric ? meta_.metric_name() : provider_meta_.metric_name();
    const bool use_turbo_provider =
        quantizer_ && provider_meta_.data_type() == IndexMeta::DT_FP32 &&
        provider_meta_.unit_size() == sizeof(float) &&
        provider_meta_.extra_meta_size() == 0 &&
        provider_meta_.element_size() ==
            static_cast<size_t>(provider_meta_.dimension()) * sizeof(float) &&
        (provider_metric_name == "SquaredEuclidean" ||
         provider_metric_name == "Cosine" ||
         provider_metric_name == "InnerProduct");
    if (use_turbo_provider) {
      IndexMeta provider_quantizer_meta = provider_meta_;
      if (use_index_metric) {
        provider_quantizer_meta.set_metric(meta_.metric_name(), 0,
                                           meta_.metric_params());
      }
      provider_quantizer_ = IndexFactory::CreateQuantizer("Fp32Quantizer");
      if (!provider_quantizer_) {
        LOG_ERROR("Failed to create provider Fp32Quantizer");
        return IndexError_NoExist;
      }
      ret =
          provider_quantizer_->init(provider_quantizer_meta, ailego::Params{});
      if (ret != 0) {
        LOG_ERROR("Failed to init provider Fp32Quantizer, ret=%d", ret);
        return ret;
      }
      BindTurboDistances<&TurboQuantizer::calc_distance_input_input,
                         &TurboQuantizer::calc_distance_input_input_batch>(
          provider_quantizer_, add_distance_, add_batch_distance_);
    } else {
      const bool layout_differs =
          provider_meta_.data_type() != meta_.data_type() ||
          provider_meta_.dimension() != meta_.dimension() ||
          provider_meta_.element_size() != meta_.element_size();
      // Turbo search leaves metric_ empty. Always create a separate metric
      // when this provider cannot use Turbo, even if its layout matches.
      if (quantizer_ || layout_differs || !use_index_metric) {
        const std::string &metric_name = use_index_metric
                                             ? meta_.metric_name()
                                             : provider_meta_.metric_name();
        const ailego::Params &metric_params =
            use_index_metric ? meta_.metric_params()
                             : provider_meta_.metric_params();
        provider_metric_ = IndexFactory::CreateMetric(metric_name);
        if (!provider_metric_) {
          LOG_ERROR("Failed to create provider metric %s", metric_name.c_str());
          return IndexError_NoExist;
        }
        ret = provider_metric_->init(provider_meta_, metric_params);
        if (ret != 0) {
          LOG_ERROR("Failed to init provider metric, ret=%d", ret);
          return ret;
        }
        if (!provider_metric_->distance() ||
            !provider_metric_->batch_distance()) {
          LOG_ERROR("Invalid provider metric distance");
          return IndexError_InvalidArgument;
        }
        add_distance_ = provider_metric_->distance();
        add_batch_distance_ = provider_metric_->batch_distance();
      }
    }
    // Turbo input vectors have no framework-managed extra values. The legacy
    // path keeps validating its metric-specific provider layout.
    const IndexMetric *add_metric =
        provider_metric_ ? provider_metric_.get() : metric_.get();
    if (!provider_quantizer_ && add_metric) {
      const size_t provider_vector_size = provider_meta_.element_size();
      const size_t provider_extra_values_size =
          add_metric->extra_values_size_per_vector();
      if (!valid_vector_layout(provider_vector_size,
                               provider_extra_values_size)) {
        LOG_ERROR(
            "Invalid HNSW provider vector layout, vector_size=%zu "
            "extra_size=%zu",
            provider_vector_size, provider_extra_values_size);
        return IndexError_InvalidArgument;
      }
    }
  }

  // Create algorithm based on entity storage mode
  switch (entity_->storage_mode()) {
    case HnswStorageMode::kBufferPool:
      alg_ = HnswAlgorithmBase::UPointer(
          new HnswAlgorithm<HnswBufferPoolStreamerEntity>(
              static_cast<HnswBufferPoolStreamerEntity &>(*entity_),
              read_only));
      break;
    case HnswStorageMode::kContiguous: {
      auto &contiguous_entity =
          static_cast<HnswContiguousStreamerEntity &>(*entity_);
      int build_ret = contiguous_entity.build_contiguous_memory();
      if (build_ret != 0) {
        LOG_ERROR("Failed to build contiguous memory, ret=%d", build_ret);
        return build_ret;
      }
      alg_ = HnswAlgorithmBase::UPointer(
          new HnswAlgorithm<HnswContiguousStreamerEntity>(contiguous_entity,
                                                          read_only));
      break;
    }
    case HnswStorageMode::kExternal:
      alg_ = HnswAlgorithmBase::UPointer(
          new HnswAlgorithm<HnswExternalStreamerEntity>(
              static_cast<HnswExternalStreamerEntity &>(*entity_), read_only));
      break;
    default:
      alg_ =
          HnswAlgorithmBase::UPointer(new HnswAlgorithm<HnswMmapStreamerEntity>(
              static_cast<HnswMmapStreamerEntity &>(*entity_), read_only));
      break;
  }
  ret = alg_->init();
  if (ret != 0) {
    return ret;
  }

  read_only_ = read_only;
  state_ = STATE_OPENED;
  magic_ = IndexContext::GenerateMagic();

  return 0;
}

bool HnswStreamer::lock_for_add() {
  if (shared_mutex_.try_lock_shared()) return true;
  // A checkpoint can finish while the insert waits. Dumps still reject
  // concurrent inserts instead of admitting them into a snapshot.
  if (exclusive_operations_.load(std::memory_order_acquire)) return false;
  std::lock_guard<std::mutex> lock(checkpoint_mutex_);
  return !exclusive_operations_.load(std::memory_order_acquire) &&
         shared_mutex_.try_lock_shared();
}

int HnswStreamer::flush_neighbor_updates() {
  if (!alg_ || !alg_->has_pending_neighbors()) return 0;
  return alg_->flush_neighbors([this]() {
    auto context = create_context();
    if (context) bind_add_dist_space(static_cast<HnswContext *>(context.get()));
    return context;
  });
}

int HnswStreamer::close() {
  LOG_INFO("HnswStreamer close");
  exclusive_operations_.fetch_add(1, std::memory_order_acq_rel);
  AILEGO_DEFER(
      [&] { exclusive_operations_.fetch_sub(1, std::memory_order_release); });
  std::lock_guard<ailego::SharedMutex> lock(shared_mutex_);
  const int neighbor_status = flush_neighbor_updates();
  if (neighbor_status != 0) return neighbor_status;

  if (metric_) {
    meta_.set_metric(metric_->name(), 0, metric_->params());
  }
  if (entity_->dirty()) {
    int ret = entity_->set_index_meta(meta_);
    if (ret != 0) return ret;
  }
  int ret = entity_->close();
  if (ret != 0) {
    return ret;
  }
  stats_.clear();
  state_ = STATE_INITED;

  return 0;
}

int HnswStreamer::flush(uint64_t checkpoint) {
  LOG_INFO("HnswStreamer flush checkpoint=%zu", (size_t)checkpoint);
  std::lock_guard<std::mutex> checkpoint_lock(checkpoint_mutex_);
  std::lock_guard<ailego::SharedMutex> lock(shared_mutex_);
  const int neighbor_status = flush_neighbor_updates();
  if (neighbor_status != 0) return neighbor_status;

  if (metric_) {
    meta_.set_metric(metric_->name(), 0, metric_->params());
  }
  entity_->set_index_meta(meta_);
  return entity_->flush(checkpoint);
}

int HnswStreamer::dump(const IndexDumper::Pointer &dumper) {
  LOG_INFO("HnswStreamer dump");

  exclusive_operations_.fetch_add(1, std::memory_order_acq_rel);
  AILEGO_DEFER(
      [&] { exclusive_operations_.fetch_sub(1, std::memory_order_release); });
  shared_mutex_.lock();
  AILEGO_DEFER([&]() { shared_mutex_.unlock(); });
  const int neighbor_status = flush_neighbor_updates();
  if (neighbor_status != 0) return neighbor_status;

  int ret = IndexHelper::SerializeToDumper(meta_, dumper.get());
  if (ret != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return ret;
  }
  if (quantizer_ && (quantizer_->require_train() ||
                     quantizer_->requires_original_vectors())) {
    std::string state;
    ret = quantizer_->serialize(&state);
    if (ret != 0) return ret;
    if (state.empty()) return IndexError_InvalidFormat;
    const size_t size = state.size();
    const uint32_t crc = ailego::Crc32c::Hash(state.data(), size, 0);
    state.resize((size + 31u) & ~size_t(31u));
    if (dumper->write(state.data(), state.size()) != state.size()) {
      return IndexError_WriteData;
    }
    ret = dumper->append(quantizer_->requires_original_vectors()
                             ? "hnsw.quantizer"
                             : HNSW_TURBO_QUANTIZER_SEG_ID,
                         size, state.size() - size, crc);
    if (ret != 0) return ret;
  }
  return entity_->dump(dumper);
}

IndexStreamer::Context::Pointer HnswStreamer::create_context() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (ailego_unlikely(state_ != STATE_OPENED)) {
    LOG_ERROR("Create context failed, open storage first!");
    return Context::Pointer();
  }

  HnswEntity::Pointer entity = entity_->clone();
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("CreateContext clone init failed");
    return Context::Pointer();
  }
  std::unique_ptr<HnswContext> ctx(
      new (std::nothrow) HnswContext(meta_.dimension(), metric_, entity));
  if (ailego_unlikely(ctx == nullptr)) {
    LOG_ERROR("Failed to new HnswContext");
    return Context::Pointer();
  }
  ctx->set_ef(ef_);
  ctx->set_po(po_);
  ctx->set_pl(pl_);
  ctx->set_max_scan_limit(max_scan_limit_);
  ctx->set_min_scan_limit(min_scan_limit_);
  ctx->set_max_scan_ratio(max_scan_ratio_);
  ctx->set_filter_mode(bf_enabled_ ? VisitFilter::BloomFilter
                                   : VisitFilter::ByteMap);
  ctx->set_filter_negative_probability(bf_negative_prob_);
  ctx->set_magic(magic_);
  ctx->set_force_padding_topk(force_padding_topk_enabled_);
  ctx->set_bruteforce_threshold(bruteforce_threshold_);

  if (ailego_unlikely(ctx->init(HnswContext::kStreamerContext)) != 0) {
    LOG_ERROR("Init HnswContext failed");
    return Context::Pointer();
  }
  uint32_t estimate_doc_count = 0;
  if (meta_.streamer_params().get(PARAM_HNSW_STREAMER_ESTIMATE_DOC_COUNT,
                                  &estimate_doc_count)) {
    LOG_DEBUG("HnswStreamer doc_count[%zu] estimate[%zu]",
              (size_t)entity->doc_cnt(), (size_t)estimate_doc_count);
  }
  ctx->check_need_adjuct_ctx(std::max(entity->doc_cnt(), estimate_doc_count));

  if (build_vector_source_) ctx->set_vector_source(build_vector_source_);

  return Context::Pointer(std::move(ctx));
}

IndexProvider::Pointer HnswStreamer::create_provider() const {
  std::lock_guard<std::mutex> lock(mutex_);
  LOG_DEBUG("HnswStreamer create provider");

  auto entity = entity_->clone();
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("Clone HnswEntity failed");
    return nullptr;
  }
  std::shared_ptr<const void> lifetime;
  entity_->retain_stable_data(&lifetime);
  return Provider::Pointer(new HnswIndexProvider(meta_, entity, "HnswStreamer",
                                                 std::move(lifetime)));
}

void HnswStreamer::prepare_write() {
  if (!entity_ || entity_->storage_mode() != HnswStorageMode::kContiguous)
    return;
  std::lock_guard<std::mutex> lock(mutex_);
  auto &contiguous = static_cast<HnswContiguousStreamerEntity &>(*entity_);
  if (contiguous.is_contiguous()) {
    contiguous.degrade_to_mmap();
    // Cached contexts share the previous immutable generation. Refresh them
    // before any query can observe newly populated or rewritten slots.
    magic_ = IndexContext::GenerateMagic();
  }
}

int HnswStreamer::update_context(HnswContext *ctx) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const HnswEntity::Pointer entity = entity_->clone();
  if (!entity) {
    LOG_ERROR("Failed to clone search context entity");
    return IndexError_Runtime;
  }
  ctx->set_max_scan_limit(max_scan_limit_);
  ctx->set_min_scan_limit(min_scan_limit_);
  ctx->set_max_scan_ratio(max_scan_ratio_);
  ctx->set_bruteforce_threshold(bruteforce_threshold_);
  return ctx->update_context(HnswContext::kStreamerContext, meta_, metric_,
                             entity, magic_);
}

void HnswStreamer::bind_add_dist_space(HnswContext *ctx) const {
  const IndexMetric *add_metric =
      provider_metric_ ? provider_metric_.get() : metric_.get();
  const size_t vector_size =
      provider_ ? provider_meta_.element_size() : meta_.element_size();
  // The quantizer path has no metric, and quantizers keep no extra values
  const size_t extra_values_size =
      add_metric ? add_metric->extra_values_size_per_vector() : 0;
  ctx->bind_dist_space(add_distance_, add_batch_distance_, provider_,
                       vector_size, extra_values_size);
}

void HnswStreamer::bind_search_dist_space(HnswContext *ctx) const {
  const size_t extra_values_size =
      metric_ ? metric_->extra_values_size_per_vector() : 0;
  ctx->bind_dist_space(search_distance_, search_batch_distance_, nullptr,
                       meta_.element_size(), extra_values_size);
  if (quantizer_ && quantizer_->supports_distance_refinement()) {
    ctx->dist_calculator().set_estimate_distance(
        [quantizer = quantizer_](const void *dp, const void *q, float *score,
                                 float *lower) {
          const auto estimate = quantizer->estimate_distance_dp_query(dp, q);
          *score = estimate.distance;
          *lower = estimate.lower_bound;
        });
  }
}

//! Add a vector with id into index
int HnswStreamer::add_with_id_impl(uint32_t id, const void *query,
                                   const IndexQueryMeta &qmeta,
                                   IndexStreamer::Context::Pointer &context) {
  if (use_id_map_) return IndexError_Unsupported;
  if (id == kInvalidNodeId) return IndexError_InvalidArgument;
  if (read_only_) return IndexError_Unsupported;
  int ret = check_params(query, qmeta);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }
  prepare_write();
  if (ctx->magic() != magic_) {
    //! context is created by another searcher or streamer
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  const auto slots = entity_->slot_count();
  if (ailego_unlikely(id >= slots && slots >= docs_soft_limit_)) {
    LOG_WARN("Current docs %zu exceed [%s]", slots,
             PARAM_HNSW_STREAMER_DOCS_SOFT_LIMIT.c_str());
  }
  if (ailego_unlikely(!lock_for_add())) {
    LOG_ERROR("Cannot add vector while dumping index");
    (*stats_.mutable_discarded_count())++;
    return IndexError_Unsupported;
  }
  AILEGO_DEFER([&]() { shared_mutex_.unlock_shared(); });

  ctx->clear();
  bind_add_dist_space(ctx);
  ctx->check_need_adjuct_ctx(slots);

  //! use the original vector from provider as the build query, fetched
  //! before mutating the entity so a missing vector cannot leave an
  //! orphan node in the index; a node added with id is keyed by id
  IndexStorage::MemoryBlock original_query_block;
  if (ailego_unlikely(provider_ != nullptr)) {
    ret = provider_->get_vector(id, original_query_block);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to get original vector from provider, id=%u", id);
      (*stats_.mutable_discarded_count())++;
      return ret;
    }
    ctx->reset_query_raw(original_query_block.data(), provider_meta_);
  } else if (ailego_unlikely(use_external_vector_ && quantizer_)) {
    if (ailego_unlikely(ctx->external_build_query() == nullptr)) {
      LOG_ERROR("External build query is not set");
      (*stats_.mutable_discarded_count())++;
      return IndexError_InvalidArgument;
    }
    ctx->reset_query_raw(ctx->external_build_query(), meta_);
  } else {
    ctx->reset_query(query, meta_);
  }

  if (metric_ && metric_->support_train()) {
    const std::lock_guard<std::mutex> lk(mutex_);
    ret = metric_->train(query, meta_.dimension());
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Hnsw streamer metric train failed");
      (*stats_.mutable_discarded_count())++;
      return ret;
    }
  }

  // Per-call external sources are borrowed only until this add returns.
  const bool replayable = storage_mode() != HnswStorageMode::kExternal ||
                          build_vector_source_ || provider_;
  const level_t level = alg_->get_random_level();
  ret = ctx->prepare_insertion(level, replayable);
  if (ret != 0) return ret;
  ret = entity_->add_vector_with_id(level, id, query);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Hnsw streamer add vector failed");
    (*stats_.mutable_discarded_count())++;
    return ret;
  }

  ret = alg_->add_node(id, level, ctx);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Hnsw steamer add node failed");
    (*stats_.mutable_discarded_count())++;
    return ret;
  }

  if (ailego_unlikely(ctx->error())) {
    (*stats_.mutable_discarded_count())++;
    return IndexError_Runtime;
  }
  (*stats_.mutable_added_count())++;

  return 0;
}

//! Add a vector into index
int HnswStreamer::add_impl(uint64_t pkey, const void *query,
                           const IndexQueryMeta &qmeta,
                           IndexStreamer::Context::Pointer &context) {
  if (read_only_) return IndexError_Unsupported;
  if (!use_id_map_) return IndexError_Unsupported;
  if (pkey == kInvalidKey) return IndexError_InvalidArgument;
  int ret = check_params(query, qmeta);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }
  prepare_write();
  if (ctx->magic() != magic_) {
    //! context is created by another searcher or streamer
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  const auto slots = entity_->slot_count();
  if (ailego_unlikely(slots >= docs_soft_limit_)) {
    LOG_WARN("Current docs %zu exceed [%s]", slots,
             PARAM_HNSW_STREAMER_DOCS_SOFT_LIMIT.c_str());
  }
  if (ailego_unlikely(!lock_for_add())) {
    LOG_ERROR("Cannot add vector while dumping index");
    (*stats_.mutable_discarded_count())++;
    return IndexError_Unsupported;
  }
  AILEGO_DEFER([&]() { shared_mutex_.unlock_shared(); });

  ctx->clear();
  bind_add_dist_space(ctx);
  ctx->check_need_adjuct_ctx(slots);

  //! use the original vector from provider as the build query
  IndexStorage::MemoryBlock original_query_block;
  if (ailego_unlikely(provider_ != nullptr)) {
    ret = provider_->get_vector(pkey, original_query_block);
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Failed to get original vector from provider, key=%llu",
                static_cast<unsigned long long>(pkey));
      (*stats_.mutable_discarded_count())++;
      return ret;
    }
    ctx->reset_query_raw(original_query_block.data(), provider_meta_);
  } else if (ailego_unlikely(use_external_vector_ && quantizer_)) {
    if (ailego_unlikely(ctx->external_build_query() == nullptr)) {
      LOG_ERROR("External build query is not set");
      (*stats_.mutable_discarded_count())++;
      return IndexError_InvalidArgument;
    }
    ctx->reset_query_raw(ctx->external_build_query(), meta_);
  } else {
    ctx->reset_query(query, meta_);
  }

  if (metric_ && metric_->support_train()) {
    const std::lock_guard<std::mutex> lk(mutex_);
    ret = metric_->train(query, meta_.dimension());
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Hnsw streamer metric train failed");
      (*stats_.mutable_discarded_count())++;
      return ret;
    }
  }

  // Per-call external sources are borrowed only until this add returns.
  const bool replayable = storage_mode() != HnswStorageMode::kExternal ||
                          build_vector_source_ || provider_;
  const level_t level = alg_->get_random_level();
  ret = ctx->prepare_insertion(level, replayable);
  if (ret != 0) return ret;
  node_id_t id;
  ret = entity_->add_vector(level, pkey, query, &id);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Hnsw streamer add vector failed");
    (*stats_.mutable_discarded_count())++;
    return ret;
  }

  ret = alg_->add_node(id, level, ctx);
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Hnsw steamer add node failed");
    (*stats_.mutable_discarded_count())++;
    return ret;
  }

  if (ailego_unlikely(ctx->error())) {
    (*stats_.mutable_discarded_count())++;
    return IndexError_Runtime;
  }
  (*stats_.mutable_added_count())++;

  return 0;
}


int HnswStreamer::search_impl(const void *query, const IndexQueryMeta &qmeta,
                              IndexStreamer::Context::Pointer &context) const {
  return search_impl(query, qmeta, 1, context);
}

//! Similarity search
int HnswStreamer::search_impl(const void *query, const IndexQueryMeta &qmeta,
                              uint32_t count,
                              IndexStreamer::Context::Pointer &context) const {
  int ret = check_params(query, qmeta, true);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }
  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }

  if (entity_->doc_cnt() <= ctx->get_bruteforce_threshold() ||
      ailego_unlikely(alg_->has_pending_neighbors())) {
    return search_bf_impl(query, qmeta, count, context);
  }

  if (ctx->magic() != magic_) {
    //! context is created by another searcher or streamer
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  ctx->clear();
  //! search always uses the vectors stored in the entity
  bind_search_dist_space(ctx);
  ctx->resize_results(count);
  ctx->check_need_adjuct_ctx(entity_->doc_cnt());
  const void *queries = query;
  for (size_t q = 0; q < count; ++q) {
    ctx->reset_query(query, meta_);
    ret = alg_->search(ctx);
    if (ailego_unlikely(ctx->dist_calculator().status() ==
                            HnswDistCalculator::Status::kMissingVector &&
                        storage_mode() == HnswStorageMode::kExternal)) {
      // Missing graph nodes can include the entry point or disconnect the
      // route to valid neighbors. Retry the batch against available records.
      return search_bf_impl(queries, qmeta, count, context);
    }
    if (ailego_unlikely(ret != 0)) {
      LOG_ERROR("Hnsw searcher fast search failed");
      return ret;
    }
    ctx->topk_to_result(q);
    query = static_cast<const char *>(query) +
            (quantizer_ ? quantizer_->quantized_query_vector_length()
                        : qmeta.element_size());
  }

  if (ailego_unlikely(ctx->error())) {
    return IndexError_Runtime;
  }

  return 0;
}

int HnswStreamer::search_candidates_impl(
    const void *query, const IndexQueryMeta &qmeta, std::vector<uint64_t> &keys,
    IndexStreamer::Context::Pointer &context,
    std::vector<float> *scores) const {
  keys.clear();
  if (scores) scores->clear();
  int ret = check_params(query, qmeta, true);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }
  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }
  if (ctx->group_by_search()) {
    return IndexError_InvalidArgument;
  }

  if (entity_->doc_cnt() <= ctx->get_bruteforce_threshold() ||
      ailego_unlikely(alg_->has_pending_neighbors())) {
    return IndexRunner::search_candidates_impl(query, qmeta, keys, context,
                                               scores);
  }

  if (ctx->magic() != magic_) {
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  ctx->clear();
  bind_search_dist_space(ctx);
  ctx->check_need_adjuct_ctx(entity_->doc_cnt());
  ctx->reset_query(query, meta_);
  ret = alg_->search(ctx);
  if (ailego_unlikely(ctx->dist_calculator().status() ==
                          HnswDistCalculator::Status::kMissingVector &&
                      storage_mode() == HnswStorageMode::kExternal)) {
    ret = search_bf_impl(query, qmeta, 1, context);
  }
  if (ailego_unlikely(ret != 0)) {
    LOG_ERROR("Hnsw searcher fast search failed");
    return ret;
  }
  ctx->topk_to_keys(keys, scores);

  if (ailego_unlikely(ctx->error())) {
    keys.clear();
    if (scores) scores->clear();
    return IndexError_Runtime;
  }
  return 0;
}

void HnswStreamer::print_debug_info() {
  for (node_id_t id = 0; id < entity_->doc_cnt(); ++id) {
    if (!entity_->contains_node(id)) {
      continue;
    }
    Neighbors neighbours = entity_->get_neighbors(0, id);
    std::cout << "node: " << id << "; ";
    if (neighbours.size() == 0) std::cout << std::endl;
    for (uint32_t i = 0; i < neighbours.size(); ++i) {
      std::cout << neighbours[i];

      if (i == neighbours.size() - 1) {
        std::cout << std::endl;
      } else {
        std::cout << ", ";
      }
    }
  }

  // entity_->print_key_map();
}

int HnswStreamer::search_bf_impl(
    const void *query, const IndexQueryMeta &qmeta,
    IndexStreamer::Context::Pointer &context) const {
  return search_bf_impl(query, qmeta, 1, context);
}

int HnswStreamer::search_bf_impl(
    const void *query, const IndexQueryMeta &qmeta, uint32_t count,
    IndexStreamer::Context::Pointer &context) const {
  int ret = check_params(query, qmeta, true);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }
  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }
  if (ctx->magic() != magic_) {
    //! context is created by another searcher or streamer
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  ctx->clear();
  //! search always uses the vectors stored in the entity
  bind_search_dist_space(ctx);
  ctx->resize_results(count);

  const bool skip_missing_vectors =
      storage_mode() == HnswStorageMode::kExternal;
  if (ctx->group_by_search()) {
    if (!ctx->group_by().is_valid()) {
      LOG_ERROR("Invalid group-by function");
      return IndexError_InvalidArgument;
    }

    for (size_t q = 0; q < count; ++q) {
      ctx->reset_query(query, meta_);
      ctx->group_topk_heaps().clear();

      for (node_id_t id = 0; id < entity_->doc_cnt(); ++id) {
        key_t key;
        const int key_status = entity_->read_key(id, &key);
        if (key_status != 0) return key_status;
        if (key == kInvalidKey) continue;

        if (!ctx->filter().is_valid() || !ctx->filter()(key)) {
          dist_t dist;
          if (!ctx->try_batch_dist(id, dist, skip_missing_vectors)) {
            if (ctx->error()) return IndexError_Runtime;
            continue;
          }

          std::string group_id = ctx->group_by()(key);

          auto &topk_heap = ctx->group_topk_heaps()[group_id];
          if (topk_heap.empty()) {
            topk_heap.limit(ctx->group_topk());
          }
          topk_heap.emplace(id, dist);
        }
      }
      ctx->topk_to_result(q);
      query = static_cast<const char *>(query) +
              (quantizer_ ? quantizer_->quantized_query_vector_length()
                          : qmeta.element_size());
    }
  } else {
    auto &filter = ctx->filter();
    auto &topk = ctx->search_heap().select<TopkHeap>();

    for (size_t q = 0; q < count; ++q) {
      ctx->reset_query(query, meta_);
      topk.clear();
      for (node_id_t id = 0; id < entity_->doc_cnt(); ++id) {
        key_t key;
        const int key_status = entity_->read_key(id, &key);
        if (key_status != 0) return key_status;
        if (key == kInvalidKey) continue;

        if (!filter.is_valid() || !filter(key)) {
          dist_t dist;
          if (!ctx->try_batch_dist(id, dist, skip_missing_vectors)) {
            if (ctx->error()) return IndexError_Runtime;
            continue;
          }
          topk.emplace(id, dist);
        }
      }
      ctx->topk_to_result(q);
      query = static_cast<const char *>(query) +
              (quantizer_ ? quantizer_->quantized_query_vector_length()
                          : qmeta.element_size());
    }
  }

  if (ailego_unlikely(ctx->error())) {
    return IndexError_Runtime;
  }

  return 0;
}

int HnswStreamer::search_bf_by_p_keys_impl(
    const void *query, const std::vector<std::vector<uint64_t>> &p_keys,
    const IndexQueryMeta &qmeta, uint32_t count,
    Context::Pointer &context) const {
  int ret = check_params(query, qmeta, true);
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  if (ailego_unlikely(p_keys.size() != count)) {
    LOG_ERROR("The size of p_keys is not equal to count");
    return IndexError_InvalidArgument;
  }

  HnswContext *ctx = dynamic_cast<HnswContext *>(context.get());
  ailego_do_if_false(ctx) {
    LOG_ERROR("Cast context to HnswContext failed");
    return IndexError_Cast;
  }
  if (ctx->magic() != magic_) {
    //! context is created by another searcher or streamer
    ret = update_context(ctx);
    if (ret != 0) {
      return ret;
    }
  }

  ctx->clear();
  //! search always uses the vectors stored in the entity
  bind_search_dist_space(ctx);
  ctx->resize_results(count);

  const bool skip_missing_vectors =
      storage_mode() == HnswStorageMode::kExternal;
  if (ctx->group_by_search()) {
    if (!ctx->group_by().is_valid()) {
      LOG_ERROR("Invalid group-by function");
      return IndexError_InvalidArgument;
    }

    for (size_t q = 0; q < count; ++q) {
      ctx->reset_query(query, meta_);
      ctx->group_topk_heaps().clear();

      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        uint64_t pk = p_keys[q][idx];
        node_id_t id;
        const int key_status = entity_->get_id(pk, &id);
        if (key_status != 0) return key_status;
        if (id == kInvalidNodeId ||
            (ctx->filter().is_valid() && ctx->filter()(pk))) {
          continue;
        }
        dist_t dist;
        if (!ctx->try_batch_dist(id, dist, skip_missing_vectors)) {
          if (ctx->error()) return IndexError_Runtime;
          continue;
        }
        std::string group_id = ctx->group_by()(pk);

        auto &topk_heap = ctx->group_topk_heaps()[group_id];
        if (topk_heap.empty()) {
          topk_heap.limit(ctx->group_topk());
        }
        topk_heap.emplace(id, dist);
      }
      ctx->topk_to_result(q);
      query = static_cast<const char *>(query) +
              (quantizer_ ? quantizer_->quantized_query_vector_length()
                          : qmeta.element_size());
    }
  } else {
    auto &filter = ctx->filter();
    auto &topk = ctx->search_heap().select<TopkHeap>();

    for (size_t q = 0; q < count; ++q) {
      ctx->reset_query(query, meta_);
      topk.clear();
      for (size_t idx = 0; idx < p_keys[q].size(); ++idx) {
        key_t pk = p_keys[q][idx];
        node_id_t id;
        const int key_status = entity_->get_id(pk, &id);
        if (key_status != 0) return key_status;
        if (id == kInvalidNodeId || (filter.is_valid() && filter(pk))) {
          continue;
        }
        dist_t dist;
        if (!ctx->try_batch_dist(id, dist, skip_missing_vectors)) {
          if (ctx->error()) return IndexError_Runtime;
          continue;
        }
        topk.emplace(id, dist);
      }
      ctx->topk_to_result(q);
      query = static_cast<const char *>(query) +
              (quantizer_ ? quantizer_->quantized_query_vector_length()
                          : qmeta.element_size());
    }
  }

  if (ailego_unlikely(ctx->error())) {
    return IndexError_Runtime;
  }

  return 0;
}


int HnswStreamer::reserve_slots(uint32_t count, bool require_growth) {
  if (state_ != STATE_OPENED) return IndexError_NoReady;
  if (read_only_) return IndexError_Unsupported;
  prepare_write();
  if (!shared_mutex_.try_lock_shared()) return IndexError_Unsupported;
  AILEGO_DEFER([&]() { shared_mutex_.unlock_shared(); });
  if (count == 0) return require_growth ? IndexError_InvalidArgument : 0;
  return entity_->add_vector_with_id(0, count - 1, nullptr, require_growth);
}

INDEX_FACTORY_REGISTER_STREAMER(HnswStreamer);

}  // namespace core
}  // namespace zvec
