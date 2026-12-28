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
#pragma once

#include <array>
#include <limits>
#include <memory>
#include <vector>
#include <ailego/pattern/scope_guard.h>
#include <turbo/quantizer/pq_int8_quantizer/pq_int8_quantizer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_context.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_meta.h>
#include "diskann_entity.h"
#include "diskann_pq_read_batch.h"
#include "diskann_resident_pq_batch.h"
#include "diskann_util.h"
#include "diskann_visit_filter.h"

namespace zvec {
namespace core {

class DistCalculator {
 public:
  typedef std::shared_ptr<DistCalculator> Pointer;

 public:
  //! Constructor
  DistCalculator(const DiskAnnEntity *entity, const IndexMeta &meta,
                 const IndexMetric::Pointer &measure,
                 const turbo::Quantizer::Pointer &data_quantizer = nullptr)
      : entity_(entity),
        query_(nullptr),
        dim_(meta.dimension()),
        compare_cnt_(0),
        quant_dp_list_(
            DiskAnnReadAllocator(entity && entity->uses_buffer_pool())),
        quant_query_scratch_(quant_dp_list_.get_allocator()),
        quant_code_scratch_(quant_dp_list_.get_allocator()) {
    bind_distance(meta, measure, data_quantizer);
  }

  void update(const DiskAnnEntity *entity, const IndexMeta &meta,
              const IndexMetric::Pointer &measure,
              const turbo::Quantizer::Pointer &data_quantizer = nullptr) {
    entity_ = entity;
    bind_distance(meta, measure, data_quantizer);
    dim_ = meta.dimension();
  }

  inline void update_distance(const IndexMetric::MatrixDistance &distance) {
    distance_ = distance;
    cosine_metric_ = false;
  }

  //! Reset query vector data
  inline void reset_query(const void *query) {
    error_code_ = 0;
    query_ = query;
  }

  //! Returns distance
  inline dist_t dist(const void *vec_lhs, const void *vec_rhs) {
    if (ailego_unlikely(vec_lhs == nullptr || vec_rhs == nullptr)) {
      LOG_ERROR("Nullptr of dense vector");

      error_code_ = IndexError_ReadData;
      return 0.0f;
    }

    float score{0.0f};
    distance_(vec_lhs, vec_rhs, dim_, &score);

    return score;
  }

  //! Returns distance between query and vec.
  inline dist_t dist(const void *vec) {
    compare_cnt_++;

    return dist(vec, query_);
  }

  inline dist_t dist(diskann_id_t id) {
    compare_cnt_++;

    const void *vec = entity_->get_vector(id);
    if (ailego_unlikely(vec == nullptr)) {
      LOG_ERROR("Get nullptr vector, id=%u", id);
      error_code_ = IndexError_ReadData;
      return 0.0f;
    }

    return dist(vec, query_);
  }

  inline dist_t dist(diskann_id_t lhs, diskann_id_t rhs) {
    compare_cnt_++;

    const void *vec_lhs = entity_->get_vector(lhs);
    if (ailego_unlikely(vec_lhs == nullptr)) {
      LOG_ERROR("Get nullptr vector, lhs id=%u", lhs);
      error_code_ = IndexError_ReadData;
      return 0.0f;
    }

    const void *vec_rhs = entity_->get_vector(rhs);
    if (ailego_unlikely(vec_rhs == nullptr)) {
      LOG_ERROR("Get nullptr vector, rhs id=%u", rhs);
      error_code_ = IndexError_ReadData;
      return 0.0f;
    }

    return dist(vec_lhs, vec_rhs);
  }

  inline dist_t dist(const IndexStorage::MemoryBlock &lhs,
                     const IndexStorage::MemoryBlock &rhs) {
    compare_cnt_++;
    return dist(lhs.data(), rhs.data());
  }

  // Use the same immutable page admission and borrowing policy for every
  // batch. Release the current pins before requesting the next batch.
  template <class Consume>
  int visit_vector_batches(const diskann_id_t *ids, size_t total,
                           Consume consume) {
    if (!total) return 0;
    if (!ids) return error_code_ = IndexError_InvalidArgument;
    std::array<IndexStorage::MemoryBlock, DiskAnnEntity::kVectorReadBatchSize>
        blocks;
    for (size_t begin = 0; begin < total;) {
      const size_t count = std::min(blocks.size(), total - begin);
      int ret;
      try {
        ret = entity_->read_vectors(ids + begin, blocks.data(), count);
      } catch (const std::bad_alloc &) {
        ret = IndexError_NoMemory;
      }
      if (ret == IndexError_NoMemory) {
        for (auto &block : blocks) block.reset();
        // Optional buffering must yield to the original one-vector read.
        for (size_t i = 0; i < count; ++i) {
          IndexStorage::MemoryBlock block;
          ret = entity_->read_vector(ids[begin + i], block);
          if (ret) return error_code_ = ret;
          ret = consume(ids + begin + i, &block, size_t{1});
          if (ret) return error_code_ = ret;
        }
        begin += count;
        continue;
      }
      if (ret) return error_code_ = ret;
      ret = consume(ids + begin, blocks.data(), count);
      if (ret) return error_code_ = ret;
      for (auto &block : blocks) block.reset();
      begin += count;
    }
    return 0;
  }

  dist_t operator()(const void *vec) {
    return dist(vec);
  }

  void bind_quantizer(const turbo::Quantizer *quantizer, const uint8_t *codes,
                      uint32_t code_size,
                      IndexStorage::Segment::Pointer paged_codes = nullptr,
                      ailego::VecBufferPool *pool = nullptr,
                      const float *inverse_norms = nullptr) {
    inverse_norms_ = inverse_norms;
    quantizer_ = quantizer;
    quant_codes_ = codes;
    quant_code_size_ = code_size;
    paged_codes_ = std::move(paged_codes);
    pq_pool_ = pool;
  }

  int quantize_query(const void *query_rotated) try {
    if (!quantizer_ || !query_rotated) return IndexError_InvalidArgument;
    // The context already owns an admitted LUT. PQ8 can consume it directly.
    adc_pq_ = dynamic_cast<const turbo::PqInt8Quantizer *>(quantizer_);
    cosine_pq_ = cosine_metric_ ? adc_pq_ : nullptr;
    quant_query_scratch_.resize(quantizer_->quantized_query_vector_length() *
                                (cosine_pq_ && !inverse_norms_ ? 2 : 1));
    if (cosine_pq_ &&
        cosine_pq_->quantize_cosine_query(
            query_rotated, quant_query_scratch_.data(), !inverse_norms_)) {
      return 0;
    }
    cosine_pq_ = nullptr;
    quantizer_->quantize_query(query_rotated, quant_query_scratch_.data());
    if (adc_pq_) return 0;
    quant_dist_impl_ =
        quantizer_->distance(quant_query_scratch_.data(), IndexQueryMeta());
    return quant_dist_impl_.valid() ? 0 : IndexError_Unsupported;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  // The medoid may have borrowed a resident page. Prepare the copy path too,
  // before graph reads can consume the remaining workspace.
  void prepare_paged_scoring(size_t count) {
    quant_dp_list_.reserve(count);
    if (quant_code_size_ &&
        count > quant_code_scratch_.max_size() / quant_code_size_)
      throw std::bad_alloc();
    quant_code_scratch_.reserve(count * quant_code_size_);
  }

  void release_query_scoring() {
    if (quant_query_scratch_.get_allocator().budget() !=
        ailego::AllocationBudget::kWorkspace)
      return;
    release_paged_scoring();
    quant_dist_impl_ = {};
    decltype(quant_query_scratch_)(quant_query_scratch_.get_allocator())
        .swap(quant_query_scratch_);
  }

  void release_paged_scoring(bool keep_small = false) {
    if (keep_small &&
        quant_code_scratch_.capacity() <= DiskAnnUtil::kSectorSize &&
        quant_dp_list_.capacity() <= DiskAnnUtil::kSectorSize / sizeof(void *))
      return;
    decltype(quant_code_scratch_)(quant_code_scratch_.get_allocator())
        .swap(quant_code_scratch_);
    decltype(quant_dp_list_)(quant_dp_list_.get_allocator())
        .swap(quant_dp_list_);
    resident_pq_batch_.clear();
  }

  int quantized_dist(const diskann_id_t *ids, uint32_t n, float *dists,
                     bool borrow_pages = true) try {
    if (n == 0) return 0;
    auto release =
        ailego::ScopeGuard::Make([&] { resident_pq_batch_.release(); });
    quant_dp_list_.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      if (entity_ && ids[i] >= entity_->doc_cnt())
        return IndexError_InvalidFormat;
      if (!paged_codes_) {
        if (!quant_codes_) return IndexError_NoReady;
        quant_dp_list_[i] =
            quant_codes_ + static_cast<size_t>(ids[i]) * quant_code_size_;
      }
    }
    if (paged_codes_ &&
        !(borrow_pages && pq_pool_ && pq_pool_->cache_enabled() &&
          resident_pq_batch_.read(*pq_pool_, *paged_codes_, ids, n,
                                  quant_code_size_, quant_dp_list_, true))) {
      const int status =
          ReadPagedQuantizedCodes(*paged_codes_, ids, n, quant_code_size_,
                                  quant_code_scratch_, quant_dp_list_.data());
      if (status != 0) return status;
    }
    if (cosine_pq_ && inverse_norms_) {
      cosine_pq_->calc_distance_dp_query_batch(
          quant_dp_list_.data(), n, quant_query_scratch_.data(), dists);
      for (uint32_t i = 0; i < n; ++i)
        dists[i] = 1.0f + dists[i] * inverse_norms_[ids[i]];
    } else if (cosine_pq_) {
      cosine_pq_->cosine_distance_batch(quant_dp_list_.data(),
                                        quant_query_scratch_.data(), n, dists);
    } else if (adc_pq_) {
      adc_pq_->calc_distance_dp_query_batch(quant_dp_list_.data(), n,
                                            quant_query_scratch_.data(), dists);
    } else {
      quant_dist_impl_.batch(quant_dp_list_.data(), n, dists);
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  int quantized_dist_unvisited(const diskann_id_t *ids, uint32_t n,
                               DiskAnnSearchVisitFilter &visited,
                               DiskAnnReadVector<diskann_id_t> &unvisited,
                               DiskAnnReadVector<float> &distances) try {
    unvisited.clear();
    for (uint32_t i = 0; i < n; ++i) {
      if (entity_ && ids[i] >= entity_->doc_cnt())
        return IndexError_InvalidFormat;
      if (!visited.visited(ids[i])) {
        visited.set_visited(ids[i]);
        unvisited.push_back(ids[i]);
      }
    }
    distances.resize(unvisited.size());
    return quantized_dist(unvisited.data(), unvisited.size(), distances.data());
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  inline void clear() {
    compare_cnt_ = 0;
    error_code_ = 0;
  }

  inline void clear_compare_cnt() {
    compare_cnt_ = 0;
  }

  inline bool error() const {
    return error_code_ != 0;
  }

  inline int error_code() const {
    return error_code_;
  }

  //! Get distances compute times
  inline uint32_t compare_cnt() const {
    return compare_cnt_;
  }

  inline uint32_t dimension() const {
    return dim_;
  }

  DistCalculator(const DistCalculator &) = delete;
  DistCalculator &operator=(const DistCalculator &) = delete;

 private:
  void bind_distance(const IndexMeta &meta, const IndexMetric::Pointer &measure,
                     const turbo::Quantizer::Pointer &external_quantizer) {
    data_quantizer_.reset();
    cosine_metric_ =
        meta.metric_name() == "Cosine" && measure->name() == "Cosine";

    // load(storage, metric) and IndexFlow can override the persisted metric.
    // A quantizer chosen for that persisted metric must not replace the
    // caller's distance function (including an unnamed custom metric).
    if (measure->name() != meta.metric_name()) {
      distance_ = measure->distance();
      return;
    }

    // An externally constructed quantizer (already initialized by the caller)
    // takes precedence over the internal factory selection below.
    if (external_quantizer) {
      turbo::DistanceImpl impl =
          external_quantizer->distance("", IndexQueryMeta());
      if (impl.valid()) {
        data_quantizer_ = external_quantizer;
        distance_ = [func = impl.func(),
                     quant_dim = static_cast<size_t>(data_quantizer_->dim())](
                        const void *m, const void *q, size_t /*dim*/,
                        float *out) { func(m, q, quant_dim, out); };
        return;
      }
      LOG_WARN("External data quantizer has no valid distance, falling back");
    }

    const char *name = nullptr;
    if (meta.data_type() == IndexMeta::DataType::DT_FP16) {
      name = "Fp16Quantizer";
    } else if (meta.data_type() == IndexMeta::DataType::DT_FP32) {
      name = "Fp32Quantizer";
    }
    if (name != nullptr) {
      turbo::Quantizer::Pointer quantizer = IndexFactory::CreateQuantizer(name);
      if (quantizer) {
        IndexMeta quant_meta = meta;
        // Legacy Cosine layout folds the stored norm into an inflated
        // dimension; the turbo-quantizer layout keeps the raw dimension and
        // accounts the norm with extra_meta_size instead.
        if (meta.metric_name() == "Cosine" && meta.extra_meta_size() == 0) {
          quant_meta.set_dimension(meta.dimension() -
                                   sizeof(float) / meta.unit_size());
        }
        if (quantizer->init(quant_meta, quant_meta.metric_params()) == 0) {
          turbo::DistanceImpl impl = quantizer->distance("", IndexQueryMeta());
          if (impl.valid()) {
            data_quantizer_ = std::move(quantizer);
            distance_ = [func = impl.func(), quant_dim = static_cast<size_t>(
                                                 data_quantizer_->dim())](
                            const void *m, const void *q, size_t /*dim*/,
                            float *out) { func(m, q, quant_dim, out); };
            return;
          }
        }
      }
    }
    distance_ = measure->distance();
  }

 private:
  const DiskAnnEntity *entity_;

  turbo::Quantizer::Pointer data_quantizer_{};

  IndexMetric::MatrixDistance distance_;
  const void *query_;
  uint32_t dim_;

  uint32_t compare_cnt_;
  int error_code_{0};

  const turbo::Quantizer *quantizer_{nullptr};
  const turbo::PqInt8Quantizer *adc_pq_{nullptr};
  const turbo::PqInt8Quantizer *cosine_pq_{nullptr};
  bool cosine_metric_{false};
  const float *inverse_norms_{nullptr};
  const uint8_t *quant_codes_{nullptr};
  uint32_t quant_code_size_{0};

  turbo::DistanceImpl quant_dist_impl_{};

  DiskAnnReadVector<const void *> quant_dp_list_;
  DiskAnnReadVector<uint8_t> quant_query_scratch_;
  DiskAnnReadVector<uint8_t> quant_code_scratch_;
  IndexStorage::Segment::Pointer paged_codes_;
  ailego::VecBufferPool *pq_pool_{nullptr};
  ResidentPqBatch resident_pq_batch_;
};

}  // namespace core
}  // namespace zvec
