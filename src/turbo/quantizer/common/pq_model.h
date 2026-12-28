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

#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include "pq_quantizer/pq_opq.h"

namespace zvec::turbo {

// Pointers in the cache point into centroids. Move the two together and
// never copy the pointers into a different codebook.
struct PqModel {
  template <class T>
  using Vector = ailego::ConditionalBudgetedVector<T>;
  using Chunk = Vector<const void *>;

  explicit PqModel(
      ailego::AllocationBudget budget = ailego::AllocationBudget::kHeap)
      : centroid(ailego::ConditionalBudgetedAllocator<float>(budget)),
        opq(budget),
        centroid_ptrs_cache(
            ailego::ConditionalBudgetedAllocator<Chunk>(budget)),
        sub_centroid_norms(
            ailego::ConditionalBudgetedAllocator<float>(budget)) {}

  void allocate_centroids(size_t bytes) {
    centroids = std::make_shared<Vector<uint8_t>>(bytes, allocator<uint8_t>());
  }

  // init() can preallocate centroids. Only a published model has a cache.
  bool trained() const noexcept {
    return !centroid_ptrs_cache.empty();
  }

  // A retry needs the OPQ settings, but creates a new rotation and codebook.
  void clear_trained_model() noexcept {
    PqModel empty(memory_policy());
    empty.opq = std::move(opq);
    empty.opq.reset_rotation();
    *this = std::move(empty);
  }

  ailego::AllocationBudget memory_policy() const {
    return centroid.get_allocator().budget();
  }

  void resize_cache(size_t chunks) {
    centroid_ptrs_cache.resize(chunks, Chunk(allocator<const void *>()));
  }

  template <class T>
  ailego::ConditionalBudgetedAllocator<T> allocator() const {
    return ailego::ConditionalBudgetedAllocator<T>(centroid.get_allocator());
  }

  PqModel(PqModel &&) = default;
  PqModel &operator=(PqModel &&) = default;

  // Consecutive [kNumCentroids][chunk_dim(m)] blocks of fp32 or fp16.
  // Only an unpublished training candidate writes these bytes. Direct
  // symmetric handles share them as const across model replacement.
  std::shared_ptr<Vector<uint8_t>> centroids;
  Vector<float> centroid;  // Optional global mean.
  PqOpq opq;
  Vector<Chunk> centroid_ptrs_cache;
  Vector<float> sub_centroid_norms;
  std::shared_ptr<const Vector<float>>
      dist_table;  // Only populated for SDC; shared with sym_distance handles.
};

// One encoder belongs to one caller. Overwrites construct it before
// truncation so every row can use the same charged scratch.
template <class Pq>
class PqRowEncoder {
 public:
  explicit PqRowEncoder(const Pq &pq)
      : pq_(pq),
        row_(pq.model_.template allocator<uint8_t>()),
        rotated_(pq.model_.template allocator<float>()) {
    if (pq.meta_.metric_name() == "Cosine" || pq.use_zero_mean_)
      row_.resize(size_t{pq.original_dim_} * pq.element_size());
    if (pq.model_.opq.enabled()) rotated_.resize(pq.original_dim_);
  }

  void operator()(const void *input, void *output) {
    float norm = 0.0f;
    if (!row_.empty()) {
      std::memcpy(row_.data(), input, row_.size());
      if (pq_.input_data_type_ == DataType::kFp16)
        transform(reinterpret_cast<ailego::Float16 *>(row_.data()), &norm);
      else
        transform(reinterpret_cast<float *>(row_.data()), &norm);
      input = row_.data();
    }
    // OPQ needs distinct input and output even for a single row.
    if (!rotated_.empty()) {
      pq_.model_.opq.rotate(static_cast<const float *>(input), rotated_.data());
      input = rotated_.data();
    }
    pq_.encode_row(input, norm, output);
  }

 private:
  // Keep the training order and save the original norm for dequantization.
  template <class T>
  void transform(T *values, float *norm) const {
    if (pq_.meta_.metric_name() == "Cosine")
      Normalizer<T>::L2(values, pq_.original_dim_, norm);
    if (pq_.use_zero_mean_) {
      for (size_t i = 0; i < pq_.original_dim_; ++i)
        values[i] -= pq_.model_.centroid[i];
    }
  }

  const Pq &pq_;
  PqModel::Vector<uint8_t> row_;
  PqModel::Vector<float> rotated_;
};

}  // namespace zvec::turbo
