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
#include <memory>
#include <vector>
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

}  // namespace zvec::turbo
