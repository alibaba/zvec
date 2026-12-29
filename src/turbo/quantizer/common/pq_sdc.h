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

#include <cstddef>
#include <memory>
#include <utility>
#include <turbo/quantizer/distance.h>
#include <zvec/core/framework/index_error.h>
#include "pq_model.h"

namespace zvec::turbo {

// PQ4 and PQ8 share the same codebook layout. Only the code packing and
// the number of centroids per chunk differ.
struct PqSdc {
  template <class Pq>
  static void BuildTable(const Pq &pq, PqModel &model) {
    if (model.dist_table) return;
    constexpr size_t k = Pq::kNumCentroids;
    auto table = std::make_shared<PqModel::Vector<float>>(
        static_cast<size_t>(pq.num_chunk_) * k * k, model.allocator<float>());
    for (size_t m = 0; m < pq.num_chunk_; ++m) {
      auto &ptrs = model.centroid_ptrs_cache[m];
      for (size_t i = 0; i < k; ++i) {
        pq.batch_fn_(ptrs.data(), ptrs[i], k, pq.chunk_dim(m),
                     table->data() + (m * k + i) * k, nullptr);
      }
    }
    model.dist_table = std::move(table);
  }

  template <class Pq>
  static int Prepare(Pq &pq) try {
    if (pq.model_.centroid_ptrs_cache.empty()) return kErrUnsupported;
    BuildTable(pq, pq.model_);
    return 0;
  } catch (const std::bad_alloc &) {
    return core::IndexError_NoMemory;
  }

  template <class Pq>
  static float Distance(const Pq &pq, const void *a, const void *b) {
    const auto &model = pq.model_;
    if (!model.dist_table)
      return Direct<Pq::kNumCentroids>(*model.centroids, pq.original_dim_,
                                       pq.num_chunk_, pq.element_size(),
                                       pq.batch_fn_, a, b);
    float result = 0;
    pq.sdc_fn_(a, b, model.dist_table->data(), pq.num_chunk_, &result);
    return result;
  }

  template <class Pq>
  static DistanceImpl Bind(const Pq &pq, const void *query) {
    // Retain only the immutable data used by this handle. Never consult a
    // later model or build a full table for an individual query.
    DistanceFunc scalar;
    BatchDistanceFunc batch;
    if (auto table = pq.model_.dist_table) {
      scalar = [table, fn = pq.sdc_fn_](const void *a, const void *b,
                                        size_t chunks, float *out) {
        fn(a, b, table->data(), chunks, out);
      };
      if (pq.batch_sdc_fn_) {
        batch = [table, fn = pq.batch_sdc_fn_](
                    const void *const *codes, const void *code, size_t count,
                    size_t chunks, float *out, const void *const *) {
          fn(codes, code, table->data(), count, chunks, out);
        };
      }
    } else {
      if (pq.model_.centroid_ptrs_cache.empty()) return {};
      std::shared_ptr<const PqModel::Vector<uint8_t>> book =
          pq.model_.centroids;
      scalar = [book = std::move(book), dim = pq.original_dim_,
                chunks = pq.num_chunk_, unit = pq.element_size(),
                fn = pq.batch_fn_](const void *a, const void *b, size_t,
                                   float *out) {
        *out = Direct<Pq::kNumCentroids>(*book, dim, chunks, unit, fn, a, b);
      };
    }
    return DistanceImpl(std::move(scalar), std::move(batch), query,
                        pq.quantized_datapoint_vector_length(), pq.num_chunk_,
                        pq.memory_policy());
  }

 private:
  template <size_t K>
  static float Direct(const PqModel::Vector<uint8_t> &book, size_t dim,
                      size_t chunks, size_t unit, const BatchDistanceFunc &fn,
                      const void *a, const void *b) {
    auto index = [](const void *code, size_t m) -> size_t {
      const auto *bytes = static_cast<const uint8_t *>(code);
      if constexpr (K == 16) return (bytes[m / 2] >> ((m & 1) * 4)) & 15;
      return bytes[m];
    };
    // Non-uniform PQ8 puts the longer chunks first.
    const size_t width = dim / chunks, extra = dim % chunks;
    const auto *block = book.data();
    float result = 0;
    for (size_t m = 0; m < chunks; ++m) {
      const size_t d = width + (m < extra);
      const size_t stride = d * unit;
      const void *candidate = block + index(b, m) * stride;
      float part = 0;
      fn(&candidate, block + index(a, m) * stride, 1, d, &part, nullptr);
      result += part;
      block += K * stride;
    }
    return result;
  }
};

}  // namespace zvec::turbo
