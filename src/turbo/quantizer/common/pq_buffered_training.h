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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>
#include <turbo/algorithm/kmeans.h>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_threads.h>
#include "core/utility/lloyd_status.h"
#include "pq_quantizer/pq_opq.h"
#include "pq_training_samples.h"

namespace zvec::turbo {

class MatrixStorageSlice final : public ailego::LloydClusterMatrixStorage {
 public:
  MatrixStorageSlice(std::shared_ptr<ailego::LloydClusterMatrixStorage> parent,
                     size_t base, size_t size)
      : parent_(std::move(parent)), base_(base), size_(size) {}

  int read(size_t offset, void *out, size_t bytes) const override {
    if (!parent_ || offset > size_ || bytes > size_ - offset ||
        offset > std::numeric_limits<size_t>::max() - base_) {
      return core::IndexError_InvalidArgument;
    }
    return parent_->read(base_ + offset, out, bytes);
  }

  int write(size_t offset, const void *data, size_t bytes) override {
    if (!parent_ || offset > size_ || bytes > size_ - offset ||
        offset > std::numeric_limits<size_t>::max() - base_) {
      return core::IndexError_InvalidArgument;
    }
    return parent_->write(base_ + offset, data, bytes);
  }

 private:
  std::shared_ptr<ailego::LloydClusterMatrixStorage> parent_;
  size_t base_;
  size_t size_;
};

// Subspaces already run in parallel. Run each subspace's Lloyd tasks on
// its current worker instead of starting another single-worker pool.
class PqInlineExecutor {
 public:
  size_t count() const {
    return 1;
  }
  const PqInlineExecutor *make_group() const {
    return this;
  }
  void submit(ailego::ClosureHandler task) const {
    task->run();
  }
  void wait_finish() const {}
};

template <class T, class Algorithm, class Pool>
int FitPqChunk(Algorithm &algorithm, Pool &local, size_t num, size_t offset,
               size_t d, size_t k, uint32_t max_iters, uint32_t chain_length,
               double epsilon, uint8_t *centroids) {
  Kmc2CentroidsGenerator<Algorithm, Pool> gen;
  gen.set_chain_length(chain_length);
  gen.set_assumption_free(false);
  auto status = algorithm.init_centroids(local, gen);
  double cost = 0;
  // Random initialization without replacement can yield fewer than k
  // centroids. Keep the original small-sample result without running Lloyd.
  const auto &cents = algorithm.centroids();
  const bool small_sample = status == ailego::LloydStatus::kCentroidMismatch &&
                            chain_length == 0 && num < k &&
                            cents.count() == num;
  if (!small_sample) {
    if (status != ailego::LloydStatus::kOk)
      return core::LloydIndexStatus(status, algorithm.matrix_status());
    for (uint32_t iter = 0; iter < max_iters; ++iter) {
      double old_cost = cost;
      status = algorithm.cluster_once(local, &cost);
      if (status != ailego::LloydStatus::kOk)
        return core::LloydIndexStatus(status, algorithm.matrix_status());
      if (std::abs(cost - old_cost) < epsilon) break;
    }
  }
  for (size_t c = 0; c < cents.count(); ++c) {
    std::memcpy(centroids + (offset * k + c * d) * sizeof(T), cents[c],
                d * sizeof(T));
  }
  return 0;
}

// One temporary file holds the selected samples, contiguous subspaces,
// transposed Lloyd batches and (only for OPQ) the reconstruction.
struct PqBufferedTraining {
  const char *name;
  size_t dimension;
  ailego::BudgetedVector<uint32_t> chunk_offsets;
  size_t centroid_count;
  size_t sample_limit;
  uint32_t max_iters;
  uint32_t chain_length;
  double epsilon;
  bool normalize;
  bool zero_mean;

  template <class T, class Model, class RunChunks>
  int train(const core::IndexHolder::Pointer &holder, size_t num,
            const std::shared_ptr<ailego::LloydClusterMatrixStorage> &file,
            Model &model, RunChunks run_chunks,
            const PqOpq::ReconstructSum &reconstruct) const {
    const auto &offsets = chunk_offsets;
    const size_t num_chunks = offsets.size() - 1;
    const size_t row_bytes = dimension * sizeof(T);
    const size_t samples_bytes = num * row_bytes;
    auto chunk_dim = [&](size_t m) { return offsets[m + 1] - offsets[m]; };
    auto &opq = model.opq;
    auto &next_center = model.centroid;
    int ret = CollectPqTrainingSamplesTo(
        holder, sample_limit, row_bytes,
        [&](size_t slot, const void *row) {
          return file->write(slot * row_bytes, row, row_bytes);
        },
        ailego::AllocationBudget::kWorkspace);
    if (ret != 0) return ret;

    using Workspace = std::vector<T, ailego::BudgetedAllocator<T>>;
    if (normalize || zero_mean) {
      Workspace row(dimension);
      if (zero_mean) next_center.assign(dimension, 0.0f);
      for (size_t i = 0; i < num; ++i) {
        ret = file->read(i * row_bytes, row.data(), row_bytes);
        if (ret != 0) return ret;
        if (normalize) {
          float norm = 0.0f;
          Normalizer<T>::L2(row.data(), dimension, &norm);
          ret = file->write(i * row_bytes, row.data(), row_bytes);
          if (ret != 0) return ret;
        }
        // Sum in precisely the selected-sample order, as on the heap path.
        if (zero_mean) {
          for (size_t d = 0; d < dimension; ++d)
            next_center[d] += static_cast<float>(row[d]);
        }
      }
      if (zero_mean) {
        for (auto &value : next_center) value /= static_cast<float>(num);
      }
    }
    const size_t tile_rows = TrainingTileRows(num, row_bytes, 2);
    Workspace tile;
    Workspace subspace;
    auto write_subspaces = [&](size_t first, size_t count,
                               const T *rows) -> int {
      subspace.resize(count * dimension);
      for (size_t m = 0; m < num_chunks; ++m) {
        const size_t offset = offsets[m];
        const size_t width = chunk_dim(m);
        for (size_t i = 0; i < count; ++i)
          std::memcpy(subspace.data() + i * width,
                      rows + i * dimension + offset, width * sizeof(T));
        int status = file->write(
            samples_bytes + (offset * num + first * width) * sizeof(T),
            subspace.data(), count * width * sizeof(T));
        if (status != 0) return status;
      }
      return 0;
    };
    if (zero_mean || !opq.enabled()) {
      tile.resize(std::min(num, tile_rows) * dimension);
      for (size_t first = 0; first < num; first += tile_rows) {
        const size_t count = std::min(tile_rows, num - first);
        ret = file->read(first * row_bytes, tile.data(), count * row_bytes);
        if (ret != 0) return ret;
        if (zero_mean) {
          for (size_t i = 0; i < count; ++i)
            for (size_t d = 0; d < dimension; ++d)
              tile[i * dimension + d] -= next_center[d];
          ret = file->write(first * row_bytes, tile.data(), count * row_bytes);
          if (ret != 0) return ret;
        }
        if (!opq.enabled()) {
          ret = write_subspaces(first, count, tile.data());
          if (ret != 0) return ret;
        }
      }
    }
    Workspace().swap(tile);
    Workspace().swap(subspace);

    auto train_chunks = [&](uint32_t iters) -> int {
      Workspace().swap(subspace);
      return run_chunks([&](size_t m, size_t lanes) -> int {
        const size_t width = chunk_dim(m);
        const size_t offset = offsets[m] * num * sizeof(T);
        const size_t bytes = num * width * sizeof(T);
        using Algorithm =
            typename NumericalKmeans<T, PqInlineExecutor>::BudgetedCluster;
        Algorithm algorithm(centroid_count, width);
        algorithm.prepare_features(
            num, std::make_shared<MatrixStorageSlice>(
                     file, 2 * samples_bytes + offset, bytes));
        {
          // Parallel workers compete with cached scratch pages. Only a
          // single row is required to feed Lloyd, so never wait for a batch.
          size_t batch =
              TrainingTileRows(num, width * sizeof(T), lanes, 64 * 1024);
          ailego::OptionalBudgetedVector<T> window;
          while (batch > 1) {
            try {
              window.resize(batch * width);
              break;
            } catch (const std::bad_alloc &) {
              batch /= 2;
            }
          }
          Workspace row;
          if (batch == 1) row.resize(width);
          T *rows = batch == 1 ? row.data() : window.data();
          for (size_t first = 0; first < num; first += batch) {
            const size_t count = std::min(batch, num - first);
            int status =
                file->read(samples_bytes + offset + first * width * sizeof(T),
                           rows, count * width * sizeof(T));
            if (status != 0) return status;
            for (size_t i = 0; i < count; ++i)
              algorithm.append(rows + i * width, width);
            if (algorithm.matrix_status()) return algorithm.matrix_status();
          }
        }
        PqInlineExecutor local;
        return FitPqChunk<T>(algorithm, local, num, offsets[m], width,
                             centroid_count, iters, chain_length, epsilon,
                             model.centroids->data());
      });
    };
    if (opq.enabled()) {
      if constexpr (std::is_same_v<T, float>) {
        ret = opq.train_rows(
            num, name,
            [&](size_t first, size_t count, float *rows) {
              return file->read(first * row_bytes, rows, count * row_bytes);
            },
            write_subspaces, train_chunks, reconstruct,
            [&](size_t first, size_t count, float *rows) {
              return file->read(3 * samples_bytes + first * row_bytes, rows,
                                count * row_bytes);
            },
            [&](size_t first, size_t count, const float *rows) {
              return file->write(3 * samples_bytes + first * row_bytes, rows,
                                 count * row_bytes);
            });
        if (ret != 0) return ret;
      } else {
        return core::IndexError_InvalidArgument;
      }
    }
    return train_chunks(max_iters);
  }
};

}  // namespace zvec::turbo
