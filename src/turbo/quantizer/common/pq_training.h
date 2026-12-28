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
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <random>
#include <thread>
#include <type_traits>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <turbo/algorithm/kmeans.h>
#include <turbo/quantizer/pq_fast_quantizer/pq_fast_quantizer.h>
#include <turbo/quantizer/pq_int4_quantizer/pq_int4_quantizer.h>
#include <turbo/quantizer/pq_int8_quantizer/pq_int8_quantizer.h>
#include <zvec/core/framework/index_threads.h>
#include "core/utility/lloyd_status.h"
#include "pq_buffered_training.h"
#include "pq_model.h"
#include "pq_training_samples.h"

namespace zvec::turbo {

struct PqTraining {
  using ScratchFactory =
      int (*)(size_t, std::shared_ptr<ailego::LloydClusterMatrixStorage> *);

  template <class Pq>
  static int Train(Pq &pq, core::IndexHolder::Pointer holder, uint32_t workers,
                   ScratchFactory scratch = nullptr) {
    return TrainConfigured(pq, std::move(holder), workers, scratch,
                           pq.memory_policy());
  }

  static PqModel *UntrainedModel(Quantizer &target) noexcept {
    auto untrained = [](PqModel &model) {
      return model.trained() ? nullptr : &model;
    };
    if (auto *pq = dynamic_cast<PqInt8Quantizer *>(&target))
      return untrained(pq->model_);
    if (auto *pq = dynamic_cast<PqInt4Quantizer *>(&target))
      return untrained(pq->model_);
    if (auto *pq = dynamic_cast<PqFastQuantizer *>(&target))
      return untrained(pq->model_);
    return nullptr;
  }

  // IVF and DiskANN use ADC on both storage backends. Keep the caller's
  // training options and let graph users request SDC via prepare_build().
  static int TrainForBuild(Quantizer &target, core::IndexHolder::Pointer input,
                           uint32_t workers, ailego::AllocationBudget budget,
                           ScratchFactory scratch) {
    auto train = [&](auto &pq) {
      return TrainConfigured(pq, std::move(input), pq.thread_count_, scratch,
                             budget, /*precompute_sdc=*/false);
    };
    if (auto *pq = dynamic_cast<PqInt8Quantizer *>(&target)) return train(*pq);
    if (auto *pq = dynamic_cast<PqInt4Quantizer *>(&target)) return train(*pq);
    if (auto *pq = dynamic_cast<PqFastQuantizer *>(&target))
      return TrainConfigured(*pq, std::move(input), workers, scratch, budget);
    return kErrUnsupported;
  }

  template <class Pq>
  static int Allocate(const Pq &pq, PqModel &model) {
    model.allocate_centroids(static_cast<size_t>(pq.original_dim_) *
                             Pq::kNumCentroids * pq.element_size());
    return model.opq.initialize_rotation();
  }

  template <class Pq>
  static int Init(Pq &pq, const core::IndexMeta &meta,
                  const ailego::Params &params) {
    int ret = pq.configure(meta, params);
    if (ret != 0) return ret;
    ret = Status([&] { return Allocate(pq, pq.model_); });
    if (ret != 0) {
      pq.initialized_ = false;
      pq.model_ = PqModel(pq.budget_);
      if constexpr (std::is_same_v<Pq, PqInt8Quantizer>)
        PqModel::Vector<uint32_t>().swap(pq.chunk_offsets_);
    }
    return ret;
  }

  // Decode into an independent model so that allocation failures cannot
  // expose a mixture of the new geometry and the old pointer cache.
  template <class Pq>
  static int Restore(Pq &pq, const void *data, size_t len) {
    if (!pq.initialized_ || !data) return kErrUnsupported;
    return Status([&]() -> int {
      Pq candidate;
      candidate.set_memory_policy(pq.budget_);
      candidate.model_ = PqModel(pq.budget_);
      candidate.model_.opq = pq.model_.opq;
      candidate.meta_ = pq.meta_;
      candidate.initialized_ = true;
      candidate.thread_count_ = pq.thread_count_;
      candidate.markov_chain_length_ = pq.markov_chain_length_;
      candidate.epsilon_ = pq.epsilon_;
      if constexpr (std::is_same_v<Pq, PqInt8Quantizer>)
        candidate.precompute_sdc_ = pq.precompute_sdc_;
      int ret = candidate.load_model(data, len);
      if (ret != 0) return ret;
      pq = std::move(candidate);
      return 0;
    });
  }

  template <class Pq, class Finish>
  static int TrainImpl(Pq &pq, core::IndexHolder::Pointer holder,
                       uint32_t workers, ScratchFactory scratch,
                       ailego::AllocationBudget budget, const char *name,
                       Finish finish) {
    if (!pq.initialized_ || !holder) return kErrUnsupported;
    return Status([&]() -> int {
      auto &live = pq.model_;
      PqModel candidate(budget);
      candidate.opq = live.opq.make_training_copy(budget);
      // Only an unused init() buffer can be lent to the first training run.
      // train, deserialize and import all populate the cache on success.
      bool borrowed =
          live.centroids && !live.trained() && live.memory_policy() == budget;
      if (!live.centroids) {
        if (int ret = Allocate(pq, candidate); ret != 0) return ret;
      } else if (!borrowed) {
        candidate.allocate_centroids(live.centroids->size());
      }
      auto restore = ailego::ScopeGuard::Make([&] {
        if (borrowed) {
          std::fill(candidate.centroids->begin(), candidate.centroids->end(),
                    0);
          live.centroids.swap(candidate.centroids);
        }
      });
      if (borrowed) live.centroids.swap(candidate.centroids);
      int ret = TrainSamples(pq, candidate, std::move(holder), workers, scratch,
                             name);
      if (ret != 0) return ret;
      // Finish all allocations before publishing the model and its budget.
      finish(candidate);
      if constexpr (std::is_same_v<Pq, PqInt8Quantizer>) {
        auto &offsets = pq.chunk_offsets_;
        if (offsets.get_allocator().budget() != budget) {
          offsets = PqModel::Vector<uint32_t>(offsets,
                                              candidate.allocator<uint32_t>());
        }
      }
      static_assert(std::is_nothrow_move_assignable_v<PqModel>);
      live = std::move(candidate);
      pq.set_memory_policy(budget);
      borrowed = false;
      return 0;
    });
  }

  template <class TrainChunk>
  static int ForEachChunk(core::IndexThreads::TaskGroup &group, size_t lanes,
                          size_t chunks, TrainChunk train) {
    std::atomic<int> error{0};
    auto record = [&](int ret) {
      int expected = 0;
      if (ret != 0) error.compare_exchange_strong(expected, ret);
    };
    // Catch at both boundaries. A failed submission can leave earlier
    // workers running with references to the samples and candidate model.
    record(Status([&] {
      for (size_t i = 0; i < std::min(lanes, chunks) && error == 0; ++i) {
        group.submit(ailego::Closure::New([&, i] {
          record(Status([&]() -> int {
            for (size_t m = i; m < chunks && error == 0; m += lanes) {
              if (int ret = train(m); ret != 0) return ret;
            }
            return 0;
          }));
        }));
      }
      return 0;
    }));
    group.wait_finish();
    return error.load();
  }

 private:
  static int TrainConfigured(PqInt8Quantizer &pq,
                             core::IndexHolder::Pointer holder,
                             uint32_t workers, ScratchFactory scratch,
                             ailego::AllocationBudget budget,
                             bool precompute_sdc = true);
  static int TrainConfigured(PqInt4Quantizer &pq,
                             core::IndexHolder::Pointer holder,
                             uint32_t workers, ScratchFactory scratch,
                             ailego::AllocationBudget budget,
                             bool precompute_sdc = true);
  static int TrainConfigured(PqFastQuantizer &pq,
                             core::IndexHolder::Pointer holder,
                             uint32_t workers, ScratchFactory scratch,
                             ailego::AllocationBudget budget);

  template <class Fn>
  static int Status(Fn fn) noexcept {
    try {
      return fn();
    } catch (const std::bad_alloc &) {
      return core::IndexError_NoMemory;
    } catch (...) {
      return core::IndexError_Runtime;
    }
  }

  // PQ4 and FastScan keep the original full-buffer partial shuffle on heap.
  static int Collect(const core::IndexHolder::Pointer &holder, size_t count,
                     size_t num, size_t stride,
                     ailego::ConditionalBudgetedVector<uint8_t> &data) {
    core::IndexHolder::Iterator::Pointer iter;
    if (int ret = core::CreateHolderIterator(holder.get(), &iter); ret != 0)
      return ret;
    data.resize(count * stride);
    size_t row = 0;
    for (; iter->is_valid(); iter->next(), ++row) {
      if (int ret = iter->status(); ret != 0) return ret;
      if (row >= count) return core::IndexError_Mismatch;
      const void *src = iter->data();
      if (int ret = iter->status(); ret != 0) return ret;
      if (!src) return core::IndexError_ReadData;
      std::memcpy(data.data() + row * stride, src, stride);
    }
    if (int ret = iter->status(); ret != 0) return ret;
    if (row != count) return core::IndexError_Mismatch;
    if (num < count) {
      std::mt19937 rng(42);
      for (size_t i = 0; i < num; ++i) {
        std::uniform_int_distribution<size_t> dist(i, count - 1);
        size_t j = dist(rng);
        if (i != j) {
          std::swap_ranges(data.data() + i * stride,
                           data.data() + (i + 1) * stride,
                           data.data() + j * stride);
        }
      }
      data.resize(num * stride);
      data.shrink_to_fit();
    }
    return 0;
  }

  template <class Pq>
  static int TrainSamples(Pq &pq, PqModel &model,
                          core::IndexHolder::Pointer holder, uint32_t workers,
                          ScratchFactory scratch, const char *name) {
    const size_t count = holder->count();
    const size_t num = std::min(count, Pq::kMaxTrainVectors);
    const size_t stride =
        static_cast<size_t>(pq.original_dim_) * pq.element_size();
    if (!num || !stride) return kErrUnsupported;
    const auto budget = model.memory_policy();
    const bool budgeted = budget == ailego::AllocationBudget::kWorkspace;
    ailego::ConditionalBudgetedVector<uint8_t> data{
        ailego::ConditionalBudgetedAllocator<uint8_t>(budget)};
    const bool cosine = pq.meta_.metric_name() == "Cosine";
    if (budgeted) {
      if (!workers) workers = std::max(std::thread::hardware_concurrency(), 1u);
      workers = std::min(workers, pq.num_chunk_);
    }
    if (budgeted || std::is_same_v<Pq, PqInt8Quantizer>) {
      if (num > std::numeric_limits<size_t>::max() / stride ||
          holder->dimension() != pq.original_dim_ ||
          holder->element_size() != stride ||
          holder->data_type() != (pq.input_data_type_ == DataType::kFp16
                                      ? core::IndexMeta::DataType::DT_FP16
                                      : core::IndexMeta::DataType::DT_FP32))
        return kErrUnsupported;

      if (budgeted && scratch) {
        const size_t regions = model.opq.enabled() ? 4 : 3;
        if (num * stride > std::numeric_limits<size_t>::max() / regions)
          return core::IndexError_Overflow;
        std::shared_ptr<ailego::LloydClusterMatrixStorage> file;
        int ret = scratch(regions * num * stride, &file);
        if (ret != 0) return ret;
        // Small matrices stay resident under the same budget.
        if (file) {
          PqBufferedTraining training{name,
                                      pq.original_dim_,
                                      {},
                                      Pq::kNumCentroids,
                                      Pq::kMaxTrainVectors,
                                      Pq::kMaxKmeansIters,
                                      pq.markov_chain_length_,
                                      pq.epsilon_,
                                      cosine,
                                      pq.use_zero_mean_};
          auto &offsets = training.chunk_offsets;
          offsets.resize(static_cast<size_t>(pq.num_chunk_) + 1);
          for (size_t m = 0; m < pq.num_chunk_; ++m)
            offsets[m + 1] = offsets[m] + pq.chunk_dim(m);
          core::SingleQueueIndexThreads pool(workers, false);
          auto run = [&](auto train) {
            auto group = pool.make_group();
            if (!group) return static_cast<int>(core::IndexError_Runtime);
            int status =
                ForEachChunk(*group, pool.count(), pq.num_chunk_,
                             [&](size_t m) { return train(m, pool.count()); });
            if (!status && model.centroid_ptrs_cache.empty())
              pq.build_centroid_ptrs_cache(model);
            return status;
          };
          auto reconstruct = [&](const float *rotated, size_t n, float *out) {
            double sum = 0;
            pq_reconstruct_batch<Pq::kNumCentroids>(
                rotated, n, pq.original_dim_, model.centroid_ptrs_cache,
                pq.l2_batch_fn_, [&](size_t m) { return pq.chunk_dim(m); }, out,
                &sum);
            return sum;
          };
          return pq.input_data_type_ == DataType::kFp16
                     ? training.train<ailego::Float16>(holder, num, file, model,
                                                       run, reconstruct)
                     : training.train<float>(holder, num, file, model, run,
                                             reconstruct);
        }
      }

      if (!model.opq.enabled() && !pq.use_zero_mean_ && !cosine) {
        ailego::ConditionalBudgetedVector<const void *> rows{
            ailego::ConditionalBudgetedAllocator<const void *>(budget)};
        std::shared_ptr<const void> lifetime;
        int ret = BorrowPqTrainingSamples(holder, Pq::kMaxTrainVectors, stride,
                                          &rows, &lifetime, budget);
        if (ret == 0) {
          holder.reset();
          return TrainChunks(pq, model, nullptr, num, stride, workers,
                             Pq::kMaxKmeansIters, rows.data());
        }
        if (ret != core::IndexError_NotImplemented) return ret;
      }
      if (int ret = ReadPqTrainingSamples(holder, Pq::kMaxTrainVectors, stride,
                                          &data, budget);
          ret != 0)
        return ret;
    } else {
      if (count > std::numeric_limits<size_t>::max() / stride)
        return kErrUnsupported;
      if (int ret = Collect(holder, count, num, stride, data); ret != 0)
        return ret;
    }
    holder.reset();
    auto prepare = [&](auto *values) {
      if (cosine) pq.normalize_batch(values, num);
      if (pq.use_zero_mean_) pq.compute_and_subtract_center(values, num, model);
    };
    if (pq.input_data_type_ == DataType::kFp16)
      prepare(reinterpret_cast<ailego::Float16 *>(data.data()));
    else
      prepare(reinterpret_cast<float *>(data.data()));

    auto train = [&](uint32_t iters) {
      return TrainChunks(pq, model, data.data(), num, stride, workers, iters);
    };
    int ret =
        model.opq.train(data.data(), num, name, train,
                        [&](const float *rotated, size_t nrows, float *x_hat) {
                          return pq_reconstruct_batch<Pq::kNumCentroids>(
                              rotated, nrows, pq.original_dim_,
                              model.centroid_ptrs_cache, pq.l2_batch_fn_,
                              [&](size_t m) { return pq.chunk_dim(m); }, x_hat);
                        });
    if (ret != 0) return ret;
    return train(Pq::kMaxKmeansIters);
  }

  template <class Pq>
  static int TrainChunks(Pq &pq, PqModel &model, const void *data, size_t num,
                         size_t stride, uint32_t workers, uint32_t max_iters,
                         const void *const *rows = nullptr) {
    core::SingleQueueIndexThreads pool(workers, false);
    auto group = pool.make_group();
    if (!group) return core::IndexError_Runtime;
    int ret = ForEachChunk(*group, pool.count(), pq.num_chunk_, [&](size_t m) {
      const size_t d = pq.chunk_dim(m);
      size_t offset = m * d;
      if constexpr (std::is_same_v<Pq, PqInt8Quantizer>)
        offset = pq.chunk_offsets_[m];
      auto train = [&](auto *typed) {
        return TrainChunk(typed, rows, num, stride, offset, d,
                          Pq::kNumCentroids, max_iters, pq.markov_chain_length_,
                          pq.epsilon_, model.centroids->data(),
                          model.memory_policy());
      };
      return pq.input_data_type_ == DataType::kFp16
                 ? train(static_cast<const ailego::Float16 *>(data))
                 : train(static_cast<const float *>(data));
    });
    if (ret == 0 && model.centroid_ptrs_cache.empty())
      pq.build_centroid_ptrs_cache(model);
    return ret;
  }

  template <class T>
  static int TrainChunk(const T *data, const void *const *rows, size_t num,
                        size_t stride, size_t offset, size_t d, size_t k,
                        uint32_t max_iters, uint32_t chain_length,
                        double epsilon, uint8_t *centroids,
                        ailego::AllocationBudget budget) {
    auto fit = [&](auto &algorithm, auto &local) {
      for (size_t i = 0; i < num; ++i) {
        const T *row =
            rows ? static_cast<const T *>(rows[i])
                 : reinterpret_cast<const T *>(
                       reinterpret_cast<const uint8_t *>(data) + i * stride);
        algorithm.append(row + offset, d);
      }
      return FitPqChunk<T>(algorithm, local, num, offset, d, k, max_iters,
                           chain_length, epsilon, centroids);
    };
    if (budget == ailego::AllocationBudget::kWorkspace) {
      typename NumericalKmeans<T, PqInlineExecutor>::BudgetedCluster algorithm(
          k, d);
      algorithm.prepare_features(num);
      PqInlineExecutor local;
      return fit(algorithm, local);
    }
    using Pool = core::SingleQueueIndexThreads;
    NumericalKmeans<T, Pool> algorithm(k, d);
    Pool local(1, false);
    return fit(algorithm, local);
  }
};

}  // namespace zvec::turbo
