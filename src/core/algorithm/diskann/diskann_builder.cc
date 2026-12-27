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

#include "diskann_builder.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>
#include <type_traits>
#include <vector>
#include <ailego/pattern/defer.h>
#include <turbo/distance/matrix.h>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/container/vector.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/interface/index_factory.h>
#include "algorithm/cluster/vector_mean.h"
#include "turbo/quantizer/common/pq_training.h"
#include "utility/budgeted_input_policy.h"
#include "utility/ordinal_access_holder.h"
#include "utility/owned_vector_holder.h"
#include "utility/pq_scratch.h"
#include "utility/prefix_index_holder.h"
#include "utility/stable_vector_holder.h"
#include "diskann_context.h"
#include "diskann_params.h"
#include "diskann_util.h"

namespace zvec {
namespace core {

int DiskAnnBuilder::init(const IndexMeta &meta, const ailego::Params &params) {
  LOG_INFO("Begin DiskAnnBuilder::init");

  if (state_ != BUILD_STATE_INIT) {
    LOG_ERROR("Cleanup DiskAnnBuilder before reinitializing it");
    return IndexError_NoReady;
  }

  cleanup();
  log_diskann_io_backend();

  params.get(PARAM_DISKANN_BUILDER_MAX_DEGREE, &max_degree_);
  params.get(PARAM_DISKANN_BUILDER_LIST_SIZE, &list_size_);
  params.get(PARAM_DISKANN_BUILDER_THREAD_COUNT, &build_thread_count_);

  if (build_thread_count_ == 0) {
    build_thread_count_ = std::max(1U, std::thread::hardware_concurrency());
  }

  if (build_thread_count_ > std::thread::hardware_concurrency()) {
    LOG_WARN("Build thread count [%s] greater than cpu cores %u",
             PARAM_DISKANN_BUILDER_THREAD_COUNT.c_str(),
             std::thread::hardware_concurrency());
  }

  uint32_t max_pq_chunk_num{0};
  if (params.get(PARAM_DISKANN_BUILDER_MAX_PQ_CHUNK_NUM, &max_pq_chunk_num)) {
    if (max_pq_chunk_num > meta.dimension()) {
      LOG_ERROR(
          "PQ Chunk Num larger than dimension, PQ Chunk Num: %d, Dimension: %d",
          max_pq_chunk_num, meta.dimension());
      return IndexError_InvalidArgument;
    }

    max_pq_chunk_num_ = max_pq_chunk_num;
  }

  if (params.has(PARAM_DISKANN_BUILDER_MEMORY_LIMIT)) {
    params.get(PARAM_DISKANN_BUILDER_MEMORY_LIMIT, &memory_limit_);
    const double memory_limit_bytes = get_memory_in_bytes(memory_limit_);
    if (!std::isfinite(memory_limit_) || memory_limit_ <= 0 ||
        !std::isfinite(memory_limit_bytes) ||
        memory_limit_bytes >
            static_cast<double>(std::numeric_limits<size_t>::max())) {
      LOG_ERROR("Invalid memory limit: %lf", memory_limit_);
      return IndexError_InvalidArgument;
    }

    memory_limit_set_ = true;
  }

  if (params.has(PARAM_DISKANN_BUILDER_MAX_TRAIN_SAMPLE_COUNT)) {
    params.get(PARAM_DISKANN_BUILDER_MAX_TRAIN_SAMPLE_COUNT,
               &max_train_sample_count_);
  }
  if (max_train_sample_count_ == 0) {
    LOG_ERROR("Max train sample count must be positive");
    return IndexError_InvalidArgument;
  }

  if (params.has(PARAM_DISKANN_BUILDER_TRAIN_SAMPLE_RATIO)) {
    params.get(PARAM_DISKANN_BUILDER_TRAIN_SAMPLE_RATIO, &train_sample_ratio_);
  }

  raw_meta_ = meta;

  int ret = DiskAnnUtil::quantizer_init_meta(meta, &build_meta_);
  if (ret != 0) {
    return ret;
  }

  metric_ = IndexFactory::CreateMetric(build_meta_.metric_name());
  if (!metric_) {
    LOG_ERROR("CreateMetric failed, name: %s",
              build_meta_.metric_name().c_str());
    return IndexError_NoExist;
  }

  ret = metric_->init(build_meta_, build_meta_.metric_params());
  if (ret != 0) {
    LOG_ERROR("IndexMeasure init failed, ret=%d", ret);
    return ret;
  }

  auto persisted = params;
  persisted.erase(PARAM_DISKANN_BUILDER_BUFFERED_BUILD);
  persisted.erase(PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH);
  raw_meta_.set_builder("DiskAnnBuilder", DiskAnnEntity::kRevision, persisted);

  ret = entity_.init(meta, max_degree_, list_size_, memory_limit_,
                     build_thread_count_);
  if (ret != 0) {
    return ret;
  }

  bool buffered_build = false;
  if (params.has(PARAM_DISKANN_BUILDER_BUFFERED_BUILD)) {
    if (!params.get<bool>(PARAM_DISKANN_BUILDER_BUFFERED_BUILD,
                          &buffered_build)) {
      return IndexError_InvalidArgument;
    }
  }
  if (buffered_build) {
    if (!list_size_ || !max_degree_) return IndexError_InvalidArgument;
    std::string scratch_prefix;
    if (!params.get(PARAM_DISKANN_BUILDER_BUILD_STORAGE_PATH,
                    &scratch_prefix) ||
        scratch_prefix.empty()) {
      return IndexError_InvalidArgument;
    }
    ret = entity_.enable_buffered_build(scratch_prefix);
    if (ret != 0) return ret;
  }

  state_ = BUILD_STATE_INITED;

  return 0;
}

int DiskAnnBuilder::init(const IndexMeta &meta, const ailego::Params &params,
                         const turbo::Quantizer::Pointer &quantizer) {
  int ret = init(meta, params);
  if (ret != 0) {
    return ret;
  }
  data_quantizer_ = quantizer;
  return 0;
}

bool DiskAnnBuilder::retain_merge_graph_input() {
  if (!buffered_build()) return false;
  retain_merge_graph_input_ = true;
  return true;
}

int DiskAnnBuilder::cleanup() {
  holder_.reset();
  algo_.reset();
  quantizer_.reset();
  data_quantizer_.reset();
  metric_.reset();
  entity_.clear();
  raw_meta_.clear();
  build_meta_.clear();
  stats_.clear();
  data_file_.clear();
  max_degree_ = kDefaultMaxDegree;
  list_size_ = kDefaultListSize;
  memory_limit_ = 0.0;
  memory_limit_set_ = false;
  max_pq_chunk_num_ = kDefaultPqChunkNum;
  pq_chunk_num_ = kDefaultPqChunkNum;
  retain_merge_graph_input_ = false;
  build_thread_count_ = 0;
  max_train_sample_count_ = kDefaultMaxTrainSampleCount;
  train_sample_ratio_ = kDefaultTrainSampleRatio;
  universal_label_.clear();
  codebook_prefix_.clear();
  index_path_prefix_ = "./diskann";
  errcode_ = 0;
  state_ = BUILD_STATE_INIT;
  return 0;
}

int DiskAnnBuilder::calculate_entry_point() {
  size_t dimension = build_meta_.dimension();

  if (build_meta_.data_type() != IndexMeta::DataType::DT_FP32 &&
      build_meta_.data_type() != IndexMeta::DataType::DT_FP16) {
    LOG_ERROR("Data type not supported");
    return IndexError_InvalidArgument;
  }

  // NumericalVectorMean accumulates both input types in double precision.
  ailego::MemoryReservation centroid_memory;
  if (entity_.buffered_build()) {
    centroid_memory.add_array(dimension,
                              build_meta_.unit_size() + sizeof(double));
  }
  // A staged row remains pinned until its consumer has finished. In-memory
  // vectors have a stable address and need no per-row handle.
  const bool buffered = entity_.buffered_build();
  IndexStorage::MemoryBlock row;
  int read_status = 0;
  const auto get_vector = [&](diskann_id_t id) -> const void * {
    if (!buffered) return entity_.get_vector(id);
    read_status = entity_.read_vector(id, row);
    return row.data();
  };
  std::vector<float> centroid_fp32;
  std::vector<ailego::Float16> centroid_fp16;

  switch (build_meta_.data_type()) {
    case IndexMeta::DataType::DT_FP32: {
      centroid_fp32.resize(dimension);
      NumericalVectorMean<float> accumulator(dimension);
      for (size_t id = 0; id < entity_.doc_cnt(); id++) {
        const auto *data = get_vector(id);
        if (read_status != 0) return read_status;
        accumulator.plus(data, dimension * sizeof(float));
      }
      accumulator.mean(centroid_fp32.data(), dimension * sizeof(float));
      break;
    }
    case IndexMeta::DataType::DT_FP16: {
      centroid_fp16.resize(dimension);
      NumericalVectorMean<ailego::Float16> accumulator(dimension);
      for (size_t id = 0; id < entity_.doc_cnt(); id++) {
        const auto *data = get_vector(id);
        if (read_status != 0) return read_status;
        accumulator.plus(data, dimension * sizeof(ailego::Float16));
      }
      accumulator.mean(centroid_fp16.data(),
                       dimension * sizeof(ailego::Float16));
      break;
    }
    default:
      return IndexError_Unsupported;
  }

  centroid_memory.retain_at_most(dimension * build_meta_.unit_size());

  // compute all to one distance
  diskann_id_t medoid_id = kInvalidId;
  float min_dist = std::numeric_limits<float>::max();

  switch (build_meta_.data_type()) {
    case IndexMeta::DataType::DT_FP32:
      for (size_t id = 0; id < entity_.doc_cnt(); id++) {
        const auto *data = get_vector(id);
        if (read_status != 0) return read_status;
        const float *data_ptr = reinterpret_cast<const float *>(data);

        float dist = 0.0f;
        turbo::SquaredEuclideanDistanceMatrix<float, 1, 1>::Compute(
            centroid_fp32.data(), data_ptr, dimension, &dist);

        if (dist < min_dist) {
          min_dist = dist;
          medoid_id = id;
        }
      }
      break;
    case IndexMeta::DataType::DT_FP16:
      for (size_t id = 0; id < entity_.doc_cnt(); id++) {
        const auto *data = get_vector(id);
        if (read_status != 0) return read_status;
        const ailego::Float16 *data_ptr =
            reinterpret_cast<const ailego::Float16 *>(data);

        float dist = 0.0f;
        turbo::SquaredEuclideanDistanceMatrix<ailego::Float16, 1, 1>::Compute(
            centroid_fp16.data(), data_ptr, dimension, &dist);

        if (dist < min_dist) {
          min_dist = dist;
          medoid_id = id;
        }
      }
      break;
    default:
      return IndexError_Unsupported;
  }

  // FP16 SIMD accumulation can overflow even for finite input vectors. If
  // every distance overflowed, do not pass kInvalidId to graph construction.
  // Recompute only this exceptional case with a wider accumulator, keeping
  // the ordinary entry-point selection and query path unchanged.
  if (medoid_id == kInvalidId) {
    double best = std::numeric_limits<double>::infinity();
    auto select = [&](const auto &centroid) -> int {
      using Value = typename std::decay_t<decltype(centroid)>::value_type;
      for (size_t id = 0; id < entity_.doc_cnt(); ++id) {
        const auto *data = get_vector(id);
        if (read_status != 0) return read_status;
        const auto *vector = static_cast<const Value *>(data);
        double distance = 0;
        for (size_t d = 0; d < dimension; ++d) {
          const double delta =
              static_cast<double>(centroid[d]) - static_cast<double>(vector[d]);
          distance += delta * delta;
        }
        if (distance < best) {
          best = distance;
          medoid_id = id;
        }
      }
      return 0;
    };
    const int ret = build_meta_.data_type() == IndexMeta::DataType::DT_FP16
                        ? select(centroid_fp16)
                        : select(centroid_fp32);
    if (ret != 0) return ret;
    if (medoid_id == kInvalidId) {
      LOG_ERROR("Cannot choose a finite DiskAnn entry point");
      return IndexError_InvalidArgument;
    }
  }

  (*entity_.mutable_medoid()) = medoid_id;

  LOG_INFO("Medoid Calculation Done. ID: %zu", (size_t)medoid_id);

  return 0;
}

int DiskAnnBuilder::calculate_pq_chunk_num() {
  size_t doc_cnt = holder_->count();
  if (doc_cnt == 0) {
    LOG_ERROR("Invalid Input. Empty Vecs.");

    return IndexError_InvalidLength;
  }

  uint32_t requested_chunk_num = max_pq_chunk_num_;
  if (requested_chunk_num == 0 || requested_chunk_num == kDefaultPqChunkNum) {
    requested_chunk_num =
        std::max(1U, static_cast<uint32_t>(build_meta_.dimension() / 2));
    LOG_INFO(
        "No Chunk Num input. Quantizing %u dimension data into %u dimension.",
        build_meta_.dimension(), requested_chunk_num);
  }

  pq_chunk_num_ = requested_chunk_num;
  if (memory_limit_set_) {
    size_t memory_limit_bytes =
        static_cast<size_t>(get_memory_in_bytes(memory_limit_));
    size_t budget_chunk_num = memory_limit_bytes / doc_cnt;
    if (budget_chunk_num == 0) {
      LOG_ERROR("Insufficient memory limit for vec, memory: %zu, vec num: %zu",
                memory_limit_bytes, doc_cnt);
      return IndexError_InvalidArgument;
    }
    pq_chunk_num_ = std::min(pq_chunk_num_,
                             static_cast<uint32_t>(std::min<size_t>(
                                 budget_chunk_num, build_meta_.dimension())));
  }

  if (pq_chunk_num_ == 0 || pq_chunk_num_ > build_meta_.dimension()) {
    LOG_ERROR("PQ Chunk Num is more than dimension, chunk num: %u, dim: %u",
              pq_chunk_num_, build_meta_.dimension());
    return IndexError_InvalidArgument;
  }

  LOG_INFO("Quantizing %u dimension data into %u bytes.",
           build_meta_.dimension(), pq_chunk_num_);

  return 0;
}

int DiskAnnBuilder::build_internal(IndexThreads::Pointer threads) {
  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  std::atomic<uint64_t> finished{0};
  AILEGO_DEFER([&] { task_group->wait_finish(); });
  for (size_t i = 0; i < threads->count(); ++i) {
    task_group->submit(ailego::Closure ::New(this, &DiskAnnBuilder::do_build, i,
                                             threads->count(), &finished));
  }

  {
    std::unique_lock<std::mutex> lk(mutex_);
    while (finished.load() < entity_.doc_cnt() && errcode_.load() == 0) {
      cond_.wait_until(lk, std::chrono::system_clock::now() +
                               std::chrono::seconds(check_interval_secs_));
      if (errcode_.load() != 0) {
        break;
      }
      LOG_INFO("Built cnt %zu, finished percent %.3f%%",
               (size_t)finished.load(),
               finished.load() * 100.0f / entity_.doc_cnt());
    }
  }

  // Workers still reference finished and entity_ after another worker fails.
  // Join outside mutex_: each worker locks it before notifying cond_.
  task_group->wait_finish();
  if (const int ret = errcode_.load(); ret != 0) {
    LOG_ERROR("Failed to build index while waiting finish");
    return ret;
  }

  return 0;
}

int DiskAnnBuilder::prune_internal(IndexThreads::Pointer threads) {
  auto task_group = threads->make_group();
  if (!task_group) {
    LOG_ERROR("Failed to create task group");
    return IndexError_Runtime;
  }

  std::atomic<uint64_t> finished{0};
  AILEGO_DEFER([&] { task_group->wait_finish(); });
  for (size_t i = 0; i < threads->count(); ++i) {
    task_group->submit(ailego::Closure ::New(this, &DiskAnnBuilder::do_prune, i,
                                             threads->count(), &finished));
  }

  {
    std::unique_lock<std::mutex> lk(mutex_);
    while (finished.load() < entity_.doc_cnt() && errcode_.load() == 0) {
      cond_.wait_until(lk, std::chrono::system_clock::now() +
                               std::chrono::seconds(check_interval_secs_));
      if (errcode_.load() != 0) {
        break;
      }
      LOG_INFO("Prune cnt %zu, finished percent %.3f%%",
               (size_t)finished.load(),
               finished.load() * 100.0f / entity_.doc_cnt());
    }
  }

  task_group->wait_finish();
  if (const int ret = errcode_.load(); ret != 0) {
    LOG_ERROR("Failed to prune index while waiting finish");
    return ret;
  }

  return 0;
}

int DiskAnnBuilder::train_quantized_data(IndexThreads::Pointer threads) {
  LOG_INFO("Starting Train: Chunk Num: %u", pq_chunk_num_);

  ailego::ElapsedTime timer;

  quantizer_ = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!quantizer_) {
    LOG_ERROR("Create PqInt8Quantizer failed");
    return IndexError_NoExist;
  }

  ailego::Params qp;
  qp.set("num_chunk", pq_chunk_num_);
  // The quantizer creates its own pool, so bound it by the caller's pool.
  const auto pq_thread_count = static_cast<uint32_t>(std::max<size_t>(
      1, std::min<size_t>(build_thread_count_, threads->count())));
  qp.set("thread_count", pq_thread_count);
  qp.set("use_zero_mean", false);
  // Keep the legacy prefix and sample order without materializing a second
  // training holder. The quantizer copies only its selected training rows.
  IndexHolder::Pointer training_holder = std::make_shared<PrefixIndexHolder>(
      holder_, max_train_sample_count_, build_meta_);
  const auto budget =
      (entity_.buffered_build() || ShouldBudgetWorkspace(holder_.get()))
          ? ailego::AllocationBudget::kWorkspace
          : ailego::AllocationBudget::kHeap;
  quantizer_->set_memory_policy(budget);
  int ret = quantizer_->configure(build_meta_, qp);
  if (ret == 0)
    ret = turbo::PqTraining::TrainForBuild(
        *quantizer_, std::move(training_holder), pq_thread_count, budget,
        CreatePqScratch);
  if (ret != 0) {
    LOG_ERROR("PqInt8Quantizer train failed, ret=%d", ret);
    return ret;
  }

  auto &quantizer_meta_buffer = entity_.pq_quantizer_meta_buffer();
  try {
    ailego::ConditionalBudgetedString serialized{
        ailego::ConditionalBudgetedAllocator<char>(
            quantizer_->memory_policy())};
    serialized.reserve(quantizer_->serialized_size());
    ret = quantizer_->serialize_to([&](const void *data, size_t n) {
      serialized.append(static_cast<const char *>(data), n);
      return 0;
    });
    if (ret == 0) quantizer_meta_buffer.swap(serialized);
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }
  if (ret != 0) {
    LOG_ERROR("PqInt8Quantizer serialize failed, ret=%d", ret);
    return ret;
  }

  size_t pq_time = timer.milli_seconds();
  LOG_INFO("Train Quantized Data Done, time: %zu ms", pq_time);

  (*entity_.mutable_pq_meta()).quantizer_meta_buffer_size =
      quantizer_meta_buffer.size();
  (*entity_.mutable_pq_meta()).chunk_num = pq_chunk_num_;

  return 0;
}

int DiskAnnBuilder::generate_quantized_data(IndexThreads::Pointer threads) {
  LOG_INFO("Starting PQ Generate: Query Memory Limit: %lf, Chunk Num: %u",
           memory_limit_, pq_chunk_num_);

  ailego::ElapsedTime timer;

  if (!quantizer_) {
    LOG_ERROR("Quantizer not exist");
    return IndexError_NoReady;
  }

  const bool buffered = entity_.buffered_build();
  const size_t num_vecs = buffered ? entity_.doc_cnt() : holder_->count();
  if (pq_chunk_num_ == 0 ||
      num_vecs > std::numeric_limits<size_t>::max() / pq_chunk_num_) {
    return IndexError_InvalidArgument;
  }
  int ret = entity_.prepare_codes(num_vecs * pq_chunk_num_);
  if (ret != 0) return ret;

  IndexHolder::Iterator::Pointer iter;
  if (!buffered) {
    ret = CreateHolderIterator(holder_.get(), &iter);
    if (ret != 0) return ret;
  }

  const size_t elem_size = build_meta_.element_size();
  if (!elem_size || elem_size > raw_meta_.element_size())
    return IndexError_InvalidArgument;
  const size_t thread_count =
      threads ? std::max<size_t>(1, threads->count()) : 1;
  constexpr size_t kEncodeMemoryBudget = 4u * 1024u * 1024u;
  size_t batch_size =
      std::min(num_vecs, std::max<size_t>(1, kEncodeMemoryBudget / elem_size));
  ailego::ConditionalBudgetedVector<uint8_t> block(entity_.build_allocator());
  if (buffered) {
    // Share one admitted allocation between input rows and encoded output.
    if (elem_size > SIZE_MAX - pq_chunk_num_) return IndexError_InvalidArgument;
    const size_t stride = elem_size + pq_chunk_num_;
    auto &pool = ailego::MemoryLimitPool::get_instance();
    size_t available = pool.capacity();
    available -= std::min(available, pool.external_used());
    available -= std::min(available, pool.metadata_used());
    const size_t budget = std::min(kEncodeMemoryBudget, available / 2);
    batch_size = std::min(num_vecs, std::max<size_t>(1, budget / stride));
    for (;;) {
      try {
        block.resize(batch_size * stride);
        break;
      } catch (const std::bad_alloc &) {
        if (batch_size <= 1) return IndexError_NoMemory;
        batch_size /= 2;
      }
    }
  } else {
    block.resize(batch_size * elem_size);
  }
  auto *input = block.data();

  size_t id = 0;
  while (id < num_vecs) {
    size_t cur = std::min(batch_size, num_vecs - id);
    if (buffered) {
      ret = entity_.read_staged_vectors(id, cur, elem_size, input);
      if (ret != 0) return ret;
    } else {
      size_t copied = 0;
      for (; copied < cur && iter->is_valid(); iter->next(), ++copied) {
        // The quantizer widens FP16 input internally.
        const uint64_t key = iter->key();
        const void *data = iter->data();
        if (iter->status() != 0) return iter->status();
        if (!data || !iter->is_valid()) return IndexError_ReadData;
        if (key != entity_.get_key(id + copied)) return IndexError_Mismatch;
        std::memcpy(input + copied * elem_size, data, elem_size);
      }
      cur = copied;
      if (!cur) break;
    }

    auto *codes = buffered ? input + batch_size * elem_size
                           : entity_.block_compressed_data().data() +
                                 id * pq_chunk_num_;
    if (thread_count > 1) {
      auto task_group = threads->make_group();
      if (!task_group) {
        LOG_ERROR("Failed to create task group");
        return IndexError_Runtime;
      }
      std::atomic<bool> no_memory{false};
      AILEGO_DEFER([&] { task_group->wait_finish(); });
      size_t stripe = DiskAnnUtil::div_round_up(cur, thread_count);
      for (size_t t = 0; t < thread_count; ++t) {
        uint64_t begin = t * stripe;
        uint64_t end = std::min<uint64_t>(begin + stripe, cur);
        if (begin >= end) {
          break;
        }
        task_group->submit(ailego::Closure::New([&, begin, end] {
          try {
            encode_pq_batch(input, codes, begin, end);
          } catch (const std::bad_alloc &) {
            no_memory.store(true, std::memory_order_relaxed);
          }
        }));
      }
      task_group->wait_finish();
      if (no_memory.load(std::memory_order_relaxed)) return IndexError_NoMemory;
    } else {
      encode_pq_batch(input, codes, 0, cur);
    }

    if (buffered) {
      ret = entity_.append_codes(codes, cur * pq_chunk_num_);
      if (ret != 0) return ret;
    }

    id += cur;
  }

  const bool has_more = iter && id == num_vecs && iter->is_valid();
  if (iter) {
    if (const int status = iter->status(); status != 0) return status;
  }
  if (id != num_vecs || has_more) {
    LOG_ERROR("PQ generate: iterated %zu vectors, expected %zu", id, num_vecs);
    return IndexError_Runtime;
  }

  if (!buffered) entity_.finish_in_memory_codes();
  size_t pq_time = timer.milli_seconds();
  LOG_INFO("Generate Quantized Data Done, time: %zu ms", pq_time);

  return 0;
}

void DiskAnnBuilder::encode_pq_batch(const uint8_t *block_data,
                                     uint8_t *block_codes, uint64_t begin,
                                     uint64_t end) {
  const size_t elem_size = build_meta_.element_size();
  for (uint64_t i = begin; i < end; ++i) {
    quantizer_->quantize_data(block_data + i * elem_size,
                              block_codes + i * pq_chunk_num_);
  }
}

void DiskAnnBuilder::do_build(uint64_t idx, size_t step_size,
                              std::atomic<uint64_t> *finished) try {
  AILEGO_DEFER([&]() {
    std::lock_guard<std::mutex> latch(mutex_);
    cond_.notify_one();
  });

  DiskAnnContext *ctx = new (std::nothrow) DiskAnnContext(
      build_meta_, metric_,
      std::shared_ptr<DiskAnnEntity>(&entity_, [](DiskAnnEntity *) {}),
      data_quantizer_);

  if (ailego_unlikely(ctx == nullptr)) {
    if (record_error(IndexError_NoMemory)) {
      LOG_ERROR("Failed to create context");
    }
    return;
  }

  DiskAnnContext::Pointer auto_ptr(ctx);
  int ret = ctx->init(DiskAnnContext::kBuilderContext, max_degree_,
                      pq_chunk_num_, build_meta_.element_size());
  if (ailego_unlikely(ret != 0)) {
    if (record_error(ret)) {
      LOG_ERROR("Failed to initialize build context");
    }
    return;
  }
  ctx->set_list_size(list_size_);

  for (uint64_t id = idx; id < entity_.doc_cnt(); id += step_size) {
    if (errcode_.load() != 0) return;
    // The medoid is the initial graph seed. Its edges are supplied by the
    // other nodes' inter_insert calls. Adding the seed concurrently can
    // replace those edges with an empty list computed before they arrived.
    if (id == entity_.medoid()) {
      (*finished)++;
      continue;
    }
    ret = algo_->add_node(id, ctx);
    if (ailego_unlikely(ret != 0)) {
      if (record_error(ret)) {
        LOG_ERROR("DiskAnn graph add node failed");
      }
      return;
    }
    ctx->clear();
    (*finished)++;
  }
} catch (const std::bad_alloc &) {
  std::lock_guard<std::mutex> latch(mutex_);
  record_error(IndexError_NoMemory);
  cond_.notify_one();
}

void DiskAnnBuilder::do_prune(uint64_t idx, size_t step_size,
                              std::atomic<uint64_t> *finished) try {
  AILEGO_DEFER([&]() {
    std::lock_guard<std::mutex> latch(mutex_);
    cond_.notify_one();
  });

  DiskAnnContext *ctx = new (std::nothrow) DiskAnnContext(
      build_meta_, metric_,
      std::shared_ptr<DiskAnnEntity>(&entity_, [](DiskAnnEntity *) {}),
      data_quantizer_);

  if (ailego_unlikely(ctx == nullptr)) {
    if (record_error(IndexError_NoMemory)) {
      LOG_ERROR("Failed to create context");
    }
    return;
  }

  DiskAnnContext::Pointer auto_ptr(ctx);
  // Final pruning compares pairs of stored vectors without a query vector.
  const auto type = entity_.buffered_build() ? DiskAnnContext::kPruneContext
                                             : DiskAnnContext::kBuilderContext;
  int ret =
      ctx->init(type, max_degree_, pq_chunk_num_, build_meta_.element_size());
  if (ailego_unlikely(ret != 0)) {
    if (record_error(ret)) {
      LOG_ERROR("Failed to initialize prune context");
    }
    return;
  }
  ctx->set_list_size(list_size_);

  for (uint64_t id = idx; id < entity_.doc_cnt(); id += step_size) {
    if (errcode_.load() != 0) return;
    ret = algo_->prune_node(id, ctx);
    if (ailego_unlikely(ret != 0)) {
      if (record_error(ret)) {
        LOG_ERROR("DiskAnn graph prune node failed");
      }
      return;
    }
    ctx->clear();
    (*finished)++;
  }
} catch (const std::bad_alloc &) {
  std::lock_guard<std::mutex> latch(mutex_);
  record_error(IndexError_NoMemory);
  cond_.notify_one();
}

int DiskAnnBuilder::train(const IndexTrainer::Pointer & /*trainer*/) {
  if (state_ != BUILD_STATE_INITED) {
    LOG_ERROR("Init the builder before DiskAnnBuilder::train");
    return IndexError_NoReady;
  }

  LOG_INFO("Begin DiskAnnBuilder::train by trainer");

  stats_.set_trained_count(0UL);
  stats_.set_trained_costtime(0UL);
  state_ = BUILD_STATE_TRAINED;

  LOG_INFO("End DiskAnnBuilder::train by trainer");

  return 0;
}

int DiskAnnBuilder::train(IndexThreads::Pointer threads,
                          IndexHolder::Pointer holder) {
  if (state_ != BUILD_STATE_INITED) {
    LOG_ERROR("Init the builder before DiskAnnBuilder::train");
    return IndexError_NoReady;
  }
  if (!holder) {
    LOG_ERROR("Invalid holder for DiskAnnBuilder::train");
    return IndexError_InvalidArgument;
  }

  if (!holder->is_matched(raw_meta_)) return IndexError_Mismatch;
  LOG_INFO("Begin DiskAnnBuilder::train");

  auto start_time = ailego::Monotime::MilliSeconds();

  holder_ = std::move(holder);

  LOG_INFO("Start to calculate chunk num");
  int ret = calculate_pq_chunk_num();
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  if (!threads) {
    threads =
        std::make_shared<SingleQueueIndexThreads>(build_thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  ret = train_quantized_data(std::move(threads));
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  stats_.set_trained_count(holder_->count());

  stats_.set_trained_costtime(ailego::Monotime::MilliSeconds() - start_time);

  state_ = BUILD_STATE_TRAINED;

  holder_.reset();

  LOG_INFO("End DiskAnnBuilder::train");

  return 0;
}

int DiskAnnBuilder::do_norm(const void *data_ptr, std::string *norm_data) {
  size_t dimension = build_meta_.dimension();
  const float *float_data_ptr = reinterpret_cast<const float *>(data_ptr);

  norm_data->resize(dimension * sizeof(float));
  float *output_buf = reinterpret_cast<float *>(&((*norm_data)[0]));
  std::memcpy(output_buf, float_data_ptr, dimension * sizeof(float));

  float norm = 0.0f;
  turbo::Normalizer<float>::L2(output_buf, dimension, &norm);

  return 0;
}

int DiskAnnBuilder::build(IndexThreads::Pointer threads,
                          IndexHolder::Pointer holder) try {
  if (state_ != BUILD_STATE_TRAINED) {
    LOG_ERROR("Train the builder before DiskAnnBuilder::build");
    return IndexError_NoReady;
  }
  if (!holder) {
    LOG_ERROR("Invalid holder for DiskAnnBuilder::build");
    return IndexError_InvalidArgument;
  }

  LOG_INFO("Start DiskAnnBuilder::build");

  auto start_time = ailego::Monotime::MilliSeconds();

  holder_ = holder;

  if (!threads) {
    threads =
        std::make_shared<SingleQueueIndexThreads>(build_thread_count_, false);
    if (!threads) {
      return IndexError_NoMemory;
    }
  }

  if (!holder->is_matched(raw_meta_) || !holder->multipass() ||
      holder->count() > std::numeric_limits<uint32_t>::max()) {
    return IndexError_Mismatch;
  }
  if (ailego_unlikely(holder->count() == 0)) {
    LOG_ERROR("Holder is empty");
    return IndexError_Runtime;
  }

  // The graph may need an owned snapshot of temporary iterator buffers.
  // Keep holder_ for deferred dump reads and in-memory PQ encoding.
  IndexHolder::Pointer graph_holder = holder;
  std::shared_ptr<const void> lifetime;
  int ret = 0;
  if (!entity_.buffered_build()) {
    auto *stable = dynamic_cast<StableVectorHolder *>(holder.get());
    ret = stable ? stable->retain_stable_data(&lifetime)
                 : IndexError_NotImplemented;
    if (ret == 0) {
      if (!lifetime) return IndexError_Runtime;
      LOG_INFO(
          "Using stable source vectors for graph: count=%zu, saved_bytes=%zu",
          holder->count(), holder->count() * raw_meta_.element_size());
    } else if (ret == IndexError_NotImplemented) {
      OwnedVectorHolder::Pointer owned;
      ret = OwnedVectorHolder::CopyFrom(holder, &owned,
                                        /*budget_policy=*/false);
      if (ret != 0) return ret;
      ret = owned->retain_stable_data(&lifetime);
      if (ret != 0) return ret;
      graph_holder = std::move(owned);
      LOG_INFO("Copied source vectors into owned graph holder: count=%zu",
               graph_holder->count());
    } else {
      return ret;
    }
  }
  IndexHolder::Iterator::Pointer iter;
  if (const int iter_ret = CreateHolderIterator(graph_holder.get(), &iter);
      iter_ret != 0) {
    LOG_ERROR("Create iterator for holder failed, ret=%d", iter_ret);
    return iter_ret;
  }
  ret = entity_.reserve_space(holder->count(), std::move(lifetime));
  if (ret != 0) return ret;
  errcode_ = 0;
  while (iter->is_valid()) {
    if (iter->status() != 0) return iter->status();
    if (entity_.doc_cnt() >= holder->count()) return IndexError_Mismatch;
    const uint64_t key = iter->key();
    if (iter->status() != 0) return iter->status();
    const void *data = iter->data();
    if (iter->status() != 0) return iter->status();
    if (!data || !iter->is_valid()) return IndexError_ReadData;
    ret = entity_.add_vector(key, data);
    if (ret != 0) return ret;
    iter->next();
  }
  if (iter->status() != 0) return iter->status();
  if (entity_.doc_cnt() != holder->count()) return IndexError_Mismatch;
  iter.reset();
  ret = entity_.prepare_vectors_for_graph();
  if (ret != 0) return ret;
  graph_holder.reset();
  LOG_INFO("Finished saving vector");

  LOG_INFO("Start to calculate entrypoint");
  ret = calculate_entry_point();
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  LOG_INFO("Start to build vamana graph");
  algo_ = std::make_unique<DiskAnnAlgorithm>(entity_, max_degree_,
                                             threads->count());
  AILEGO_DEFER([&] { algo_.reset(); });
  ret = build_internal(threads);
  if (ret != 0) {
    return ret;
  }

  LOG_INFO("Start final cleanup..");
  ret = prune_internal(threads);
  if (ret != 0) {
    return ret;
  }

  ret = entity_.compact_neighbors();
  if (ret != 0) return ret;

  // Buffered PQ must encode the exact snapshot used to build the graph.
  algo_.reset();
  if (!entity_.buffered_build()) entity_.release_vectors();
  LOG_INFO("Start to generate quantized data");
  {
    AILEGO_DEFER([&] {
      if (entity_.buffered_build() && !retain_merge_graph_input_)
        entity_.release_vectors();
    });
    ret = generate_quantized_data(threads);
  }
  if (ailego_unlikely(ret != 0)) {
    return ret;
  }

  // Dump and publication retries use the serialized codebook in entity_.
  if (entity_.buffered_build()) quantizer_.reset();

  state_ = BUILD_STATE_BUILT;

  stats_.set_built_count(entity_.doc_cnt());
  stats_.set_built_costtime(ailego::Monotime::MilliSeconds() - start_time);

  LOG_INFO("End DiskAnnBuilder::build");

  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int DiskAnnBuilder::dump(const IndexDumper::Pointer &dumper) {
  if (state_ != BUILD_STATE_BUILT) {
    LOG_INFO("Build the index before DiskAnnBuilder::dump");
    return IndexError_NoReady;
  }

  LOG_INFO("Begin DiskAnnBuilder::dump");

  raw_meta_.set_searcher("DiskAnnSearcher", 0, ailego::Params());
  auto start_time = ailego::Monotime::MilliSeconds();

  int ret = IndexHelper::SerializeToDumper(raw_meta_, dumper.get());
  if (ret != 0) {
    LOG_ERROR("Failed to serialize meta into dumper.");
    return ret;
  }

  ret = entity_.dump(holder_, raw_meta_, dumper, retain_merge_graph_input_);
  if (ret != 0) {
    LOG_ERROR("Index dump failed, ret: %d", ret);
    return ret;
  }

  stats_.set_dumped_count(holder_->count());
  stats_.set_dumped_costtime(ailego::Monotime::MilliSeconds() - start_time);

  LOG_INFO("DiskAnnBuilder::dump");

  return 0;
}

INDEX_FACTORY_REGISTER_BUILDER(DiskAnnBuilder);

}  // namespace core
}  // namespace zvec
