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

#include "quantizer/pq_int8_quantizer/pq_int8_quantizer.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <turbo/algorithm/kmeans.h>
#include <turbo/norm/normalizer.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_threads.h>
#include "quantizer/common/pq_training_samples.h"

namespace zvec {
namespace turbo {

// ---------------------------------------------------------------------------
// PQ serialization payload (follows the QuantizerSerHeader).
// ---------------------------------------------------------------------------
// Version 1 retains the uniform layout byte for byte. Version 2 uses the same
// payload, but distributes original_dim % num_chunk dimensions to the leading
// chunks. Older readers must reject it instead of assuming a uniform stride.
constexpr uint16_t kPqInt8NonUniformSerVersion = 2;

struct PqInt8SerPayload {
  uint32_t original_dim;
  uint32_t num_chunk;
  uint32_t chunk_dim;      // base width: original_dim / num_chunk
  uint32_t num_centroids;  // always 256 for int8
  uint8_t use_zero_mean;
  uint8_t input_data_type;  // turbo DataType: kFp32=3, kFp16=2
  uint8_t rotate_type;      // RotateType, 0 = no rotation (was reserved)
  uint8_t reserved;
};

int PqInt8Quantizer::setup_functions() {
  const QuantizeType input_quantize_type = input_data_type_ == DataType::kFp16
                                               ? QuantizeType::kFp16
                                               : QuantizeType::kFp32;

  // Dispatch ISA kernels (scalar only for now).
  auto pq_k = get_pq_kernels(DataType::kInt8);
  adc_fn_ = pq_k.asymmetric_distance;
  sdc_fn_ = pq_k.symmetric_distance;
  batch_sdc_fn_ = pq_k.batch_symmetric_distance;
  batch_adc_fn_ = pq_k.batch_asymmetric_distance;

  // L2-only batch distance for encoding: the PQ codebook is trained in L2
  // space regardless of the search metric.  Data type matches input.
  l2_batch_fn_ =
      get_batch_distance_func(MetricType::kSquaredEuclidean, input_data_type_,
                              input_quantize_type, CpuArchType::kAuto);

  // Inner-product batch distance for the precomputed residual tables.
  // Metric-independent: the IP kernel returns -<a, b> per element.
  ip_batch_fn_ =
      get_batch_distance_func(MetricType::kInnerProduct, input_data_type_,
                              input_quantize_type, CpuArchType::kAuto);

  // The search LUT always reuses one of the two kernels above, so no third
  // dispatch is needed: Cosine = normalize + L2 is monotonic with
  // squared-Euclidean after normalization, and only InnerProduct needs the IP
  // kernel.  Metrics with no registered kernel leave batch_fn_ empty and are
  // rejected by the check below.  The metric is owned by the caller's
  // IndexMeta; serialize() stamps it into the header only as a sanity check
  // (deserialize() never restores it).
  switch (metric_from_name(meta_.metric_name())) {
    case MetricType::kInnerProduct:
      batch_fn_ = ip_batch_fn_;
      break;
    case MetricType::kSquaredEuclidean:
      batch_fn_ = l2_batch_fn_;
      break;
    case MetricType::kCosine:
      batch_fn_ = l2_batch_fn_;
      extra_meta_size_ = kExtraMetaSizeCosine;
      break;
    case MetricType::kMipsSquaredEuclidean:
    case MetricType::kUnknown:
      break;
  }

  if (!adc_fn_ || !sdc_fn_ || !batch_adc_fn_ || !l2_batch_fn_ ||
      !ip_batch_fn_ || !batch_fn_) {
    return kErrUnsupported;
  }
  return 0;
}

int PqInt8Quantizer::init(const IndexMeta &meta, const ailego::Params &params) {
  initialized_ = false;
  meta_ = meta;

  // Map core IndexMeta::DataType to turbo DataType.
  if (meta.data_type() == IndexMeta::DataType::DT_FP16) {
    input_data_type_ = DataType::kFp16;
  } else if (meta.data_type() == IndexMeta::DataType::DT_FP32) {
    input_data_type_ = DataType::kFp32;
  } else {
    return kErrUnsupported;
  }

  uint32_t d = meta.dimension();
  original_dim_ = d;

  // Read num_chunk from params (required).
  uint32_t nsq = 0;
  if (!params.get("num_chunk", &nsq) || nsq == 0) {
    return kErrUnsupported;
  }
  if (d == 0 || nsq > d) {
    return kErrUnsupported;
  }

  num_chunk_ = nsq;
  setup_chunk_offsets();

  // Pre-allocate centroids as raw bytes in the original data type.
  model_.centroids.resize(static_cast<size_t>(original_dim_) * kNumCentroids *
                          element_size());

  // Dispatch kernels and batch distance functions.
  if (setup_functions() != 0) {
    return kErrUnsupported;
  }

  // Read optional training params (aligned with multi_chunk_cluster)
  params.get("thread_count", &thread_count_);
  params.get("markov_chain_length", &markov_chain_length_);
  params.get("epsilon", &epsilon_);
  params.get("use_zero_mean", &use_zero_mean_);
  precompute_sdc_ = true;
  params.get("precompute_sdc", &precompute_sdc_);
  // Reinitialization must release a previously trained table, including its
  // capacity, before allocating training samples for the new codebook.
  std::vector<float>().swap(model_.dist_table);

  int opq_ret = model_.opq.init(original_dim_, input_data_type_, params);
  if (opq_ret != 0) return opq_ret;

  if (use_zero_mean_ && meta_.metric_name() != "SquaredEuclidean" &&
      meta_.metric_name() != "Cosine") {
    use_zero_mean_ = false;
  }

  // Set output meta: the quantized representation is INT8 codes with
  // num_chunk_ bytes (+ extra_meta_size_ for Cosine norm storage).
  meta_.set_meta(IndexMeta::DataType::DT_INT8, num_chunk_);
  meta_.set_extra_meta_size(extra_meta_size_);
  initialized_ = true;
  return 0;
}

void PqInt8Quantizer::setup_chunk_offsets() {
  const uint32_t base_dim = original_dim_ / num_chunk_;
  const uint32_t large_chunks = original_dim_ % num_chunk_;
  chunk_offsets_.resize(static_cast<size_t>(num_chunk_) + 1);
  chunk_offsets_[0] = 0;
  for (size_t m = 0; m < num_chunk_; ++m) {
    chunk_offsets_[m + 1] =
        chunk_offsets_[m] + base_dim + (m < large_chunks ? 1 : 0);
  }
}

// ---------------------------------------------------------------------------
// Simple Lloyd's KMeans for one chunk (templated on data type T).
// ---------------------------------------------------------------------------

template <typename T>
void PqInt8Quantizer::train_chunk(const T *data, size_t num, size_t stride,
                                  size_t sub_idx, uint32_t max_iters,
                                  const void *const *rows) {
  const size_t k = kNumCentroids;
  const size_t d = chunk_dim(sub_idx);
  const size_t offset = chunk_offsets_[sub_idx];
  uint8_t *centroids_m = model_.centroids.data() + offset * k * sizeof(T);

  // Non-spherical L2 KMeans: the PQ codebook must minimize L2 reconstruction
  // error, so centroids are the true (magnitude-preserving) means.
  turbo::NumericalKmeans<T, SingleQueueIndexThreads> algorithm(k, d);

  // Append sub-vectors (NumericalKmeans handles transpose internally)
  for (size_t i = 0; i < num; ++i) {
    const T *row =
        rows ? static_cast<const T *>(rows[i])
             : reinterpret_cast<const T *>(
                   reinterpret_cast<const uint8_t *>(data) + i * stride);
    algorithm.append(row + offset, d);
  }

  // Single-threaded pool -- parallelism is at the chunk level.
  auto local_threads = std::make_shared<SingleQueueIndexThreads>(1, false);

  // KMC2 centroid initialization.
  turbo::Kmc2CentroidsGenerator<
      turbo::NumericalKmeans<T, SingleQueueIndexThreads>,
      SingleQueueIndexThreads>
      gen;
  gen.set_chain_length(markov_chain_length_);
  gen.set_assumption_free(false);
  algorithm.init_centroids(*local_threads, gen);

  // Lloyd iterations
  double cost = 0.0;
  for (uint32_t iter = 0; iter < max_iters; ++iter) {
    double old_cost = cost;
    bool result = algorithm.cluster_once(*local_threads, &cost);
    if (!result) {
      break;
    }
    double new_epsilon = std::abs(cost - old_cost);
    if (new_epsilon < epsilon_) {
      break;
    }
  }

  // Extract centroids into the flat model_.centroids byte buffer
  const auto &cents = algorithm.centroids();
  for (size_t c = 0; c < cents.count(); ++c) {
    std::memcpy(centroids_m + c * d * sizeof(T), cents[c], d * sizeof(T));
  }
}

int PqInt8Quantizer::train(IndexHolder::Pointer holder) {
  if (!holder) {
    return kErrUnsupported;
  }

  const size_t input_count = holder->count();
  const uint32_t elem_size = element_size();
  const size_t vec_bytes = static_cast<size_t>(original_dim_) * elem_size;
  if (!input_count || holder->dimension() != original_dim_ ||
      holder->element_size() != vec_bytes ||
      holder->data_type() != (input_data_type_ == DataType::kFp16
                                  ? IndexMeta::DataType::DT_FP16
                                  : IndexMeta::DataType::DT_FP32)) {
    return kErrUnsupported;
  }
  size_t num = std::min(input_count, static_cast<size_t>(kMaxTrainVectors));
  if (num > std::numeric_limits<size_t>::max() / vec_bytes) {
    return kErrUnsupported;
  }

  auto finish_training = [this]() {
    // ADC-only consumers do not need the quadratic centroid-pair table.
    build_centroid_ptrs_cache();
    if (precompute_sdc_) compute_dist_table();
    compute_sub_centroid_norms();
    return 0;
  };

  // Ordinary L2/IP training only reads the samples. KMeans copies each
  // chunk's sub-vectors into its own small matrix; a full-width sample copy
  // is unnecessary when the source can guarantee stable addresses.
  if (!model_.opq.enabled() && !use_zero_mean_ &&
      meta_.metric_name() != "Cosine") {
    std::vector<const void *> rows;
    std::shared_ptr<const void> lifetime;
    int ret = BorrowPqTrainingSamples(holder, kMaxTrainVectors, vec_bytes,
                                      &rows, &lifetime);
    if (ret == 0) {
      holder.reset();
      train_all_chunks(nullptr, num, 0, kMaxKmeansIters, rows.data());
      // All workers have joined; the learned centroids own their data.
      std::vector<const void *>().swap(rows);
      lifetime.reset();
      return finish_training();
    }
    if (ret != IndexError_NotImplemented) return ret;
  }

  std::vector<uint8_t> all_data;
  if (const int ret = CollectPqTrainingSamplesStatus(holder, kMaxTrainVectors,
                                                     vec_bytes, &all_data);
      ret != 0) {
    return ret;
  }
  holder.reset();

  size_t data_stride = original_dim_ * elem_size;

  // For Cosine: normalize training data so centroids are learned in
  // normalized space (L2 minimization == maximizing cosine similarity).
  if (meta_.metric_name() == "Cosine") {
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(reinterpret_cast<ailego::Float16 *>(all_data.data()), num);
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(all_data.data()), num);
        break;
      default:
        break;
    }
  }

  // Zero-mean centering: subtract the per-dimension mean; the centroid is
  // saved for quantize_data / quantize_query / dequantize.  For Cosine this
  // runs AFTER normalization, so all paths keep the same order
  // (normalize -> center; dequantize: un-center -> rescale).
  if (use_zero_mean_) {
    switch (input_data_type_) {
      case DataType::kFp16:
        compute_and_subtract_center(
            reinterpret_cast<ailego::Float16 *>(all_data.data()), num);
        break;
      case DataType::kFp32:
        compute_and_subtract_center(reinterpret_cast<float *>(all_data.data()),
                                    num);
        break;
      default:
        break;
    }
  }

  model_.opq.train(
      all_data.data(), num, "PqInt8Quantizer",
      [&](uint32_t max_iters) {
        train_all_chunks(all_data.data(), num, data_stride, max_iters);
        build_centroid_ptrs_cache();
      },
      [this](const float *rotated, size_t count, float *x_hat) {
        return encode_reconstruct_batch(rotated, count, x_hat);
      });

  train_all_chunks(all_data.data(), num, data_stride, kMaxKmeansIters);

  return finish_training();
}

void PqInt8Quantizer::train_all_chunks(const void *data, size_t num,
                                       size_t stride, uint32_t max_iters,
                                       const void *const *rows) {
  // Create thread pool.
  auto threads =
      std::make_shared<SingleQueueIndexThreads>(thread_count_, false);
  auto task_group = threads->make_group();

  // Distribute chunks across threads, dispatched by data type.
  std::atomic<size_t> finished{0};
  size_t pool_count = threads->count();

  auto submit_training = [&](const auto *typed_data) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(typed_data)>>;
    for (size_t i = 0; i < pool_count; ++i) {
      task_group->submit(
          ailego::Closure::New([this, typed_data, num, stride, rows, i,
                                pool_count, max_iters, &finished]() {
            for (uint32_t m = static_cast<uint32_t>(i); m < num_chunk_;
                 m += static_cast<uint32_t>(pool_count)) {
              train_chunk<T>(typed_data, num, stride, m, max_iters, rows);
              finished++;
            }
          }));
    }
  };

  switch (input_data_type_) {
    case DataType::kFp16:
      submit_training(reinterpret_cast<const ailego::Float16 *>(data));
      break;
    case DataType::kFp32:
      submit_training(reinterpret_cast<const float *>(data));
      break;
    default:
      break;
  }

  task_group->wait_finish();
}

float PqInt8Quantizer::encode_reconstruct_batch(const float *rotated,
                                                size_t num,
                                                float *x_hat) const {
  return pq_reconstruct_batch<kNumCentroids>(
      rotated, num, original_dim_, model_.centroid_ptrs_cache, l2_batch_fn_,
      [this](size_t m) { return chunk_dim(m); }, x_hat);
}

void PqInt8Quantizer::build_centroid_ptrs_cache() {
  const size_t k = kNumCentroids;
  const size_t type_size = element_size();
  const uint8_t *base = model_.centroids.data();

  model_.centroid_ptrs_cache.resize(num_chunk_);
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    const size_t offset = chunk_offsets_[m];
    auto &ptrs = model_.centroid_ptrs_cache[m];
    ptrs.resize(k);
    for (size_t c = 0; c < k; ++c) {
      ptrs[c] = base + (offset * k + c * d) * type_size;
    }
  }
}

void PqInt8Quantizer::compute_dist_table() {
  const size_t k = kNumCentroids;
  model_.dist_table.resize(static_cast<size_t>(num_chunk_) * k * k, 0.0f);

  // Centroid-to-centroid distances via the metric-aware batch_fn_:
  // L2:  dist_table[m][i][j] = ||c_m[i] - c_m[j]||^2
  // IP:  dist_table[m][i][j] = -dot(c_m[i], c_m[j])
  // Cosine: centroids trained on normalized data, uses L2.
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    float *table_m = model_.dist_table.data() + m * k * k;

    // Use pre-built centroid pointer cache.
    // const_cast: .data() returns const void* const* but batch_fn_
    // expects const void**.  The kernel never modifies the pointer array.
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    const void *centroid_i = centroid_ptrs[0];
    for (uint32_t i = 0; i < k; ++i) {
      batch_fn_(const_cast<const void **>(centroid_ptrs.data()),
                reinterpret_cast<const uint8_t *>(centroid_i) +
                    static_cast<size_t>(i) * d * element_size(),
                k, d, table_m + i * k, nullptr);
    }
  }
}

void PqInt8Quantizer::compute_sub_centroid_norms() {
  const size_t k = kNumCentroids;
  model_.sub_centroid_norms.resize(static_cast<size_t>(num_chunk_) * k);

  // ||c_m[j]||^2 = dist(zero, c_m[j]): reuse the L2 batch kernel with a
  // zero query vector instead of hand-rolling a norm loop.
  std::vector<uint8_t> zero(chunk_dim(0) * element_size(), 0);
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    // const_cast: see compute_dist_table for rationale.
    l2_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), zero.data(),
                 k, chunk_dim(m), model_.sub_centroid_norms.data() + m * k,
                 nullptr);
  }
}

void PqInt8Quantizer::quantize_data(const void *input, void *output) const {
  uint8_t *code = reinterpret_cast<uint8_t *>(output);
  const uint32_t elem_size = element_size();

  // For Cosine: normalize FIRST (codebook is trained in normalized space);
  // the original norm is stored after the PQ code for dequantize().
  std::vector<uint8_t> norm_vec_storage;
  float vec_norm = 0.0f;
  const void *vec = input;

  if (meta_.metric_name() == "Cosine") {
    norm_vec_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_vec_storage.data(), input, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(reinterpret_cast<ailego::Float16 *>(norm_vec_storage.data()),
                  &vec_norm);
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_vec_storage.data()),
                  &vec_norm);
        break;
      default:
        break;
    }
    vec = norm_vec_storage.data();
  }

  // Zero-mean centering: subtract centroid before encoding.
  std::vector<uint8_t> centered_vec_storage;
  if (use_zero_mean_) {
    centered_vec_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_vec_storage.data(), vec, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_vec_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(reinterpret_cast<float *>(centered_vec_storage.data()));
        break;
      default:
        break;
    }
    vec = centered_vec_storage.data();
  }

  // OPQ: rotate last, mirroring train().
  std::vector<float> rotated_vec_storage;
  vec = model_.opq.apply(vec, &rotated_vec_storage);

  // Encode with L2-only batch distance (search-metric independent),
  // fusing argmin into the distance loop.
  float dists[kNumCentroids];
  const uint8_t *vec_bytes = reinterpret_cast<const uint8_t *>(vec);

  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const void *sub_vec =
        vec_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];

    // Compute L2 distances from this sub-vector to all 256 centroids.
    l2_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub_vec,
                 kNumCentroids, chunk_dim(m), dists, nullptr);

    // Argmin: find nearest centroid.  Seeding with +infinity skips NaN
    // distances from dead centroids; a dists[0] seed would pin them to 0
    // because (x < NaN) is always false.
    float best_dist = std::numeric_limits<float>::infinity();
    uint32_t best_idx = 0;
    for (uint32_t j = 0; j < kNumCentroids; ++j) {
      if (dists[j] < best_dist) {
        best_dist = dists[j];
        best_idx = j;
      }
    }
    code[m] = static_cast<uint8_t>(best_idx);
  }

  // Store norm after PQ code for Cosine dequantize support.
  // memcpy: num_chunk_ is arbitrary, so code + num_chunk_ carries no float
  // alignment guarantee (dequantize() reads it back the same way).
  if (meta_.metric_name() == "Cosine") {
    std::memcpy(code + num_chunk_, &vec_norm, sizeof(vec_norm));
  }
}

void PqInt8Quantizer::quantize_query(const void *input, void *output) const {
  float *lut = reinterpret_cast<float *>(output);
  const uint32_t elem_size = element_size();

  // For Cosine: normalize FIRST (Cosine uses an L2 LUT on normalized data),
  // consistent with train() / quantize_data().
  std::vector<uint8_t> norm_query_storage;
  const void *query = input;

  if (meta_.metric_name() == "Cosine") {
    norm_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_query_storage.data(), input, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(
            reinterpret_cast<ailego::Float16 *>(norm_query_storage.data()));
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_query_storage.data()));
        break;
      default:
        break;
    }
    query = norm_query_storage.data();
  }

  // Zero-mean centering: subtract centroid before LUT computation.
  std::vector<uint8_t> centered_query_storage;
  if (use_zero_mean_) {
    centered_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_query_storage.data(), query,
                original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_query_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(
            reinterpret_cast<float *>(centered_query_storage.data()));
        break;
      default:
        break;
    }
    query = centered_query_storage.data();
  }

  // OPQ: rotate last, exactly as quantize_data() does.
  std::vector<float> rotated_query_storage;
  query = model_.opq.apply(query, &rotated_query_storage);

  // LUT[m][j] = distance(q_m, c_m[j]) via the metric-aware batch_fn_.
  // L2/Cosine: ||q_m - c_m[j]||^2   IP: -dot(q_m, c_m[j]).
  // const_cast: see compute_dist_table for rationale.
  const uint8_t *query_bytes = reinterpret_cast<const uint8_t *>(query);
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    const void *sub_query =
        query_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub_query,
              kNumCentroids, chunk_dim(m), lut + m * kNumCentroids, nullptr);
  }

  // Cosine: the LUT holds ||q_m - c_m[j]||^2 on L2-normalized vectors, and
  // ||q - c||^2 = 2 - 2*cos_sim = 2*(1 - cos_sim).  Scale by 0.5 so the ADC
  // sum yields cosine distance (1 - cos_sim) directly on every ADC path.
  if (meta_.metric_name() == "Cosine") {
    const size_t lut_size = static_cast<size_t>(num_chunk_) * kNumCentroids;
    for (size_t i = 0; i < lut_size; ++i) {
      lut[i] *= 0.5f;
    }
  }
}

bool PqInt8Quantizer::quantize_cosine_query(const void *input, void *output,
                                            bool include_norms) const {
  if (!num_chunk_ || use_zero_mean_ || model_.opq.enabled() || !input ||
      !output ||
      model_.sub_centroid_norms.size() !=
          static_cast<size_t>(num_chunk_) * kNumCentroids)
    return false;
  const auto *bytes = static_cast<const uint8_t *>(input);
  auto *lut = static_cast<float *>(output);
  float squared_norm = 0.0f;
  for (uint32_t i = 0; i < original_dim_; ++i) {
    const float value =
        input_data_type_ == DataType::kFp16
            ? static_cast<float>(static_cast<const ailego::Float16 *>(input)[i])
            : static_cast<const float *>(input)[i];
    squared_norm += value * value;
  }
  const float inverse_norm =
      squared_norm > 0.0f ? 1.0f / std::sqrt(squared_norm) : 0.0f;
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    ip_batch_fn_(
        const_cast<const void **>(model_.centroid_ptrs_cache[m].data()),
        bytes + static_cast<size_t>(chunk_offsets_[m]) * element_size(),
        kNumCentroids, chunk_dim(m), lut + m * kNumCentroids, nullptr);
  }
  if (!include_norms) {
    for (size_t i = 0; i < static_cast<size_t>(num_chunk_) * kNumCentroids; ++i)
      lut[i] *= inverse_norm;
    return true;
  }
  // Expand backward in the caller's double-sized buffer, without a temporary
  // allocation. Keeping each dot/norm pair together halves code traversals.
  for (size_t i = static_cast<size_t>(num_chunk_) * kNumCentroids; i-- > 0;) {
    lut[2 * i] = lut[i] * inverse_norm;
    lut[2 * i + 1] = model_.sub_centroid_norms[i];
  }
  return true;
}

bool PqInt8Quantizer::cosine_inverse_norms(const uint8_t *codes, size_t count,
                                           size_t stride, float *output) const {
  if (!num_chunk_ || use_zero_mean_ || model_.opq.enabled() || !codes ||
      !output || stride < num_chunk_ ||
      model_.sub_centroid_norms.size() !=
          static_cast<size_t>(num_chunk_) * kNumCentroids)
    return false;
  const void *batch[256];
  for (size_t first = 0; first < count; first += 256) {
    const size_t n = std::min<size_t>(256, count - first);
    for (size_t i = 0; i < n; ++i) batch[i] = codes + (first + i) * stride;
    batch_adc_fn_(batch, model_.sub_centroid_norms.data(), n, num_chunk_,
                  output + first, nullptr);
    for (size_t i = 0; i < n; ++i) {
      float &v = output[first + i];
      v = v > 0.0f ? 1.0f / std::sqrt(v) : 0.0f;
    }
  }
  return true;
}

void PqInt8Quantizer::cosine_distance_batch(const void *const *codes,
                                            const void *query_lut, size_t count,
                                            float *distances) const {
  const auto *lut = static_cast<const float *>(query_lut);
  for (size_t i = 0; i < count; ++i) {
    const auto *code = static_cast<const uint8_t *>(codes[i]);
    float dot = 0.0f, norm = 0.0f;
#if defined(AILEGO_ARM64_NEON)
    float32x2_t a = vdup_n_f32(0), b = a, c = a, d = a;
    size_t m = 0;
    for (; m + 4 <= num_chunk_; m += 4) {
      a = vadd_f32(a,
                   vld1_f32(lut + 2 * ((m + 0) * kNumCentroids + code[m + 0])));
      b = vadd_f32(b,
                   vld1_f32(lut + 2 * ((m + 1) * kNumCentroids + code[m + 1])));
      c = vadd_f32(c,
                   vld1_f32(lut + 2 * ((m + 2) * kNumCentroids + code[m + 2])));
      d = vadd_f32(d,
                   vld1_f32(lut + 2 * ((m + 3) * kNumCentroids + code[m + 3])));
    }
    auto sum = vadd_f32(vadd_f32(a, c), vadd_f32(b, d));
    for (; m < num_chunk_; ++m)
      sum = vadd_f32(sum, vld1_f32(lut + 2 * (m * kNumCentroids + code[m])));
    dot = vget_lane_f32(sum, 0);
    norm = vget_lane_f32(sum, 1);
#else
    for (size_t m = 0; m < num_chunk_; ++m) {
      const auto *pair = lut + 2 * (m * kNumCentroids + code[m]);
      dot += pair[0];
      norm += pair[1];
    }
#endif
    distances[i] = norm > 0.0f ? 1.0f + dot / std::sqrt(norm) : 1.0f;
  }
}

float PqInt8Quantizer::calc_distance_dp_query(const void *dp,
                                              const void *query) const {
  // dp = pq_code (uint8_t[num_chunk])
  // query = LUT (float[num_chunk * 256])
  float d = 0.0f;
  adc_fn_(reinterpret_cast<const uint8_t *>(dp),
          reinterpret_cast<const float *>(query), num_chunk_, &d);
  // Cosine LUT is pre-scaled by 0.5 in quantize_query, so the ADC sum is
  // already the cosine distance -- no conversion needed here.
  return d;
}

void PqInt8Quantizer::calc_distance_dp_query_batch(const void *const *dp_list,
                                                   int dp_num,
                                                   const void *query,
                                                   float *dist_list) const {
  // ISA-dispatched batch4 ADC kernel (4-way ILP + SIMD gather).
  // const_cast: batch_adc_fn_ expects const void**; kernel is read-only.
  batch_adc_fn_(const_cast<const void **>(dp_list), query,
                static_cast<size_t>(dp_num), num_chunk_, dist_list, nullptr);
  // Cosine LUT is pre-scaled by 0.5 in quantize_query, so the batch ADC sums
  // are already cosine distances -- no conversion applied here.
}

float PqInt8Quantizer::calc_distance_dp_query_unquantized(
    const void *dp, const void *query) const {
  // Build LUT on the fly, then use ADC.
  std::vector<float> lut(static_cast<size_t>(num_chunk_) * kNumCentroids);
  quantize_query(query, lut.data());
  float d = 0.0f;
  adc_fn_(reinterpret_cast<const uint8_t *>(dp), lut.data(), num_chunk_, &d);
  return d;
}

void PqInt8Quantizer::calc_distance_dp_query_batch_unquantized(
    const void *const *dp_list, int dp_num, const void *query,
    float *dist_list) const {
  std::vector<float> lut(static_cast<size_t>(num_chunk_) * kNumCentroids);
  quantize_query(query, lut.data());
  // Use ISA-dispatched batch4 ADC kernel (4-way ILP + SIMD gather).
  // const_cast: see calc_distance_dp_query_batch for rationale.
  batch_adc_fn_(const_cast<const void **>(dp_list), lut.data(),
                static_cast<size_t>(dp_num), num_chunk_, dist_list, nullptr);
}

float PqInt8Quantizer::calc_distance_dp_dp(const void *dp1,
                                           const void *dp2) const {
  if (model_.dist_table.empty()) {
    const auto *a = static_cast<const uint8_t *>(dp1);
    const auto *b = static_cast<const uint8_t *>(dp2);
    float distance = 0.0f;
    for (uint32_t m = 0; m < num_chunk_; ++m) {
      const void *candidate = model_.centroid_ptrs_cache[m][b[m]];
      float part = 0.0f;
      batch_fn_(&candidate, model_.centroid_ptrs_cache[m][a[m]], 1,
                chunk_dim(m), &part, nullptr);
      distance += part;
    }
    return distance;
  }
  float d = 0.0f;
  sdc_fn_(reinterpret_cast<const uint8_t *>(dp1),
          reinterpret_cast<const uint8_t *>(dp2), model_.dist_table.data(),
          num_chunk_, &d);
  return d;
}

int PqInt8Quantizer::quantize(const void *query, const IndexQueryMeta &qmeta,
                              std::string *out, IndexQueryMeta *ometa) const {
  // Validate unit_size against the input data type.
  size_t expected_unit = 0;
  switch (input_data_type_) {
    case DataType::kFp16:
      expected_unit = sizeof(ailego::Float16);
      break;
    case DataType::kFp32:
      expected_unit = sizeof(float);
      break;
    default:
      break;
  }
  if (qmeta.unit_size() != expected_unit) {
    return kErrUnsupported;
  }

  size_t lut_bytes = quantized_query_vector_length();
  out->resize(lut_bytes);
  quantize_query(query, &(*out)[0]);

  *ometa = qmeta;
  ometa->set_meta(IndexMeta::DataType::DT_FP32, original_dim_,
                  static_cast<uint32_t>(type_), 0);
  return 0;
}

int PqInt8Quantizer::build_centroid_distance_table(const void *centroids,
                                                   size_t centroid_num,
                                                   std::string *table) const {
  //! The three-term decomposition below is pure L2 algebra.  IVF forces the
  //! residual meta's metric to L2 on both the build and the restore side, so
  //! any other metric here means that contract was broken.
  if (meta_.metric_name() != "SquaredEuclidean") {
    return kErrUnsupported;
  }
  //! Refuse zero-mean: the shift applied here (term2) and in
  //! quantize_precomputed_query() (term3) cancels on merge, so the scan would
  //! rank against ||q - c_i - c_m[j]||^2 and drop the mean the codes carry.
  if (use_zero_mean_) {
    return kErrUnsupported;
  }
  if (centroids == nullptr || centroid_num == 0 || table == nullptr ||
      num_chunk_ == 0 || model_.centroids.empty() ||
      model_.sub_centroid_norms.empty()) {
    return kErrInvalidArgument;
  }

  const size_t row_floats = static_cast<size_t>(num_chunk_) * kNumCentroids;
  //! Mimic faiss precomputed_table_max_bytes: refuse oversized tables so
  //! the caller can fall back to the per-list path.
  const size_t kMaxTableBytes = 1ULL << 30;
  if (centroid_num * row_floats * sizeof(float) > kMaxTableBytes) {
    return kErrUnsupported;
  }

  table->resize(centroid_num * row_floats * sizeof(float));
  float *tab = reinterpret_cast<float *>(&(*table)[0]);
  const uint32_t elem_size = element_size();

  auto build_for_type = [&](auto *typed_dummy) {
    using T = std::remove_pointer_t<decltype(typed_dummy)>;
    std::vector<T> buf(original_dim_);
    std::vector<float> rotated;
    float dists[kNumCentroids];
    const T *src = reinterpret_cast<const T *>(centroids);
    for (size_t i = 0; i < centroid_num; ++i) {
      std::memcpy(buf.data(), src + i * original_dim_,
                  original_dim_ * sizeof(T));
      //! Rotation is orthogonal, so L2 decomposition holds in the rotated
      //! space.  OPQ is gated to fp32 in init(), hence the constexpr branch.
      if constexpr (std::is_same_v<T, float>) {
        if (model_.opq.enabled()) {
          rotated.resize(original_dim_);
          model_.opq.rotate(buf.data(), rotated.data());
          std::memcpy(buf.data(), rotated.data(),
                      original_dim_ * sizeof(float));
        }
      }
      const uint8_t *buf_bytes = reinterpret_cast<const uint8_t *>(buf.data());
      float *row = tab + i * row_floats;
      for (uint32_t m = 0; m < num_chunk_; ++m) {
        //! term2 = ||c_m[j]||^2 + 2<c_i^m, c_m[j]>.  The IP kernel returns
        //! the negated inner product, i.e. dists[j] = -<c_i^m, c_m[j]>.
        const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
        // const_cast: see compute_dist_table for rationale.
        ip_batch_fn_(
            const_cast<const void **>(centroid_ptrs.data()),
            buf_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size,
            kNumCentroids, chunk_dim(m), dists, nullptr);
        const float *rn = model_.sub_centroid_norms.data() + m * kNumCentroids;
        float *out_m = row + m * kNumCentroids;
        for (uint32_t j = 0; j < kNumCentroids; ++j) {
          out_m[j] = rn[j] - 2.0f * dists[j];
        }
      }
    }
  };

  switch (input_data_type_) {
    case DataType::kFp16:
      build_for_type(static_cast<ailego::Float16 *>(nullptr));
      break;
    case DataType::kFp32:
      build_for_type(static_cast<float *>(nullptr));
      break;
    default:
      return kErrUnsupported;
  }
  return 0;
}

int PqInt8Quantizer::quantize_precomputed_query(const void *query,
                                                const IndexQueryMeta &qmeta,
                                                std::string *out,
                                                IndexQueryMeta *ometa) const {
  //! Same L2-only contract as build_centroid_distance_table().
  if (meta_.metric_name() != "SquaredEuclidean") {
    return kErrUnsupported;
  }
  //! Same zero-mean restriction as build_centroid_distance_table().
  if (use_zero_mean_) {
    return kErrUnsupported;
  }

  // Validate unit_size against the input data type (same as quantize()).
  size_t expected_unit = 0;
  switch (input_data_type_) {
    case DataType::kFp16:
      expected_unit = sizeof(ailego::Float16);
      break;
    case DataType::kFp32:
      expected_unit = sizeof(float);
      break;
    default:
      break;
  }
  if (query == nullptr || out == nullptr ||
      qmeta.unit_size() != expected_unit || model_.centroids.empty()) {
    return kErrInvalidArgument;
  }

  const uint32_t elem_size = element_size();

  //! Preprocessing mirrors quantize_query() so the query lands in the same
  //! space as the codebook: Cosine normalization only (inert on the residual
  //! path, whose metric is intrinsically L2); zero-mean is gated out above.
  std::vector<uint8_t> norm_query_storage;
  const void *prep = query;
  if (meta_.metric_name() == "Cosine") {
    norm_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(norm_query_storage.data(), query, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        normalize(
            reinterpret_cast<ailego::Float16 *>(norm_query_storage.data()));
        break;
      case DataType::kFp32:
        normalize(reinterpret_cast<float *>(norm_query_storage.data()));
        break;
      default:
        break;
    }
    prep = norm_query_storage.data();
  }

  std::vector<uint8_t> centered_query_storage;
  if (use_zero_mean_) {
    centered_query_storage.resize(original_dim_ * elem_size);
    std::memcpy(centered_query_storage.data(), prep, original_dim_ * elem_size);
    switch (input_data_type_) {
      case DataType::kFp16:
        subtract_center(
            reinterpret_cast<ailego::Float16 *>(centered_query_storage.data()));
        break;
      case DataType::kFp32:
        subtract_center(
            reinterpret_cast<float *>(centered_query_storage.data()));
        break;
      default:
        break;
    }
    prep = centered_query_storage.data();
  }

  //! Rotation closes the preprocessing chain here as well, keeping this path
  //! in lockstep with quantize_query().
  std::vector<float> rotated_query_storage;
  prep = model_.opq.apply(prep, &rotated_query_storage);

  //! term3 LUT: -2<q^m, c_m[j]>.  The IP kernel returns the negated inner
  //! product, i.e. dists[j] = -<q^m, c_m[j]>, so LUT = 2 * dists.  The
  //! merged LUT keeps the plain float[num_chunk * 256] layout consumed by
  //! calc_distance_dp_query_batch().
  out->resize(quantized_query_vector_length());
  float *lut = reinterpret_cast<float *>(&(*out)[0]);
  const uint8_t *prep_bytes = reinterpret_cast<const uint8_t *>(prep);
  float dists[kNumCentroids];
  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const uint8_t *sub =
        prep_bytes + static_cast<size_t>(chunk_offsets_[m]) * elem_size;
    const auto &centroid_ptrs = model_.centroid_ptrs_cache[m];
    // const_cast: see compute_dist_table for rationale.
    ip_batch_fn_(const_cast<const void **>(centroid_ptrs.data()), sub,
                 kNumCentroids, chunk_dim(m), dists, nullptr);
    float *lut_m = lut + m * kNumCentroids;
    for (uint32_t j = 0; j < kNumCentroids; ++j) {
      lut_m[j] = 2.0f * dists[j];
    }
  }

  *ometa = qmeta;
  ometa->set_meta(IndexMeta::DataType::DT_FP32, original_dim_,
                  static_cast<uint32_t>(type_), 0);
  return 0;
}

int PqInt8Quantizer::merge_query_distance_table(
    const void *query_table, const std::string &centroid_table,
    size_t centroid_id, std::string *out) const {
  const size_t row_bytes = quantized_query_vector_length();
  if (query_table == nullptr || out == nullptr || num_chunk_ == 0 ||
      centroid_table.size() < (centroid_id + 1) * row_bytes) {
    return kErrInvalidArgument;
  }

  out->resize(row_bytes);
  const float *qtab = reinterpret_cast<const float *>(query_table);
  const float *ctab = reinterpret_cast<const float *>(centroid_table.data()) +
                      centroid_id * (row_bytes / sizeof(float));
  float *merged = reinterpret_cast<float *>(&(*out)[0]);
  const size_t floats = row_bytes / sizeof(float);
  //! term2 + term3: element-wise sum; term1 is added back by the caller.
  for (size_t i = 0; i < floats; ++i) {
    merged[i] = qtab[i] + ctab[i];
  }
  return 0;
}

int PqInt8Quantizer::dequantize(const void *in, const IndexQueryMeta &qmeta,
                                std::string *out) const {
  (void)qmeta;
  const uint8_t *code = reinterpret_cast<const uint8_t *>(in);
  size_t byte_size = static_cast<size_t>(original_dim_) * sizeof(float);
  out->resize(byte_size);
  float *result = reinterpret_cast<float *>(&(*out)[0]);

  // Reconstruct by concatenating the selected centroids per chunk,
  // converting from the original data type to float.
  const size_t k = kNumCentroids;
  const uint32_t elem_size = element_size();

  for (uint32_t m = 0; m < num_chunk_; ++m) {
    const size_t d = chunk_dim(m);
    const size_t offset = chunk_offsets_[m];
    const uint8_t *centroids_m =
        model_.centroids.data() + offset * k * elem_size;
    const uint8_t *centroid =
        centroids_m + static_cast<size_t>(code[m]) * d * elem_size;

    switch (input_data_type_) {
      case DataType::kFp16: {
        const ailego::Float16 *src =
            reinterpret_cast<const ailego::Float16 *>(centroid);
        for (size_t j = 0; j < d; ++j) {
          result[offset + j] = static_cast<float>(src[j]);
        }
        break;
      }
      case DataType::kFp32:
        std::memcpy(result + offset, centroid, d * sizeof(float));
        break;
      default:
        break;
    }
  }

  // Undo the rotation first: codes live in the rotated space.
  if (model_.opq.enabled()) {
    std::vector<float> rotated(result, result + original_dim_);
    model_.opq.rotate_inverse(rotated.data(), result);
  }

  // Undo zero-mean centering: add the centroid back FIRST (centering was
  // applied in the original-type space during encode).
  if (use_zero_mean_) {
    for (uint32_t j = 0; j < original_dim_; ++j) {
      result[j] += model_.centroid[j];
    }
  }

  // For Cosine: rescale the un-centered unit-space vector back to the
  // original magnitude using the stored norm.
  if (meta_.metric_name() == "Cosine") {
    float norm = 0.0f;
    std::memcpy(&norm, code + num_chunk_, sizeof(float));
    for (uint32_t j = 0; j < original_dim_; ++j) {
      result[j] *= norm;
    }
  }
  return 0;
}

DistanceImpl PqInt8Quantizer::distance(const void *query,
                                       const IndexQueryMeta &qmeta) const {
  (void)qmeta;

  // ADC: CodebookAsymmetricDistanceFunc matches DistanceFunc directly (no
  // lambda needed).
  DistanceFunc adc_func = adc_fn_;

  // Batch ADC: ISA-dispatched batch4 kernel, no lambda needed.
  BatchDistanceFunc batch_func = batch_adc_fn_;

  // The query is already quantized (LUT) by the caller; copy it directly.
  size_t lut_bytes = quantized_query_vector_length();
  std::string lut_storage(static_cast<const char *>(query), lut_bytes);

  return DistanceImpl(std::move(adc_func), std::move(batch_func),
                      std::move(lut_storage), static_cast<size_t>(num_chunk_));
}

DistanceImpl PqInt8Quantizer::sym_distance(const void *query,
                                           const IndexQueryMeta &qmeta) const {
  (void)qmeta;

  if (model_.dist_table.empty()) {
    DistanceFunc direct = [this](const void *a, const void *b, size_t,
                                 float *out) {
      *out = calc_distance_dp_dp(a, b);
    };
    return DistanceImpl(std::move(direct),
                        std::string(static_cast<const char *>(query),
                                    quantized_datapoint_vector_length()),
                        static_cast<size_t>(num_chunk_));
  }

  // SDC kernel needs a lambda: 5 parameters (extra dist_table pointer)
  // vs DistanceFunc's 4.
  auto sdc = sdc_fn_;
  const void *dt = model_.dist_table.data();
  DistanceFunc sdc_func = [sdc, dt](const void *a, const void *b, size_t dim,
                                    float *out) { sdc(a, b, dt, dim, out); };

  // The query is a PQ code (uint8_t[num_chunk]), NOT a LUT: SDC compares two
  // PQ codes via the centroid-to-centroid model_.dist_table.
  size_t code_bytes = quantized_datapoint_vector_length();
  std::string code_storage(static_cast<const char *>(query), code_bytes);

  BatchDistanceFunc batch_func;
  if (batch_sdc_fn_) {
    batch_func = [batch_sdc = batch_sdc_fn_, dt](
                     const void *const *vectors, const void *query_code,
                     size_t count, size_t chunks, float *out,
                     const void *const *) {
      batch_sdc(vectors, query_code, dt, count, chunks, out);
    };
  }
  return DistanceImpl(std::move(sdc_func), std::move(batch_func),
                      std::move(code_storage), static_cast<size_t>(num_chunk_));
}

// ---------------------------------------------------------------------------
// Serialization
// ---------------------------------------------------------------------------
int PqInt8Quantizer::serialize(std::string *out) const {
  if (!out || !initialized_) return kErrUnsupported;

  QuantizerSerHeader hdr{};
  hdr.magic = kQuantizerMagic;
  hdr.version = original_dim_ % num_chunk_ == 0 ? kQuantizerSerVersion
                                                : kPqInt8NonUniformSerVersion;
  hdr.quant_type = static_cast<uint16_t>(QuantizeType::kPQ);
  hdr.dim = original_dim_;
  hdr.metric = static_cast<uint32_t>(metric_from_name(meta_.metric_name()));
  hdr.data_type = static_cast<uint16_t>(DataType::kInt8);

  PqInt8SerPayload payload{};
  payload.original_dim = original_dim_;
  payload.num_chunk = num_chunk_;
  payload.chunk_dim = original_dim_ / num_chunk_;
  payload.num_centroids = kNumCentroids;
  payload.use_zero_mean = use_zero_mean_ ? 1 : 0;
  payload.input_data_type = static_cast<uint8_t>(input_data_type_);
  payload.rotate_type = model_.opq.rotate_type();

  // The rotator blob is self-describing (RotatorSerHeader + matrix), so the
  // payload only needs the type tag to know whether one follows.
  std::string preprocessor_blob;
  int opq_ret = model_.opq.serialize(&preprocessor_blob);
  if (opq_ret != 0) return opq_ret;

  size_t centroids_bytes = model_.centroids.size();
  size_t centroid_bytes =
      use_zero_mean_ ? model_.centroid.size() * sizeof(float) : 0;
  const uint64_t payload_bytes = uint64_t{sizeof(payload)} + centroids_bytes +
                                 centroid_bytes + preprocessor_blob.size();
  if (payload_bytes > std::numeric_limits<uint32_t>::max()) {
    return kErrUnsupported;
  }
  hdr.payload_size = static_cast<uint32_t>(payload_bytes);

  out->clear();
  out->append(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
  out->append(reinterpret_cast<const char *>(&payload), sizeof(payload));
  out->append(reinterpret_cast<const char *>(model_.centroids.data()),
              centroids_bytes);
  // Append zero-mean centroid for centering support.
  if (use_zero_mean_) {
    out->append(reinterpret_cast<const char *>(model_.centroid.data()),
                centroid_bytes);
  }
  out->append(preprocessor_blob);
  // model_.dist_table is NOT serialized: it is a build-phase-only derivative of
  // the codebook (used by SDC), recomputable on demand and unneeded after
  // deserialization (search uses ADC).
  return 0;
}

int PqInt8Quantizer::deserialize(std::string &in) {
  return deserialize(in.data(), in.size());
}

//! Contract: init(meta) must run before deserialize(), enforced via
//! initialized_.  The metric policy (batch_fn_, extra_meta_size_) is taken from
//! meta_ and is intentionally NOT restored from hdr.metric: load paths (e.g.
//! IVFResidualCodec) own the metric via the persisted IndexMeta and may even
//! rewrite it before init().
int PqInt8Quantizer::deserialize(const void *data, size_t len) {
  if (!initialized_ || data == nullptr) return kErrUnsupported;
  if (len < sizeof(QuantizerSerHeader) + sizeof(PqInt8SerPayload)) {
    return kErrUnsupported;
  }

  const char *ptr = reinterpret_cast<const char *>(data);
  QuantizerSerHeader hdr;
  std::memcpy(&hdr, ptr, sizeof(hdr));
  ptr += sizeof(hdr);

  if (hdr.magic != kQuantizerMagic) return kErrUnsupported;
  if (hdr.version != kQuantizerSerVersion &&
      hdr.version != kPqInt8NonUniformSerVersion) {
    return kErrUnsupported;
  }
  if (hdr.quant_type != static_cast<uint16_t>(QuantizeType::kPQ)) {
    return kErrUnsupported;
  }
  // Accept data_type == 0 for backward compat with indices serialized before
  // the field was populated (zero-initialized default → treat as kInt8).
  // Note: DataType::kInt4 also equals 0, so a raw kInt4 stamp is
  // indistinguishable from legacy; foreign PQ layouts must stamp a non-zero
  // data_type (see QuantizerSerHeader in quantizer.h).
  if (hdr.data_type != static_cast<uint16_t>(DataType::kInt8) &&
      hdr.data_type != 0) {
    return kErrUnsupported;
  }
  // The codebook is only decodable under the metric it was trained in.
  if (hdr.metric !=
      static_cast<uint32_t>(metric_from_name(meta_.metric_name()))) {
    return kErrUnsupported;
  }

  PqInt8SerPayload payload;
  std::memcpy(&payload, ptr, sizeof(payload));
  ptr += sizeof(payload);

  // Validate geometry before division, allocation or publishing any new state.
  // A v1 payload must remain uniform: treating a damaged v1 codebook as v2
  // would change the meaning of every code after the first enlarged chunk.
  if (payload.original_dim == 0 || payload.num_chunk == 0 ||
      payload.num_chunk > payload.original_dim ||
      hdr.dim != payload.original_dim ||
      payload.chunk_dim != payload.original_dim / payload.num_chunk ||
      payload.num_centroids != kNumCentroids || payload.use_zero_mean > 1 ||
      (hdr.version == kQuantizerSerVersion &&
       payload.original_dim % payload.num_chunk != 0)) {
    return kErrUnsupported;
  }

  // Restore input data type.  Old payloads have input_data_type == 0
  // (was reserved), which maps to kInt4 -- treat as kFp32 for compat.
  DataType restored_data_type;
  if (payload.input_data_type == 0 ||
      payload.input_data_type == static_cast<uint8_t>(DataType::kInt4) ||
      payload.input_data_type == static_cast<uint8_t>(DataType::kInt8)) {
    restored_data_type = DataType::kFp32;
  } else {
    restored_data_type = static_cast<DataType>(payload.input_data_type);
  }
  if (restored_data_type != DataType::kFp16 &&
      restored_data_type != DataType::kFp32) {
    return kErrUnsupported;
  }

  uint64_t preprocessor_bytes = 0;
  if (payload.rotate_type != 0) {
    if (payload.rotate_type != static_cast<uint8_t>(RotateType::kOpq) ||
        restored_data_type != DataType::kFp32 ||
        payload.original_dim >
            static_cast<uint32_t>(std::numeric_limits<int>::max())) {
      return kErrUnsupported;
    }
    preprocessor_bytes =
        sizeof(RotatorSerHeader) +
        uint64_t{payload.original_dim} * payload.original_dim * sizeof(float);
    if (preprocessor_bytes > std::numeric_limits<uint32_t>::max()) {
      return kErrUnsupported;
    }
  }

  // All chunk widths sum to original_dim, including when chunks are unequal.
  // Check sizes in 64 bits before narrowing to size_t on 32-bit platforms.
  const size_t unit = restored_data_type == DataType::kFp16
                          ? sizeof(ailego::Float16)
                          : sizeof(float);
  const uint64_t centroids_bytes64 =
      uint64_t{payload.original_dim} * kNumCentroids * unit;
  const uint64_t centroid_bytes64 =
      payload.use_zero_mean ? uint64_t{payload.original_dim} * sizeof(float)
                            : 0;
  const uint64_t payload_bytes = sizeof(payload) + centroids_bytes64 +
                                 centroid_bytes64 + preprocessor_bytes;
  if (hdr.payload_size != payload_bytes ||
      len - sizeof(QuantizerSerHeader) < payload_bytes) {
    return kErrUnsupported;
  }
  const size_t centroids_bytes = static_cast<size_t>(centroids_bytes64);
  const size_t centroid_bytes = static_cast<size_t>(centroid_bytes64);

  original_dim_ = payload.original_dim;
  num_chunk_ = payload.num_chunk;
  input_data_type_ = restored_data_type;
  setup_chunk_offsets();
  model_.centroids.resize(centroids_bytes);
  std::memcpy(model_.centroids.data(), ptr, centroids_bytes);
  ptr += centroids_bytes;

  // Restore zero-mean centroid if centering was enabled.
  use_zero_mean_ = payload.use_zero_mean != 0;
  model_.centroid.clear();
  if (use_zero_mean_) {
    model_.centroid.resize(original_dim_);
    std::memcpy(model_.centroid.data(), ptr, centroid_bytes);
    ptr += centroid_bytes;
  }
  int opq_ret = model_.opq.deserialize(payload.rotate_type, original_dim_, ptr,
                                       static_cast<size_t>(preprocessor_bytes));
  if (opq_ret != 0) return opq_ret;
  // ADC search only needs the codebook and a query LUT. Release the SDC table;
  // prepare_build() restores it before graph construction or inserts into a
  // reopened writable index.
  std::vector<float>().swap(model_.dist_table);

  // Re-dispatch kernels and batch distance functions.
  if (setup_functions() != 0) {
    return kErrUnsupported;
  }

  // Set output meta: the quantized representation is INT8 codes with
  // num_chunk_ bytes (+ extra_meta_size_ for Cosine norm storage).
  meta_.set_meta(IndexMeta::DataType::DT_INT8, num_chunk_);
  meta_.set_extra_meta_size(extra_meta_size_);

  // Pre-build centroid pointer cache for fast encode/search.
  build_centroid_ptrs_cache();

  // Pre-compute sub-centroid norms for the precomputed residual table.
  compute_sub_centroid_norms();

  return 0;
}

int PqInt8Quantizer::import_codebook(const void *data, size_t len) {
  // init() owns the geometry, so the codebook size is fully determined; a
  // mismatch means the caller repacked against a different layout.
  if (!initialized_ || data == nullptr) return kErrUnsupported;
  if (len != model_.centroids.size()) return kErrUnsupported;

  std::memcpy(model_.centroids.data(), data, len);

  // Discard derivatives of the old codebook, including an allocated SDC table.
  // SDC can compute directly from the newly imported centroids.
  std::vector<float>().swap(model_.dist_table);
  build_centroid_ptrs_cache();
  compute_sub_centroid_norms();

  return 0;
}

INDEX_FACTORY_REGISTER_QUANTIZER(PqInt8Quantizer);

// ---------------------------------------------------------------------------
// Template helper implementations (type-dispatched at call sites)
// ---------------------------------------------------------------------------

template <typename T>
void PqInt8Quantizer::normalize(T *data, size_t num) const {
  for (size_t i = 0; i < num; ++i) {
    float norm = 0.0f;
    turbo::Normalizer<T>::L2(data + i * original_dim_, original_dim_, &norm);
  }
}

template <typename T>
void PqInt8Quantizer::compute_and_subtract_center(T *data, size_t num) {
  model_.centroid.assign(original_dim_, 0.0f);
  for (size_t i = 0; i < num; ++i) {
    const T *v = data + i * original_dim_;
    for (uint32_t d = 0; d < original_dim_; ++d) {
      model_.centroid[d] += static_cast<float>(v[d]);
    }
  }
  for (uint32_t d = 0; d < original_dim_; ++d) {
    model_.centroid[d] /= static_cast<float>(num);
  }
  for (size_t i = 0; i < num; ++i) {
    T *v = data + i * original_dim_;
    for (uint32_t d = 0; d < original_dim_; ++d) {
      v[d] -= model_.centroid[d];
    }
  }
}

template <typename T>
void PqInt8Quantizer::normalize(T *vec, float *norm_out) const {
  float norm = 0.0f;
  turbo::Normalizer<T>::L2(vec, original_dim_, &norm);
  if (norm_out) {
    *norm_out = norm;
  }
}

template <typename T>
void PqInt8Quantizer::subtract_center(T *vec) const {
  for (uint32_t d = 0; d < original_dim_; ++d) {
    vec[d] -= model_.centroid[d];
  }
}

}  // namespace turbo
}  // namespace zvec
