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

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
#include <ailego/internal/cpu_features.h>
#include <gtest/gtest.h>
#include <zvec/ailego/container/params.h>
#include <zvec/turbo/turbo.h>
// Every ISA header unconditionally: the kernels live in the library, which
// compiles each one with its own march flags. This TU is built for the
// baseline arch, so guarding the includes with __AVX2__ / __ARM_NEON would
// compile the SIMD tests away everywhere instead of selecting them at run
// time from CpuFeatures.
#include "distance/avx2/pq_quantizer_int8/pq_distance.h"
#include "distance/avx512/pq_quantizer_int8/pq_distance.h"
#include "distance/neon/pq_quantizer_int8/pq_distance.h"
#include "distance/scalar/pq_quantizer_int8/pq_distance.h"
#include "quantizer/common/pq_training_samples.h"
#include "quantizer/pq_int8_quantizer/pq_int8_quantizer.h"
#include "zvec/core/framework/index_factory.h"

using namespace zvec;
using namespace zvec::core;
using namespace zvec::ailego;
using zvec::turbo::DataType;

// Reference squared Euclidean distance between two raw fp32 vectors.
static float reference_sq_euclidean(const float *a, const float *b,
                                    size_t dim) {
  float sum = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    float diff = a[i] - b[i];
    sum += diff * diff;
  }
  return sum;
}

// Helper to create a PqInt8Quantizer via the factory.
static std::shared_ptr<zvec::turbo::Quantizer> make_pq_quantizer(
    size_t dim, size_t num_chunk) {
  auto q = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!q) return nullptr;

  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());

  Params params;
  params.set("num_chunk", static_cast<uint32_t>(num_chunk));
  if (q->init(meta, params) != 0) return nullptr;
  return q;
}

// Helper: build a holder with random fp32 vectors.
static std::shared_ptr<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>
make_random_holder(size_t count, size_t dim, uint32_t seed = 42) {
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) vec[j] = dist(gen);
    holder->emplace(i + 1, vec);
  }
  return holder;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

TEST(PqInt8Quantizer, InitInvalidParams) {
  // Every chunk must contain at least one dimension.
  EXPECT_EQ(make_pq_quantizer(10, 11), nullptr);
  EXPECT_EQ(make_pq_quantizer(0, 1), nullptr);

  // num_chunk = 0
  auto q2 = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  ASSERT_TRUE(q2);
  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, 16);
  meta.set_metric("SquaredEuclidean", 0, Params());
  Params params;
  params.set("num_chunk", static_cast<uint32_t>(0));
  EXPECT_NE(0, q2->init(meta, params));
}

TEST(PqQuantizer, PublicScoresAndThresholds) {
  for (const char *name :
       {"PqInt4Quantizer", "PqInt8Quantizer", "PqFastQuantizer"}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct", "Cosine"}) {
      SCOPED_TRACE(std::string(name) + "/" + metric);
      auto quantizer = IndexFactory::CreateQuantizer(name);
      ASSERT_NE(nullptr, quantizer);
      IndexMeta meta;
      meta.set_meta(IndexMeta::DataType::DT_FP32, 16);
      meta.set_metric(metric, 0, Params());
      Params params;
      params.set("num_chunk", uint32_t{4});
      ASSERT_EQ(0, quantizer->init(meta, params));
      const bool inner_product = std::string(metric) == "InnerProduct";
      ASSERT_EQ(inner_product, quantizer->support_score_normalization());
      if (inner_product) {
        float score = -3.25f;
        quantizer->normalize_score(&score);
        EXPECT_FLOAT_EQ(3.25f, score);
        quantizer->denormalize_score(&score);
        EXPECT_FLOAT_EQ(-3.25f, score);
      }
    }
  }
}

TEST(PqInt8Quantizer, TrainAndEncode) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);
  EXPECT_TRUE(quantizer->require_train());

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Quantize a few vectors and check code length.
  auto iter = holder->create_iterator();
  size_t checked = 0;
  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  for (; iter->is_valid() && checked < 10; iter->next(), ++checked) {
    quantizer->quantize_data(iter->data(), code.data());
    // Each code byte should be in [0, 255].
    for (size_t m = 0; m < NSQ; ++m) {
      EXPECT_LE(code[m], 255u);
    }
  }
  EXPECT_EQ(10u, checked);
}

TEST(PqInt8Quantizer, AdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const float *v = reinterpret_cast<const float *>(iter->data());
    raw_vecs[i].assign(v, v + DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = raw_vecs[0]
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(raw_vecs[0].data(), lut.data());

  // ADC distances should be a reasonable approximation of true distance.
  // With 8 chunks and 32 dims (sub_dim=4), PQ error is non-trivial
  // but should be bounded.
  float max_rel_error = 0.0f;
  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_sq_euclidean(raw_vecs[i].data(), raw_vecs[0].data(), DIM);
    if (true_dist > 1e-6f) {
      float rel = std::fabs(adc_dist - true_dist) / true_dist;
      max_rel_error = std::max(max_rel_error, rel);
    }
    // ADC distance must be non-negative.
    EXPECT_GE(adc_dist, 0.0f) << "i=" << i;
  }
  // With 8 subs and 2000 training points, max relative error should be
  // well below 100% (generous bound; actual error is typically <30%).
  EXPECT_LT(max_rel_error, 1.0f) << "max_rel_error=" << max_rel_error;
}

TEST(PqInt8Quantizer, SdcDistance) {
  const size_t DIM = 17;
  const size_t NSQ = 4;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Encode two vectors and compute SDC distance.
  auto iter = holder->create_iterator();
  std::vector<uint8_t> code1(quantizer->quantized_datapoint_vector_length());
  std::vector<uint8_t> code2(quantizer->quantized_datapoint_vector_length());

  iter->is_valid();
  quantizer->quantize_data(iter->data(), code1.data());
  iter->next();
  iter->is_valid();
  quantizer->quantize_data(iter->data(), code2.data());

  float sdc_dist = quantizer->calc_distance_dp_dp(code1.data(), code2.data());
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::string decoded1, decoded2;
  ASSERT_EQ(0, quantizer->dequantize(code1.data(), qmeta, &decoded1));
  ASSERT_EQ(0, quantizer->dequantize(code2.data(), qmeta, &decoded2));
  EXPECT_NEAR(reference_sq_euclidean(
                  reinterpret_cast<const float *>(decoded1.data()),
                  reinterpret_cast<const float *>(decoded2.data()), DIM),
              sdc_dist, 1e-4f);
}

TEST(PqInt8Quantizer, DistanceImplAdcAndSdc) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Quantize query[0] as LUT.
  auto iter = holder->create_iterator();
  iter->is_valid();
  const float *query_raw = reinterpret_cast<const float *>(iter->data());

  size_t lut_bytes = quantizer->quantized_query_vector_length();
  std::string lut_storage(lut_bytes, '\0');
  quantizer->quantize_query(query_raw, &lut_storage[0]);

  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  auto dist_impl = quantizer->distance(lut_storage.data(), qmeta);
  ASSERT_TRUE(dist_impl.valid());

  // func() should be set (ADC path).
  EXPECT_TRUE(static_cast<bool>(dist_impl.func()));

  // Encode a candidate and compute distance via DistanceImpl (ADC path).
  iter->next();
  iter->is_valid();
  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code.data());

  float d = dist_impl(code.data());
  EXPECT_GE(d, 0.0f);
}

TEST(PqInt8Quantizer, SerializeDeserialize) {
  const size_t DIM = 17;
  const size_t NSQ = 4;
  const size_t COUNT = 500;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Serialize.
  std::string blob;
  ASSERT_EQ(0, quantizer->serialize(&blob));
  EXPECT_GT(blob.size(), sizeof(zvec::turbo::QuantizerSerHeader));

  // Deserialize into a second quantizer (deserialize() requires init() first).
  auto q2 = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q2);
  ASSERT_EQ(0, q2->deserialize(blob));

  // Encode the same vector with both and compare codes.
  auto iter = holder->create_iterator();
  iter->is_valid();
  std::vector<uint8_t> code1(quantizer->quantized_datapoint_vector_length());
  std::vector<uint8_t> code2(q2->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code1.data());
  q2->quantize_data(iter->data(), code2.data());

  for (size_t m = 0; m < NSQ; ++m) {
    EXPECT_EQ(code1[m], code2[m]) << "m=" << m;
  }

  // ADC distances should also match (same codebook → same LUT → same ADC).
  size_t lut_len = quantizer->quantized_query_vector_length();
  std::vector<float> lut1(lut_len / sizeof(float));
  std::vector<float> lut2(lut_len / sizeof(float));
  quantizer->quantize_query(iter->data(), lut1.data());
  q2->quantize_query(iter->data(), lut2.data());

  float adc1 = quantizer->calc_distance_dp_query(code1.data(), lut1.data());
  float adc2 = q2->calc_distance_dp_query(code2.data(), lut2.data());
  EXPECT_NEAR(adc1, adc2, 1e-6f);

  // Reopening for writes restores SDC separately; ADC above needs no prepare.
  iter->next();
  ASSERT_TRUE(iter->is_valid());
  quantizer->quantize_data(iter->data(), code2.data());
  const float sdc = quantizer->calc_distance_dp_dp(code1.data(), code2.data());
  ASSERT_EQ(0, q2->prepare_build());
  EXPECT_NEAR(sdc, q2->calc_distance_dp_dp(code1.data(), code2.data()), 1e-6f);
  ASSERT_EQ(0, q2->prepare_build());  // Safe to prepare again.
  EXPECT_NEAR(sdc, q2->calc_distance_dp_dp(code1.data(), code2.data()), 1e-6f);
}

TEST(PqInt8Quantizer, OpqSerializeDeserializeUniformAndNonUniformChunks) {
  for (uint32_t dim : {8u, 9u}) {
    SCOPED_TRACE(dim);
    auto quantizer = IndexFactory::CreateQuantizer("PqInt8Quantizer");
    ASSERT_TRUE(quantizer);

    IndexMeta meta;
    meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    Params params;
    params.set("num_chunk", uint32_t{2});
    params.set("rotate_type", std::string("opq"));
    params.set("opq_iter", uint32_t{2});
    params.set("opq_pq_iter", uint32_t{2});
    params.set("thread_count", uint32_t{2});
    ASSERT_EQ(0, quantizer->init(meta, params));

    auto holder = make_random_holder(500, dim);
    ASSERT_EQ(0, quantizer->train(holder));
    std::string blob;
    ASSERT_EQ(0, quantizer->serialize(&blob));

    auto restored = make_pq_quantizer(dim, 2);
    ASSERT_TRUE(restored);
    ASSERT_EQ(0, restored->deserialize(blob));
    std::string restored_blob;
    ASSERT_EQ(0, restored->serialize(&restored_blob));
    EXPECT_EQ(blob, restored_blob);

    auto iter = holder->create_iterator();
    ASSERT_TRUE(iter->is_valid());
    std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
    std::vector<uint8_t> restored_code(code.size());
    quantizer->quantize_data(iter->data(), code.data());
    restored->quantize_data(iter->data(), restored_code.data());
    EXPECT_EQ(code, restored_code);

    std::vector<float> lut(quantizer->quantized_query_vector_length() /
                           sizeof(float));
    quantizer->quantize_query(iter->data(), lut.data());
    EXPECT_TRUE(std::isfinite(
        quantizer->calc_distance_dp_query(code.data(), lut.data())));
    EXPECT_NE(0, restored->deserialize(blob.data(), blob.size() - 1));
  }
}

// Legacy indexes hand their codebook over through import_codebook(), so the
// in-memory layout it expects stays pinned down: [chunk][cluster][chunk_dim].
TEST(PqInt8Quantizer, ImportCodebook) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 500;
  const size_t SUB_DIM = DIM / NSQ;
  const size_t CLUSTER_NUM = 256;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Read the trained codebook back through dequantize(): a code with the same
  // cluster in every chunk decodes to that cluster's centroid of each chunk.
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::vector<float> codebook(NSQ * CLUSTER_NUM * SUB_DIM, 0.0f);
  for (size_t c = 0; c < CLUSTER_NUM; ++c) {
    std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length(),
                              static_cast<uint8_t>(c));
    std::string decoded;
    ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
    ASSERT_EQ(decoded.size(), DIM * sizeof(float));
    const float *centroids = reinterpret_cast<const float *>(decoded.data());
    for (size_t m = 0; m < NSQ; ++m) {
      std::memcpy(&codebook[(m * CLUSTER_NUM + c) * SUB_DIM],
                  centroids + m * SUB_DIM, SUB_DIM * sizeof(float));
    }
  }

  auto q2 = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q2);
  ASSERT_EQ(
      0, q2->import_codebook(codebook.data(), codebook.size() * sizeof(float)));

  auto iter = holder->create_iterator();
  iter->is_valid();
  std::vector<uint8_t> code1(quantizer->quantized_datapoint_vector_length());
  std::vector<uint8_t> code2(q2->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code1.data());
  q2->quantize_data(iter->data(), code2.data());

  for (size_t m = 0; m < NSQ; ++m) {
    EXPECT_EQ(code1[m], code2[m]) << "m=" << m;
  }

  size_t lut_len = quantizer->quantized_query_vector_length();
  std::vector<float> lut1(lut_len / sizeof(float));
  std::vector<float> lut2(lut_len / sizeof(float));
  quantizer->quantize_query(iter->data(), lut1.data());
  q2->quantize_query(iter->data(), lut2.data());

  float adc1 = quantizer->calc_distance_dp_query(code1.data(), lut1.data());
  float adc2 = q2->calc_distance_dp_query(code2.data(), lut2.data());
  EXPECT_NEAR(adc1, adc2, 1e-5f);
}

TEST(PqInt8Quantizer, ImportCodebookRejectsWrongSize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;

  // Without init() the geometry is unknown, so there is nothing to import into.
  auto uninitialized = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  ASSERT_TRUE(uninitialized);
  std::vector<float> codebook(NSQ * 256 * (DIM / NSQ), 0.0f);
  EXPECT_EQ(zvec::turbo::kErrUnsupported,
            uninitialized->import_codebook(codebook.data(),
                                           codebook.size() * sizeof(float)));

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);
  EXPECT_EQ(zvec::turbo::kErrUnsupported,
            quantizer->import_codebook(nullptr, 0));
  EXPECT_EQ(zvec::turbo::kErrUnsupported,
            quantizer->import_codebook(codebook.data(),
                                       codebook.size() * sizeof(float) - 4));
}

TEST(PqInt8Quantizer, DeserializeRejectsForeignDataType) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 500;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  std::string blob;
  ASSERT_EQ(0, quantizer->serialize(&blob));

  // Sanity: the serialized header must advertise kInt8 codes.
  zvec::turbo::QuantizerSerHeader hdr;
  ASSERT_GE(blob.size(), sizeof(hdr));
  std::memcpy(&hdr, blob.data(), sizeof(hdr));
  EXPECT_EQ(static_cast<uint16_t>(DataType::kInt8), hdr.data_type);

  // Simulate a foreign blob by flipping the code data type to a non-zero,
  // non-int8 value.
  hdr.data_type = static_cast<uint16_t>(DataType::kFp16);
  std::memcpy(blob.data(), &hdr, sizeof(hdr));

  auto q2 = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q2);
  EXPECT_EQ(zvec::turbo::kErrUnsupported, q2->deserialize(blob));

  // Backward compat: data_type == 0 (blobs serialized before the field was
  // populated) must still be accepted and parsed as int8 codes.
  hdr.data_type = 0;
  std::memcpy(blob.data(), &hdr, sizeof(hdr));
  auto q3 = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q3);
  EXPECT_EQ(0, q3->deserialize(blob));
}

// ---------------------------------------------------------------------------
// SIMD Consistency Tests
// ---------------------------------------------------------------------------

namespace {

// Helper to generate random uint8 codes
void fill_random_codes(uint8_t *codes, size_t len, std::mt19937 &gen) {
  std::uniform_int_distribution<int> dist(0, 255);
  for (size_t i = 0; i < len; ++i) {
    codes[i] = static_cast<uint8_t>(dist(gen));
  }
}

// Helper to generate random LUT (ADC)
void fill_random_lut(float *lut, size_t num_chunk, std::mt19937 &gen) {
  constexpr size_t kNumCentroids = 256;
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (size_t m = 0; m < num_chunk; ++m) {
    for (size_t c = 0; c < kNumCentroids; ++c) {
      lut[m * kNumCentroids + c] = dist(gen);
    }
  }
}

// Helper to generate random dist_table (SDC)
void fill_random_sdc_table(float *table, size_t num_chunk, std::mt19937 &gen) {
  constexpr size_t kTablePerSub = 256 * 256;
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  for (size_t m = 0; m < num_chunk; ++m) {
    for (size_t i = 0; i < kTablePerSub; ++i) {
      table[m * kTablePerSub + i] = dist(gen);
    }
  }
}

// One ISA's PQ kernel triple. get_pq_kernels() only ever hands back the set
// dispatch picked for this host, so the tests below reach for every
// implementation directly: a kernel no host ever calls is a kernel whose bugs
// surface only in production.
struct KernelSet {
  zvec::turbo::CodebookAsymmetricDistanceFunc adc;
  zvec::turbo::CodebookSymmetricDistanceFunc sdc;
  zvec::turbo::CodebookBatchAsymmetricDistanceFunc batch;
};

constexpr size_t kInt8NumCentroids = 256;

// num_chunk sweep: 1 = minimum, 8 = AVX2 chunk, 16 = AVX512 chunk,
// 12 = AVX2 remainder, 17 = one past the AVX512 chunk.
constexpr size_t kChunkSweep[] = {1, 4, 8, 12, 16, 17};

// Every check seeds `out` with a value the kernel must overwrite, so a stub
// that silently returns without writing fails here instead of handing back
// whatever the caller's buffer held.
void check_adc(zvec::turbo::CodebookAsymmetricDistanceFunc fn, float tol,
               uint32_t seed) {
  std::mt19937 gen(seed);
  for (size_t num_sq : kChunkSweep) {
    std::vector<uint8_t> codes(num_sq);
    std::vector<float> lut(num_sq * kInt8NumCentroids);
    fill_random_codes(codes.data(), num_sq, gen);
    fill_random_lut(lut.data(), num_sq, gen);

    float expected = 0.0f;
    zvec::turbo::scalar::pq_adc_int8_distance(codes.data(), lut.data(), num_sq,
                                              &expected);
    float got = -1.0f;
    fn(codes.data(), lut.data(), num_sq, &got);
    EXPECT_NEAR(expected, got, tol) << "ADC mismatch for M=" << num_sq;
  }
}

void check_sdc(zvec::turbo::CodebookSymmetricDistanceFunc fn, float tol,
               uint32_t seed) {
  constexpr size_t kTablePerSub = kInt8NumCentroids * kInt8NumCentroids;
  std::mt19937 gen(seed);
  for (size_t num_sq : kChunkSweep) {
    std::vector<uint8_t> codes_a(num_sq);
    std::vector<uint8_t> codes_b(num_sq);
    std::vector<float> dist_table(num_sq * kTablePerSub);
    fill_random_codes(codes_a.data(), num_sq, gen);
    fill_random_codes(codes_b.data(), num_sq, gen);
    fill_random_sdc_table(dist_table.data(), num_sq, gen);

    float expected = 0.0f;
    zvec::turbo::scalar::pq_sdc_int8_distance(
        codes_a.data(), codes_b.data(), dist_table.data(), num_sq, &expected);
    float got = -1.0f;
    fn(codes_a.data(), codes_b.data(), dist_table.data(), num_sq, &got);
    EXPECT_NEAR(expected, got, tol) << "SDC mismatch for M=" << num_sq;
  }
}

// Batch ADC must agree with the scalar single-code reference candidate by
// candidate. The `num` sweep covers the 4-way unrolled main loop, its
// leftovers and the single-candidate path; because each unrolled lane owns its
// own LUT row, a hoisted/shared row pointer shows up as a mismatch on i >= 1.
void check_batch(zvec::turbo::CodebookBatchAsymmetricDistanceFunc fn, float tol,
                 uint32_t seed) {
  std::mt19937 gen(seed);
  for (size_t num_sq : kChunkSweep) {
    for (size_t num : {1, 3, 4, 7, 9}) {
      std::vector<std::vector<uint8_t>> codes(num,
                                              std::vector<uint8_t>(num_sq));
      std::vector<const void *> candidates(num);
      for (size_t i = 0; i < num; ++i) {
        fill_random_codes(codes[i].data(), num_sq, gen);
        candidates[i] = codes[i].data();
      }
      std::vector<float> lut(num_sq * kInt8NumCentroids);
      fill_random_lut(lut.data(), num_sq, gen);

      std::vector<float> expected(num, 0.0f);
      for (size_t i = 0; i < num; ++i) {
        zvec::turbo::scalar::pq_adc_int8_distance(codes[i].data(), lut.data(),
                                                  num_sq, &expected[i]);
      }

      std::vector<float> got(num, -1.0f);
      fn(candidates.data(), lut.data(), num, num_sq, got.data(), nullptr);
      for (size_t i = 0; i < num; ++i) {
        EXPECT_NEAR(expected[i], got[i], tol)
            << "batch ADC mismatch for M=" << num_sq << " num=" << num
            << " i=" << i;
      }
    }
  }
}

void check_kernel_set(const KernelSet &k, float tol, uint32_t seed) {
  ASSERT_TRUE(k.adc);
  ASSERT_TRUE(k.sdc);
  ASSERT_TRUE(k.batch);
  check_adc(k.adc, tol, seed);
  check_sdc(k.sdc, tol, seed + 1);
  check_batch(k.batch, tol, seed + 2);
}

}  // anonymous namespace

// The scalar single-code kernels are the reference, so only its batch path is
// a real assertion here.
TEST(PqInt8SimdConsistency, ScalarBatchMatchesSingle) {
  check_batch(zvec::turbo::scalar::pq_adc_int8_batch_distance, 1e-5f, 2024);
}

TEST(PqInt8SimdConsistency, Avx2MatchesScalar) {
  if (!zvec::ailego::internal::CpuFeatures::static_flags_.AVX2) {
    GTEST_SKIP() << "host CPU lacks AVX2";
  }
  const KernelSet k = {zvec::turbo::avx2::pq_adc_int8_distance_avx2,
                       zvec::turbo::avx2::pq_sdc_int8_distance_avx2,
                       zvec::turbo::avx2::pq_adc_int8_batch_distance_avx2};
  check_kernel_set(k, 1e-5f, 2100);
}

TEST(PqInt8SimdConsistency, Avx512MatchesScalar) {
  // Matches the dispatch condition in get_pq_kernels(): these kernels stay
  // within AVX512F and need no BW/VL extension.
  if (!zvec::ailego::internal::CpuFeatures::static_flags_.AVX512F) {
    GTEST_SKIP() << "host CPU lacks AVX512F";
  }
  const KernelSet k = {zvec::turbo::avx512::pq_adc_int8_distance_avx512,
                       zvec::turbo::avx512::pq_sdc_int8_distance_avx512,
                       zvec::turbo::avx512::pq_adc_int8_batch_distance_avx512};
  check_kernel_set(k, 1e-5f, 2200);
}

TEST(PqInt8SimdConsistency, NeonMatchesScalar) {
  if (!zvec::ailego::internal::CpuFeatures::static_flags_.NEON) {
    GTEST_SKIP() << "host CPU lacks NEON";
  }
  const KernelSet k = {zvec::turbo::neon::pq_adc_int8_distance_neon,
                       zvec::turbo::neon::pq_sdc_int8_distance_neon,
                       zvec::turbo::neon::pq_adc_int8_batch_distance_neon};
  // NEON accumulates via float32x4_t, a different rounding order than the
  // scalar sequential sum, so allow slightly more slack than x86.
  check_kernel_set(k, 1e-4f, 2300);
}

// Whatever dispatch picked must also be correct: this is the set the quantizer
// actually runs.
TEST(PqInt8SimdConsistency, DispatchedMatchesScalar) {
  auto kernels = zvec::turbo::get_pq_kernels(zvec::turbo::DataType::kInt8,
                                             zvec::turbo::QuantizeType::kPQ);
  const KernelSet k = {kernels.asymmetric_distance, kernels.symmetric_distance,
                       kernels.batch_asymmetric_distance};
  check_kernel_set(k, 1e-4f, 2400);
}

// ---------------------------------------------------------------------------
// Cosine Metric Tests
// ---------------------------------------------------------------------------

// Helper to create a PqInt8Quantizer with Cosine metric.
static std::shared_ptr<zvec::turbo::Quantizer> make_pq_cosine_quantizer(
    size_t dim, size_t num_chunk) {
  auto q = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!q) return nullptr;

  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("Cosine", 0, Params());

  Params params;
  params.set("num_chunk", static_cast<uint32_t>(num_chunk));
  if (q->init(meta, params) != 0) return nullptr;
  return q;
}

// Reference cosine distance: 1 - (a·b) / (||a|| * ||b||).
static float reference_cosine_distance(const float *a, const float *b,
                                       size_t dim) {
  float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    dot += a[i] * b[i];
    norm_a += a[i] * a[i];
    norm_b += b[i] * b[i];
  }
  float denom = std::sqrt(norm_a) * std::sqrt(norm_b);
  if (denom < 1e-12f) return 1.0f;
  return 1.0f - dot / denom;
}

// Helper: generate random vectors with varying norms (not unit length).
static std::shared_ptr<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>
make_cosine_holder(size_t count, size_t dim, uint32_t seed = 42) {
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> scale(0.5f, 5.0f);
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<float> vec(dim);
    float s = scale(gen);
    for (size_t j = 0; j < dim; ++j) vec[j] = dist(gen) * s;
    holder->emplace(i + 1, vec);
  }
  return holder;
}

// Verify that quantize_data stores the correct L2 norm after the PQ code.
TEST(PqInt8Quantizer, CosineNormStorage) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 500;

  auto quantizer = make_pq_cosine_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  // extra_meta_size should be sizeof(float) for Cosine.
  EXPECT_EQ(quantizer->quantized_datapoint_vector_length(),
            NSQ + sizeof(float));

  auto holder = make_cosine_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());

  for (size_t checked = 0; iter->is_valid() && checked < 10;
       iter->next(), ++checked) {
    const float *v = reinterpret_cast<const float *>(iter->data());

    // Compute expected norm.
    float expected_norm_sq = 0.0f;
    for (size_t j = 0; j < DIM; ++j) expected_norm_sq += v[j] * v[j];
    float expected_norm = std::sqrt(expected_norm_sq);

    quantizer->quantize_data(iter->data(), code.data());

    // Read stored norm from after the PQ code.
    float stored_norm = 0.0f;
    std::memcpy(&stored_norm, code.data() + NSQ, sizeof(float));

    EXPECT_NEAR(stored_norm, expected_norm, expected_norm * 1e-5f)
        << "Norm mismatch at vector " << checked;
  }
}

// Verify that dequantize reconstructs a vector with approximately correct
// direction (cosine similarity close to 1) and magnitude.
TEST(PqInt8Quantizer, CosineDequantize) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_cosine_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_cosine_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  size_t code_len = quantizer->quantized_datapoint_vector_length();

  float max_cos_dist = 0.0f;
  float max_norm_rel_error = 0.0f;

  for (size_t i = 0; iter->is_valid() && i < 50; iter->next(), ++i) {
    const float *v = reinterpret_cast<const float *>(iter->data());

    // Compute original norm.
    float orig_norm_sq = 0.0f;
    for (size_t j = 0; j < DIM; ++j) orig_norm_sq += v[j] * v[j];
    float orig_norm = std::sqrt(orig_norm_sq);

    // Encode.
    std::vector<uint8_t> code(code_len);
    quantizer->quantize_data(iter->data(), code.data());

    // Decode.
    IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
    std::string decoded;
    ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
    ASSERT_EQ(decoded.size(), DIM * sizeof(float));

    const float *recon = reinterpret_cast<const float *>(decoded.data());

    // Check cosine similarity between original and reconstructed.
    float cos_dist = reference_cosine_distance(v, recon, DIM);
    max_cos_dist = std::max(max_cos_dist, cos_dist);

    // Check norm of reconstructed vector ≈ original norm.
    float recon_norm_sq = 0.0f;
    for (size_t j = 0; j < DIM; ++j) recon_norm_sq += recon[j] * recon[j];
    float recon_norm = std::sqrt(recon_norm_sq);

    if (orig_norm > 1e-6f) {
      float rel_err = std::fabs(recon_norm - orig_norm) / orig_norm;
      max_norm_rel_error = std::max(max_norm_rel_error, rel_err);
    }
  }

  // PQ with 8 subs and 2000 training vectors: cosine distance should be
  // small (< 0.3 is generous; typically < 0.1).
  EXPECT_LT(max_cos_dist, 0.3f) << "max_cos_dist=" << max_cos_dist;

  // Reconstructed norm should closely match original.  PQ centroid
  // concatenation in normalized space is not exactly unit-length, so
  // the norm carries the centroid approximation error (~10-15% for
  // 8 subs with sub_dim=4 and 2000 training vectors).
  EXPECT_LT(max_norm_rel_error, 0.2f)
      << "max_norm_rel_error=" << max_norm_rel_error;
}

// Verify Cosine search distances via ADC are consistent with true cosine
// distance and fall in the expected range [0, 2].
TEST(PqInt8Quantizer, CosineAdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_cosine_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_cosine_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const float *v = reinterpret_cast<const float *>(iter->data());
    raw_vecs[i].assign(v, v + DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = raw_vecs[0].
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(raw_vecs[0].data(), lut.data());

  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_cosine_distance(raw_vecs[i].data(), raw_vecs[0].data(), DIM);

    // Cosine distance should be in [0, 2].
    EXPECT_GE(adc_dist, -0.01f) << "i=" << i;
    EXPECT_LE(adc_dist, 2.01f) << "i=" << i;

    // PQ approximation: should be roughly correlated (within 0.5).
    EXPECT_LT(std::fabs(adc_dist - true_dist), 0.5f)
        << "i=" << i << " adc=" << adc_dist << " true=" << true_dist;
  }
}

// Verify that dequantize for L2 metric (no norm storage) still works.
TEST(PqInt8Quantizer, L2Dequantize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  // L2 metric: no extra meta.
  EXPECT_EQ(quantizer->quantized_datapoint_vector_length(), NSQ);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  iter->is_valid();

  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code.data());

  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::string decoded;
  ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
  ASSERT_EQ(decoded.size(), DIM * sizeof(float));

  const float *recon = reinterpret_cast<const float *>(decoded.data());
  const float *orig = reinterpret_cast<const float *>(iter->data());

  // L2 PQ reconstruction should be a reasonable approximation.
  float recon_err = reference_sq_euclidean(orig, recon, DIM);
  float orig_norm = reference_sq_euclidean(orig, orig, DIM);
  // Relative reconstruction error should be bounded.
  if (orig_norm > 1e-6f) {
    EXPECT_LT(recon_err / orig_norm, 1.0f)
        << "recon_err=" << recon_err << " orig_norm=" << orig_norm;
  }
}

// ---------------------------------------------------------------------------
// InnerProduct Metric Tests
// ---------------------------------------------------------------------------

// Helper to create a PqInt8Quantizer with InnerProduct metric.
static std::shared_ptr<zvec::turbo::Quantizer> make_pq_ip_quantizer(
    size_t dim, size_t num_chunk) {
  auto q = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!q) return nullptr;

  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("InnerProduct", 0, Params());

  Params params;
  params.set("num_chunk", static_cast<uint32_t>(num_chunk));
  if (q->init(meta, params) != 0) return nullptr;
  return q;
}

// Reference inner-product distance: -dot(a, b).
static float reference_ip_distance(const float *a, const float *b, size_t dim) {
  float dot = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    dot += a[i] * b[i];
  }
  return -dot;
}

// Verify IP metric: no extra meta, ADC distances approximate true IP.
TEST(PqInt8Quantizer, InnerProductAdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_ip_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  // IP metric should NOT add extra meta (unlike Cosine).
  EXPECT_EQ(quantizer->quantized_datapoint_vector_length(), NSQ);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const float *v = reinterpret_cast<const float *>(iter->data());
    raw_vecs[i].assign(v, v + DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = raw_vecs[0].
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(raw_vecs[0].data(), lut.data());

  float max_abs_error = 0.0f;
  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_ip_distance(raw_vecs[i].data(), raw_vecs[0].data(), DIM);

    // IP distance can be positive or negative; relative error is
    // meaningless near zero crossings.  Use absolute error instead.
    float abs_err = std::fabs(adc_dist - true_dist);
    max_abs_error = std::max(max_abs_error, abs_err);
  }
  // PQ IP distance: absolute error should be bounded.
  // With 8 subs and dim=32, typical max abs error is a few units.
  EXPECT_LT(max_abs_error, static_cast<float>(DIM) * 0.5f)
      << "max_abs_error=" << max_abs_error;
}

// Verify IP dequantize works (same as L2: centroid concat, no norm rescale).
TEST(PqInt8Quantizer, InnerProductDequantize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_ip_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  EXPECT_EQ(quantizer->quantized_datapoint_vector_length(), NSQ);

  auto holder = make_random_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  iter->is_valid();

  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code.data());

  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::string decoded;
  ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
  ASSERT_EQ(decoded.size(), DIM * sizeof(float));

  const float *recon = reinterpret_cast<const float *>(decoded.data());
  const float *orig = reinterpret_cast<const float *>(iter->data());

  // IP PQ reconstruction: centroid concat, same as L2.
  float recon_err = reference_sq_euclidean(orig, recon, DIM);
  float orig_norm = reference_sq_euclidean(orig, orig, DIM);
  if (orig_norm > 1e-6f) {
    EXPECT_LT(recon_err / orig_norm, 1.0f)
        << "recon_err=" << recon_err << " orig_norm=" << orig_norm;
  }
}

// ---------------------------------------------------------------------------
// Zero-Mean Centering Tests
// ---------------------------------------------------------------------------

// Helper to create a PqInt8Quantizer with zero-mean centering enabled.
static std::shared_ptr<zvec::turbo::Quantizer> make_pq_zero_mean_quantizer(
    size_t dim, size_t num_chunk) {
  auto q = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!q) return nullptr;

  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());

  Params params;
  params.set("num_chunk", static_cast<uint32_t>(num_chunk));
  params.set("use_zero_mean", true);
  if (q->init(meta, params) != 0) return nullptr;
  return q;
}

// Helper: build a holder with random fp32 vectors that have a large offset
// (non-zero mean).  This simulates real-world data where centering helps.
static std::shared_ptr<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>
make_offset_holder(size_t count, size_t dim, float offset = 10.0f,
                   uint32_t seed = 42) {
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(dim);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) vec[j] = dist(gen) + offset;
    holder->emplace(i + 1, vec);
  }
  return holder;
}

// Verify basic functionality: train, encode, ADC distance with centering.
TEST(PqInt8Quantizer, ZeroMeanTrainAndEncode) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);
  EXPECT_TRUE(quantizer->require_train());

  // Use offset data to exercise the centering path meaningfully.
  auto holder = make_offset_holder(COUNT, DIM, 10.0f);
  ASSERT_EQ(0, quantizer->train(holder));

  // Quantize a few vectors and check code length.
  auto iter = holder->create_iterator();
  size_t checked = 0;
  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  for (; iter->is_valid() && checked < 10; iter->next(), ++checked) {
    quantizer->quantize_data(iter->data(), code.data());
    for (size_t m = 0; m < NSQ; ++m) {
      EXPECT_LE(code[m], 255u);
    }
  }
  EXPECT_EQ(10u, checked);
}

// Verify ADC distance accuracy with centering on offset data.
TEST(PqInt8Quantizer, ZeroMeanAdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  // Offset data: centering should improve PQ accuracy for high-offset vectors.
  auto holder = make_offset_holder(COUNT, DIM, 10.0f);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const float *v = reinterpret_cast<const float *>(iter->data());
    raw_vecs[i].assign(v, v + DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = raw_vecs[0].
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(raw_vecs[0].data(), lut.data());

  // ADC distances should approximate true L2 distances.
  float max_rel_error = 0.0f;
  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_sq_euclidean(raw_vecs[i].data(), raw_vecs[0].data(), DIM);
    if (true_dist > 1e-6f) {
      float rel = std::fabs(adc_dist - true_dist) / true_dist;
      max_rel_error = std::max(max_rel_error, rel);
    }
    EXPECT_GE(adc_dist, 0.0f) << "i=" << i;
  }
  EXPECT_LT(max_rel_error, 1.0f) << "max_rel_error=" << max_rel_error;
}

// Verify dequantize correctly adds centroid back.
TEST(PqInt8Quantizer, ZeroMeanDequantize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;
  const float OFFSET = 10.0f;

  auto quantizer = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_offset_holder(COUNT, DIM, OFFSET);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  iter->is_valid();

  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code.data());

  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::string decoded;
  ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
  ASSERT_EQ(decoded.size(), DIM * sizeof(float));

  const float *recon = reinterpret_cast<const float *>(decoded.data());
  const float *orig = reinterpret_cast<const float *>(iter->data());

  // Reconstructed vector should be near the original (which has ~10 offset).
  float recon_err = reference_sq_euclidean(orig, recon, DIM);
  float orig_norm = reference_sq_euclidean(orig, orig, DIM);
  if (orig_norm > 1e-6f) {
    EXPECT_LT(recon_err / orig_norm, 1.0f)
        << "recon_err=" << recon_err << " orig_norm=" << orig_norm;
  }

  // The reconstructed values should be around OFFSET (not near zero),
  // confirming that the centroid was added back.
  float recon_mean = 0.0f;
  for (size_t j = 0; j < DIM; ++j) recon_mean += recon[j];
  recon_mean /= DIM;
  EXPECT_GT(recon_mean, OFFSET * 0.5f)
      << "Reconstructed mean too low; centroid may not be added back";
}

// Verify serialize/deserialize preserves the zero-mean centroid.
TEST(PqInt8Quantizer, ZeroMeanSerializeDeserialize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 500;

  auto quantizer = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_offset_holder(COUNT, DIM, 5.0f);
  ASSERT_EQ(0, quantizer->train(holder));

  // Serialize.
  std::string blob;
  ASSERT_EQ(0, quantizer->serialize(&blob));
  EXPECT_GT(blob.size(), sizeof(zvec::turbo::QuantizerSerHeader));

  // Deserialize into a second quantizer (deserialize() requires init() first).
  auto q2 = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(q2);
  ASSERT_EQ(0, q2->deserialize(blob));

  // Encode the same vector with both and compare codes.
  auto iter = holder->create_iterator();
  iter->is_valid();
  std::vector<uint8_t> code1(quantizer->quantized_datapoint_vector_length());
  std::vector<uint8_t> code2(q2->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code1.data());
  q2->quantize_data(iter->data(), code2.data());

  for (size_t m = 0; m < NSQ; ++m) {
    EXPECT_EQ(code1[m], code2[m]) << "m=" << m;
  }

  // ADC distances should also match.
  size_t lut_len = quantizer->quantized_query_vector_length();
  std::vector<float> lut1(lut_len / sizeof(float));
  std::vector<float> lut2(lut_len / sizeof(float));
  quantizer->quantize_query(iter->data(), lut1.data());
  q2->quantize_query(iter->data(), lut2.data());

  float adc1 = quantizer->calc_distance_dp_query(code1.data(), lut1.data());
  float adc2 = q2->calc_distance_dp_query(code2.data(), lut2.data());
  EXPECT_NEAR(adc1, adc2, 1e-6f);

  // Dequantize from q2 should also produce vectors in the offset range.
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  std::string decoded;
  ASSERT_EQ(0, q2->dequantize(code2.data(), qmeta, &decoded));
  const float *recon = reinterpret_cast<const float *>(decoded.data());
  float recon_mean = 0.0f;
  for (size_t j = 0; j < DIM; ++j) recon_mean += recon[j];
  recon_mean /= DIM;
  EXPECT_GT(recon_mean, 2.5f)
      << "Deserialized quantizer centroid not restored properly";
}

// Verify that centering does not significantly degrade PQ accuracy.
// Centering benefits data with skewed distributions or high-mean non-uniform
// spread; for uniform+offset data, the error should remain comparable.
TEST(PqInt8Quantizer, ZeroMeanAccuracyComparable) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;
  const float OFFSET = 50.0f;

  // Train without centering.
  auto q_no_center = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q_no_center);
  auto holder = make_offset_holder(COUNT, DIM, OFFSET);
  ASSERT_EQ(0, q_no_center->train(holder));

  // Train with centering.
  auto q_center = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(q_center);
  ASSERT_EQ(0, q_center->train(holder));

  // Compute average reconstruction error for both.
  auto iter = holder->create_iterator();
  float err_no_center_sum = 0.0f;
  float err_center_sum = 0.0f;
  size_t checked = 0;

  size_t code_len_no = q_no_center->quantized_datapoint_vector_length();
  size_t code_len_yes = q_center->quantized_datapoint_vector_length();
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);

  for (; iter->is_valid() && checked < 100; iter->next(), ++checked) {
    const float *orig = reinterpret_cast<const float *>(iter->data());

    // Without centering.
    std::vector<uint8_t> code1(code_len_no);
    q_no_center->quantize_data(iter->data(), code1.data());
    std::string decoded1;
    q_no_center->dequantize(code1.data(), qmeta, &decoded1);
    err_no_center_sum += reference_sq_euclidean(
        orig, reinterpret_cast<const float *>(decoded1.data()), DIM);

    // With centering.
    std::vector<uint8_t> code2(code_len_yes);
    q_center->quantize_data(iter->data(), code2.data());
    std::string decoded2;
    q_center->dequantize(code2.data(), qmeta, &decoded2);
    err_center_sum += reference_sq_euclidean(
        orig, reinterpret_cast<const float *>(decoded2.data()), DIM);
  }

  float avg_err_no_center = err_no_center_sum / checked;
  float avg_err_center = err_center_sum / checked;

  // Centering should not degrade accuracy by more than 2x.
  EXPECT_LT(avg_err_center, avg_err_no_center * 2.0f)
      << "Centering degraded accuracy too much: center_err=" << avg_err_center
      << " no_center_err=" << avg_err_no_center;
}

// Zero-mean centering is incompatible with the precomputed residual protocol:
// build_centroid_distance_table() would subtract the mean from the coarse
// centroid (term2) while quantize_precomputed_query() subtracts it from the
// query (term3), so the two cancel on merge and the scan ranks against
// ||q - c_i - c_m[j]||^2 instead of ||q - c_i - mean - c_m[j]||^2.  The gap
// includes 2<c_m[j], mean>, which depends on the code, so it reorders results
// inside a single list.  Both halves must refuse so a caller cannot pick up
// one of them alone.
TEST(PqInt8Quantizer, PrecomputeZeroMeanGates) {
  const size_t DIM = 16;
  const size_t NSQ = 4;

  auto zm = make_pq_zero_mean_quantizer(DIM, NSQ);
  ASSERT_TRUE(zm);
  ASSERT_EQ(0, zm->train(make_offset_holder(500, DIM, 5.0f)));
  auto zm_pq = std::dynamic_pointer_cast<zvec::turbo::PqInt8Quantizer>(zm);
  ASSERT_TRUE(zm_pq);

  std::vector<float> centroid(DIM, 0.0f);
  std::vector<float> query(DIM, 5.0f);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, DIM);
  IndexQueryMeta ometa;
  std::string table;
  std::string qtable;
  EXPECT_NE(0,
            zm_pq->build_centroid_distance_table(centroid.data(), 1, &table));
  EXPECT_NE(0, zm_pq->quantize_precomputed_query(query.data(), qmeta, &qtable,
                                                 &ometa));

  // Guard against a vacuous test: the very same calls succeed once centering
  // is off, so the refusal above is attributable to use_zero_mean and not to
  // the arguments.
  auto plain = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(plain);
  ASSERT_EQ(0, plain->train(make_offset_holder(500, DIM, 5.0f)));
  auto plain_pq =
      std::dynamic_pointer_cast<zvec::turbo::PqInt8Quantizer>(plain);
  ASSERT_TRUE(plain_pq);
  EXPECT_EQ(
      0, plain_pq->build_centroid_distance_table(centroid.data(), 1, &table));
  EXPECT_EQ(0, plain_pq->quantize_precomputed_query(query.data(), qmeta,
                                                    &qtable, &ometa));
}

// ---------------------------------------------------------------------------
// FP16 Input Tests
// ---------------------------------------------------------------------------

#include <zvec/ailego/utility/float_helper.h>

// Helper to create a PqInt8Quantizer with FP16 input type.
static std::shared_ptr<zvec::turbo::Quantizer> make_pq_fp16_quantizer(
    size_t dim, size_t num_chunk, const char *metric = "SquaredEuclidean") {
  auto q = IndexFactory::CreateQuantizer("PqInt8Quantizer");
  if (!q) return nullptr;

  IndexMeta meta;
  meta.set_meta(IndexMeta::DataType::DT_FP16, dim);
  meta.set_metric(metric, 0, Params());

  Params params;
  params.set("num_chunk", static_cast<uint32_t>(num_chunk));
  if (q->init(meta, params) != 0) return nullptr;
  return q;
}

// Helper: build a holder with random fp16 vectors (via Float16).
static std::shared_ptr<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>
make_random_fp16_holder(size_t count, size_t dim, uint32_t seed = 42) {
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>(dim);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<ailego::Float16> vec(dim);
    for (size_t j = 0; j < dim; ++j) vec[j] = ailego::Float16(dist(gen));
    holder->emplace(i + 1, vec);
  }
  return holder;
}

// Convert a Float16 vector to fp32 for reference distance computation.
static std::vector<float> fp16_to_fp32(const ailego::Float16 *v, size_t dim) {
  std::vector<float> out(dim);
  for (size_t i = 0; i < dim; ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

// Verify FP16 init succeeds and output meta is correct.
TEST(PqInt8Fp16, InitAndOutputMeta) {
  auto q = make_pq_fp16_quantizer(16, 4);
  ASSERT_TRUE(q);

  // input_data_type should be kFp16.
  EXPECT_EQ(q->input_data_type(), DataType::kFp16);

  // Output meta: data_type = DT_INT8, dimension = num_chunk.
  const auto &meta = q->meta();
  EXPECT_EQ(meta.data_type(), IndexMeta::DataType::DT_INT8);
  EXPECT_EQ(meta.dimension(), 4u);
  // L2 metric: no extra meta.
  EXPECT_EQ(meta.extra_meta_size(), 0u);
  EXPECT_EQ(meta.element_size(), 4u);

  // Cosine FP16: extra meta for norm storage.
  auto q_cos = make_pq_fp16_quantizer(32, 8, "Cosine");
  ASSERT_TRUE(q_cos);
  EXPECT_EQ(q_cos->meta().extra_meta_size(), sizeof(float));
  EXPECT_EQ(q_cos->meta().element_size(), 8u + sizeof(float));
}

// Verify basic train + encode with FP16 input.
TEST(PqInt8Fp16, TrainAndEncode) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);
  EXPECT_TRUE(quantizer->require_train());

  auto holder = make_random_fp16_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  size_t checked = 0;
  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  for (; iter->is_valid() && checked < 10; iter->next(), ++checked) {
    quantizer->quantize_data(iter->data(), code.data());
    for (size_t m = 0; m < NSQ; ++m) {
      EXPECT_LE(code[m], 255u);
    }
  }
  EXPECT_EQ(10u, checked);
}

// Verify ADC distances with FP16 input are reasonable.
TEST(PqInt8Fp16, AdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_fp16_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors (as fp32 for reference) and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const ailego::Float16 *v =
        reinterpret_cast<const ailego::Float16 *>(iter->data());
    raw_vecs[i] = fp16_to_fp32(v, DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = first vector (must use FP16 data from holder).
  auto iter2 = holder->create_iterator();
  iter2->is_valid();
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(iter2->data(), lut.data());

  float max_rel_error = 0.0f;
  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_sq_euclidean(raw_vecs[i].data(), raw_vecs[0].data(), DIM);
    if (true_dist > 1e-6f) {
      float rel = std::fabs(adc_dist - true_dist) / true_dist;
      max_rel_error = std::max(max_rel_error, rel);
    }
    EXPECT_GE(adc_dist, 0.0f) << "i=" << i;
  }
  // FP16 has lower precision than FP32, so allow slightly larger error.
  EXPECT_LT(max_rel_error, 1.5f) << "max_rel_error=" << max_rel_error;
}

// Verify dequantize from FP16 PQ produces reasonable fp32 reconstruction.
TEST(PqInt8Fp16, Dequantize) {
  const size_t DIM = 16;
  const size_t NSQ = 4;
  const size_t COUNT = 1000;

  auto quantizer = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_fp16_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  auto iter = holder->create_iterator();
  iter->is_valid();

  const ailego::Float16 *orig_fp16 =
      reinterpret_cast<const ailego::Float16 *>(iter->data());
  std::vector<float> orig_fp32 = fp16_to_fp32(orig_fp16, DIM);

  std::vector<uint8_t> code(quantizer->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code.data());

  // Dequantize always outputs fp32.
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP16, DIM);
  std::string decoded;
  ASSERT_EQ(0, quantizer->dequantize(code.data(), qmeta, &decoded));
  ASSERT_EQ(decoded.size(), DIM * sizeof(float));

  const float *recon = reinterpret_cast<const float *>(decoded.data());
  float recon_err = reference_sq_euclidean(orig_fp32.data(), recon, DIM);
  float orig_norm =
      reference_sq_euclidean(orig_fp32.data(), orig_fp32.data(), DIM);
  if (orig_norm > 1e-6f) {
    EXPECT_LT(recon_err / orig_norm, 1.0f)
        << "recon_err=" << recon_err << " orig_norm=" << orig_norm;
  }
}

// Verify serialize/deserialize round-trip preserves FP16 PQ codes.
TEST(PqInt8Fp16, SerializeDeserialize) {
  const size_t DIM = 65;
  const size_t NSQ = 8;
  const size_t COUNT = 500;

  auto quantizer = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(quantizer);

  auto holder = make_random_fp16_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Serialize.
  std::string blob;
  ASSERT_EQ(0, quantizer->serialize(&blob));
  EXPECT_GT(blob.size(), sizeof(zvec::turbo::QuantizerSerHeader));

  // Deserialize into a second quantizer (deserialize() requires init() first).
  auto q2 = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(q2);
  ASSERT_EQ(0, q2->deserialize(blob));

  // Verify deserialized quantizer reports FP16 input type.
  EXPECT_EQ(q2->input_data_type(), DataType::kFp16);

  // Encode the same vector with both and compare codes.
  auto iter = holder->create_iterator();
  iter->is_valid();
  std::vector<uint8_t> code1(quantizer->quantized_datapoint_vector_length());
  std::vector<uint8_t> code2(q2->quantized_datapoint_vector_length());
  quantizer->quantize_data(iter->data(), code1.data());
  q2->quantize_data(iter->data(), code2.data());

  for (size_t m = 0; m < NSQ; ++m) {
    EXPECT_EQ(code1[m], code2[m]) << "m=" << m;
  }

  // ADC distances should also match (same codebook → same LUT → same ADC).
  size_t lut_len = quantizer->quantized_query_vector_length();
  std::vector<float> lut1(lut_len / sizeof(float));
  std::vector<float> lut2(lut_len / sizeof(float));
  quantizer->quantize_query(iter->data(), lut1.data());
  q2->quantize_query(iter->data(), lut2.data());

  float adc1 = quantizer->calc_distance_dp_query(code1.data(), lut1.data());
  float adc2 = q2->calc_distance_dp_query(code2.data(), lut2.data());
  EXPECT_NEAR(adc1, adc2, 1e-6f);
}

// Helper: build a holder with random fp16 vectors with varying norms (Cosine).
static std::shared_ptr<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>
make_cosine_fp16_holder(size_t count, size_t dim, uint32_t seed = 42) {
  auto holder =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP16>>(dim);
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> scale(0.5f, 5.0f);
  for (size_t i = 0; i < count; ++i) {
    NumericalVector<ailego::Float16> vec(dim);
    float s = scale(gen);
    for (size_t j = 0; j < dim; ++j) vec[j] = ailego::Float16(dist(gen) * s);
    holder->emplace(i + 1, vec);
  }
  return holder;
}

// Verify FP16 with Cosine metric: train, encode, ADC distance range.
TEST(PqInt8Fp16, CosineAdcDistance) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  auto quantizer = make_pq_fp16_quantizer(DIM, NSQ, "Cosine");
  ASSERT_TRUE(quantizer);

  // Cosine FP16: extra meta = sizeof(float).
  EXPECT_EQ(quantizer->quantized_datapoint_vector_length(),
            NSQ + sizeof(float));

  auto holder = make_cosine_fp16_holder(COUNT, DIM);
  ASSERT_EQ(0, quantizer->train(holder));

  // Collect raw vectors (as fp32) and PQ codes.
  std::vector<std::vector<float>> raw_vecs(COUNT);
  std::vector<std::vector<uint8_t>> pq_codes(COUNT);
  size_t code_len = quantizer->quantized_datapoint_vector_length();
  size_t lut_len = quantizer->quantized_query_vector_length();

  auto iter = holder->create_iterator();
  for (size_t i = 0; iter->is_valid(); iter->next(), ++i) {
    const ailego::Float16 *v =
        reinterpret_cast<const ailego::Float16 *>(iter->data());
    raw_vecs[i] = fp16_to_fp32(v, DIM);
    pq_codes[i].resize(code_len);
    quantizer->quantize_data(iter->data(), pq_codes[i].data());
  }

  // Build LUT for query = first vector (must use FP16 data from holder).
  auto iter2 = holder->create_iterator();
  iter2->is_valid();
  std::vector<float> lut(lut_len / sizeof(float));
  quantizer->quantize_query(iter2->data(), lut.data());

  for (size_t i = 1; i < COUNT; ++i) {
    float adc_dist =
        quantizer->calc_distance_dp_query(pq_codes[i].data(), lut.data());
    float true_dist =
        reference_cosine_distance(raw_vecs[i].data(), raw_vecs[0].data(), DIM);

    // Cosine ADC distance should be in [0, 2] (with some tolerance).
    EXPECT_GE(adc_dist, -0.05f) << "i=" << i;
    EXPECT_LE(adc_dist, 2.05f) << "i=" << i;

    // PQ approximation: should be roughly correlated.
    EXPECT_LT(std::fabs(adc_dist - true_dist), 0.5f)
        << "i=" << i << " adc=" << adc_dist << " true=" << true_dist;
  }
}

// Verify FP16 PQ produces ADC distance rankings consistent with FP32 PQ.
// Both quantizers train independent codebooks, so raw codes differ, but the
// relative distance ordering should be largely preserved on the same data.
TEST(PqInt8Fp16, ConsistencyWithFp32) {
  const size_t DIM = 32;
  const size_t NSQ = 8;
  const size_t COUNT = 2000;

  // Train FP32 quantizer.
  auto q_fp32 = make_pq_quantizer(DIM, NSQ);
  ASSERT_TRUE(q_fp32);
  auto holder_fp32 = make_random_holder(COUNT, DIM, 123);
  ASSERT_EQ(0, q_fp32->train(holder_fp32));

  // Build FP16 quantizer with same seed data.
  auto q_fp16 = make_pq_fp16_quantizer(DIM, NSQ);
  ASSERT_TRUE(q_fp16);
  auto holder_fp16 = make_random_fp16_holder(COUNT, DIM, 123);
  ASSERT_EQ(0, q_fp16->train(holder_fp16));

  // Build LUTs for the first vector in each holder.
  size_t lut_len = q_fp32->quantized_query_vector_length();
  std::vector<float> lut_fp32(lut_len / sizeof(float));
  std::vector<float> lut_fp16(lut_len / sizeof(float));

  auto iter32 = holder_fp32->create_iterator();
  auto iter16 = holder_fp16->create_iterator();
  iter32->is_valid();
  iter16->is_valid();
  q_fp32->quantize_query(iter32->data(), lut_fp32.data());
  q_fp16->quantize_query(iter16->data(), lut_fp16.data());

  // Encode next 200 vectors and collect ADC distances.
  size_t code_len = q_fp32->quantized_datapoint_vector_length();
  std::vector<uint8_t> code32(code_len), code16(code_len);

  std::vector<float> adc32_vec, adc16_vec;
  iter32->next();
  iter16->next();
  for (size_t i = 1; i < 201 && iter32->is_valid() && iter16->is_valid();
       iter32->next(), iter16->next(), ++i) {
    q_fp32->quantize_data(iter32->data(), code32.data());
    q_fp16->quantize_data(iter16->data(), code16.data());
    adc32_vec.push_back(
        q_fp32->calc_distance_dp_query(code32.data(), lut_fp32.data()));
    adc16_vec.push_back(
        q_fp16->calc_distance_dp_query(code16.data(), lut_fp16.data()));
  }

  // Compute Spearman rank correlation between FP32 and FP16 ADC distances.
  size_t n = adc32_vec.size();
  ASSERT_GT(n, 10u);

  // Count concordant vs discordant pairs (Kendall tau).
  size_t concordant = 0, discordant = 0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      bool same_order =
          (adc32_vec[i] < adc32_vec[j]) == (adc16_vec[i] < adc16_vec[j]);
      if (same_order)
        ++concordant;
      else
        ++discordant;
    }
  }
  double tau = static_cast<double>(concordant - discordant) /
               static_cast<double>(concordant + discordant);

  // Kendall tau > 0.5 means strong rank correlation (generous threshold;
  // FP16 precision loss and different codebooks cause some reordering).
  EXPECT_GT(tau, 0.5) << "Kendall tau=" << tau;
}

// Keep the previous seeded sampling result byte-for-byte while avoiding an
// all-input vector copy. The reference deliberately shuffles the full input.
TEST(PqInt8Quantizer, StreamingSamplePreservesLegacyOrder) {
  constexpr size_t kCount = 65573, kLimit = 65536, kDim = 2;
  std::vector<float> shuffled(kCount * kDim);
  auto input =
      std::make_shared<MultiPassIndexHolder<IndexMeta::DataType::DT_FP32>>(
          kDim);
  std::mt19937 data_rng(123);
  for (size_t i = 0; i < kCount; ++i) {
    NumericalVector<float> row(kDim);
    for (size_t d = 0; d < kDim; ++d) {
      row[d] = static_cast<float>(data_rng() >> 8) / 16777216.0f;
      shuffled[i * kDim + d] = row[d];
    }
    ASSERT_TRUE(input->emplace(i, std::move(row)));
  }
  std::mt19937 rng(42);
  for (size_t i = 0; i < kLimit; ++i) {
    std::uniform_int_distribution<size_t> distribution(i, kCount - 1);
    size_t j = distribution(rng);
    for (size_t d = 0; d < kDim; ++d) {
      std::swap(shuffled[i * kDim + d], shuffled[j * kDim + d]);
    }
  }
  std::vector<uint8_t> actual;
  ASSERT_TRUE(turbo::CollectPqTrainingSamples(input, kLimit,
                                              kDim * sizeof(float), &actual));
  ASSERT_EQ(kLimit * kDim * sizeof(float), actual.size());
  EXPECT_EQ(0, std::memcmp(shuffled.data(), actual.data(), actual.size()));
  // Below the limit every vector stays in input order.
  ASSERT_TRUE(turbo::CollectPqTrainingSamples(input, kCount + 1,
                                              kDim * sizeof(float), &actual));
  auto iter = input->create_iterator();
  for (size_t i = 0; i < kCount; ++i, iter->next()) {
    EXPECT_EQ(
        0, std::memcmp(iter->data(), actual.data() + i * kDim * sizeof(float),
                       kDim * sizeof(float)));
  }
}

TEST(PqInt8Quantizer, SkippingSdcPrecomputePreservesEncodingAndDistances) {
  constexpr size_t kDim = 17, kChunks = 4, kCount = 512;
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct", "Cosine"}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(metric);
      IndexMeta meta(type, kDim);
      meta.set_metric(metric, 0, Params());
      Params params;
      params.set("num_chunk", static_cast<uint32_t>(kChunks));
      params.set("thread_count", uint32_t{1});
      auto cached = std::make_shared<turbo::PqInt8Quantizer>();
      auto direct = std::make_shared<turbo::PqInt8Quantizer>();
      ASSERT_EQ(0, cached->init(meta, params));
      params.set("precompute_sdc", false);
      ASSERT_EQ(0, direct->init(meta, params));
      IndexHolder::Pointer holder;
      if (type == IndexMeta::DT_FP32) {
        holder = make_random_holder(kCount, kDim);
      } else {
        holder = make_random_fp16_holder(kCount, kDim);
      }
      ASSERT_EQ(0, cached->train(holder));
      ASSERT_EQ(0, direct->train(holder));
      std::string cached_meta, direct_meta;
      ASSERT_EQ(0, cached->serialize(&cached_meta));
      ASSERT_EQ(0, direct->serialize(&direct_meta));
      auto iter = holder->create_iterator();
      std::vector<uint8_t> trained_code(
          direct->quantized_datapoint_vector_length());
      direct->quantize_data(iter->data(), trained_code.data());
      EXPECT_TRUE(std::isfinite(direct->calc_distance_dp_dp(
          trained_code.data(), trained_code.data())));
      // KMeans initialization is randomized. Compare both distance paths
      // using the same learned codebook, rather than independent trainings.
      ASSERT_EQ(0, direct->deserialize(cached_meta));
      ASSERT_EQ(0, direct->serialize(&direct_meta));
      EXPECT_EQ(cached_meta, direct_meta);

      auto restored = std::make_shared<turbo::PqInt8Quantizer>();
      ASSERT_EQ(0, restored->init(meta, params));
      ASSERT_EQ(0, restored->deserialize(direct_meta));
      std::vector<uint8_t> query(cached->quantized_datapoint_vector_length());
      cached->quantize_data(iter->data(), query.data());
      std::vector<uint8_t> lut(cached->quantized_query_vector_length());
      cached->quantize_query(iter->data(), lut.data());
      IndexQueryMeta qmeta(type, kDim);
      auto symmetric = direct->sym_distance(query.data(), qmeta);
      ASSERT_TRUE(symmetric.valid());
      for (size_t i = 0; i < 8; ++i, iter->next()) {
        std::vector<uint8_t> code(query.size()), actual(query.size());
        cached->quantize_data(iter->data(), code.data());
        direct->quantize_data(iter->data(), actual.data());
        EXPECT_EQ(code, actual);
        restored->quantize_data(iter->data(), actual.data());
        EXPECT_EQ(code, actual);
        const float expected =
            cached->calc_distance_dp_dp(query.data(), code.data());
        const float tolerance = 1e-3F * (1.0F + std::abs(expected));
        EXPECT_NEAR(expected,
                    direct->calc_distance_dp_dp(query.data(), code.data()),
                    tolerance);
        EXPECT_NEAR(expected, symmetric(code.data()), tolerance);
        EXPECT_NEAR(expected,
                    restored->calc_distance_dp_dp(query.data(), code.data()),
                    tolerance);
        EXPECT_FLOAT_EQ(
            cached->calc_distance_dp_query(code.data(), lut.data()),
            direct->calc_distance_dp_query(code.data(), lut.data()));
        EXPECT_FLOAT_EQ(
            cached->calc_distance_dp_query(code.data(), lut.data()),
            restored->calc_distance_dp_query(code.data(), lut.data()));
      }
    }
  }
}

TEST(PqInt8Quantizer, ReplacingCodebookInvalidatesSdcTable) {
  constexpr size_t kDim = 17, kChunks = 4;
  auto quantizer = std::make_shared<turbo::PqInt8Quantizer>();
  IndexMeta meta(IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  Params params;
  params.set("num_chunk", uint32_t{kChunks});
  params.set("thread_count", uint32_t{1});
  ASSERT_EQ(0, quantizer->init(meta, params));
  ASSERT_EQ(0, quantizer->train(make_random_holder(512, kDim)));
  std::vector<float> codebook(kDim * 256, 0.0F);
  ASSERT_EQ(0, quantizer->import_codebook(codebook.data(),
                                          codebook.size() * sizeof(float)));
  std::vector<uint8_t> a(kChunks, 0), b(kChunks, 255);
  EXPECT_FLOAT_EQ(0.0F, quantizer->calc_distance_dp_dp(a.data(), b.data()));
  auto distance = quantizer->sym_distance(
      a.data(), IndexQueryMeta(IndexMeta::DT_FP32, kDim));
  ASSERT_TRUE(distance.valid());
  EXPECT_FLOAT_EQ(0.0F, distance(b.data()));
  // Replace the imported book with a different, non-uniform one. The old
  // handle must keep the zero book alive independently of the quantizer.
  codebook.back() = 2.0f;
  ASSERT_EQ(0, quantizer->import_codebook(codebook.data(),
                                          codebook.size() * sizeof(float)));
  EXPECT_FLOAT_EQ(4.0f, quantizer->calc_distance_dp_dp(a.data(), b.data()));
  EXPECT_FLOAT_EQ(0.0f, distance(b.data()));
}

// Exercise build-time SDC and search-time ADC through DistanceImpl. Five
// chunks cover both SIMD and packed-code tails.
TEST(PqInt8Quantizer, SymmetricBatchAndRestoredAdc) {
  constexpr size_t dim = 20, chunks = 5, count = 17;
  for (const char *metric : {"SquaredEuclidean", "InnerProduct", "Cosine"}) {
    SCOPED_TRACE(metric);
    IndexMeta meta;
    meta.set_meta(IndexMeta::DataType::DT_FP32, dim);
    meta.set_metric(metric, 0, Params());
    Params params;
    params.set("num_chunk", static_cast<uint32_t>(chunks));
    auto original = IndexFactory::CreateQuantizer("PqInt8Quantizer");
    ASSERT_TRUE(original);
    ASSERT_EQ(0, original->init(meta, params));
    auto holder = make_random_holder(512, dim);
    ASSERT_EQ(0, original->train(holder));
    std::string blob;
    ASSERT_EQ(0, original->serialize(&blob));
    auto restored = IndexFactory::CreateQuantizer("PqInt8Quantizer");
    ASSERT_TRUE(restored);
    ASSERT_EQ(0, restored->init(meta, params));
    ASSERT_EQ(0, restored->deserialize(blob));

    std::vector<std::vector<uint8_t>> codes(
        count + 1,
        std::vector<uint8_t>(original->quantized_datapoint_vector_length()));
    auto iter = holder->create_iterator();
    for (size_t i = 0; i < codes.size(); ++i, iter->next()) {
      ASSERT_TRUE(iter->is_valid());
      original->quantize_data(iter->data(), codes[i].data());
    }
    std::vector<const void *> rows;
    for (size_t i = 1; i < codes.size(); ++i) rows.push_back(codes[i].data());
    IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
    {
      auto pq =
          std::dynamic_pointer_cast<zvec::turbo::PqInt8Quantizer>(original);
      ASSERT_TRUE(pq);
      auto distance = pq->sym_distance(codes[0].data(), qmeta);
      ASSERT_TRUE(distance.valid());
      if (ailego::internal::CpuFeatures::static_flags_.NEON) {
        ASSERT_TRUE(distance.batch_valid());
      }
      distance.batch(nullptr, 0, nullptr);
      for (size_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        std::vector<float> out(n + 2, -12345.0f);
        distance.batch(rows.data(), n, out.data() + 1);
        EXPECT_EQ(-12345.0f, out.front());
        EXPECT_EQ(-12345.0f, out.back());
        for (size_t i = 0; i < n; ++i) {
          const float expected =
              original->calc_distance_dp_dp(rows[i], codes[0].data());
          EXPECT_NEAR(expected, out[i + 1],
                      1e-5f * std::max(1.0f, std::fabs(expected)));
        }
      }
    }
    // Deserialization deliberately omits the build-only SDC table; its ADC
    // batch path should still agree with the original quantizer.
    auto query_iter = holder->create_iterator();
    ASSERT_TRUE(query_iter->is_valid());
    std::string lut(original->quantized_query_vector_length(), '\0');
    original->quantize_query(query_iter->data(), &lut[0]);
    auto original_adc = original->distance(lut.data(), qmeta);
    auto restored_adc = restored->distance(lut.data(), qmeta);
    ASSERT_TRUE(restored_adc.batch_valid());
    std::vector<float> out(count);
    restored_adc.batch(rows.data(), count, out.data());
    for (size_t i = 0; i < count; ++i)
      EXPECT_NEAR(original_adc(rows[i]), out[i], 1e-4f);
  }
}

// DiskANN's stored PQ codebook is L2 even when its final metric is cosine.
// Compare the optional ADC against decoded vectors with unequal lengths,
// including zero vectors, non-unit queries, uneven chunks and SIMD tails.
TEST(PqInt8Quantizer, DiskAnnCosineAdcMatchesReconstruction) {
  // Cross the inverse-norm helper's 256-code batch boundary twice.
  constexpr size_t dim = 17, chunks = 5, count = 531;
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    SCOPED_TRACE(type);
    IndexMeta meta(type, dim);
    meta.set_metric("SquaredEuclidean", 0, Params());
    Params params;
    params.set("num_chunk", uint32_t{chunks});
    auto q = std::make_shared<turbo::PqInt8Quantizer>();
    ASSERT_EQ(0, q->init(meta, params));
    std::vector<float> book(dim * 256);
    size_t offset = 0;
    for (size_t m = 0; m < chunks; ++m) {
      const size_t width = dim / chunks + (m < dim % chunks ? 1 : 0);
      for (size_t c = 0; c < 256; ++c)
        for (size_t d = 0; d < width; ++d)
          book[offset++] = c ? (int((c * 7 + d * 11 + m) % 23) - 11) *
                                   (0.03125f * (1 + c % 5))
                             : 0.0f;
    }
    std::vector<Float16> half_book(book.begin(), book.end());
    ASSERT_EQ(0, q->import_codebook(
                     type == IndexMeta::DT_FP32
                         ? static_cast<void *>(book.data())
                         : static_cast<void *>(half_book.data()),
                     dim * 256 * (type == IndexMeta::DT_FP32 ? 4 : 2)));
    std::string serialized;
    ASSERT_EQ(0, q->serialize(&serialized));
    auto restored = std::make_shared<turbo::PqInt8Quantizer>();
    ASSERT_EQ(0, restored->init(meta, params));
    ASSERT_EQ(0, restored->deserialize(serialized));
    std::vector<uint8_t> codes(count * chunks);
    std::vector<const void *> rows;
    for (size_t i = 0; i < count; ++i) {
      for (size_t m = 0; m < chunks; ++m)
        codes[i * chunks + m] = i ? (i * 19 + m * 7) % 256 : 0;
      rows.push_back(codes.data() + i * chunks);
    }
    for (float scale : {0.0f, 1.0f, 4.0f}) {
      std::vector<float> query(dim);
      for (size_t j = 0; j < dim; ++j) query[j] = (int(j % 7) - 3) * scale;
      std::vector<Float16> half_query(query.begin(), query.end());
      const void *input = type == IndexMeta::DT_FP32
                              ? static_cast<void *>(query.data())
                              : static_cast<void *>(half_query.data());
      std::vector<float> lut(2 * chunks * 256), actual(count),
          restored_actual(count);
      ASSERT_TRUE(q->quantize_cosine_query(input, lut.data()));
      q->cosine_distance_batch(rows.data(), lut.data(), count, actual.data());
      std::vector<float> inverse_norms(count), cached_norm_actual(count);
      ASSERT_TRUE(q->cosine_inverse_norms(codes.data(), count, chunks,
                                          inverse_norms.data()));
      ASSERT_TRUE(q->quantize_cosine_query(input, lut.data(), false));
      q->calc_distance_dp_query_batch(rows.data(), count, lut.data(),
                                      cached_norm_actual.data());
      for (size_t i = 0; i < count; ++i)
        EXPECT_NEAR(actual[i], 1 + cached_norm_actual[i] * inverse_norms[i],
                    2e-5f);
      ASSERT_TRUE(restored->quantize_cosine_query(input, lut.data()));
      restored->cosine_distance_batch(rows.data(), lut.data(), count,
                                      restored_actual.data());
      for (size_t i = 0; i < count; ++i) {
        std::string decoded;
        ASSERT_EQ(0,
                  q->dequantize(rows[i], IndexQueryMeta(type, dim), &decoded));
        double dot = 0, qnorm = 0, vnorm = 0;
        for (size_t j = 0; j < dim; ++j) {
          const float v = reinterpret_cast<const float *>(decoded.data())[j];
          dot += query[j] * v;
          qnorm += query[j] * query[j];
          vnorm += v * v;
        }
        const float expected =
            qnorm > 0 && vnorm > 0 ? 1 - dot / std::sqrt(qnorm * vnorm) : 1;
        EXPECT_NEAR(expected, actual[i], 2e-5f) << i;
        EXPECT_FLOAT_EQ(actual[i], restored_actual[i]);
      }
    }
  }
}

TEST(PqInt8Quantizer, DiskAnnCosineAdcRejectsUnsupportedPreprocessing) {
  std::vector<float> input(8, 1), output(2 * 2 * 256);
  std::array<uint8_t, 2> codes{};
  turbo::PqInt8Quantizer uninitialized;
  EXPECT_FALSE(
      uninitialized.quantize_cosine_query(input.data(), output.data()));
  EXPECT_FALSE(
      uninitialized.cosine_inverse_norms(codes.data(), 1, 2, output.data()));
  for (bool centered : {false, true}) {
    IndexMeta meta(IndexMeta::DT_FP32, 8);
    meta.set_metric("SquaredEuclidean", 0, Params());
    Params params;
    params.set("num_chunk", uint32_t{2});
    params.set("use_zero_mean", centered);
    if (!centered) params.set("rotate_type", "opq");
    turbo::PqInt8Quantizer q;
    ASSERT_EQ(0, q.init(meta, params));
    EXPECT_FALSE(q.quantize_cosine_query(input.data(), output.data()));
    EXPECT_FALSE(q.cosine_inverse_norms(codes.data(), 1, 2, output.data()));
  }
}
