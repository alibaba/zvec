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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include <turbo/quantizer/common/pq_training.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/ivf/ivf_builder.h"
#include "algorithm/ivf/ivf_dumper.h"
#include "algorithm/ivf/ivf_searcher.h"
#include "algorithm/ivf/ivf_streamer.h"
#include "interface/indexes/buffered_input.h"
#include "tests/ailego/buffer/pool_payload_budget.h"
#include "tests/lloyd_allocation_probe.h"
#include "tests/test_util.h"
#include "utility/pq_scratch.h"

namespace zvec::core_interface {
namespace {

constexpr uint32_t kDimension = 17;
constexpr uint32_t kCount = 37;
constexpr uint32_t kTopK = 7;
using TestCase = std::tuple<QuantizerType, MetricType>;

const char *MetricName(MetricType metric) {
  switch (metric) {
    case MetricType::kInnerProduct:
      return "InnerProduct";
    case MetricType::kCosine:
      return "Cosine";
    default:
      return "SquaredEuclidean";
  }
}

class IVFTurboIndexTest : public testing::TestWithParam<TestCase> {
 protected:
  void SetUp() override {
    const auto *info = testing::UnitTest::GetInstance()->current_test_info();
    path_ = std::string("ivf_turbo_interface_") + info->name() + ".index";
    std::replace(path_.begin(), path_.end(), '/', '_');
    test_util::RemoveTestFiles(path_);
    test_util::RemoveTestFiles(path_ + ".merged");
    core::IndexMeta meta;
    meta.set_meta(core::IndexMeta::DT_FP32, kDimension);
    meta.set_metric(MetricName(std::get<1>(GetParam())), 0, ailego::Params());
    quantizer_ = core::IndexFactory::CreateQuantizer(
        std::get<0>(GetParam()) == QuantizerType::kNone ? "Fp32Quantizer"
                                                        : "Int8Quantizer");
    ASSERT_NE(nullptr, quantizer_);
    ASSERT_EQ(0, quantizer_->init(meta, ailego::Params()));
    std::mt19937 random(8121);
    std::uniform_real_distribution<float> value(-3.0f, 2.0f);
    for (uint32_t i = 0; i < kCount; ++i) {
      vectors_.emplace_back(kDimension);
      for (auto &v : vectors_.back()) {
        v = value(random);
      }
    }
  }

  void TearDown() override {
    test_util::RemoveTestFiles(path_);
    test_util::RemoveTestFiles(path_ + ".merged");
  }

  IVFIndexParam::Pointer param(QuantizerType quantizer) const {
    return IVFIndexParamBuilder()
        .with_metric_type(std::get<1>(GetParam()))
        .with_data_type(DataType::DT_FP32)
        .with_dimension(kDimension)
        .with_n_list(4)
        .with_n_iters(4)
        .with_quantizer_param(QuantizerParam(quantizer))
        .build();
  }

  void populate(Index *index) const {
    for (uint32_t i = 0; i < kCount; ++i) {
      ASSERT_EQ(0, index->add(VectorData{DenseVector{vectors_[i].data()}}, i));
    }
    ASSERT_EQ(0, index->train());
    EXPECT_EQ(kCount, index->get_doc_count());
  }

  std::string decoded_vector(uint32_t id) const {
    core::IndexQueryMeta encoded_meta;
    std::string encoded;
    std::string decoded;
    EXPECT_EQ(0, quantizer_->quantize(
                     vectors_[id].data(),
                     core::IndexQueryMeta(core::IndexMeta::DT_FP32, kDimension),
                     &encoded, &encoded_meta));
    EXPECT_EQ(0,
              quantizer_->dequantize(encoded.data(), encoded_meta, &decoded));
    return decoded;
  }

  std::vector<float> expected_scores(
      const std::vector<std::vector<float>> &vectors,
      turbo::Quantizer::Pointer quantizer, const float *query) const {
    std::vector<float> distances;
    std::string code(quantizer->quantized_datapoint_vector_length(), '\0');
    for (const auto &row : vectors) {
      quantizer->quantize_data(row.data(), code.data());
      distances.push_back(
          quantizer->calc_distance_dp_query_unquantized(code.data(), query));
    }
    std::sort(distances.begin(), distances.end());
    if (std::get<1>(GetParam()) == MetricType::kInnerProduct) {
      for (auto &distance : distances) {
        distance = -distance;
      }
    }
    return distances;
  }

  std::vector<std::pair<uint64_t, float>> check_search_and_fetch(
      Index *index) const {
    const auto *query = vectors_[7].data();
    const auto expected = expected_scores(vectors_, quantizer_, query);
    auto params = IVFQueryParamBuilder()
                      .with_topk(kTopK)
                      .with_nprobe(4)
                      .with_fetch_vector(true)
                      .build();
    SearchResult result;
    EXPECT_EQ(0,
              index->search(VectorData{DenseVector{query}}, params, &result));
    EXPECT_EQ(kTopK, result.doc_list_.size());
    std::vector<std::pair<uint64_t, float>> rows;
    for (size_t i = 0; i < result.doc_list_.size(); ++i) {
      const auto &doc = result.doc_list_[i];
      EXPECT_LT(doc.key(), kCount);
      if (doc.key() >= kCount) {
        continue;
      }
      rows.emplace_back(doc.key(), doc.score());
      EXPECT_NEAR(expected[i], doc.score(),
                  1e-4f * std::max(1.0f, std::abs(expected[i])));
      const auto decoded = decoded_vector(static_cast<uint32_t>(doc.key()));
      const void *vector = result.reverted_vector_list_.empty()
                               ? doc.vector()
                               : result.reverted_vector_list_[i].data();
      EXPECT_NE(nullptr, vector);
      if (vector) {
        EXPECT_EQ(0, std::memcmp(decoded.data(), vector, decoded.size()));
      }
      VectorDataBuffer fetched;
      EXPECT_EQ(0, index->fetch(static_cast<uint32_t>(doc.key()), &fetched));
      EXPECT_EQ(decoded,
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    return rows;
  }

  std::string path_;
  turbo::Quantizer::Pointer quantizer_;
  std::vector<std::vector<float>> vectors_;
};

TEST_P(IVFTurboIndexTest, AddTrainSearchFetchAndReopenWithDefaultQuantizer) {
  auto index =
      IndexFactory::CreateAndInitIndex(*param(std::get<0>(GetParam())));
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  populate(index.get());
  auto before = check_search_and_fetch(index.get());
  ASSERT_EQ(0, index->close());
  index.reset();

  // The on-disk quantizer must override the default FP32 configuration.
  auto reopened =
      IndexFactory::CreateAndInitIndex(*param(QuantizerType::kNone));
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(0,
            reopened->open(path_, {StorageOptions::StorageType::kMMAP, false}));
  EXPECT_EQ(before, check_search_and_fetch(reopened.get()));
  ASSERT_EQ(0, reopened->close());
  ASSERT_EQ(0,
            reopened->open(path_, {StorageOptions::StorageType::kMMAP, false}));
  EXPECT_EQ(before, check_search_and_fetch(reopened.get()));
  ASSERT_EQ(0, reopened->close());
}

TEST_P(IVFTurboIndexTest, MergeDecodesSourceVectorsBeforeRebuilding) {
  auto source =
      IndexFactory::CreateAndInitIndex(*param(std::get<0>(GetParam())));
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(0, source->open(path_, {StorageOptions::StorageType::kMMAP, true}));
  populate(source.get());
  auto target = IndexFactory::CreateAndInitIndex(*param(QuantizerType::kNone));
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0, target->open(path_ + ".merged",
                            {StorageOptions::StorageType::kMMAP, true}));
  IndexFilter filter;
  filter.set([](uint64_t key) { return key == 7; });
  ASSERT_EQ(0, target->merge({source}, filter));
  EXPECT_EQ(kCount - 1, target->get_doc_count());

  std::vector<std::vector<float>> merged_vectors;
  for (uint32_t i = 0; i < kCount; ++i) {
    if (i != 7) {
      auto decoded = decoded_vector(i);
      merged_vectors.emplace_back(kDimension);
      std::memcpy(merged_vectors.back().data(), decoded.data(), decoded.size());
    }
  }
  auto fp32 = core::IndexFactory::CreateQuantizer("Fp32Quantizer");
  ASSERT_NE(nullptr, fp32);
  core::IndexMeta meta;
  meta.set_meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric(MetricName(std::get<1>(GetParam())), 0, ailego::Params());
  ASSERT_EQ(0, fp32->init(meta, ailego::Params()));
  auto expected = expected_scores(merged_vectors, fp32, vectors_[7].data());
  SearchResult result;
  ASSERT_EQ(0,
            target->search(
                VectorData{DenseVector{vectors_[7].data()}},
                IVFQueryParamBuilder().with_nprobe(4).with_topk(kTopK).build(),
                &result));
  ASSERT_EQ(kTopK, result.doc_list_.size());
  for (size_t i = 0; i < kTopK; ++i) {
    EXPECT_NEAR(expected[i], result.doc_list_[i].score(),
                1e-4f * std::max(1.0f, std::abs(expected[i])));
  }
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, target->close());
}

INSTANTIATE_TEST_SUITE_P(
    Fp32AndInt8, IVFTurboIndexTest,
    testing::Combine(
        testing::Values(QuantizerType::kNone, QuantizerType::kInt8),
        testing::Values(MetricType::kL2sq, MetricType::kInnerProduct,
                        MetricType::kCosine)));

void CheckLegacyFp32File(bool half_postings) {
  const std::string path = half_postings ? "ivf_legacy_half_postings.index"
                                         : "ivf_turbo_legacy_fp32.index";
  test_util::RemoveTestFiles(path);
  core::IndexMeta meta;
  meta.set_meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  if (half_postings) {
    // The legacy builder preserves this descriptor without writing Turbo codes.
    meta.set_quantizer("Fp32Quantizer", 0, ailego::Params());
    params.set(core::PARAM_IVF_BUILDER_QUANTIZER_CLASS, "HalfFloatConverter");
  }
  auto holder =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          kDimension);
  ailego::NumericalVector<float> vector(kDimension);
  for (uint32_t j = 0; j < kDimension; ++j) {
    vector[j] = 0.125f * j;
  }
  holder->emplace(29, vector);
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  ASSERT_EQ(0, builder.train(core::IndexThreads::Pointer(), holder));
  ASSERT_EQ(0, builder.build(core::IndexThreads::Pointer(), holder));
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_n_list(1)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, false}));
  SearchResult result;
  auto query = IVFQueryParamBuilder()
                   .with_topk(1)
                   .with_nprobe(1)
                   .with_fetch_vector(true)
                   .build();
  ASSERT_EQ(
      0, index->search(VectorData{DenseVector{vector.data()}}, query, &result));
  ASSERT_EQ(1U, result.doc_list_.size());
  EXPECT_EQ(29U, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0.0f, result.doc_list_[0].score());
  EXPECT_NE(nullptr, result.doc_list_[0].vector());
  EXPECT_TRUE(result.reverted_vector_list_.empty());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(29, &fetched));
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                        kDimension * sizeof(float)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());
  test_util::RemoveTestFiles(path);
}

TEST(IVFTurboCompatibility, ReopensLegacyFp32File) {
  CheckLegacyFp32File(false);
}

TEST(IVFTurboCompatibility, LegacyDescriptorDoesNotSelectTurboDecoding) {
  CheckLegacyFp32File(true);
}

TEST(IVFTurboCompatibility, RotatedInt8TrainsAndSearchesThroughCentroids) {
  constexpr uint32_t dim = 64;
  constexpr uint32_t count = 32;
  const std::string path = "ivf_legacy_rotated_int8.index";
  test_util::RemoveTestFiles(path);
  AILEGO_DEFER([&]() { test_util::RemoveTestFiles(path); });

  class CentroidSearchIndex : public IVFIndex {
   public:
    int init(const BaseIndexParam &param) {
      proxima_index_params_.set(core::PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD,
                                0u);
      return Index::init(param);
    }
  };

  const auto param =
      IVFIndexParamBuilder()
          .with_dimension(dim)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(1)
          .with_quantizer_param(QuantizerParam(QuantizerType::kInt8, true))
          .build();
  auto writer = std::make_shared<CentroidSearchIndex>();
  ASSERT_EQ(0, writer->init(*param));
  Index::Pointer index = writer;
  ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, true}));
  std::array<float, dim> row;
  for (uint32_t id = 0; id < count; ++id) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = id + j;
    ASSERT_EQ(0, index->add({DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, index->train());
  EXPECT_EQ(count, index->get_doc_count());
  ASSERT_EQ(0, index->close());

  auto reader = std::make_shared<CentroidSearchIndex>();
  ASSERT_EQ(0, reader->init(*param));
  index = reader;
  ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, false}));
  const auto query = IVFQueryParamBuilder().with_topk(1).with_nprobe(1).build();
  SearchResult result;
  ASSERT_EQ(0, index->search({DenseVector{row.data()}}, query, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  EXPECT_EQ(count - 1, result.doc_list_.front().key());
  EXPECT_TRUE(std::isfinite(result.doc_list_.front().score()));
  ASSERT_EQ(0, index->close());
}

// Force the old public pipeline to produce a genuine converter-based artifact.
class LegacyIVFIndexForTest : public IVFIndex {
 public:
  int init_legacy(const BaseIndexParam &param) {
    return init(param);
  }

 protected:
  int create_and_init_converter_reformer(const QuantizerParam &quantizer,
                                         const BaseIndexParam &param) override {
    return Index::create_and_init_converter_reformer(quantizer, param);
  }
};

TEST(IVFTurboCompatibility, ReopensLegacyInt8AndMergesWithTurbo) {
  constexpr uint32_t dim = 8;
  constexpr uint32_t count = 20;
  const std::string legacy_path = "ivf_turbo_legacy_int8.index";
  const std::string turbo_path = "ivf_turbo_mixed_source.index";
  const std::string target_path = "ivf_turbo_mixed_target.index";
  struct Cleanup {
    std::vector<std::string> paths;
    ~Cleanup() {
      for (const auto &path : paths) test_util::RemoveTestFiles(path);
    }
  } cleanup{{legacy_path, turbo_path, target_path}};
  for (const auto &path : cleanup.paths) test_util::RemoveTestFiles(path);
  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(dim)
                   .with_n_list(2)
                   .with_n_iters(4)
                   .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
                   .build();
  std::vector<std::vector<float>> vectors(count * 2, std::vector<float>(dim));
  for (uint32_t i = 0; i < count * 2; ++i) {
    for (uint32_t j = 0; j < dim; ++j) {
      vectors[i][j] = 0.13f * static_cast<float>((i * 17 + j * 7) % 31) - 1.0f;
    }
  }

  auto legacy_writer = std::make_shared<LegacyIVFIndexForTest>();
  ASSERT_EQ(0, legacy_writer->init_legacy(*param));
  Index::Pointer old_index = legacy_writer;
  ASSERT_EQ(0, old_index->open(legacy_path,
                               {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = 0; i < count; ++i) {
    ASSERT_EQ(0, old_index->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }
  ASSERT_EQ(0, old_index->train());
  VectorDataBuffer original_fetch;
  ASSERT_EQ(0, old_index->fetch(3, &original_fetch));
  ASSERT_EQ(0, old_index->close());
  old_index.reset();
  legacy_writer.reset();

  auto legacy = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, legacy);
  ASSERT_EQ(0, legacy->open(legacy_path,
                            {StorageOptions::StorageType::kMMAP, false}));
  VectorDataBuffer reopened_fetch;
  ASSERT_EQ(0, legacy->fetch(3, &reopened_fetch));
  EXPECT_EQ(std::get<DenseVectorBuffer>(original_fetch.vector_buffer).data,
            std::get<DenseVectorBuffer>(reopened_fetch.vector_buffer).data);
  SearchResult legacy_result;
  ASSERT_EQ(0, legacy->search(
                   VectorData{DenseVector{vectors[3].data()}},
                   IVFQueryParamBuilder().with_nprobe(2).with_topk(1).build(),
                   &legacy_result));
  ASSERT_EQ(1U, legacy_result.doc_list_.size());
  EXPECT_EQ(3U, legacy_result.doc_list_[0].key());

  auto turbo = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, turbo);
  ASSERT_EQ(
      0, turbo->open(turbo_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = count; i < count * 2; ++i) {
    ASSERT_EQ(0, turbo->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }
  ASSERT_EQ(0, turbo->train());

  const uint32_t removed_key = 5;
  std::vector<float> expected_distances;
  for (uint32_t i = 0; i < count * 2; ++i) {
    if (i == removed_key) continue;
    VectorDataBuffer fetched;
    ASSERT_EQ(0, (i < count ? legacy : turbo)->fetch(i, &fetched));
    const auto &bytes = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    ASSERT_EQ(dim * sizeof(float), bytes.size());
    std::vector<float> decoded(dim);
    std::memcpy(decoded.data(), bytes.data(), bytes.size());
    float distance = 0.0f;
    for (uint32_t j = 0; j < dim; ++j) {
      const float delta = decoded[j] - vectors[3][j];
      distance += delta * delta;
    }
    expected_distances.push_back(distance);
  }
  std::sort(expected_distances.begin(), expected_distances.end());

  auto target_param = IVFIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(dim)
                          .with_n_list(2)
                          .with_n_iters(4)
                          .build();
  auto target = IndexFactory::CreateAndInitIndex(*target_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(
      0, target->open(target_path, {StorageOptions::StorageType::kMMAP, true}));
  IndexFilter filter;
  filter.set(
      [removed_key = removed_key](uint64_t key) { return key == removed_key; });
  ASSERT_EQ(0, target->merge({legacy, turbo}, filter));
  EXPECT_EQ(count * 2 - 1, target->get_doc_count());
  SearchResult merged_result;
  ASSERT_EQ(
      0, target->search(
             VectorData{DenseVector{vectors[3].data()}},
             IVFQueryParamBuilder().with_nprobe(2).with_topk(count * 2).build(),
             &merged_result));
  ASSERT_EQ(expected_distances.size(), merged_result.doc_list_.size());
  for (size_t i = 0; i < expected_distances.size(); ++i) {
    EXPECT_NEAR(expected_distances[i], merged_result.doc_list_[i].score(),
                1e-4f * std::max(1.0f, expected_distances[i]));
  }
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, turbo->close());
  ASSERT_EQ(0, legacy->close());
}

constexpr uint32_t kPqDimension = 12;
constexpr uint32_t kPqCount = 321;
constexpr uint32_t kPqTopK = 7;
using PqCase = std::tuple<int, bool, MetricType, bool>;

class IVFPqTest : public testing::TestWithParam<PqCase> {
 protected:
  void SetUp() override {
    path_ = std::string("ivf_pq_") +
            testing::UnitTest::GetInstance()->current_test_info()->name();
    std::replace(path_.begin(), path_.end(), '/', '_');
    std::mt19937 random(963);
    std::normal_distribution<float> value(0.0f, 2.0f);
    for (uint32_t i = 0; i < kPqCount; ++i) {
      vectors_.emplace_back(kPqDimension);
      for (auto &v : vectors_.back()) v = value(random);
    }
  }
  void TearDown() override {
    for (const auto &suffix : {"", ".fine", ".merge"})
      test_util::RemoveTestFiles(path_ + suffix);
  }
  IVFIndexParam::Pointer param(bool pq = true) const {
    auto builder = IVFIndexParamBuilder()
                       .with_dimension(kPqDimension)
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(std::get<2>(GetParam()))
                       .with_n_list(3)
                       .with_n_iters(3);
    if (pq) {
      int mode = std::get<0>(GetParam());
      PqQuantizerParam quantizer(3, mode == 8 ? 8 : 4, std::get<1>(GetParam()));
      quantizer.fast_scan = mode == 0;
      quantizer.opq_iter = 2;
      quantizer.opq_pq_iter = 2;
      builder.with_quantizer_param(quantizer);
    }
    return builder.build();
  }
  StorageOptions::StorageType storage() const {
    return std::get<3>(GetParam()) ? StorageOptions::StorageType::kBufferPool
                                   : StorageOptions::StorageType::kMMAP;
  }
  void build(const Index::Pointer &index) const {
    for (uint32_t i = 0; i < kPqCount; ++i) {
      ASSERT_EQ(0, index->add(VectorData{DenseVector{vectors_[i].data()}}, i));
    }
    ASSERT_EQ(0, index->train());
  }
  void same(const SearchResult &expected, const SearchResult &actual) const {
    ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
    std::map<uint64_t, float> expected_by_key, actual_by_key;
    for (size_t i = 0; i < expected.doc_list_.size(); ++i) {
      // Quantized ties may be emitted in either order, but ranks and the
      // complete set of (ID, score) pairs must agree.
      EXPECT_FLOAT_EQ(expected.doc_list_[i].score(),
                      actual.doc_list_[i].score());
      expected_by_key.emplace(expected.doc_list_[i].key(),
                              expected.doc_list_[i].score());
      actual_by_key.emplace(actual.doc_list_[i].key(),
                            actual.doc_list_[i].score());
    }
    ASSERT_EQ(expected_by_key.size(), actual_by_key.size());
    for (const auto &entry : expected_by_key) {
      auto found = actual_by_key.find(entry.first);
      ASSERT_NE(actual_by_key.end(), found);
      EXPECT_FLOAT_EQ(entry.second, found->second);
    }
  }
  std::string path_;
  std::vector<std::vector<float>> vectors_;
};

TEST_P(IVFPqTest, ScoresPersistenceCandidatesAndRefinement) {
  auto config = param();
  IVFIndexParam roundtrip;
  ASSERT_TRUE(roundtrip.deserialize_from_json(config->serialize_to_json()));
  const auto *pq =
      dynamic_cast<PqQuantizerParam *>(roundtrip.quantizer_param.get());
  ASSERT_NE(nullptr, pq);
  EXPECT_EQ(std::get<0>(GetParam()) == 0, pq->fast_scan);
  EXPECT_EQ(std::get<1>(GetParam()), pq->enable_rotate);
  EXPECT_EQ(2u, pq->opq_iter);
  EXPECT_EQ(2u, pq->opq_pq_iter);
  auto index = IndexFactory::CreateAndInitIndex(roundtrip);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path_, {storage(), true}));
  build(index);
  const VectorData query{DenseVector{vectors_[7].data()}};
  auto query_param =
      IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqCount).build();
  SearchResult all;
  ASSERT_EQ(0, index->search(query, query_param, &all));
  ASSERT_EQ(kPqCount, all.doc_list_.size());

  // The merged internal-ID API must preserve PQ/OPQ/FastScan score semantics.
  std::vector<int64_t> internal_ids(kPqCount);
  std::vector<float> internal_scores(kPqCount);
  ASSERT_EQ(0,
            index->search_internal_ids(query, query_param, internal_ids.data(),
                                       internal_scores.data()));
  for (size_t i = 0; i < all.doc_list_.size(); ++i) {
    EXPECT_EQ(all.doc_list_[i].key(), static_cast<uint64_t>(internal_ids[i]));
    EXPECT_FLOAT_EQ(all.doc_list_[i].score(), internal_scores[i]);
  }

  // Independently encode and score each row with the persisted Turbo state.
  auto disk = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, disk->init(ailego::Params{}));
  ASSERT_EQ(0, disk->open(path_, false));
  core::IVFSearcher searcher;
  ASSERT_EQ(0, searcher.init(ailego::Params{}));
  ASSERT_EQ(0, searcher.load(disk, nullptr));
  auto quantizer = searcher.quantizer();
  ASSERT_NE(nullptr, quantizer);
  std::string encoded_query(quantizer->quantized_query_vector_length(), '\0');
  quantizer->quantize_query(vectors_[7].data(), encoded_query.data());
  const size_t code_size = quantizer->quantized_datapoint_vector_length();
  std::string code(code_size, '\0');
  std::string packed(code_size * 32, '\0');
  auto *packer = dynamic_cast<turbo::PackedCodeQuantizer *>(quantizer.get());
  for (const auto &doc : all.doc_list_) {
    ASSERT_LT(doc.key(), kPqCount);
    quantizer->quantize_data(vectors_[doc.key()].data(), code.data());
    float expected;
    if (packer) {
      ASSERT_EQ(0,
                packer->pack_codes(code.data(), 1, code_size, packed.data()));
      packer->calc_distance_packed_block(packed.data(), 1, encoded_query.data(),
                                         &expected);
    } else {
      expected =
          quantizer->calc_distance_dp_query(code.data(), encoded_query.data());
    }
    if (std::get<2>(GetParam()) == MetricType::kInnerProduct)
      expected = -expected;
    EXPECT_NEAR(expected, doc.score(),
                1e-4f * std::max(1.0f, std::abs(expected)));
  }
  ASSERT_EQ(0, searcher.unload());
  ASSERT_EQ(0, disk->close());

  auto filtered_param = IVFQueryParamBuilder()
                            .with_nprobe(3)
                            .with_topk(kPqTopK)
                            .with_fetch_vector(true)
                            .build();
  auto set_filter = [](const IVFQueryParam::Pointer &p) {
    p->filter = std::make_shared<IndexFilter>();
    p->filter->set([](uint64_t id) { return id % 3 == 0; });
  };
  set_filter(filtered_param);
  SearchResult filtered;
  ASSERT_EQ(0, index->search(query, filtered_param, &filtered));
  ASSERT_EQ(kPqTopK, filtered.doc_list_.size());
  for (size_t i = 0; i < filtered.doc_list_.size(); ++i) {
    auto id = filtered.doc_list_[i].key();
    EXPECT_NE(0u, id % 3);
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index->fetch(id, &fetched));
    auto decoded = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    EXPECT_EQ(decoded, filtered.reverted_vector_list_[i]);
    if (packer)
      EXPECT_EQ(0, std::memcmp(decoded.data(), vectors_[id].data(),
                               kPqDimension * sizeof(float)));
  }
  auto excluded =
      IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqTopK).build();
  excluded->filter = std::make_shared<IndexFilter>();
  excluded->filter->set([](uint64_t) { return true; });
  SearchResult empty;
  ASSERT_EQ(0, index->search(query, excluded, &empty));
  EXPECT_TRUE(empty.doc_list_.empty());
  excluded->filter.reset();
  excluded->bf_pks = std::make_shared<std::vector<uint64_t>>();
  ASSERT_EQ(0, index->search(query, excluded, &empty));
  EXPECT_TRUE(empty.doc_list_.empty());

  // Candidate-ID search must retain this index's own PQ scores.
  auto selected = IVFQueryParamBuilder().with_topk(kPqTopK).build();
  selected->bf_pks = std::make_shared<std::vector<uint64_t>>();
  for (const auto &doc : filtered.doc_list_)
    selected->bf_pks->push_back(doc.key());
  selected->bf_pks->push_back(kPqCount + 100);
  SearchResult selected_result;
  ASSERT_EQ(0, index->search(query, selected, &selected_result));
  same(filtered, selected_result);

  auto fine = IndexFactory::CreateAndInitIndex(*param(false));
  ASSERT_NE(nullptr, fine);
  ASSERT_EQ(0, fine->open(path_ + ".fine", {storage(), true}));
  build(fine);
  auto refiner = std::make_shared<RefinerParam>();
  refiner->reference_index = fine;
  for (float scale : {0.0f, 0.5f, 1.0f, 2.5f, 4.0f}) {
    SCOPED_TRACE(scale);
    auto candidates_param =
        IVFQueryParamBuilder()
            .with_topk(uint32_t(kPqTopK * std::max(1.0f, scale)))
            .with_nprobe(3)
            .build();
    set_filter(candidates_param);
    SearchResult candidates;
    ASSERT_EQ(0, index->search(query, candidates_param, &candidates));
    auto exact_param = IVFQueryParamBuilder()
                           .with_topk(kPqTopK)
                           .with_fetch_vector(true)
                           .build();
    exact_param->bf_pks = std::make_shared<std::vector<uint64_t>>();
    for (const auto &doc : candidates.doc_list_)
      exact_param->bf_pks->push_back(doc.key());
    SearchResult expected, actual;
    ASSERT_EQ(0, fine->search(query, exact_param, &expected));
    auto refined_param = IVFQueryParamBuilder()
                             .with_topk(kPqTopK)
                             .with_nprobe(3)
                             .with_fetch_vector(true)
                             .with_refiner_param(refiner)
                             .build();
    set_filter(refined_param);
    refiner->scale_factor_ = scale;
    ASSERT_EQ(0, index->search(query, refined_param, &actual));
    same(expected, actual);
    EXPECT_EQ(expected.reverted_vector_list_, actual.reverted_vector_list_);
  }
  for (float invalid : {-1.0f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::max()}) {
    refiner->scale_factor_ = invalid;
    auto p = IVFQueryParamBuilder()
                 .with_topk(kPqTopK)
                 .with_refiner_param(refiner)
                 .build();
    SearchResult result;
    EXPECT_NE(0, index->search(query, p, &result));
  }
  ASSERT_EQ(0, fine->close());
  ASSERT_EQ(0, index->close());
  auto reopened = IndexFactory::CreateAndInitIndex(*param(false));
  ASSERT_EQ(0, reopened->open(path_, {storage(), false}));
  SearchResult after;
  ASSERT_EQ(0, reopened->search(query, query_param, &after));
  same(all, after);
  // Merge must consume decoded/original input, never packed posting bytes.
  std::vector<std::string> decoded(kPqCount);
  for (uint32_t id = 0; id < kPqCount; ++id) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, reopened->fetch(id, &fetched));
    decoded[id] = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  }
  auto merged = IndexFactory::CreateAndInitIndex(*param(false));
  ASSERT_EQ(0, merged->open(path_ + ".merge", {storage(), true}));
  IndexFilter merge_filter;
  merge_filter.set([](uint64_t id) { return id == 7; });
  ASSERT_EQ(0, merged->merge({reopened}, merge_filter));
  EXPECT_EQ(kPqCount - 1, merged->get_doc_count());
  for (uint32_t id = 0; id < kPqCount; ++id) {
    if (id == 7) continue;
    VectorDataBuffer fetched;
    // Merge's existing contract compacts surviving IDs in source order.
    ASSERT_EQ(0, merged->fetch(id < 7 ? id : id - 1, &fetched));
    const auto &actual =
        std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    ASSERT_EQ(decoded[id].size(), actual.size());
    for (uint32_t d = 0; d < kPqDimension; ++d) {
      float expected_value, actual_value;
      std::memcpy(&expected_value, decoded[id].data() + d * sizeof(float),
                  sizeof(float));
      std::memcpy(&actual_value, actual.data() + d * sizeof(float),
                  sizeof(float));
      // Cosine FP32 storage normalizes and reconstructs its components.
      EXPECT_NEAR(expected_value, actual_value,
                  1e-5f * std::max(1.0f, std::abs(expected_value)));
    }
  }
  ASSERT_EQ(0, merged->close());
  ASSERT_EQ(0, reopened->close());
}

INSTANTIATE_TEST_SUITE_P(
    Turbo, IVFPqTest,
    testing::Combine(testing::Values(8, 4, 0), testing::Bool(),
                     testing::Values(MetricType::kL2sq,
                                     MetricType::kInnerProduct,
                                     MetricType::kCosine),
                     testing::Bool()));

void CheckTrainedIVF(core::IVFBuilder &builder, const std::string &path,
                     const std::string &key, const float *row,
                     const core::IndexQueryMeta &query_meta,
                     uint64_t expected, bool nested = false) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_NE(nullptr, dumper);
  ASSERT_EQ(0, dumper->create(path));
  ASSERT_EQ(0, builder.dump(dumper));
  ASSERT_EQ(0, dumper->close());
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  core::IVFSearcher searcher;
  ailego::Params search_params;
  search_params.set(core::PARAM_IVF_SEARCHER_NPROBE, 3U);
  search_params.set(core::PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
  ASSERT_EQ(0, searcher.init(search_params));
  ASSERT_EQ(0, searcher.load(storage, nullptr));
  auto check_options = [](const ailego::Params &options) {
    EXPECT_EQ(2U,
              options.get_as_uint32(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
    EXPECT_FALSE(options.has(core::CLUSTER_TRAINING_STORAGE_PATH));
    EXPECT_FALSE(options.has(core::CLUSTER_BUDGET_WORKSPACE));
  };
  auto check_meta_params = [&](const ailego::Params &builder_params) {
    ailego::Params saved;
    ASSERT_TRUE(builder_params.get(key, &saved));
    check_options(saved);
    if (nested) {
      // The single active level is itself stratified. The unused second
      // level must also keep ordinary settings but no workspace options.
      ailego::Params level;
      ASSERT_TRUE(builder_params.get(
          core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
          &level));
      for (const auto &child : {core::STRATIFIED_CLUSTER_FIRST_PARAMS,
                                core::STRATIFIED_CLUSTER_SECOND_PARAMS}) {
        ailego::Params options;
        ASSERT_TRUE(level.get(child, &options));
        check_options(options);
      }
    }
  };
  check_meta_params(searcher.meta().builder_params());
  if (!searcher.posting_meta().builder_params().empty()) {
    check_meta_params(searcher.posting_meta().builder_params());
  }
  auto context = searcher.create_context();
  ASSERT_NE(nullptr, context);
  context->set_topk(1);
  ASSERT_EQ(0, searcher.search_impl(row, query_meta, context));
  const auto &matches = context->result(0);
  ASSERT_EQ(1U, matches.size());
  EXPECT_EQ(expected, matches[0].key());
  EXPECT_FLOAT_EQ(0.0f, matches[0].score());
}

TEST(IVFTraining, CentroidHandoffKeepsOnlyPublishedIndexCharged) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const auto baseline = pool.external_used();
  constexpr size_t dim = 128;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto holder =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (size_t i = 0; i < 64; ++i) {
    row[0] = static_cast<float>(i);
    holder->emplace(i, row);
  }
  ailego::Params level, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  params.set(core::STRATIFIED_TRAINER_CLUSTER_COUNT, "2");
  params.set(core::STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1", level);
  auto trainer = core::IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_EQ(0, trainer->init(meta, params));
  ASSERT_EQ(0, trainer->train(nullptr, holder));
  const auto live = pool.external_used();
  ASSERT_GT(live, baseline);
  core::IVFBuilder builder;
  ailego::Params build;
  build.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  ASSERT_EQ(0, builder.init(meta, build));
  {
    ailego::MemoryReservation filler;
    filler.add(pool.available() - 128);
    ASSERT_EQ(core::IndexError_NoMemory, builder.train(trainer));
    EXPECT_EQ(nullptr, builder.centroid_index());
  }
  ASSERT_EQ(live, pool.external_used());
  ASSERT_EQ(0, builder.train(trainer));
  auto index = builder.centroid_index();
  ASSERT_NE(nullptr, index);
  ASSERT_GT(index->size(), 0u);
  // MemoryReadStorage also retains the unpacked segment directory.
  const auto retained = pool.external_used() - live;
  EXPECT_GE(retained, index->size());
  ASSERT_EQ(0, trainer->cleanup());
  ASSERT_EQ(0, builder.cleanup());
  EXPECT_EQ(baseline + retained, pool.external_used());
  index.reset();
  EXPECT_EQ(baseline, pool.external_used());
}

// Exercise the real BufferPool holder through the builder's level-one
// parameters. A full set of concurrent read + transpose batches alone
// would need 12 or 14 MiB on top of both files and their metadata.
TEST(IVFTraining, WideBufferedInputWithExplicitAndDefaultOptKmeans) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_wide_opt_kmeans.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  for (const uint32_t dim : {8192u, 4096u}) {
    SCOPED_TRACE(dim);
    const uint32_t count = dim == 8192 ? 192 : 448;
    const size_t input_pages =
        (count * dim * sizeof(float) + 4096U - 1) / ailego::kVectorPageSize + 1;
    const size_t min_pool =
        2 * ailego::PoolPayloadBudget::storage_metadata_bytes(input_pages,
                                                              true) +
        (8UL << 20);
    ASSERT_EQ(
        0, ailego::PoolPayloadBudget::get_instance().init(
               std::max<size_t>((dim == 8192 ? 24UL : 22UL) << 20, min_pool)));
    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
    std::vector<float> row(dim);
    for (uint32_t i = 0; i < count; ++i) {
      row.front() = static_cast<float>(i);
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());
    const std::string key =
        core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
    for (bool paged : {false, true}) {
      SCOPED_TRACE(paged);
      test_util::RemoveTestFiles(path);
      ailego::Params level, params;
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
      if (paged) {
        level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
        if (dim == 8192)
          level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".training");
      }
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(meta, params));
      {
        ailego::MemoryReservation filler;
        // Input pages are evictable. Reserving only available() might still
        // leave enough reclaimable space for the whole training run.
        const size_t headroom =
            pool.capacity() - pool.external_used() - pool.metadata_used();
        ASSERT_GT(headroom, 256UL << 10);
        filler.add(headroom - (256UL << 10));
        ASSERT_EQ(core::IndexError_NoMemory, builder.train(nullptr, input));
        ASSERT_EQ(0, input->status());
      }
      ASSERT_EQ(0, builder.train(nullptr, input));
      ASSERT_EQ(0, builder.build(nullptr, input));
      CheckTrainedIVF(builder, path, key, row.data(), query_meta, count - 1);
    }
  }
}

TEST(IVFTraining, AutomaticSampleBudgetCoversOrdinalAndTwoLevelTraining) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_budgeted_sample.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  constexpr uint32_t dim = 256, count = 256;
  core::IndexQueryMeta qmeta(core::IndexMeta::DT_FP32, dim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(qmeta, path + ".input");
  std::vector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    row[0] = static_cast<float>(i);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  for (bool nested : {false, true}) {
    SCOPED_TRACE(nested);
    ailego::Params params, level;
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, nested ? "2*2" : "3");
    params.set(core::PARAM_IVF_BUILDER_TRAIN_SAMPLE_RATIO, 0.5f);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(key, level);
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params));
    {
      // 128 sampled rows need 128 KiB for either the first Lloyd matrix or
      // the rows mounted for two-level clustering.
      ailego::MemoryReservation filler;
      const auto room =
          pool.capacity() - pool.external_used() - pool.metadata_used();
      ASSERT_GT(room, 64UL << 10);
      filler.add(room - (64UL << 10));
      EXPECT_EQ(core::IndexError_NoMemory, builder.train(nullptr, input));
      EXPECT_EQ(nullptr, builder.centroid_index());
      ASSERT_EQ(0, input->status());
    }
    ASSERT_EQ(0, builder.train(nullptr, input));
    ASSERT_EQ(0, builder.build(nullptr, input));
    test_util::RemoveTestFiles(path);
    CheckTrainedIVF(builder, path, key, row.data(), qmeta, count - 1);
  }
}

TEST(IVFTraining, OrdinalReaderOomDoesNotInvalidateOtherReaders) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_ordinal_retry.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  const core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, 4);
  auto input = std::make_shared<BufferedInput>(meta, path);
  const float row[] = {1, 2, 3, 4};
  ASSERT_EQ(0, input->add(7, row));
  ASSERT_EQ(0, input->prepare());
  core::OrdinalAccessHolder::Reader::Pointer first, extra;
  ASSERT_EQ(0, input->create_ordinal_reader(&first));
  ASSERT_EQ(0, input->create_ordinal_reader(&extra));
  uint64_t key = 0;
  const void *data = nullptr;
  ASSERT_EQ(0, first->read(0, &key, &data));
  {
    const auto room =
        pool.capacity() - pool.external_used() - pool.metadata_used();
    ASSERT_GT(room, 1024U);
    ailego::MemoryReservation filler;
    filler.add(room - 1024U);
    EXPECT_EQ(core::IndexError_NoMemory, extra->read(0, &key, &data));
    EXPECT_EQ(nullptr, data);
    EXPECT_EQ(0, input->status());
  }
  ASSERT_EQ(0, first->read(0, &key, &data));
  ASSERT_EQ(7u, key);
  ASSERT_NE(nullptr, data);
  EXPECT_EQ(0, std::memcmp(row, data, sizeof(row)));
  EXPECT_EQ(0, input->status());
}

TEST(IVFTraining, BufferedInputReadOomRecoversAfterResetStatus) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_buffered_read_oom.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(32UL << 20));
  constexpr uint32_t kRetryCount = 32U, kRetryDim = 256U;
  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kRetryDim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kRetryDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(query_meta, path + ".retry");
  std::vector<float> row(kRetryDim);
  for (uint32_t i = 0; i < kRetryCount; ++i) {
    row.front() = static_cast<float>(i);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  ASSERT_EQ(0, input->flush());

  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  ailego::Params level, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  params.set(key, level);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");

  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  const size_t read_oom_room =
      kRetryCount * kRetryDim * sizeof(float) + page_bytes;
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  {
    const size_t fixed = pool.external_used() + pool.metadata_used();
    ASSERT_GT(pool.capacity(), fixed + read_oom_room);
    ailego::MemoryReservation filler;
    filler.add(pool.capacity() - fixed - read_oom_room);
    EXPECT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
    ASSERT_EQ(core::IndexError_NoMemory, input->status());
  }
  input->reset_status();
  ASSERT_EQ(0, builder.train(threads, input));
  ASSERT_EQ(0, input->status());
  ASSERT_EQ(0, builder.build(threads, input));
  EXPECT_EQ(kRetryCount, builder.stats().built_count());
  CheckTrainedIVF(builder, path, key, row.data(), query_meta, kRetryCount - 1);
}

TEST(IVFTraining, ForcedPagingStillHonorsExplicitStoragePath) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_forced_paging.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(std::max<size_t>(
                   32UL << 20,
                   2 * ailego::PoolPayloadBudget::storage_metadata_bytes(1) +
                       (8UL << 20))));
  constexpr uint32_t count = 32U, dim = 4096U;
  constexpr size_t tight = (5UL << 20) / 4;
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
  std::vector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    row.front() = static_cast<float>(i);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  ASSERT_EQ(0, input->flush());
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  ailego::Params level, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  params.set(key, level);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  {
    // A single full batch (512 KiB) fits resident within 1.25 MiB on every
    // platform page size (4 KiB, 16 KiB, and 64 KiB).
    core::IVFBuilder resident_builder;
    ASSERT_EQ(0, resident_builder.init(meta, params));
    const size_t fixed = pool.external_used() + pool.metadata_used();
    ASSERT_GT(pool.capacity(), fixed + tight);
    ailego::MemoryReservation filler;
    filler.add(pool.capacity() - fixed - tight);
    ASSERT_EQ(0, resident_builder.train(threads, input));
  }

  level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".training");
  params.set(key, level);
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  {
    // Explicit storage path must still force paging, whose writable storage
    // metadata alone exceeds 1.25 MiB across page sizes.
    const size_t fixed = pool.external_used() + pool.metadata_used();
    ASSERT_GT(pool.capacity(), fixed + tight);
    ailego::MemoryReservation filler;
    filler.add(pool.capacity() - fixed - tight);
    EXPECT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
  }
  ASSERT_EQ(0, builder.train(threads, input));
  ASSERT_EQ(0, builder.build(threads, input));
  test_util::RemoveTestFiles(path);
  CheckTrainedIVF(builder, path, key, row.data(), query_meta, count - 1);
}

TEST(IVFTraining, SecondLevelFailureCanRetryAndReopen) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_second_level_retry.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(32UL << 20));
  constexpr uint32_t dim = 129, count = 128;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = static_cast<float>(i);
    input->emplace(i, row);
  }
  for (const std::string layout : {"mixed", "budgeted", "nested"}) {
    SCOPED_TRACE(layout);
    const bool nested = layout == "nested";
    const bool budgeted = layout != "mixed";
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(4, false);
    ailego::Params params;
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, nested ? "3" : "2*3");
    const std::string key =
        core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "2";
    ailego::Params level;
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    if (budgeted) {
      level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      if (nested) {
        level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".training");
        ailego::Params parent;
        parent.set(core::STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
        parent.set(core::STRATIFIED_CLUSTER_SECOND_COUNT, 3U);
        parent.set(core::STRATIFIED_CLUSTER_FIRST_PARAMS, level);
        parent.set(core::STRATIFIED_CLUSTER_SECOND_PARAMS, level);
        params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, "StratifiedCluster");
        params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
                   parent);
      }
    } else {
      // Only the second level runs Lloyd in an inner pool.
      params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS,
                 "KmeansCluster*OptKmeansCluster");
    }
    params.set(key, level);
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params));
    if (budgeted) {
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), 4096U);
      filler.add(pool.available() - 4096U);
      ASSERT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
    } else {
      auto fault = AllocationProbe::LloydBatch(dim * sizeof(float), true);
      ASSERT_EQ(core::IndexError_NoMemory,
                fault.run([&] { return builder.train(threads, input); }));
      ASSERT_GT(fault.hits.load(), 0);
    }
    ASSERT_EQ(0, builder.train(threads, input));
    ASSERT_EQ(0, builder.build(threads, input));
    test_util::RemoveTestFiles(path);
    CheckTrainedIVF(builder, path, key, row.data(),
                    core::IndexQueryMeta(core::IndexMeta::DT_FP32, dim),
                    count - 1, nested);
  }
}

TEST(IVFTraining, ExplicitStratifiedClusterPropagatesBufferPoolBudget) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_explicit_stratified_bp.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    test_util::RemoveTestFiles(path + ".input");
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));
  const size_t baseline = pool.external_used();

  constexpr uint32_t dim = 129U, count = 256U;
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
  std::vector<float> row(dim, 0.0f);
  for (uint32_t i = 0; i < count; ++i) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = static_cast<float>(i + j);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  ASSERT_EQ(0, input->flush());

  auto make_params = [](const std::string &mode) {
    ailego::Params params;
    if (mode == "1x3") {
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1*3");
    } else if (mode == "explicit_implicit_children") {
      ailego::Params parent;
      parent.set(core::STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
      parent.set(core::STRATIFIED_CLUSTER_SECOND_COUNT, 3U);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");
      params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, "StratifiedCluster");
      params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
                 parent);
    } else {
      ailego::Params child, parent;
      child.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      parent.set(core::STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
      parent.set(core::STRATIFIED_CLUSTER_SECOND_COUNT, 3U);
      parent.set(core::STRATIFIED_CLUSTER_FIRST_PARAMS, child);
      parent.set(core::STRATIFIED_CLUSTER_SECOND_PARAMS, child);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");
      params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, "StratifiedCluster");
      params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
                 parent);
    }
    return params;
  };

  auto threads = std::make_shared<core::SingleQueueIndexThreads>(2, false);
  for (const std::string mode :
       {"1x3", "explicit_implicit_children", "explicit_budgeted_children"}) {
    SCOPED_TRACE(mode);
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, make_params(mode)));
    {
      const size_t headroom =
          pool.capacity() - pool.external_used() - pool.metadata_used();
      ASSERT_GT(headroom, 192UL << 10);
      ailego::MemoryReservation filler;
      filler.add(headroom - (192UL << 10));
      EXPECT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
    }
    // With ample space, neither level may fall back to unbudgeted Lloyd heap
    // allocations.
    auto fault = AllocationProbe::LloydBatch(dim * sizeof(float), false);
    ASSERT_EQ(0, fault.run([&] { return builder.train(threads, input); }));
    EXPECT_EQ(0, fault.hits.load());
  }
  input.reset();
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(IVFTraining, KmeansMultiThreadFallbackAcrossPageBoundaryInputs) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_kmeans_page_boundary.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    test_util::RemoveTestFiles(path + ".input");
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(16UL << 20));

  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  ASSERT_GE(page_bytes, 4096U);
  ASSERT_EQ(0U, page_bytes % sizeof(float));
  const uint32_t page_floats =
      static_cast<uint32_t>(page_bytes / sizeof(float));
  const std::vector<uint32_t> dims = {page_floats - 1U, page_floats,
                                      page_floats + 1U};
  constexpr uint32_t kCount = 4U;

  // 1. Direct BufferedInput (ordinal) + IVFBuilder (KmeansCluster): whenever a
  //    single worker succeeds across a continuous budget sweep, 2, 4, and
  //    default thread counts must also succeed with identical centroids and no
  //    extra capacity-wait timeouts.
  for (uint32_t dim : dims) {
    SCOPED_TRACE(::testing::Message() << "ordinal dim=" << dim);
    test_util::RemoveTestFiles(path + ".input");
    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
    std::vector<float> row(dim, 0.0f);
    for (uint32_t i = 0; i < kCount; ++i) {
      std::fill(row.begin(), row.end(), static_cast<float>(i + 1));
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());

    ailego::Params level, params;
    level.set(core::KMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, "KmeansCluster");
    params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
               level);

    // Every component of the sole centroid is the mean of 1, 2, 3 and 4.
    const std::vector<float> mean(dim, 2.5f);
    auto check_centroid = [&](core::IVFBuilder &builder) {
      auto ci = builder.centroid_index();
      ASSERT_NE(nullptr, ci);
      ASSERT_EQ(1u, ci->centroids_count());
      auto ctx = ci->create_context();
      ASSERT_NE(nullptr, ctx);
      ctx->set_topk(1);
      ASSERT_EQ(0, ci->search(mean.data(), query_meta, 1, ctx));
      ASSERT_EQ(1u, ctx->result().size());
      EXPECT_FLOAT_EQ(0.0f, ctx->result()[0].score());
    };

    // Sweep a continuous budget band around the 1-worker/multi-worker boundary.
    const size_t base_room = page_bytes * 16U;
    bool observed_single_success = false;
    for (size_t step = 0; step < 8; ++step) {
      const size_t room = base_room + step * (16UL << 10);
      SCOPED_TRACE(::testing::Message() << "room=" << room);
      int single_ret = 0;
      {
        const size_t headroom =
            pool.capacity() - pool.external_used() - pool.metadata_used();
        ASSERT_GT(headroom, room);
        ailego::MemoryReservation filler;
        filler.add(headroom - room);
        core::IVFBuilder b1;
        ASSERT_EQ(0, b1.init(meta, params));
        auto t1 = std::make_shared<core::SingleQueueIndexThreads>(1, false);
        single_ret = b1.train(t1, input);
        if (single_ret == 0) check_centroid(b1);
      }
      if (single_ret != 0) continue;
      observed_single_success = true;

      for (uint32_t nthreads : {2U, 4U, 0U}) {
        SCOPED_TRACE(::testing::Message() << "threads=" << nthreads);
        const size_t headroom =
            pool.capacity() - pool.external_used() - pool.metadata_used();
        ASSERT_GT(headroom, room);
        ailego::MemoryReservation filler;
        filler.add(headroom - room);
        const auto timeouts_before = pool.stats().capacity_wait_timeouts;
        core::IVFBuilder bn;
        ASSERT_EQ(0, bn.init(meta, params));
        core::IndexThreads::Pointer t;
        if (nthreads > 0) {
          t = std::make_shared<core::SingleQueueIndexThreads>(nthreads, false);
        }
        ASSERT_EQ(0, bn.train(t, input));
        EXPECT_EQ(timeouts_before, pool.stats().capacity_wait_timeouts);
        check_centroid(bn);
      }
    }
    EXPECT_TRUE(observed_single_success);
  }

  // 2. Public IVFIndex + Cosine + BufferPool (sequential CosineFp32Converter):
  //    scanning a continuous budget band around 360-400 KiB on 16 KiB pages
  //    must stay monotonic (no mid-band OOM from speculative extra workers).
  {
    const uint32_t dim = page_floats + 1U;
    auto param = IVFIndexParamBuilder()
                     .with_dimension(dim)
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kCosine)
                     .with_n_list(1)
                     .with_n_iters(2)
                     .build();
    const size_t base_room = page_bytes * 21U + (8UL << 10);
    bool ever_succeeded = false;
    for (size_t step = 0; step < 10; ++step) {
      const size_t room = base_room + step * (8UL << 10);
      SCOPED_TRACE(::testing::Message() << "cosine room=" << room);
      test_util::RemoveTestFiles(path);
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0,
                index->open(path, {StorageOptions::StorageType::kBufferPool,
                                   true}));
      std::vector<float> row(dim, 0.0f);
      for (uint32_t i = 0; i < kCount; ++i) {
        row[0] = static_cast<float>(i + 1);
        row[dim - 1] = 1.0f;
        ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
      }
      // Start each budget step with cold input. Flush and reclaim ingestion
      // pages before measuring waits, then give training exactly room bytes.
      ASSERT_EQ(0, index->flush());
      const size_t headroom =
          pool.capacity() - pool.external_used() - pool.metadata_used();
      ASSERT_GT(headroom, room);
      ailego::MemoryReservation filler;
      ASSERT_NO_THROW(filler.add(headroom));
      filler.retain_at_most(headroom - room);
      const auto timeouts_before = pool.stats().capacity_wait_timeouts;
      const int ret = index->train();
      if (ever_succeeded) {
        ASSERT_EQ(0, ret);
        EXPECT_EQ(timeouts_before, pool.stats().capacity_wait_timeouts);
      } else if (ret == 0) {
        ever_succeeded = true;
      }
      ASSERT_EQ(0, index->close());
    }
    EXPECT_TRUE(ever_succeeded);
  }
}

TEST(IVFTraining, NestedStratifiedBufferPoolAutoBudgetClearsAllSimilars) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_nested_stratified_similars.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path + ".input");
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(32UL << 20));
  const size_t baseline = pool.external_used();

  constexpr uint32_t kDim = 1U, kCount = 1024U;
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kDim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
  for (uint32_t i = 0; i < kCount; ++i) {
    float v = static_cast<float>(i % 13);
    ASSERT_EQ(0, input->add(i, &v));
  }
  ASSERT_EQ(0, input->prepare());
  ASSERT_EQ(0, input->flush());

  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  for (const char *combo :
       {"KmeansCluster*StratifiedCluster", "StratifiedCluster*KmeansCluster"}) {
    SCOPED_TRACE(combo);
    ailego::Params leaf, nested, params;
    leaf.set(core::KMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    nested.set(core::STRATIFIED_CLUSTER_FIRST_CLASS, "KmeansCluster");
    nested.set(core::STRATIFIED_CLUSTER_SECOND_CLASS, "KmeansCluster");
    nested.set(core::STRATIFIED_CLUSTER_FIRST_COUNT, 1U);
    nested.set(core::STRATIFIED_CLUSTER_SECOND_COUNT, 1U);
    nested.set(core::STRATIFIED_CLUSTER_FIRST_PARAMS, leaf);
    nested.set(core::STRATIFIED_CLUSTER_SECOND_PARAMS, leaf);

    const bool first_nested =
        std::string(combo).rfind("StratifiedCluster", 0) == 0;
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1*1");
    params.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS, combo);
    params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
               first_nested ? nested : leaf);
    params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "2",
               first_nested ? leaf : nested);

    {
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(meta, params));
      ASSERT_EQ(0, builder.train(threads, input));
      ASSERT_NE(nullptr, builder.centroid_index());
      EXPECT_EQ(1U, builder.centroid_index()->centroids_count());
    }
  }
  input.reset();
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(IVFTraining, InvertedHeaderStripsWorkspaceAndPreservesBuilderMeta) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_inverted_header_workspace.index";
  const std::string trainer_path = path + ".trainer";
  const std::string marker = "ivf_unique_trainer_workspace_marker_98765";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    test_util::RemoveTestFiles(trainer_path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(32UL << 20));
  constexpr uint32_t dim = 8U, count = 128U, kCustomRevision = 7U;
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    row[0] = static_cast<float>(i);
    input->emplace(i, row);
  }
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  const std::string trainer_level_key =
      core::STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1";

  ailego::Params level, optimizer, builder_params, trainer_params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::CLUSTER_TRAINING_STORAGE_PATH, marker);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  optimizer.set(key, level);
  optimizer.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  builder_params.set(key, level);
  builder_params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_CLASS, "IVFBuilder");
  builder_params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, optimizer);
  builder_params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS,
                     "HalfFloatConverter");
  builder_params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
  trainer_params.set(core::STRATIFIED_TRAINER_CLUSTER_COUNT, "4");
  trainer_params.set(trainer_level_key, level);

  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  meta.set_trainer("StratifiedClusterTrainer", kCustomRevision, trainer_params);
  meta.set_builder("IVFBuilder", kCustomRevision, builder_params);

  core::IndexMeta dumped_trainer_meta;
  {
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    auto trainer =
        core::IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, trainer);
    ASSERT_EQ(0, trainer->init(meta, meta.trainer_params()));
    ASSERT_EQ(0, trainer->train(threads, input));

    test_util::RemoveTestFiles(trainer_path);
    auto trainer_dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, trainer_dumper);
    ASSERT_EQ(0, trainer_dumper->create(trainer_path));
    ASSERT_EQ(0, trainer->dump(trainer_dumper));
    ASSERT_EQ(0, trainer_dumper->close());

    // Live trainer metadata must stay untouched after dump().
    ailego::Params live_level;
    ASSERT_TRUE(
        trainer->meta().trainer_params().get(trainer_level_key, &live_level));
    EXPECT_TRUE(live_level.get_as_bool(core::CLUSTER_BUDGET_WORKSPACE));
    EXPECT_EQ(marker,
              live_level.get_as_string(core::CLUSTER_TRAINING_STORAGE_PATH));

    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(trainer->meta(), builder_params));
    ASSERT_EQ(0, builder.train(trainer));
    ASSERT_EQ(0, builder.build(threads, input));
    test_util::RemoveTestFiles(path);
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());

    auto file_contains = [](const std::string &file_path,
                            const std::string &needle) {
      std::ifstream in(file_path, std::ios::binary);
      std::string content((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
      return content.find(needle) != std::string::npos;
    };
    EXPECT_FALSE(file_contains(path, marker));
    EXPECT_FALSE(file_contains(trainer_path, marker));

    auto check_clean = [&](const core::IndexMeta &saved_meta,
                           bool check_builder_rev) {
      EXPECT_EQ("IVFBuilder", saved_meta.builder_name());
      if (check_builder_rev) {
        EXPECT_EQ(kCustomRevision, saved_meta.builder_revision());
      }
      EXPECT_EQ("StratifiedClusterTrainer", saved_meta.trainer_name());
      EXPECT_EQ(kCustomRevision, saved_meta.trainer_revision());
      ailego::Params saved_level, saved_opt, saved_opt_level, saved_tlevel;
      ASSERT_TRUE(saved_meta.builder_params().get(key, &saved_level));
      EXPECT_EQ(2U, saved_level.get_as_uint32(
                        core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
      EXPECT_FALSE(saved_level.has(core::CLUSTER_BUDGET_WORKSPACE));
      EXPECT_FALSE(saved_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
      ASSERT_TRUE(saved_meta.builder_params().get(
          core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, &saved_opt));
      ASSERT_TRUE(saved_opt.get(key, &saved_opt_level));
      EXPECT_FALSE(saved_opt_level.has(core::CLUSTER_BUDGET_WORKSPACE));
      EXPECT_FALSE(saved_opt_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
      ASSERT_TRUE(
          saved_meta.trainer_params().get(trainer_level_key, &saved_tlevel));
      EXPECT_FALSE(saved_tlevel.has(core::CLUSTER_BUDGET_WORKSPACE));
      EXPECT_FALSE(saved_tlevel.has(core::CLUSTER_TRAINING_STORAGE_PATH));
    };

    auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));
    core::IndexMeta top_meta;
    ASSERT_EQ(
        0, core::IndexHelper::DeserializeFromStorage(storage.get(), &top_meta));
    check_clean(top_meta, /*check_builder_rev=*/false);

    core::IVFSearcher searcher;
    ailego::Params search_params;
    search_params.set(core::PARAM_IVF_SEARCHER_NPROBE, 4U);
    search_params.set(core::PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
    ASSERT_EQ(0, searcher.init(search_params));
    ASSERT_EQ(0, searcher.load(storage, nullptr));
    check_clean(searcher.posting_meta(), /*check_builder_rev=*/true);

    auto trainer_storage =
        core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, trainer_storage);
    ASSERT_EQ(0, trainer_storage->init({}));
    ASSERT_EQ(0, trainer_storage->open(trainer_path, false));
    ASSERT_EQ(0, core::IndexHelper::DeserializeFromStorage(
                     trainer_storage.get(), &dumped_trainer_meta));
    check_clean(dumped_trainer_meta, /*check_builder_rev=*/true);
  }

  // Persisted trainer and builder params must train cleanly with the pool off.
  ASSERT_EQ(0, pool.init(0));
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  auto retrain = core::IndexFactory::CreateTrainer("StratifiedClusterTrainer");
  ASSERT_NE(nullptr, retrain);
  ASSERT_EQ(0, retrain->init(dumped_trainer_meta,
                             dumped_trainer_meta.trainer_params()));
  EXPECT_EQ(0, retrain->train(threads, input));
  core::IVFBuilder rebuild;
  ASSERT_EQ(0, rebuild.init(dumped_trainer_meta,
                            dumped_trainer_meta.builder_params()));
  EXPECT_EQ(0, rebuild.train(threads, input));
}

// Budgeted Lloyd admits complete batches on the calling thread before
// dispatch. Leave room for the input ordinals and converter, but not a
// resident training matrix. Retrying with the worker probe armed also checks
// that the BP path never reverts to the legacy worker-local heap batch.
void RejectCoarseTraining(const Index::Pointer &index, size_t room) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto headroom =
      pool.capacity() - pool.external_used() - pool.metadata_used();
  ASSERT_GT(headroom, room);
  ailego::MemoryReservation filler;
  ASSERT_NO_THROW(filler.add(headroom - room));
  ASSERT_EQ(core::IndexError_NoMemory, index->train());
  EXPECT_FALSE(index->is_trained());
}

TEST(IVFTraining, CosineUsesAutomaticBudgetBeforePostingTraining) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16UL << 20));
  const std::string path = "ivf_cosine_coarse.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  constexpr uint32_t dim = 129;
  auto options = IVFIndexParamBuilder()
                     .with_dimension(dim)
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kCosine)
                     .with_n_list(3)
                     .with_n_iters(2);
  for (bool pq : {false, true}) {
    SCOPED_TRACE(pq);
    test_util::RemoveTestFiles(path);
    if (pq) options.with_quantizer_param(PqQuantizerParam(3, 4));
    const auto param = options.build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    constexpr auto bp = StorageOptions::StorageType::kBufferPool;
    ASSERT_EQ(0, index->open(path, {bp, true}));
    std::mt19937 rng(273);
    std::normal_distribution<float> value;
    std::vector<float> row(dim);
    for (uint32_t i = 0; i < kPqCount; ++i) {
      for (float &v : row) v = value(rng);
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
    }
    // Reclaim input pages before measuring the sub-page budget. Reclaim
    // can itself grow the eviction queue and change the metadata charge.
    ASSERT_EQ(0, index->flush());
    auto &queue = ailego::BlockEvictionQueue::get_instance();
    for (int i = 0; i < 16 && pool.stats().page_used != 0; ++i) {
      queue.reclaim_for_allocation(pool.capacity());
    }
    ASSERT_EQ(0U, pool.stats().page_used);
    // A normalized training matrix no longer needs to fit. Force a real
    // refusal with less than one source page, then retry the same index.
    ASSERT_NO_FATAL_FAILURE(
        RejectCoarseTraining(index, ailego::kVectorPageSize / 2));
    {
      ailego::MemoryReservation filler;
      if (!pq) {
        // Enough for a reader and centroids, below the 163 KiB input.
        auto &budget = ailego::MemoryLimitPool::get_instance();
        const size_t room = 128UL << 10;
        const size_t headroom = budget.capacity() - budget.external_used() -
                                budget.metadata_used();
        ASSERT_GT(headroom, room);
        ASSERT_NO_THROW(filler.add(headroom - room));
      }
      ASSERT_EQ(0, index->train());
    }
    auto query = IVFQueryParamBuilder().with_nprobe(3).with_topk(3).build();
    SearchResult before, after;
    ASSERT_EQ(
        0, index->search(VectorData{DenseVector{row.data()}}, query, &before));
    ASSERT_EQ(3U, before.doc_list_.size());
    ASSERT_EQ(0, index->close());
    auto reopened = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, reopened->open(path, {bp, false, true}));
    ASSERT_EQ(0, reopened->search(VectorData{DenseVector{row.data()}}, query,
                                  &after));
    ASSERT_EQ(before.doc_list_.size(), after.doc_list_.size());
    for (size_t i = 0; i < before.doc_list_.size(); ++i) {
      EXPECT_EQ(before.doc_list_[i].key(), after.doc_list_[i].key());
      EXPECT_FLOAT_EQ(before.doc_list_[i].score(), after.doc_list_[i].score());
    }
    ASSERT_EQ(0, reopened->close());
  }
}

// Mode -1 is unquantized IVF. The bools select the PQ stage and BufferPool.
class IVFLloydStatusTest
    : public testing::TestWithParam<std::tuple<int, bool, bool>> {};

TEST_P(IVFLloydStatusTest, AllocationFailureCanRetry) {
  const auto [mode, pq_stage, pooled] = GetParam();
  constexpr uint32_t width = 43, dim = 3 * width;
  const auto storage = pooled ? StorageOptions::StorageType::kBufferPool
                              : StorageOptions::StorageType::kMMAP;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(16u << 20));
  const std::string path = "ivf_lloyd_" + std::to_string(mode) +
                           std::to_string(pq_stage) + std::to_string(pooled);
  test_util::RemoveTestFiles(path);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });

  auto builder = IVFIndexParamBuilder()
                     .with_dimension(dim)
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_n_list(3)
                     .with_n_iters(3);
  if (mode >= 0) {
    PqQuantizerParam pq(3, mode == 8 ? 8 : 4);
    pq.fast_scan = mode == 0;
    builder.with_quantizer_param(pq);
  }
  auto index = IndexFactory::CreateAndInitIndex(*builder.build());
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(0, index->open(path, {storage, true}));
  std::mt19937 random(963);
  std::normal_distribution<float> value;
  std::vector<float> row(dim);
  for (uint32_t i = 0; i < kPqCount; ++i) {
    for (auto &v : row) v = value(random);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
  }
  if (pooled && !pq_stage) {
    // Coarse training must retry without a worker-local heap batch.
    ASSERT_NO_FATAL_FAILURE(RejectCoarseTraining(index, 64UL << 10));
    auto fault = AllocationProbe::LloydBatch(dim * sizeof(float));
    ASSERT_EQ(0, fault.run([&] { return index->train(); }));
    EXPECT_EQ(0, fault.hits.load());
  } else if (pooled) {
    // Pooled PQ reserves the first transposition batch on the chunk worker.
    const size_t bytes = AllocationProbe::Measure<ailego::BudgetedString>(
        [&](auto &batch) { batch.reserve(32 * width * sizeof(float)); });
    AllocationProbe fault{bytes, true, 1};
    fault.aligned = true;
    EXPECT_EQ(core::IndexError_NoMemory,
              fault.run([&] { return index->train(); }));
    ASSERT_GT(fault.hits.load(), 0);
    ASSERT_EQ(0, index->train());
  } else {
    // Heap PQ dispatches Lloyd to a nested worker.
    auto fault = AllocationProbe::LloydBatch(
        (pq_stage ? width : dim) * sizeof(float), pq_stage);
    EXPECT_EQ(core::IndexError_NoMemory,
              fault.run([&] { return index->train(); }));
    ASSERT_GT(fault.hits.load(), 0);
    if (pq_stage) ASSERT_GT(fault.outer_hits.load(), 0);
    ASSERT_EQ(0, index->train());
  }
  ASSERT_EQ(kPqCount, index->get_doc_count());
  auto query =
      IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqCount).build();
  SearchResult result;
  ASSERT_EQ(0,
            index->search(VectorData{DenseVector{row.data()}}, query, &result));
  EXPECT_EQ(kPqCount, result.doc_list_.size());
  ASSERT_EQ(0, index->close());
}

INSTANTIATE_TEST_SUITE_P(KeyPaths, IVFLloydStatusTest,
                         testing::Values(std::make_tuple(-1, false, false),
                                         std::make_tuple(0, false, true),
                                         std::make_tuple(0, true, false),
                                         std::make_tuple(8, true, true)));

TEST(IVFTraining, MipsRetryAfterOverwriteMatchesFreshBuild) {
  constexpr uint32_t kDim = 129U, kCount = 4096U;
  // MipsConverter appends m_values[129 % 4] = 3 dimensions.
  constexpr uint32_t kMipsDim = kDim + 3U;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  const std::string retry_path = "ivf_mips_retry_overwrite.index";
  const std::string fresh_path = "ivf_mips_fresh_baseline.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(retry_path);
    test_util::RemoveTestFiles(fresh_path);
    EXPECT_EQ(0, pool.init(previous));
  });

  auto param = IVFIndexParamBuilder()
                   .with_dimension(kDim)
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_n_list(2)
                   .with_n_iters(2)
                   .build();
  std::vector<float> pos(kDim, 0.0f), neg(kDim, 0.0f), huge(kDim, 0.0f);
  pos[0] = 1.0f;
  neg[0] = -1.0f;
  huge[0] = 1e10f;

  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  test_util::RemoveTestFiles(retry_path);
  test_util::RemoveTestFiles(fresh_path);

  auto retried = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, retried);
  ASSERT_EQ(0, retried->open(retry_path, {storage, true}));
  for (uint32_t i = 0; i < kCount; ++i) {
    const auto &vec = i == 0 ? huge : (i < kCount / 2 ? pos : neg);
    ASSERT_EQ(0, retried->add(VectorData{DenseVector{vec.data()}}, i));
  }

  // Candidate MipsConverter allocation failure must report
  // IndexError_NoMemory (not IndexError_NoExist) and leave the index
  // retryable.
  {
    last_request_bytes = 0;
    std::unique_ptr<core::IndexConverter> probe_conv(
        ailego::Factory<core::IndexConverter>::Make("MipsConverter"));
    ASSERT_NE(nullptr, probe_conv);
    const size_t conv_bytes = last_request_bytes;
    probe_conv.reset();
    AllocationProbe conv_fault{conv_bytes, /*worker=*/false, /*reject=*/1};
    EXPECT_EQ(core::IndexError_NoMemory,
              conv_fault.run([&] { return retried->train(); }));
    ASSERT_GT(conv_fault.hits.load(), 0);
  }

  ASSERT_NO_FATAL_FAILURE(RejectCoarseTraining(retried, 256UL << 10));

  // Overwrite the 1e10 outlier with a unit vector, then retry training.
  ASSERT_EQ(0, retried->add(VectorData{DenseVector{pos.data()}}, 0));
  auto fault = AllocationProbe::LloydBatch(kMipsDim * sizeof(float), false);
  ASSERT_EQ(0, fault.run([&] { return retried->train(); }));
  EXPECT_EQ(0, fault.hits.load());
  ASSERT_EQ(kCount, retried->get_doc_count());

  auto fresh = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, fresh);
  ASSERT_EQ(0, fresh->open(fresh_path, {storage, true}));
  for (uint32_t i = 0; i < kCount; ++i) {
    const auto &vec = i < kCount / 2 ? pos : neg;
    ASSERT_EQ(0, fresh->add(VectorData{DenseVector{vec.data()}}, i));
  }
  ASSERT_EQ(0, fresh->train());
  ASSERT_EQ(kCount, fresh->get_doc_count());

  auto read_l2_norm = [](const std::string &file_path) {
    auto st = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    EXPECT_NE(nullptr, st);
    EXPECT_EQ(0, st->init({}));
    EXPECT_EQ(0, st->open(file_path, false));
    auto seg = st->get("ivf.centroid", 0);
    if (!seg) return 0.0f;
    const std::string centroid_file = file_path + ".centroid";
    auto remove_centroid = ailego::ScopeGuard::Make(
        [&] { test_util::RemoveTestFiles(centroid_file); });
    std::vector<char> raw(seg->data_size());
    EXPECT_EQ(raw.size(), seg->fetch(0, raw.data(), raw.size()));
    std::ofstream out(centroid_file, std::ios::binary | std::ios::trunc);
    out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
    out.close();
    auto cst = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    EXPECT_NE(nullptr, cst);
    EXPECT_EQ(0, cst->init({}));
    EXPECT_EQ(0, cst->open(centroid_file, false));
    core::IndexMeta saved;
    EXPECT_EQ(0, core::IndexHelper::DeserializeFromStorage(cst.get(), &saved));
    return saved.reformer_params().get_as_float("mips.reformer.l2_norm");
  };
  const float retried_norm = read_l2_norm(retry_path);
  const float fresh_norm = read_l2_norm(fresh_path);
  EXPECT_NEAR(1.0f, fresh_norm, 1e-3f);
  EXPECT_NEAR(fresh_norm, retried_norm, 1e-3f);

  auto query = IVFQueryParamBuilder().with_nprobe(1).with_topk(1).build();
  for (const auto *q : {&pos, &neg}) {
    SearchResult retried_res, fresh_res;
    ASSERT_EQ(0, retried->search(VectorData{DenseVector{q->data()}}, query,
                                 &retried_res));
    ASSERT_EQ(0, fresh->search(VectorData{DenseVector{q->data()}}, query,
                               &fresh_res));
    ASSERT_EQ(1U, retried_res.doc_list_.size());
    ASSERT_EQ(1U, fresh_res.doc_list_.size());
    EXPECT_NEAR(1.0f, fresh_res.doc_list_[0].score(), 1e-2f);
    EXPECT_NEAR(fresh_res.doc_list_[0].score(),
                retried_res.doc_list_[0].score(), 1e-2f);
  }
  ASSERT_EQ(0, retried->close());
  ASSERT_EQ(0, fresh->close());
}

TEST(IVFPqStorage, NewIndexReusesEncodingWorkspaceUnderTightBudget) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  const std::string path = "ivf_pq_new_workspace.index";
  test_util::RemoveTestFiles(path);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));

  constexpr uint32_t dim = 96, rows = 65;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("Cosine", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", 8U);
  params.set("thread_count", 1U);
  meta.set_quantizer("PqFastQuantizer", 0, params);
  auto pq = core::IndexFactory::CreateQuantizer(meta.quantizer_name());
  ASSERT_TRUE(pq);
  ASSERT_EQ(0, pq->init(meta, params));
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  std::mt19937 rng(1043);
  std::normal_distribution<float> value;
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < rows; ++i) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = value(rng);
    input->emplace(i, row);
  }

  ailego::Params options;
  options.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  options.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, options, pq));
  ASSERT_EQ(0, builder.train({}, input));
  ASSERT_EQ(0, builder.build({}, input));
  ASSERT_EQ(ailego::AllocationBudget::kWorkspace, pq->memory_policy());
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  ASSERT_TRUE(dumper);
  ASSERT_EQ(0, dumper->create(path));

  // One cosine scratch row must serve both full blocks and the final tail.
  const auto scratch = AllocationProbe::Measure<turbo::PqModel::Vector<uint8_t>>(
      [&](auto &v) { v.resize(dim * sizeof(float)); });
  AllocationProbe probe{scratch, false, 0};
  probe.aligned = true;
  constexpr size_t room = 32UL << 10;
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation pressure;
  pressure.add(pool.available() - room);
  ASSERT_EQ(0, probe.run([&] { return builder.dump(dumper); }));
  EXPECT_EQ(1, probe.hits.load());
  EXPECT_EQ(rows, builder.stats().dumped_count());
  ASSERT_EQ(0, dumper->close());
}

TEST(IVFPqStorage, OverwriteReservesEncodingWorkspaceBeforeTruncate) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr auto bp = StorageOptions::StorageType::kBufferPool;
  constexpr auto mmap = StorageOptions::StorageType::kMMAP;
  static constexpr uint32_t dim = 24, rows = 4099;
  const std::string path = "ivf_pq_overwrite_retry.index";
  auto contents = [&] {
    std::ifstream file(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), {});
  };
  auto add_rows = [&](const Index::Pointer &index, uint32_t count) {
    std::mt19937 random(963);
    std::normal_distribution<float> value;
    std::array<float, dim> row;
    for (uint32_t i = 0; i < count; ++i) {
      for (auto &v : row) v = value(random);
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
    }
  };
  struct Case {
    const char *name;
    int bits;
    bool fast_scan;
    bool opq;
    MetricType metric;
  };
  for (const auto &item : {
           Case{"Cosine PQ8", 8, false, false, MetricType::kCosine},
           Case{"Cosine PQ4", 4, false, false, MetricType::kCosine},
           Case{"Cosine FastScan", 4, true, false, MetricType::kCosine},
           Case{"OPQ", 4, false, true, MetricType::kL2sq},
           Case{"Cosine OPQ", 8, false, true, MetricType::kCosine},
       }) {
    SCOPED_TRACE(item.name);
    test_util::RemoveTestFiles(path);
    auto cleanup =
        ailego::ScopeGuard::Make([&] { test_util::RemoveTestFiles(path); });
    PqQuantizerParam pq(6, item.bits, item.opq);
    pq.fast_scan = item.fast_scan;
    pq.opq_iter = pq.opq_pq_iter = 1;
    auto params = IVFIndexParamBuilder()
                      .with_dimension(dim)
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(item.metric)
                      .with_n_list(1)
                      .with_n_iters(1)
                      .with_quantizer_param(pq)
                      .build();
    auto seed = IndexFactory::CreateAndInitIndex(*params);
    ASSERT_TRUE(seed);
    ASSERT_EQ(0, seed->open(path, {mmap, true}));
    ASSERT_NO_FATAL_FAILURE(add_rows(seed, kPqCount));
    ASSERT_EQ(0, seed->train());
    auto quantizer = std::static_pointer_cast<core::IVFStreamer>(
                         seed->index_searcher())->quantizer();
    ASSERT_TRUE(quantizer);
    ASSERT_EQ(0, seed->close());
    const auto original = contents();
    ASSERT_FALSE(original.empty());

    auto target = IndexFactory::CreateAndInitIndex(*params);
    ASSERT_TRUE(target);
    ASSERT_EQ(0, target->open(path, {bp, true}));
    ASSERT_NO_FATAL_FAILURE(add_rows(target, rows));
    // The first record table holds labels. Reject the second (dump keys)
    // to isolate the completed build from training's higher memory peak.
    using Records = ailego::BudgetedVector<core::IVFBuildRecords::Record>;
    AllocationProbe stop{AllocationProbe::Measure<Records>(
                             [&](auto &v) { v.resize(rows); }),
                         false, 2};
    stop.aligned = true;
    ASSERT_EQ(core::IndexError_NoMemory,
              stop.run([&] { return target->train(); }));
    ASSERT_EQ(2, stop.hits.load());
    ASSERT_TRUE(original == contents());
    {
      // Measure actual charges, including allocator headers and packing.
      // For Cosine + OPQ allow one input copy but no rotation buffer.
      ailego::MemoryReservation pressure;
      {
        core::IVFDumper buffers(quantizer->meta(), nullptr, 1, 32, quantizer,
                                true, rows);
        ASSERT_EQ(0, buffers.reserve_keys(rows, {}));
        buffers.prepare_overwrite(rows, 0);
        ailego::BudgetedVector<char> code(
            quantizer->quantized_datapoint_vector_length());
        ailego::BudgetedVector<float> input;
        if (item.opq && item.metric == MetricType::kCosine) input.resize(dim);
        pressure.add(pool.capacity() - pool.used());
      }
      EXPECT_EQ(core::IndexError_NoMemory, target->train());
      EXPECT_TRUE(original == contents());
    }
    auto reader = IndexFactory::CreateAndInitIndex(*params);
    ASSERT_TRUE(reader);
    const int status = reader->open(path, {mmap, false, true});
    EXPECT_EQ(0, status);
    if (status == 0) {
      EXPECT_EQ(kPqCount, reader->get_doc_count());
      ASSERT_EQ(0, reader->close());
    }
    ASSERT_EQ(0, target->train());
    EXPECT_EQ(rows, target->get_doc_count());
    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, reader->open(path, {bp, false, true}));
    EXPECT_EQ(rows, reader->get_doc_count());
    ASSERT_EQ(0, reader->close());
  }
}

TEST(IVFPqStorage, LabelAllocationFailureReleasesEarlyCodebook) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  const std::string path = "ivf_pq_label_retry.index";
  test_util::RemoveTestFiles(path);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(8UL << 20));

  constexpr uint32_t dim = 256, count = 641;
  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  PqQuantizerParam pq(2, 8, false);
  pq.fast_scan = false;
  auto params = IVFIndexParamBuilder()
                    .with_dimension(dim)
                    .with_data_type(DataType::DT_FP32)
                    .with_metric_type(MetricType::kL2sq)
                    .with_n_list(1)
                    .with_n_iters(1)
                    .with_quantizer_param(pq)
                    .build();
  auto index = IndexFactory::CreateAndInitIndex(*params);
  ASSERT_TRUE(index);
  ASSERT_EQ(0, index->open(path, {storage, true}));
  for (uint32_t i = 0; i < count; ++i) {
    float row[dim];
    for (uint32_t j = 0; j < dim; ++j)
      row[j] = static_cast<float>((i * 13 + j * 7) % 1009) * 0.0005f;
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row}}, i));
  }

  // Skip BufferedInput's ordinal table when its entries match the label
  // record size. Only reject the labels, after PQ has published its model.
  using Record = core::IVFBuildRecords::Record;
  using Ordinal = std::pair<uint32_t, size_t>;
  constexpr int label_hit = sizeof(Ordinal) == sizeof(Record) ? 2 : 1;
  using Records = ailego::BudgetedVector<Record>;
  const auto bytes =
      AllocationProbe::Measure<Records>([&](auto &v) { v.resize(count); });
  AllocationProbe fault{bytes, false, label_hit};
  fault.aligned = true;
  const size_t before = pool.external_used();
  ASSERT_EQ(core::IndexError_NoMemory,
            fault.run([&] { return index->train(); }));
  ASSERT_EQ(label_hit, fault.hits.load());
  EXPECT_FALSE(index->is_trained());
  EXPECT_FALSE(std::ifstream(path).good());
  // The prepared input and IVF centroids survive, but a full PQ8 codebook
  // must not overlap the next training attempt.
  EXPECT_LT(pool.external_used(), before + 256 * dim * sizeof(float));

  ASSERT_EQ(0, index->train());
  ASSERT_TRUE(index->is_trained());
  VectorDataBuffer expected, actual;
  ASSERT_EQ(0, index->fetch(count - 1, &expected));
  ASSERT_EQ(0, index->close());
  ASSERT_EQ(0, index->open(path, {storage, false}));
  ASSERT_EQ(0, index->fetch(count - 1, &actual));
  EXPECT_EQ(std::get<DenseVectorBuffer>(expected.vector_buffer).data,
            std::get<DenseVectorBuffer>(actual.vector_buffer).data);
  ASSERT_EQ(0, index->close());
}

TEST(IVFPqStorage, BufferedOpqRetryAndQueryLifetime) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  constexpr uint32_t dim = 24;
  for (int bits : {8, 4}) {
    SCOPED_TRACE(bits);
    const std::string path = "ivf_opq_retry_" + std::to_string(bits);
    test_util::RemoveTestFiles(path);
    auto cleanup =
        ailego::ScopeGuard::Make([&] { test_util::RemoveTestFiles(path); });
    PqQuantizerParam pq(6, bits, true);
    pq.opq_iter = pq.opq_pq_iter = 1;
    auto params = IVFIndexParamBuilder()
                      .with_dimension(dim)
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kL2sq)
                      .with_n_list(3)
                      .with_n_iters(2)
                      .with_quantizer_param(pq)
                      .build();
    auto index = IndexFactory::CreateAndInitIndex(*params);
    ASSERT_TRUE(index);
    ASSERT_EQ(0, index->open(path, {storage, true}));
    std::vector<float> row(dim);
    std::mt19937 random(963);
    std::normal_distribution<float> value;
    for (uint32_t i = 0; i < kPqCount; ++i) {
      for (auto &v : row) v = value(random);
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
    }
    using Floats = ailego::ConditionalBudgetedVector<float>;
    const auto book = AllocationProbe::Measure<Floats>(
        [&](auto &v) { v.resize(dim * (1u << bits)); });
    if (bits == 8) {
      // The first codebook belongs to training, the second to the reader.
      AllocationProbe fault{book, false, 2};
      fault.aligned = true;
      ASSERT_EQ(core::IndexError_NoMemory,
                fault.run([&] { return index->train(); }));
      EXPECT_EQ(kPqCount, index->get_doc_count());
      EXPECT_EQ(core::IndexError_NoReady, index->flush());

      // An empty mmap HNSW target inspects source metadata before merging.
      // The published IVF source has no reader until train() retries below.
      const auto target_path = path + ".hnsw";
      test_util::RemoveTestFiles(target_path);
      auto remove_target = ailego::ScopeGuard::Make(
          [&] { test_util::RemoveTestFiles(target_path); });
      auto config = HNSWIndexParamBuilder()
                        .with_dimension(dim)
                        .with_data_type(DataType::DT_FP32)
                        .with_metric_type(MetricType::kL2sq)
                        .build();
      auto target = IndexFactory::CreateAndInitIndex(*config);
      ASSERT_TRUE(target);
      constexpr auto mmap = StorageOptions::StorageType::kMMAP;
      ASSERT_EQ(0, target->open(target_path, {mmap, true}));
      EXPECT_EQ(core::IndexError_NoReady,
                target->merge({index}, IndexFilter{}));
      EXPECT_EQ(0u, target->get_doc_count());
      ASSERT_EQ(0, target->close());

      // The dump is already published. Fail storage admission on the retry.
      ailego::MemoryReservation filler;
      filler.add(pool.available());
      EXPECT_EQ(core::IndexError_NoMemory, index->train());
      EXPECT_FALSE(index->is_trained());
      EXPECT_EQ(kPqCount, index->get_doc_count());
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(kPqCount, index->get_doc_count());
    ASSERT_EQ(0, index->close());
    EXPECT_EQ(baseline, pool.external_used());
    {
      ailego::MemoryReservation filler;
      filler.add(pool.available());
      EXPECT_EQ(core::IndexError_NoMemory, index->open(path, {storage, false}));
    }

    // Loading a saved model needs one codebook and one rotation, no QR.
    const auto matrix =
        AllocationProbe::Measure<Floats>([&](auto &v) { v.resize(dim * dim); });
    for (size_t size : {book, matrix}) {
      AllocationProbe load{size, false, 2};
      load.aligned = true;
      ASSERT_EQ(0,
                load.run([&] { return index->open(path, {storage, false}); }));
      EXPECT_EQ(1, load.hits.load());
      if (size == book) ASSERT_EQ(0, index->close());
    }
    {
      auto ctx = index->index_searcher()->create_context();
      auto *ivf = dynamic_cast<core::IVFSearcherContext *>(ctx.get());
      ASSERT_NE(nullptr, ivf);
      const auto &entity = ivf->entity();
      const size_t lut = entity->quantizer()->quantized_query_vector_length();
      const size_t before = pool.external_used();
      core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, dim);
      ASSERT_EQ(0, entity->bind_query(row.data(), meta));
      EXPECT_GE(pool.external_used(), before + lut);
      EXPECT_LT(pool.external_used(), before + 2 * lut);
      auto first = entity->query_distance();
      std::string saved(first.query_storage());
      std::fill(row.begin(), row.end(), 0.0f);
      ASSERT_EQ(0, entity->bind_query(row.data(), meta));
      ctx->reset();
      EXPECT_EQ(saved, first.query_storage());
      first = {};
      EXPECT_EQ(before, pool.external_used());
    }

    VectorDataBuffer result;
    ASSERT_EQ(0, index->fetch(7, &result));
    const auto scratch =
        AllocationProbe::Measure<Floats>([&](auto &v) { v.resize(dim); });
    AllocationProbe decode{scratch, false, 1};
    decode.aligned = true;
    EXPECT_EQ(core::IndexError_NoMemory,
              decode.run([&] { return index->fetch(7, &result); }));
    EXPECT_EQ(0, index->fetch(7, &result));
    EXPECT_EQ(core::IndexError_NoExist, index->fetch(kPqCount, &result));
    ASSERT_EQ(0, index->close());
    EXPECT_EQ(baseline, pool.external_used());
  }
}

TEST(IVFPqStorage, InternalIdsAllocationFailureCanRetry) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  const std::string path = "ivf_pq_internal_ids_oom.index";
  test_util::RemoveTestFiles(path);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  auto params = IVFIndexParamBuilder()
                    .with_dimension(kPqDimension)
                    .with_data_type(DataType::DT_FP32)
                    .with_metric_type(MetricType::kL2sq)
                    .with_n_list(3)
                    .with_n_iters(2)
                    .with_quantizer_param(PqQuantizerParam(3, 8, false))
                    .build();
  auto index = IndexFactory::CreateAndInitIndex(*params);
  ASSERT_TRUE(index);
  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  ASSERT_EQ(0, index->open(path, {storage, true}));
  std::mt19937 random(963);
  std::normal_distribution<float> value;
  std::array<float, kPqDimension> row;
  const VectorData input{DenseVector{row.data()}};
  for (uint32_t i = 0; i < kPqCount; ++i) {
    for (auto &v : row) v = value(random);
    ASSERT_EQ(0, index->add(input, i));
  }
  ASSERT_EQ(0, index->train());

  constexpr size_t kLimit = 113;
  auto query = IVFQueryParamBuilder().with_nprobe(3).with_topk(kLimit).build();
  SearchResult expected;
  ASSERT_EQ(0, index->search(input, query, &expected));
  ASSERT_EQ(kLimit, expected.doc_list_.size());

  // Each worker starts with empty thread-local ID and score buffers.
  const auto heap_bytes =
      AllocationProbe::VectorBytes<core::IndexDocument>(kLimit);
  const auto id_bytes = AllocationProbe::VectorBytes<uint64_t>(kLimit);
  const auto score_bytes = AllocationProbe::VectorBytes<float>(kLimit);
  for (size_t bytes : {heap_bytes, id_bytes, score_bytes}) {
    std::array<int64_t, kLimit> ids;
    std::array<float, kLimit> scores;
    std::thread worker([&] {
      SCOPED_TRACE(bytes);
      auto search = [&] {
        return index->search_internal_ids(input, query, ids.data(),
                                          scores.data());
      };
      AllocationProbe fault{bytes, false, 1};
      int status = 0;
      ASSERT_NO_THROW(status = fault.run(search));
      EXPECT_EQ(core::IndexError_NoMemory, status);
      EXPECT_EQ(1, fault.hits.load());
      ASSERT_EQ(0, search());
      for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(static_cast<int64_t>(expected.doc_list_[i].key()), ids[i]);
        EXPECT_FLOAT_EQ(expected.doc_list_[i].score(), scores[i]);
      }
    });
    worker.join();
  }
  ASSERT_EQ(0, index->close());
}

TEST(IVFPqStorage, ReusesBufferedContextsUntilCloseOrWorkerExit) {
  // Observe the actual search context without keeping it alive.
  struct ObservedIndex : IVFIndex {
    using Index::init;
    using Index::storage_;
    std::weak_ptr<core::IVFEntity> last_entity;
    AllocationProbe *collect_fault{nullptr};

    int _collect_dense_result(const VectorData &query,
                              const core::IndexQueryMeta &meta,
                              const BaseIndexQueryParam::Pointer &params,
                              SearchResult *result,
                              core::IndexContext::Pointer &context) override {
      last_entity = static_cast<core::IVFSearcherContext &>(*context).entity();
      auto collect = [&] {
        return IVFIndex::_collect_dense_result(query, meta, params, result,
                                               context);
      };
      return collect_fault ? collect_fault->run(collect) : collect();
    }
  };
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  const std::string path = "ivf_pq_worker.index";
  test_util::RemoveTestFiles(path);
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  const auto baseline = pool.external_used();
  constexpr auto storage = StorageOptions::StorageType::kBufferPool;
  auto params = IVFIndexParamBuilder()
                    .with_dimension(kPqDimension)
                    .with_data_type(DataType::DT_FP32)
                    .with_metric_type(MetricType::kL2sq)
                    .with_n_list(3)
                    .with_n_iters(2)
                    .with_quantizer_param(PqQuantizerParam(3, 8, false))
                    .build();
  auto observed = std::make_shared<ObservedIndex>();
  ASSERT_EQ(0, observed->init(*params));
  Index::Pointer index = observed;
  ASSERT_EQ(0, index->open(path, {storage, true}));
  std::vector<float> row(kPqDimension);
  std::mt19937 random(963);
  std::normal_distribution<float> value;
  for (uint32_t i = 0; i < kPqCount; ++i) {
    for (auto &v : row) v = value(random);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, i));
  }
  ASSERT_EQ(0, index->train());
  const auto loaded = pool.external_used();
  // A second search must borrow and return the same entity.
  std::thread repeat([&] {
    auto query =
        IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqTopK).build();
    SearchResult result;
    const VectorData input{DenseVector{row.data()}};
    ASSERT_EQ(0, index->search(input, query, &result));
    auto first = observed->last_entity;
    std::array<int64_t, kPqTopK> ids;
    ASSERT_EQ(0, index->search_internal_ids(input, query, ids.data(), nullptr));
    ASSERT_EQ(0, index->search(input, query, &result));
    ASSERT_FALSE(first.expired());
    EXPECT_EQ(first.lock(), observed->last_entity.lock());
  });
  repeat.join();
  EXPECT_TRUE(observed->last_entity.expired());
  EXPECT_EQ(loaded, pool.external_used());

  // Check before the calling thread exits or another fallback replaces its
  // result. The ID-only API must not retain fetched rows after close.
  auto check_fallback = [&](bool linear) {
    SCOPED_TRACE(linear);
    std::weak_ptr<ailego::VecBufferPool> pages =
        observed->storage_->vec_buffer_pool();
    ASSERT_FALSE(pages.expired());
    auto query = IVFQueryParamBuilder()
                     .with_nprobe(3)
                     .with_topk(1)
                     .with_fetch_vector(true)
                     .build();
    query->is_linear = linear;
    if (!linear) {
      query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 1);
    }
    const VectorData input{DenseVector{row.data()}};
    {
      SearchResult expected;
      ASSERT_EQ(0, index->search(input, query, &expected));
      ASSERT_EQ(1u, expected.doc_list_.size());
      ASSERT_EQ(1u, expected.reverted_vector_list_.size());
      int64_t id = -1;
      float score = -1;
      ASSERT_EQ(0, index->search_internal_ids(input, query, &id, &score));
      EXPECT_EQ(static_cast<int64_t>(expected.doc_list_[0].key()), id);
      EXPECT_FLOAT_EQ(expected.doc_list_[0].score(), score);
    }
    ASSERT_EQ(0, index->close());
    EXPECT_TRUE(pages.expired());
  };
  for (bool linear : {false, true}) {
    std::thread(check_fallback, linear).join();
    ASSERT_EQ(0, index->open(path, {storage, false}));
  }

  // Direct search, successful refinement, and an error after acquisition.
  for (float scale : {0.0f, 2.0f, -1.0f}) {
    SCOPED_TRACE(scale);
    auto query =
        IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqTopK).build();
    if (scale != 0) {
      query->refiner_param = std::make_shared<RefinerParam>();
      query->refiner_param->reference_index = index;
      query->refiner_param->scale_factor_ = scale;
    }
    std::promise<int> done;
    std::promise<void> release;
    std::thread worker([&] {
      SearchResult result;
      done.set_value(
          index->search(VectorData{DenseVector{row.data()}}, query, &result));
      release.get_future().wait();
    });
    auto join = ailego::ScopeGuard::Make([&] {
      release.set_value();
      worker.join();
    });
    ASSERT_EQ(scale < 0 ? core::IndexError_InvalidArgument : 0,
              done.get_future().get());
    // Only a successful call can leave an idle context. Close must release
    // it and its model even while the worker stays alive.
    if (scale < 0) {
      EXPECT_EQ(loaded, pool.external_used());
    } else {
      auto entity = observed->last_entity.lock();
      ASSERT_TRUE(entity);
      EXPECT_FALSE(entity->query_distance().valid());
    }
    ASSERT_EQ(0, index->close());
    EXPECT_TRUE(observed->last_entity.expired());
    EXPECT_EQ(baseline, pool.external_used());
    ASSERT_EQ(0, index->open(path, {storage, false}));
    EXPECT_EQ(loaded, pool.external_used());
  }

  // Measure the budgeted scratch token allocated by each provider segment
  // clone. Warm the query context first so its own clones are out of scope.
  auto segment = observed->storage_->get(core::IVF_INVERTED_BODY_SEG_ID);
  ASSERT_TRUE(segment);
  const auto before = pool.external_used();
  auto clone = segment->clone();
  ASSERT_TRUE(clone);
  const auto scratch = pool.external_used() - before;
  ASSERT_GT(scratch, 0u);
  clone.reset();
  segment.reset();

  auto query = IVFQueryParamBuilder()
                   .with_nprobe(3)
                   .with_topk(1)
                   .with_fetch_vector(true)
                   .build();
  query->bf_pks = std::make_shared<std::vector<uint64_t>>(1, 1);
  const VectorData input{DenseVector{row.data()}};
  SearchResult result;
  auto search = [&] { return index->search(input, query, &result); };
  ASSERT_EQ(0, search());
  ASSERT_EQ(1u, result.reverted_vector_list_.size());
  query->filter = std::make_shared<IndexFilter>();
  query->filter->set([](uint64_t) { return true; });
  AllocationProbe fault{scratch, false, 1};
  fault.aligned = true;
  ASSERT_EQ(0, fault.run(search));
  EXPECT_EQ(0, fault.hits.load());
  EXPECT_TRUE(result.doc_list_.empty());
  EXPECT_TRUE(result.reverted_vector_list_.empty());

  query->filter.reset();
  // A hit already owns its posting. Decoding must not clone a provider.
  EXPECT_EQ(0, fault.run(search));
  EXPECT_EQ(0, fault.hits.load());
  ASSERT_EQ(1u, result.reverted_vector_list_.size());
  const auto previous_vector = result.reverted_vector_list_.front();
  // Only fail the result allocation, after search has fetched the posting.
  AllocationProbe decode{AllocationProbe::VectorBytes<std::string>(1), false,
                         1};
  observed->collect_fault = &decode;
  EXPECT_EQ(core::IndexError_NoMemory, search());
  observed->collect_fault = nullptr;
  EXPECT_EQ(1, decode.hits.load());
  ASSERT_EQ(1u, result.reverted_vector_list_.size());
  EXPECT_EQ(previous_vector, result.reverted_vector_list_.front());
  EXPECT_TRUE(observed->last_entity.expired());
  ASSERT_EQ(0, search());
  ASSERT_EQ(1u, result.reverted_vector_list_.size());
  ASSERT_EQ(0, index->close());
}

// Writeback staging and page metadata depend on the storage backend.
uint32_t PagedPqSampleCount(uint32_t dim) {
  for (uint32_t count = 1025; count <= 65536; count = 2 * count - 1) {
    const size_t bytes = 3UL * count * dim * sizeof(float);
    if (bytes > core::TemporaryBufferStorage::EstimatedOverheadBytes(bytes))
      return count;
  }
  return 0;
}

TEST(IVFPqStorage, PreservesSuppliedTrainingOptionsAndDefersSdc) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr uint32_t dim = 24, chunks = 6;
  core::IndexQueryMeta qmeta(core::IndexMeta::DT_FP32, dim);
  auto heap =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  auto buffered = std::make_shared<BufferedInput>(qmeta, "ivf_options.input");
  std::mt19937 rng(963);
  std::normal_distribution<float> value;
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < kPqCount; ++i) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = value(rng);
    heap->emplace(i, row);
    ASSERT_EQ(0, buffered->add(i, row.data()));
  }
  ASSERT_EQ(0, buffered->prepare());

  ailego::Params descriptor;
  descriptor.set("num_chunk", chunks);
  auto training = descriptor;
  training.set("use_zero_mean", true);
  training.set("rotate_type", std::string("opq"));
  training.set("opq_iter", 1U);
  training.set("opq_pq_iter", 1U);
  training.set("thread_count", 2U);
  ailego::Params options;
  options.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");

  for (const auto *name :
       {"PqInt4Quantizer", "PqInt8Quantizer", "PqFastQuantizer"}) {
    SCOPED_TRACE(name);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    meta.set_quantizer(name, 0, descriptor);
    for (bool pooled : {false, true}) {
      SCOPED_TRACE(pooled);
      core::IndexHolder::Pointer input = heap;
      if (pooled) input = buffered;
      auto pq = core::IndexFactory::CreateQuantizer(name);
      ASSERT_TRUE(pq);
      ASSERT_EQ(0, pq->init(meta, training));
      // init already includes the rotation. Training adds the global mean.
      const size_t expected = pq->serialized_size() + dim * sizeof(float);
      auto builder = core::IndexFactory::CreateBuilder("IVFBuilder");
      ASSERT_TRUE(builder);
      ASSERT_EQ(0, builder->init(meta, options, pq));
      ASSERT_EQ(0, builder->train(input));
      const size_t k =
          dynamic_cast<turbo::PqInt8Quantizer *>(pq.get()) ? 256 : 16;
      const size_t table =
          AllocationProbe::Measure<turbo::PqModel::Vector<float>>(
              [&](auto &v) { v.resize(chunks * k * k); });
      AllocationProbe sdc{table, false, 0};
      sdc.aligned = true;
      ASSERT_EQ(0, sdc.run([&] { return builder->build(input); }));
      EXPECT_EQ(0, sdc.hits.load());
      std::string model;
      ASSERT_EQ(0, pq->serialize(&model));
      ASSERT_EQ(expected, model.size());
      const std::string path = "ivf_pq_dump_size.index";
      test_util::RemoveTestFiles(path);
      auto cleanup =
          ailego::ScopeGuard::Make([&] { test_util::RemoveTestFiles(path); });
      auto dumper = core::IndexFactory::CreateDumper("FileDumper");
      ASSERT_TRUE(dumper);
      ASSERT_EQ(0, dumper->create(path));
      core::IVFDumper postings(pq->meta(), dumper, 1);
      ASSERT_EQ(0, postings.dump_turbo_quantizer(pq));
      EXPECT_EQ(core::IVFUtility::AlignedSize(model.size()),
                postings.dumped_size());
      ASSERT_EQ(0, dumper->close());
      auto loaded = core::IndexFactory::CreateQuantizer(name);
      ASSERT_TRUE(loaded);
      ASSERT_EQ(0, loaded->configure(meta, descriptor));
      ASSERT_EQ(0, loaded->deserialize(model));
      std::string saved;
      ASSERT_EQ(0, loaded->serialize(&saved));
      EXPECT_TRUE(model == saved);

      if (pq->type() == turbo::QuantizeType::kPQ) {
        // Only explicit graph preparation should allocate the pair table.
        ASSERT_EQ(0, sdc.run([&] { return pq->prepare_build(); }));
        EXPECT_EQ(1, sdc.hits.load());
      }
    }
  }
}

template <typename Pq>
void CheckBufferedSymmetricHandles(const char *name, uint32_t dim, size_t k) {
  SCOPED_TRACE(name);
  constexpr uint32_t chunks = 5;
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", chunks);
  params.set("thread_count", 2U);
  meta.set_quantizer(name, 0, params);
  core::IndexQueryMeta qmeta(core::IndexMeta::DT_FP32, dim);
  auto input = std::make_shared<BufferedInput>(qmeta, "ivf_sdc.input");
  auto other =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  std::mt19937 rng(963);
  std::normal_distribution<float> value;
  ailego::NumericalVector<float> row(dim), first(dim), last(dim);
  for (uint32_t i = 0; i < kPqCount; ++i) {
    for (uint32_t j = 0; j < dim; ++j) row[j] = value(rng);
    if (i == 0) first = row;
    if (i == kPqCount - 1) last = row;
    ASSERT_EQ(0, input->add(i, row.data()));
    for (uint32_t j = 0; j < dim; ++j) row[j] *= 0.01f;
    other->emplace(i, row);
  }
  ASSERT_EQ(0, input->prepare());
  auto pq = std::make_shared<Pq>();
  ASSERT_EQ(0, pq->init(meta, params));
  auto builder = core::IndexFactory::CreateBuilder("IVFBuilder");
  ailego::Params options;
  options.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");
  ASSERT_TRUE(builder);
  ASSERT_EQ(0, builder->init(meta, options, pq));
  ASSERT_EQ(0, builder->train(input));
  ASSERT_EQ(0, builder->build(input));
  builder.reset();

  std::vector<uint8_t> a(pq->quantized_datapoint_vector_length()), b(a.size());
  pq->quantize_data(first.data(), a.data());
  pq->quantize_data(last.data(), b.data());
  const float expected = pq->calc_distance_dp_dp(a.data(), b.data());
  ASSERT_GT(expected, 0.0f);
  const size_t table = AllocationProbe::Measure<turbo::PqModel::Vector<float>>(
      [&](auto &v) { v.resize(chunks * k * k); });
  AllocationProbe allocations{table, false, 0};
  allocations.aligned = true;
  const size_t before = pool.external_used();
  std::vector<turbo::DistanceImpl> handles;
  allocations.run([&] {
    for (int i = 0; i < 16; ++i)
      handles.push_back(pq->sym_distance(a.data(), qmeta));
    return 0;
  });
  EXPECT_EQ(0, allocations.hits.load());
  // Handles share one book. Each owns only its query bytes.
  EXPECT_LT(pool.external_used(), before + dim * k * sizeof(float));
  auto check = [&](const turbo::DistanceImpl &h) {
    ASSERT_TRUE(h.valid());
    EXPECT_FLOAT_EQ(expected, h(b.data()));
    const void *ptr = b.data();
    float result;
    h.batch(&ptr, 1, &result);
    EXPECT_FLOAT_EQ(expected, result);
  };
  check(handles.front());
  AllocationProbe fail{table, false, 1};
  fail.aligned = true;
  EXPECT_EQ(core::IndexError_NoMemory,
            fail.run([&] { return pq->prepare_build(); }));
  EXPECT_FLOAT_EQ(expected, pq->calc_distance_dp_dp(a.data(), b.data()));
  check(handles.front());
  ASSERT_EQ(0, allocations.run([&] { return pq->prepare_build(); }));
  ASSERT_EQ(0, allocations.run([&] { return pq->prepare_build(); }));
  EXPECT_EQ(1, allocations.hits.load());
  auto prepared = pq->sym_distance(a.data(), qmeta);
  const float from_table = prepared(b.data());
  EXPECT_NEAR(expected, from_table, 1e-5f * std::max(1.0f, expected));

  ASSERT_EQ(0, pq->train(other));
  ASSERT_FLOAT_EQ(expected, handles.front()(b.data()));
  std::string replacement;
  ASSERT_EQ(0, pq->serialize(&replacement));
  ASSERT_EQ(0, pq->deserialize(replacement));
  check(handles.back());
  pq.reset();
  for (const auto &handle : handles) check(handle);
  EXPECT_FLOAT_EQ(from_table, prepared(b.data()));
  const size_t retained = pool.external_used();
  handles.clear();
  EXPECT_GE(retained, pool.external_used() + dim * k * sizeof(float));
}

TEST(IVFPqStorage, SymmetricHandlesRetainCodebookWithoutBuildingTables) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  // Odd packed code length for PQ4 and non-uniform chunk widths for PQ8.
  CheckBufferedSymmetricHandles<turbo::PqInt4Quantizer>("PqInt4Quantizer", 40,
                                                        16);
  CheckBufferedSymmetricHandles<turbo::PqInt8Quantizer>("PqInt8Quantizer", 43,
                                                        256);
}

TEST(IVFPqStorage, BufferedRebuildPublishesOnlyOnSuccess) {
  auto &pool = ailego::PoolPayloadBudget::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });

  constexpr uint32_t dim = 128;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", 8U);
  params.set("thread_count", 2U);
  meta.set_quantizer("PqInt8Quantizer", 0, params);
  auto input = std::make_shared<BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, dim), "ivf_rebuild.input");
  std::mt19937 rng(963);
  std::normal_distribution<float> value;
  ailego::NumericalVector<float> row(dim);
  auto seed =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  const auto count = PagedPqSampleCount(dim);
  ASSERT_GT(count, 0U);
  for (size_t i = 0; i < count; ++i) {
    for (size_t j = 0; j < dim; ++j) row[j] = value(rng);
    if (i < kPqCount) seed->emplace(i, row);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  auto original = core::IndexFactory::CreateQuantizer(meta.quantizer_name());
  ASSERT_TRUE(original);
  ASSERT_EQ(0, original->init(meta, params));
  ASSERT_EQ(0, original->train(seed));
  std::string saved;
  ASSERT_EQ(0, original->serialize(&saved));

  using Budget = ailego::AllocationBudget;
  using Bytes = ailego::ConditionalBudgetedVector<uint8_t>;
  for (auto source : {Budget::kHeap, Budget::kWorkspace}) {
    SCOPED_TRACE(static_cast<int>(source));
    auto pq = core::IndexFactory::CreateQuantizer(meta.quantizer_name());
    ASSERT_TRUE(pq);
    pq->set_memory_policy(source);
    ASSERT_EQ(0, pq->configure(meta, params));
    ASSERT_EQ(0, pq->deserialize(saved));
    ailego::Params options;
    options.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "3");
    auto builder = core::IndexFactory::CreateBuilder("IVFBuilder");
    ASSERT_TRUE(builder);
    ASSERT_EQ(0, builder->init(meta, options, pq));
    ASSERT_EQ(0, builder->train(input));

    const size_t book = AllocationProbe::Measure<Bytes>(
        [&](auto &v) { v.resize(dim * 256 * sizeof(float)); });
    AllocationProbe fail{book, false, 1};
    fail.aligned = true;
    EXPECT_EQ(core::IndexError_NoMemory,
              fail.run([&] { return builder->build(input); }));
    EXPECT_EQ(1, fail.hits.load());
    EXPECT_EQ(source, pq->memory_policy());
    std::string after;
    EXPECT_EQ(0, pq->serialize(&after));
    EXPECT_TRUE(saved == after);

    // Both reader policies must page the same input and skip the SDC table.
    const size_t samples = AllocationProbe::Measure<Bytes>(
        [&](auto &v) { v.resize(count * dim * sizeof(float)); });
    AllocationProbe resident{samples, false, 1};
    resident.aligned = true;
    const size_t before = pool.external_used();
    ASSERT_EQ(0, resident.run([&] { return builder->build(input); }));
    EXPECT_EQ(0, resident.hits.load());
    EXPECT_LT(pool.external_used(), before + 8UL * 256 * 256 * sizeof(float));
    EXPECT_EQ(Budget::kWorkspace, pq->memory_policy());
    EXPECT_EQ(0, pq->serialize(&after));
    EXPECT_TRUE(saved != after);

    // Reusing the model with a heap input must release the workspace again.
    auto heap = core::IndexFactory::CreateBuilder("IVFBuilder");
    ASSERT_TRUE(heap);
    ASSERT_EQ(0, heap->init(meta, options, pq));
    ASSERT_EQ(0, heap->train(seed));
    ASSERT_EQ(0, heap->build(seed));
    EXPECT_EQ(Budget::kHeap, pq->memory_policy());
  }
}

TEST(IVFPqStorage, BufferedTrainingAndHeapReloadShareCodebookFormat) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  ASSERT_EQ(0, ailego::PoolPayloadBudget::get_instance().init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  const size_t baseline = pool.external_used();
  constexpr uint32_t dim = 129;
  const auto count = PagedPqSampleCount(dim);
  ASSERT_GT(count, 0U);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set("num_chunk", 4U);
  params.set("thread_count", 2U);
  params.set("precompute_sdc", false);
  std::vector<float> row(dim);
  std::string blob, expected(4, '\0');
  {
    auto input = std::make_shared<BufferedInput>(
        core::IndexQueryMeta(core::IndexMeta::DT_FP32, dim),
        "ivf_pq_scratch.input");
    std::mt19937 rng(963);
    std::normal_distribution<float> values;
    for (uint32_t i = 0; i < count; ++i) {
      for (auto &v : row) v = values(rng);
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    turbo::PqInt8Quantizer pq;
    static bool paged;
    paged = false;
    pq.set_memory_policy(ailego::AllocationBudget::kWorkspace);
    ASSERT_EQ(0, pq.init(meta, params));
    auto scratch = [](size_t bytes, auto *out) {
      const int ret = core::CreatePqScratch(bytes, out);
      paged = *out != nullptr;
      return ret;
    };
    ASSERT_EQ(0, turbo::PqTraining::Train(pq, input, 2, scratch));
    ASSERT_TRUE(paged);
    ASSERT_EQ(0, pq.serialize(&blob));
    pq.quantize_data(row.data(), expected.data());
  }
  EXPECT_EQ(baseline, pool.external_used());
  auto heap = core::IndexFactory::CreateQuantizer("PqInt8Quantizer");
  ASSERT_NE(nullptr, heap);
  ASSERT_EQ(0, heap->init(meta, params));
  ASSERT_EQ(0, heap->deserialize(blob));
  std::string actual(4, '\0');
  heap->quantize_data(row.data(), actual.data());
  EXPECT_EQ(expected, actual);
  EXPECT_EQ(baseline, pool.external_used());
}

TEST(IVFPqStorage, PackedBlocksAcrossPages) {
  const std::string path = "ivf_pq_cross_page.index";
  struct Cleanup {
    std::string path;
    ~Cleanup() {
      test_util::RemoveTestFiles(path);
      test_util::RemoveTestFiles(path + ".merged");
    }
  } cleanup{path};
  // Five chunks produce 96-byte blocks. The posting body exceeds a 16 KiB
  // page and the block stride does not divide either 4 KiB or 16 KiB pages.
  PqQuantizerParam pq(5, 4);
  pq.fast_scan = true;
  auto config = IVFIndexParamBuilder()
                    .with_dimension(30)
                    .with_data_type(DataType::DT_FP32)
                    .with_metric_type(MetricType::kL2sq)
                    .with_n_list(7)
                    .with_n_iters(3)
                    .with_quantizer_param(pq)
                    .build();
  auto mmap = IndexFactory::CreateAndInitIndex(*config);
  ASSERT_NE(nullptr, mmap);
  ASSERT_EQ(0, mmap->open(path, {StorageOptions::StorageType::kMMAP, true}));
  std::mt19937 random(905);
  std::normal_distribution<float> value(0.0f, 1.0f);
  std::vector<float> vector(30);
  for (uint32_t id = 0; id < 8193; ++id) {
    for (auto &v : vector) v = value(random);
    ASSERT_EQ(0, mmap->add(VectorData{DenseVector{vector.data()}}, id));
  }
  ASSERT_EQ(0, mmap->train());
  auto pooled = IndexFactory::CreateAndInitIndex(*config);
  ASSERT_EQ(
      0, pooled->open(path, {StorageOptions::StorageType::kBufferPool, false}));
  auto run = [&](const Index::Pointer &index, uint32_t nprobe, bool filtered,
                 float radius = 0.0f) {
    auto param = IVFQueryParamBuilder()
                     .with_nprobe(nprobe)
                     .with_topk(8193)
                     .with_radius(radius)
                     .build();
    if (filtered) {
      param->filter = std::make_shared<IndexFilter>();
      param->filter->set([](uint64_t id) { return id % 7 == 0; });
    }
    SearchResult result;
    EXPECT_EQ(0, index->search(VectorData{DenseVector{vector.data()}}, param,
                               &result));
    std::map<uint64_t, float> scores;
    for (const auto &doc : result.doc_list_)
      scores.emplace(doc.key(), doc.score());
    return scores;
  };
  for (uint32_t nprobe : {1u, 7u, 0u}) {
    SCOPED_TRACE(nprobe);
    for (bool filtered : {false, true}) {
      SCOPED_TRACE(filtered);
      auto expected = run(mmap, nprobe, filtered);
      ASSERT_FALSE(expected.empty());
      if (nprobe == 7 && !filtered) EXPECT_EQ(8193u, expected.size());
      if (nprobe == 1 || nprobe == 0) EXPECT_LT(expected.size(), 8193u);
      for (int pass = 0; pass < 3; ++pass) {
        // Cold contiguous reads and warm resident page spans must agree.
        EXPECT_EQ(expected, run(pooled, nprobe, filtered));
      }
    }
  }
  auto all_scores = run(mmap, 7, false);
  // Restricted-key scoring must retain complete packed blocks across pages.
  auto candidates = IVFQueryParamBuilder().with_topk(8193).build();
  candidates->bf_pks = std::make_shared<std::vector<uint64_t>>();
  for (const auto &entry : all_scores) {
    if (entry.first % 3 == 0) candidates->bf_pks->push_back(entry.first);
  }
  candidates->bf_pks->push_back(10000);  // Missing keys are ignored.
  for (const auto &index : {mmap, pooled}) {
    SearchResult selected;
    ASSERT_EQ(0, index->search(VectorData{DenseVector{vector.data()}},
                               candidates, &selected));
    ASSERT_EQ(candidates->bf_pks->size() - 1, selected.doc_list_.size());
    for (const auto &doc : selected.doc_list_) {
      EXPECT_EQ(0u, doc.key() % 3);
      EXPECT_FLOAT_EQ(all_scores.at(doc.key()), doc.score());
    }
  }
  run(pooled, 7, false, 1.0f);
  EXPECT_EQ(all_scores, run(pooled, 7, false));
  auto merged = IndexFactory::CreateAndInitIndex(*config);
  ASSERT_EQ(0, merged->open(path + ".merged",
                            {StorageOptions::StorageType::kBufferPool, true}));
  ASSERT_EQ(0, merged->merge({pooled}, IndexFilter{}));
  EXPECT_EQ(8193u, merged->get_doc_count());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, merged->fetch(8192, &fetched));
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                        vector.size() * sizeof(float)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  EXPECT_EQ(8193u, run(merged, 7, false).size());
  ASSERT_EQ(0, merged->close());
  ASSERT_EQ(0, pooled->close());
  ASSERT_EQ(0, mmap->close());
}

TEST(IVFPqValidation, InvalidParameters) {
  for (const auto &pq : {PqQuantizerParam(0, 4), PqQuantizerParam(3, 6),
                         PqQuantizerParam(5, 4), PqQuantizerParam(13, 8)}) {
    auto param = IVFIndexParamBuilder()
                     .with_dimension(kPqDimension)
                     .with_data_type(DataType::DT_FP32)
                     .with_metric_type(MetricType::kL2sq)
                     .with_quantizer_param(pq)
                     .build();
    EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*param));
  }
  PqQuantizerParam pq(3, 8);
  pq.fast_scan = true;
  auto param = IVFIndexParamBuilder()
                   .with_dimension(kPqDimension)
                   .with_data_type(DataType::DT_FP32)
                   .with_metric_type(MetricType::kL2sq)
                   .with_quantizer_param(pq)
                   .build();
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*param));
}

}  // namespace
}  // namespace zvec::core_interface
