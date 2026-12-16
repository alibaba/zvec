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
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <sys/wait.h>
#include <unistd.h>
#elif defined(__linux__)
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <ailego/pattern/defer.h>
#include <gtest/gtest.h>
#include <turbo/algorithm/kmeans.h>
#include <turbo/quantizer/common/pq_quantizer/packed_code_quantizer.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/interface/index.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/ivf/ivf_builder.h"
#include "algorithm/ivf/ivf_searcher.h"
#include "interface/indexes/buffered_input.h"
#include "tests/ailego/buffer/pool_payload_budget.h"
#include "tests/lloyd_allocation_probe.h"
#include "tests/test_util.h"
#include "utility/budgeted_input_policy.h"
#include "utility/temporary_buffer_storage.h"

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

TEST(IVFTurboCompatibility, ReopensLegacyFp32File) {
  const std::string path = "ivf_turbo_legacy_fp32.index";
  test_util::RemoveTestFiles(path);
  core::IndexMeta meta;
  meta.set_meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params params;
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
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
  ASSERT_EQ(0, index->search(
                   VectorData{DenseVector{vector.data()}},
                   IVFQueryParamBuilder().with_topk(1).with_nprobe(1).build(),
                   &result));
  ASSERT_EQ(1U, result.doc_list_.size());
  EXPECT_EQ(29U, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0.0f, result.doc_list_[0].score());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(29, &fetched));
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                        kDimension * sizeof(float)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());
  test_util::RemoveTestFiles(path);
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
    ASSERT_EQ(0, pool.init((dim == 8192 ? 24UL : 22UL) << 20));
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
      if (paged) {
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

constexpr uint32_t kTrainingDim = 8192, kTrainingBatch = 32;
constexpr size_t kTrainingBlock = kTrainingBatch * kTrainingDim * sizeof(float);

void CheckIVFTrainingBudget(uint32_t count, size_t room, bool explicit_path) {
  SCOPED_TRACE(::testing::Message() << "rows=" << count << " room=" << room
                                    << " explicit_path=" << explicit_path);
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kTrainingDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  auto input = std::make_shared<BufferedInput>(
      core::IndexQueryMeta(core::IndexMeta::DT_FP32, kTrainingDim),
      "ivf_tail.input");
  std::vector<float> row(kTrainingDim);
  for (uint32_t i = 0; i < count; ++i) {
    row.front() = static_cast<float>(i);
    ASSERT_EQ(0, input->add(i, row.data()));
  }
  ASSERT_EQ(0, input->prepare());
  ASSERT_EQ(0, input->flush());
  ailego::Params level, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  if (explicit_path)
    level.set(core::CLUSTER_TRAINING_STORAGE_PATH, "ivf_tail.training");
  params.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
             level);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  const size_t fixed = pool.external_used() + pool.metadata_used();
  ASSERT_GT(pool.capacity(), fixed + room);
  ailego::MemoryReservation filler;
  filler.add(pool.capacity() - fixed - room);
  EXPECT_EQ(0, builder.train(threads, input));
  EXPECT_EQ(0, input->status());
}

TEST(IVFTraining, ResidentBatchImportAndTailFitOneWorkspace) {
  if (kTrainingBlock >
      ailego::VecBufferPool::metadata_bytes_for_page_count(1, true)) {
    GTEST_SKIP() << "A single block is already paged on this platform";
  }
  // One matrix block and one scratch block fit. Growing the input cache
  // from half a block to a full block would exceed the first budget.
  CheckIVFTrainingBudget(kTrainingBatch,
                         2 * kTrainingBlock + 3 * kTrainingBlock / 8, false);
  // A partial tail fits alongside the reverse transpose, a full cache cannot.
  for (uint32_t tail : {1U, 8U, 16U}) {
    CheckIVFTrainingBudget(kTrainingBatch + tail,
                           2 * kTrainingBlock + 3 * kTrainingBlock / 4, false);
  }
}

TEST(IVFTraining, PagedTailFitsAlongsideOneBatchWorkspace) {
  const size_t room = ailego::PoolPayloadBudget::storage_metadata_bytes(1) +
                      2 * kTrainingBlock + 3 * kTrainingBlock / 4;
  for (bool explicit_path : {false, true}) {
    // Six batches exceed both the resident working set and paging overhead
    // under `room`. An explicit path forces paging even for smaller matrices.
    const uint32_t full = (explicit_path ? 2 : 6) * kTrainingBatch;
    for (uint32_t count : {full, full + 1, full + kTrainingBatch}) {
      CheckIVFTrainingBudget(count, room, explicit_path);
    }
  }
}

TEST(IVFTraining, AutoPagingPrefersResidentWhenPagingCostsMore) {
  struct Case {
    uint32_t count;
    uint32_t dim;
    size_t room;
    uint32_t chain_length;
    bool assumption_free;
  };
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const bool cold_child = std::getenv("ZVEC_COLD_START_CHILD") != nullptr;
  const std::string path =
      cold_child ? "ivf_auto_resident_cold.index" : "ivf_auto_resident.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });

  // Dynamically pick an FP32 256-row dimension whose matrix is just slightly
  // larger than storage overhead + one batch (crossover point), so a naive
  // cost comparison would page and fail under cold-start overhead, while
  // resident fits within `crossover_room`.
  constexpr uint32_t kCrossoverCount = 256U;
  ASSERT_EQ(0, pool.init(32UL << 20));
  uint32_t crossover_dim = 1024U;
  while (crossover_dim < 16384U) {
    const size_t matrix_bytes =
        static_cast<size_t>(kCrossoverCount) * crossover_dim * sizeof(float);
    const size_t batch_bytes =
        static_cast<size_t>(kTrainingBatch) * crossover_dim * sizeof(float);
    const size_t paging_overhead =
        core::TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes) +
        batch_bytes;
    if (matrix_bytes > paging_overhead) break;
    crossover_dim += 2U;
  }
  const size_t crossover_matrix =
      static_cast<size_t>(kCrossoverCount) * crossover_dim * sizeof(float);
  const size_t crossover_batch =
      static_cast<size_t>(kTrainingBatch) * crossover_dim * sizeof(float);
  const size_t crossover_room =
      crossover_matrix + crossover_batch + (200UL << 10);

  const std::vector<Case> cases = {
      {64U, 13824U, (13UL << 20) / 2, 0U, false},
      {64U, 16384U, (13UL << 20) / 2, 0U, false},
      {32U, 32768U, 9UL << 20, 0U, false},
      {kCrossoverCount, crossover_dim, crossover_room, 0U, false},
      {kCrossoverCount, crossover_dim, crossover_room, 32U, false},
      {kCrossoverCount, crossover_dim, crossover_room, 32U, true},
  };
  for (const auto &c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "count=" << c.count << " dim=" << c.dim
                 << " chain=" << c.chain_length << " af=" << c.assumption_free);
    ASSERT_EQ(0, pool.init(32UL << 20));
    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, c.dim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, c.dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
    std::vector<float> row(c.dim);
    for (uint32_t i = 0; i < c.count; ++i) {
      row.front() = static_cast<float>(i);
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());
    const std::string key =
        core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
    ailego::Params level, params;
    level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, c.chain_length);
    level.set(core::OPTKMEANS_CLUSTER_ASSUMPTION_FREE, c.assumption_free);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(key, level);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params));
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    {
      const size_t fixed = pool.external_used() + pool.metadata_used();
      ASSERT_GT(pool.capacity(), fixed + c.room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - c.room);
      ASSERT_EQ(0, builder.train(threads, input));
      ASSERT_EQ(0, input->status());
    }
    ASSERT_EQ(0, builder.build(threads, input));
    EXPECT_EQ(c.count, builder.stats().built_count());
    test_util::RemoveTestFiles(path);
    CheckTrainedIVF(builder, path, key, row.data(), query_meta, c.count - 1);
  }

  if (!cold_child) {
    // 1. Multi-centroid adjacent 1-byte budgets: increasing the budget across
    // the exact resident Lloyd peak must never regress from paging to OOM.
    {
      constexpr uint32_t kMultiCount = 8192U, kMultiDim = 256U,
                         kCentroids = 128;
      ASSERT_EQ(0, pool.init(32UL << 20));
      core::IndexMeta meta(core::IndexMeta::DT_FP32, kMultiDim);
      meta.set_metric("SquaredEuclidean", 0, ailego::Params());
      auto input = std::make_shared<
          core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(kMultiDim);
      ailego::NumericalVector<float> vec(kMultiDim);
      for (uint32_t i = 0; i < kMultiCount; ++i) {
        vec[0] = static_cast<float>(i % kCentroids);
        input->emplace(i, vec);
      }
      const std::string key =
          core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
      ailego::Params level, params;
      level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT,
                 std::to_string(kCentroids));

      const size_t row_bytes = kMultiDim * sizeof(float);
      const size_t matrix_bytes = kMultiCount * row_bytes;
      const size_t batch_bytes = kTrainingBatch * row_bytes;
      const size_t cent_bytes = kCentroids * row_bytes;
      const size_t naive_peak = matrix_bytes + 2 * cent_bytes +
                                kCentroids * kMultiDim * sizeof(double) +
                                batch_bytes;
      const size_t exact_peak =
          ailego::BudgetedStringAllocationBytes(matrix_bytes) +
          2 * ailego::BudgetedStringAllocationBytes(cent_bytes) +
          turbo::NumericalKmeansContext<float, kTrainingBatch,
                                        true>::estimated_bytes(kCentroids,
                                                               kMultiDim) +
          ailego::BudgetedStringAllocationBytes(batch_bytes);
      auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
      for (const size_t room :
           {naive_peak - 1, naive_peak + 3072, exact_peak - 1, exact_peak}) {
        SCOPED_TRACE(::testing::Message() << "multi_centroid room=" << room);
        core::IVFBuilder builder;
        ASSERT_EQ(0, builder.init(meta, params));
        const size_t fixed = pool.external_used() + pool.metadata_used();
        ASSERT_GT(pool.capacity(), fixed + room);
        ailego::MemoryReservation filler;
        filler.add(pool.capacity() - fixed - room);
        ASSERT_EQ(0, builder.train(threads, input));
      }
    }

    // 2. AF-KMC2 sampling heap + bench_probs + scores dominated init phase:
    // resident cannot fit the full AF-KMC2 scratch, so auto-paging must run.
    {
      constexpr uint32_t kAfCount = 65536U, kAfDim = 32U, kAfCentroids = 4U,
                         kAfChain = 4096U;
      ASSERT_EQ(0, pool.init(32UL << 20));
      core::IndexMeta meta(core::IndexMeta::DT_FP32, kAfDim);
      meta.set_metric("SquaredEuclidean", 0, ailego::Params());
      auto input = std::make_shared<
          core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(kAfDim);
      ailego::NumericalVector<float> vec(kAfDim);
      for (uint32_t i = 0; i < kAfCount; ++i) {
        vec[0] = static_cast<float>(i % kAfCentroids);
        input->emplace(i, vec);
      }
      const std::string key =
          core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
      ailego::Params level, params;
      level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, kAfChain);
      level.set(core::OPTKMEANS_CLUSTER_ASSUMPTION_FREE, true);
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT,
                 std::to_string(kAfCentroids));

      const size_t row_bytes = kAfDim * sizeof(float);
      const size_t matrix_alloc =
          ailego::BudgetedStringAllocationBytes(kAfCount * row_bytes);
      const size_t cent_alloc =
          ailego::BudgetedStringAllocationBytes(kAfCentroids * row_bytes);
      const size_t probs_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(kAfCount);
      using SampleItem = std::pair<size_t, double>;
      const size_t heap_alloc =
          ailego::BudgetedAllocator<SampleItem>::allocation_bytes(kAfChain);
      const size_t benches_alloc =
          ailego::BudgetedStringAllocationBytes(kAfChain * row_bytes);
      const size_t batch_alloc =
          ailego::BudgetedStringAllocationBytes(kTrainingBatch * row_bytes);
      const size_t scores_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(kAfChain);
      // k == 4 >= 3: later candidate iterations overlap scores with sampling.
      const size_t exact_init = matrix_alloc + cent_alloc + probs_alloc +
                                heap_alloc + benches_alloc + batch_alloc +
                                2 * scores_alloc;
      const size_t room = exact_init - (64UL << 10);
      auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(meta, params));
      const size_t fixed = pool.external_used() + pool.metadata_used();
      ASSERT_GT(pool.capacity(), fixed + room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - room);
      ASSERT_EQ(0, builder.train(threads, input));
    }

    // 3. Two-centroid K-MC2 and AF-KMC2: the single candidate iteration frees
    // batch (and AF-KMC2's sampling heap) before allocating scores, and
    // chain_length > count clamps benches to count. Budgets between the true
    // resident peak and the over-counted (+scores) peak must stay resident.
    {
      constexpr uint32_t kTwoCentroids = 2U;
      ASSERT_EQ(0, pool.init(32UL << 20));
      core::IndexMeta meta(core::IndexMeta::DT_FP32, crossover_dim);
      meta.set_metric("SquaredEuclidean", 0, ailego::Params());
      auto input = std::make_shared<
          core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(crossover_dim);
      ailego::NumericalVector<float> vec(crossover_dim);
      for (uint32_t i = 0; i < kCrossoverCount; ++i) {
        vec[0] = static_cast<float>(i % kTwoCentroids);
        input->emplace(i, vec);
      }
      const size_t row_bytes = crossover_dim * sizeof(float);
      const size_t matrix_alloc =
          ailego::BudgetedStringAllocationBytes(crossover_matrix);
      const size_t cent_alloc =
          ailego::BudgetedStringAllocationBytes(kTwoCentroids * row_bytes);
      const size_t benches_alloc =
          ailego::BudgetedStringAllocationBytes(kCrossoverCount * row_bytes);
      const size_t batch_alloc =
          ailego::BudgetedStringAllocationBytes(crossover_batch);
      const size_t scores_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(kCrossoverCount);
      const size_t probs_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(kCrossoverCount);
      const size_t bench_probs_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(kCrossoverCount);
      using SampleItem = std::pair<size_t, double>;
      const size_t heap_alloc =
          ailego::BudgetedAllocator<SampleItem>::allocation_bytes(
              kCrossoverCount);
      const size_t kmc2_exact =
          matrix_alloc + cent_alloc + benches_alloc + batch_alloc;
      const size_t afkmc2_exact = matrix_alloc + cent_alloc + probs_alloc +
                                  benches_alloc + bench_probs_alloc +
                                  heap_alloc + batch_alloc;

      const std::string key =
          core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
      auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
      struct TwoCentroidCase {
        uint32_t chain;
        bool assumption_free;
        size_t room;
      };
      const std::vector<TwoCentroidCase> two_cases = {
          {kCrossoverCount, false, kmc2_exact},
          {kCrossoverCount, false, kmc2_exact + scores_alloc / 2},
          {kCrossoverCount, true, afkmc2_exact},
          {kCrossoverCount, true, afkmc2_exact + scores_alloc / 2},
          {kCrossoverCount * 2U, true, afkmc2_exact + scores_alloc / 2},
      };
      for (const auto &tc : two_cases) {
        SCOPED_TRACE(::testing::Message()
                     << "two_centroid chain=" << tc.chain
                     << " af=" << tc.assumption_free << " room=" << tc.room);
        ailego::Params level, params;
        level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
        level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, tc.chain);
        level.set(core::OPTKMEANS_CLUSTER_ASSUMPTION_FREE, tc.assumption_free);
        level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
        params.set(key, level);
        params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT,
                   std::to_string(kTwoCentroids));
        core::IVFBuilder builder;
        ASSERT_EQ(0, builder.init(meta, params));
        const size_t fixed = pool.external_used() + pool.metadata_used();
        ASSERT_GT(pool.capacity(), fixed + tc.room);
        ailego::MemoryReservation filler;
        filler.add(pool.capacity() - fixed - tc.room);
        ASSERT_EQ(0, builder.train(threads, input));
      }
    }

    // 4. Single-centroid non-spherical AF-KMC2 still allocates a batch buffer
    // while `probs` is live when sampling the first centroid.
    {
      constexpr uint32_t kSingleAfCount = 8192U, kSingleAfDim = 256U;
      ASSERT_EQ(0, pool.init(32UL << 20));
      core::IndexMeta meta(core::IndexMeta::DT_FP32, kSingleAfDim);
      meta.set_metric("SquaredEuclidean", 0, ailego::Params());
      auto input = std::make_shared<
          core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(kSingleAfDim);
      ailego::NumericalVector<float> vec(kSingleAfDim);
      for (uint32_t i = 0; i < kSingleAfCount; ++i) {
        vec[0] = static_cast<float>(i);
        input->emplace(i, vec);
      }
      const std::string key =
          core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
      ailego::Params level, params;
      level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 32U);
      level.set(core::OPTKMEANS_CLUSTER_ASSUMPTION_FREE, true);
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");

      const size_t row_bytes = kSingleAfDim * sizeof(float);
      const size_t exact_init =
          ailego::BudgetedStringAllocationBytes(kSingleAfCount * row_bytes) +
          ailego::BudgetedStringAllocationBytes(row_bytes) +
          ailego::BudgetedAllocator<float>::allocation_bytes(kSingleAfCount) +
          ailego::BudgetedStringAllocationBytes(kTrainingBatch * row_bytes);
      auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
      for (const size_t room :
           {size_t{8445472}, exact_init - 1, exact_init, exact_init + 4096}) {
        SCOPED_TRACE(::testing::Message() << "single_af room=" << room);
        core::IVFBuilder builder;
        ASSERT_EQ(0, builder.init(meta, params));
        const size_t fixed = pool.external_used() + pool.metadata_used();
        ASSERT_GT(pool.capacity(), fixed + room);
        ailego::MemoryReservation filler;
        filler.add(pool.capacity() - fixed - room);
        ASSERT_EQ(0, builder.train(threads, input));
      }
    }
  }

  // Re-run in a clean child process so process-global eviction queues and page
  // allocators start genuinely cold.
#if defined(__APPLE__) || defined(__linux__)
  if (!cold_child) {
    char exe_buf[4096]{};
    bool have_exe = false;
#if defined(__APPLE__)
    uint32_t exe_len = sizeof(exe_buf);
    have_exe = _NSGetExecutablePath(exe_buf, &exe_len) == 0;
#else
    ssize_t exe_len = readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (exe_len > 0) {
      exe_buf[exe_len] = '\0';
      have_exe = true;
    }
#endif
    ASSERT_TRUE(have_exe);
    const pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      setenv("ZVEC_COLD_START_CHILD", "1", 1);
      execl(exe_buf, exe_buf,
            "--gtest_filter=IVFTraining."
            "AutoPagingPrefersResidentWhenPagingCostsMore",
            nullptr);
      _exit(127);
    }
    int status = 0;
    ASSERT_EQ(pid, waitpid(pid, &status, 0));
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(0, WEXITSTATUS(status));
  }
#endif
}

TEST(IVFTraining, BufferedInputImportBoundaryAndRetry) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_buffered_import_boundary.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  constexpr size_t kTrainingBatch = 32U;
  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";

  // 1. BufferedInput resident/paged boundaries across row widths < 1 page,
  // == 1 page, and > 1 page. Dynamically pick 32-aligned counts from
  // EstimatedOverheadBytes() so auto-paging is feasible on both 4 KiB and
  // 16 KiB page platforms.
  struct RowWidthCase {
    const char *label;
    uint32_t dim;
  };
  const uint32_t page_floats =
      static_cast<uint32_t>(page_bytes / sizeof(float));
  const std::vector<RowWidthCase> width_cases = {
      {"lt_page", 256U},
      {"eq_page", page_floats},
      {"gt_page", page_floats + 256U},
  };
  for (const auto &wc : width_cases) {
    SCOPED_TRACE(wc.label);
    ASSERT_EQ(0, pool.init(64UL << 20));
    const size_t row_bytes = static_cast<size_t>(wc.dim) * sizeof(float);
    const size_t batch_alloc =
        ailego::BudgetedStringAllocationBytes(kTrainingBatch * row_bytes);
    const size_t cent_alloc = ailego::BudgetedStringAllocationBytes(row_bytes);
    const size_t context_alloc =
        turbo::NumericalKmeansContext<float, kTrainingBatch,
                                      true>::estimated_bytes(1, wc.dim);
    const size_t reader_alloc =
        ailego::BudgetedMappedBuffer::charged_bytes(row_bytes) + page_bytes;

    // Pick a 32-aligned count large enough that matrix_alloc exceeds
    // paging_overhead and paged training comfortably fits below resident_peak.
    uint32_t count = kTrainingBatch;
    while (count < 65536U) {
      const size_t matrix_bytes = static_cast<size_t>(count) * row_bytes;
      const size_t matrix_alloc =
          ailego::BudgetedStringAllocationBytes(matrix_bytes);
      const size_t storage_overhead =
          core::TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes);
      const size_t paging_overhead = storage_overhead + batch_alloc;
      const size_t paged_need =
          storage_overhead + 2 * batch_alloc + reader_alloc + (512UL << 10);
      if (matrix_alloc > paging_overhead &&
          matrix_alloc + batch_alloc + page_bytes > paged_need) {
        break;
      }
      count += kTrainingBatch;
    }
    const size_t matrix_alloc =
        ailego::BudgetedStringAllocationBytes(count * row_bytes);
    const size_t naive_import = matrix_alloc + batch_alloc + page_bytes;
    const size_t exact_import = matrix_alloc + batch_alloc + reader_alloc;
    const size_t init_peak = matrix_alloc + cent_alloc + batch_alloc;
    const size_t lloyd_peak =
        matrix_alloc + 2 * cent_alloc + context_alloc + batch_alloc;
    const size_t exact_resident =
        std::max({exact_import, init_peak, lloyd_peak});

    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, wc.dim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, wc.dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    test_util::RemoveTestFiles(path);
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
    std::vector<float> row(wc.dim);
    for (uint32_t i = 0; i < count; ++i) {
      row.front() = static_cast<float>(i);
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());

    ailego::Params level, params;
    level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(key, level);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);

    std::vector<size_t> rooms = {exact_resident - 1, exact_resident,
                                 exact_resident + 1};
    if (exact_import >= exact_resident) {
      rooms.push_back(naive_import - 1);
      rooms.push_back(naive_import);
      rooms.push_back(naive_import + 1);
    }
    for (const size_t room : rooms) {
      SCOPED_TRACE(::testing::Message()
                   << wc.label << " count=" << count << " room=" << room);
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(meta, params));
      const size_t fixed = pool.external_used() + pool.metadata_used();
      ASSERT_GT(pool.capacity(), fixed + room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - room);
      ASSERT_EQ(0, builder.train(threads, input));
      ASSERT_EQ(0, input->status());
    }
  }

  // 2. True BufferedInput read OOM recovery: use a small non-pageable 32-row
  // matrix with enough room for matrix_alloc but not for BufferedInput's row
  // mapping, confirming input->status() records IndexError_NoMemory before
  // releasing budget, resetting status, and completing train/build/search.
  {
    ASSERT_EQ(0, pool.init(32UL << 20));
    constexpr uint32_t kRetryCount = 32U, kRetryDim = 256U;
    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kRetryDim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, kRetryDim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    test_util::RemoveTestFiles(path);
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".input");
    std::vector<float> row(kRetryDim);
    for (uint32_t i = 0; i < kRetryCount; ++i) {
      row.front() = static_cast<float>(i);
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());

    ailego::Params level, params;
    level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(key, level);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);

    const size_t matrix_alloc = ailego::BudgetedStringAllocationBytes(
        kRetryCount * kRetryDim * sizeof(float));
    const size_t read_oom_room = matrix_alloc + page_bytes - 1;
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
    CheckTrainedIVF(builder, path, key, row.data(), query_meta,
                    kRetryCount - 1);
  }

  // 3. Pure in-memory MultiPassIndexHolder needs 0 iterator workspace bytes:
  // a budget where resident fits without a spurious page_bytes surcharge (and
  // paging cannot fit) must succeed.
  {
    ASSERT_EQ(0, pool.init(32UL << 20));
    constexpr uint32_t kDim = 32U;
    const size_t row_bytes = kDim * sizeof(float);
    const size_t batch_alloc =
        ailego::BudgetedStringAllocationBytes(kTrainingBatch * row_bytes);
    uint32_t count = 32U;
    while (count < 262144U) {
      const size_t matrix_bytes = static_cast<size_t>(count) * row_bytes;
      const size_t matrix_alloc =
          ailego::BudgetedStringAllocationBytes(matrix_bytes);
      const size_t paging_overhead =
          core::TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes) +
          batch_alloc;
      if (matrix_alloc > paging_overhead) break;
      count += kTrainingBatch;
    }
    const size_t matrix_alloc =
        ailego::BudgetedStringAllocationBytes(count * row_bytes);
    const size_t cent_alloc = ailego::BudgetedStringAllocationBytes(row_bytes);
    const size_t context_alloc =
        turbo::NumericalKmeansContext<float, kTrainingBatch,
                                      true>::estimated_bytes(1, kDim);
    const size_t exact_resident =
        std::max(matrix_alloc + batch_alloc,
                 matrix_alloc + 2 * cent_alloc + context_alloc + batch_alloc);
    // Strictly below exact_resident + page_bytes (where adding a spurious
    // page_bytes for MultiPassIndexHolder would falsely trigger paging).
    const size_t room = exact_resident + 512U;
    ASSERT_LT(room, exact_resident + page_bytes);

    core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    auto input =
        std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
            kDim);
    ailego::NumericalVector<float> vec(kDim);
    for (uint32_t i = 0; i < count; ++i) {
      vec[0] = static_cast<float>(i);
      input->emplace(i, vec);
    }
    ailego::Params level, params;
    level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
    params.set(key, level);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params));
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    const size_t fixed = pool.external_used() + pool.metadata_used();
    ASSERT_GT(pool.capacity(), fixed + room);
    ailego::MemoryReservation filler;
    filler.add(pool.capacity() - fixed - room);
    ASSERT_EQ(0, builder.train(threads, input));
  }
}

TEST(IVFTraining, ConverterWrappersPreserveBufferedInputWorkspace) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_converter_wrapper_workspace.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(64UL << 20));
  constexpr uint32_t kDim = 256U;
  constexpr size_t kTrainingBatch = 32U;
  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  const size_t raw_row_bytes = kDim * sizeof(float);
  const size_t expected_workspace =
      ailego::BudgetedMappedBuffer::charged_bytes(raw_row_bytes) + page_bytes;

  // 1. Verify every converter wrapper preserves underlying BufferedInput
  // iterator_workspace_bytes() after TrainAndTransform.
  {
    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kDim);
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".wrap");
    std::vector<float> row(kDim);
    for (uint32_t i = 0; i < 64U; ++i) {
      for (uint32_t d = 0; d < kDim; ++d) {
        row[d] = static_cast<float>((i + d) % 19U) * 0.1f + 0.05f;
      }
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());
    ASSERT_EQ(expected_workspace,
              core::HolderIteratorWorkspaceBytes(input.get()));

    struct WrapSpec {
      const char *converter;
      const char *metric;
    };
    const std::vector<WrapSpec> wrappers = {
        {"Int8StreamingConverter", "SquaredEuclidean"},
        {"Int4StreamingConverter", "SquaredEuclidean"},
        {"Int8QuantizerConverter", "SquaredEuclidean"},
        {"Int4QuantizerConverter", "SquaredEuclidean"},
        {"HalfFloatConverter", "SquaredEuclidean"},
        {"CosineFp16Converter", "Cosine"},
        {"MipsConverter", "InnerProduct"},
        {"BinaryConverter", "InnerProduct"},
        {"RawUint8Converter", "SquaredEuclidean"},
        {"UniformUint4Converter", "SquaredEuclidean"},
        {"UniformUint7Converter", "SquaredEuclidean"},
        {"UniformUint8Converter", "SquaredEuclidean"},
    };
    for (const auto &spec : wrappers) {
      SCOPED_TRACE(spec.converter);
      core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
      meta.set_metric(spec.metric, 0, ailego::Params());
      auto conv = core::IndexFactory::CreateConverter(spec.converter);
      ASSERT_NE(nullptr, conv);
      ASSERT_EQ(0, conv->init(meta, ailego::Params()));
      ASSERT_EQ(0, conv->train(input));
      ASSERT_EQ(0, conv->transform(input));
      auto wrapped = conv->result();
      ASSERT_NE(nullptr, wrapped);
      EXPECT_TRUE(core::ShouldBudgetWorkspace(wrapped.get()));
      EXPECT_EQ(expected_workspace,
                core::HolderIteratorWorkspaceBytes(wrapped.get()));
    }
  }

  // 2. End-to-end IVFBuilder::train monotonicity for all four integer
  // quantizer converters across the old (1-page) boundary and the true
  // import peak (-1 / 0 / +1), plus forced paging comparison.
  struct IntConverterCase {
    const char *converter;
    size_t train_row_bytes;
    bool uses_aligned_scratch;
  };
  const std::vector<IntConverterCase> int_cases = {
      {"Int8StreamingConverter", kDim * sizeof(float), true},
      {"Int4StreamingConverter", kDim * sizeof(float), true},
      {"Int8QuantizerConverter", kDim * sizeof(int8_t), false},
      {"Int4QuantizerConverter", (kDim / 2) * sizeof(uint8_t), false},
  };
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);

  for (const auto &ic : int_cases) {
    SCOPED_TRACE(ic.converter);
    ASSERT_EQ(0, pool.init(64UL << 20));
    const size_t batch_alloc = ailego::BudgetedStringAllocationBytes(
        kTrainingBatch * ic.train_row_bytes);
    const size_t aligned_alloc =
        ic.uses_aligned_scratch
            ? ailego::BudgetedAllocator<float>::allocation_bytes(kDim)
            : 0;
    uint32_t count = kTrainingBatch;
    while (count < 131072U) {
      const size_t matrix_bytes =
          static_cast<size_t>(count) * ic.train_row_bytes;
      const size_t matrix_alloc =
          ailego::BudgetedStringAllocationBytes(matrix_bytes);
      const size_t storage_overhead =
          core::TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes);
      const size_t paging_overhead = storage_overhead + batch_alloc;
      const size_t paged_need = storage_overhead + 2 * batch_alloc +
                                expected_workspace + aligned_alloc +
                                (512UL << 10);
      if (matrix_alloc > paging_overhead &&
          matrix_alloc + batch_alloc + page_bytes + aligned_alloc >
              paged_need) {
        break;
      }
      count += kTrainingBatch;
    }

    const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kDim);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    test_util::RemoveTestFiles(path);
    auto input = std::make_shared<BufferedInput>(query_meta, path + ".int");
    std::vector<float> row(kDim);
    for (uint32_t i = 0; i < count; ++i) {
      row[0] = static_cast<float>(i % 64U) * 0.25f;
      row[1] = static_cast<float>((i / 64U) % 64U) * 0.25f;
      ASSERT_EQ(0, input->add(i, row.data()));
    }
    ASSERT_EQ(0, input->prepare());
    ASSERT_EQ(0, input->flush());

    const size_t matrix_alloc =
        ailego::BudgetedStringAllocationBytes(count * ic.train_row_bytes);
    const size_t old_boundary =
        matrix_alloc + batch_alloc + page_bytes + aligned_alloc;
    const size_t exact_import =
        matrix_alloc + batch_alloc + expected_workspace + aligned_alloc;

    auto run_train = [&](size_t room, bool force_paging) {
      ailego::Params level, params;
      level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      if (force_paging) {
        level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".paged");
      }
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
      params.set(core::PARAM_IVF_BUILDER_CONVERTER_CLASS, ic.converter);
      core::IVFBuilder builder;
      EXPECT_EQ(0, builder.init(meta, params));
      const size_t fixed = pool.external_used() + pool.metadata_used();
      EXPECT_GT(pool.capacity(), fixed + room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - room);
      const int ret = builder.train(threads, input);
      EXPECT_EQ(0, input->status());
      return ret;
    };

    for (const size_t room :
         {old_boundary - 1, old_boundary, old_boundary + 1, exact_import - 1,
          exact_import, exact_import + 1}) {
      SCOPED_TRACE(::testing::Message()
                   << ic.converter << " count=" << count << " room=" << room);
      EXPECT_EQ(0, run_train(room, /*force_paging=*/false));
    }
    EXPECT_EQ(0, run_train(old_boundary + 1, /*force_paging=*/true));
  }
}

TEST(IVFTraining, FlatProviderImportBoundaryAndRetry) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_flat_provider_import_boundary.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  constexpr uint32_t kDim = 2048U;
  constexpr size_t kTrainingBatch = 32U;
  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  const size_t row_bytes = kDim * sizeof(float);
  const size_t batch_bytes = kTrainingBatch * row_bytes;
  const size_t batch_alloc = ailego::BudgetedStringAllocationBytes(batch_bytes);
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";

  // Pick a 32-aligned count large enough for auto-paging on both 4 KiB and
  // 16 KiB page platforms (1024 rows = 8 MiB on 16 KiB pages).
  const size_t col_provider_ws =
      core::StorageBlockReadWorkspaceBytes(batch_bytes) +
      ailego::BudgetedAllocator<uint8_t>::allocation_bytes(batch_bytes);
  uint32_t count = kTrainingBatch;
  while (count < 16384U) {
    const size_t matrix_bytes = static_cast<size_t>(count) * row_bytes;
    const size_t matrix_alloc =
        ailego::BudgetedStringAllocationBytes(matrix_bytes);
    const size_t storage_overhead =
        core::TemporaryBufferStorage::EstimatedOverheadBytes(matrix_bytes);
    const size_t paging_overhead = storage_overhead + batch_alloc;
    const size_t paged_need =
        storage_overhead + 2 * batch_alloc + col_provider_ws + (512UL << 10);
    if (matrix_alloc > paging_overhead &&
        matrix_alloc + batch_alloc + page_bytes > paged_need) {
      break;
    }
    count += kTrainingBatch;
  }

  ASSERT_EQ(0, pool.init(64UL << 20));
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto holder =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          kDim);
  ailego::NumericalVector<float> vec(kDim);
  for (uint32_t i = 0; i < count; ++i) {
    vec[0] = static_cast<float>(i % 16U);
    vec[1] = static_cast<float>(i / 16U);
    holder->emplace(i, vec);
  }
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  const size_t matrix_alloc =
      ailego::BudgetedStringAllocationBytes(count * row_bytes);

  struct FlatModeCase {
    const char *label;
    bool column_major;
    uint32_t k;
    uint32_t chain;
  };
  const std::vector<FlatModeCase> cases = {
      {"row_k1", false, 1U, 0U},
      {"col_k1", true, 1U, 0U},
      {"row_k4", false, 4U, 32U},
      {"col_k4", true, 4U, 32U},
  };

  for (const auto &fc : cases) {
    SCOPED_TRACE(fc.label);
    ASSERT_EQ(0, pool.init(64UL << 20));
    const std::string flat_file = path + "." + fc.label + ".flat";
    auto remove_flat = ailego::ScopeGuard::Make(
        [&] { test_util::RemoveTestFiles(flat_file); });
    test_util::RemoveTestFiles(flat_file);

    auto flat_builder = core::IndexFactory::CreateBuilder("FlatBuilder");
    ASSERT_NE(nullptr, flat_builder);
    ailego::Params flat_params;
    flat_params.set("proxima.flat.column_major_order", fc.column_major);
    ASSERT_EQ(0, flat_builder->init(meta, flat_params));
    ASSERT_EQ(0, flat_builder->build(threads, holder));
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(flat_file));
    ASSERT_EQ(0, flat_builder->dump(dumper));
    ASSERT_EQ(0, dumper->close());

    auto storage = core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->open(flat_file, false));
    auto searcher = core::IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, searcher);
    ASSERT_EQ(0, searcher->init(ailego::Params()));
    ASSERT_EQ(0, searcher->load(storage, nullptr));
    auto provider = searcher->create_provider();
    ASSERT_NE(nullptr, provider);

    const size_t expected_ws =
        core::StorageBlockReadWorkspaceBytes(batch_bytes) +
        (fc.column_major
             ? ailego::BudgetedAllocator<uint8_t>::allocation_bytes(batch_bytes)
             : 0);
    EXPECT_EQ(expected_ws, core::HolderIteratorWorkspaceBytes(provider.get()));
    EXPECT_GT(expected_ws, page_bytes);

    const size_t cent_alloc =
        ailego::BudgetedStringAllocationBytes(fc.k * row_bytes);
    const size_t context_alloc =
        turbo::NumericalKmeansContext<float, kTrainingBatch,
                                      true>::estimated_bytes(fc.k, kDim);
    size_t init_scratch = batch_alloc;
    if (fc.chain > 0 && fc.k > 1) {
      const size_t benches_alloc =
          ailego::BudgetedStringAllocationBytes(fc.chain * row_bytes);
      const size_t scores_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(fc.chain);
      init_scratch = benches_alloc + batch_alloc + scores_alloc;
    }
    const size_t old_import = matrix_alloc + batch_alloc + page_bytes;
    const size_t exact_import = matrix_alloc + batch_alloc + expected_ws;
    const size_t init_peak = matrix_alloc + cent_alloc + init_scratch;
    const size_t lloyd_peak =
        matrix_alloc + 2 * cent_alloc + context_alloc + batch_alloc;
    const size_t old_resident = std::max({old_import, init_peak, lloyd_peak});
    const size_t exact_resident =
        std::max({exact_import, init_peak, lloyd_peak});

    enum class Mode { kDefault, kAuto, kForced };
    auto run_train = [&](size_t room, Mode mode) {
      ailego::Params level, params;
      if (mode != Mode::kDefault) {
        level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      }
      if (mode == Mode::kForced) {
        level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".paged");
      }
      level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, fc.chain);
      level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
      params.set(key, level);
      params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, std::to_string(fc.k));
      core::IVFBuilder builder;
      EXPECT_EQ(0, builder.init(meta, params));
      const size_t fixed = pool.external_used() + pool.metadata_used();
      EXPECT_GT(pool.capacity(), fixed + room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - room);
      return builder.train(threads, provider);
    };

    for (const size_t room :
         {old_resident - 1, old_resident, old_resident + 1, exact_resident - 1,
          exact_resident, exact_resident + 1}) {
      SCOPED_TRACE(::testing::Message() << fc.label << " room=" << room);
      EXPECT_EQ(0, run_train(room, Mode::kAuto));
    }
    EXPECT_EQ(0, run_train(old_resident + 1, Mode::kDefault));
    EXPECT_EQ(0, run_train(old_resident + 1, Mode::kForced));

    // Verify failure under an impossible budget releases all temporary
    // reservations so subsequent training succeeds cleanly.
    const size_t baseline_ext = pool.external_used();
    EXPECT_EQ(core::IndexError_NoMemory, run_train(64UL << 10, Mode::kAuto));
    EXPECT_EQ(baseline_ext, pool.external_used());
    EXPECT_EQ(0, run_train(exact_resident + (1UL << 20), Mode::kAuto));
    EXPECT_EQ(baseline_ext, pool.external_used());
  }

  // Unmodeled storage-backed holders report kUnknownIteratorWorkspace so
  // auto-paging conservatively avoids assuming a resident matrix fits.
  struct UnmodeledBudgetedHolder : core::IndexHolder,
                                   core::BudgetedInputPolicy {
    size_t count() const override {
      return 0;
    }
    size_t dimension() const override {
      return 0;
    }
    core::IndexMeta::DataType data_type() const override {
      return core::IndexMeta::DT_FP32;
    }
    size_t element_size() const override {
      return 0;
    }
    bool multipass() const override {
      return true;
    }
    bool budget_workspace() const override {
      return true;
    }
    Iterator::Pointer create_iterator() override {
      return nullptr;
    }
  };
  UnmodeledBudgetedHolder unmodeled;
  EXPECT_EQ(core::BudgetedInputPolicy::kUnknownIteratorWorkspace,
            core::HolderIteratorWorkspaceBytes(&unmodeled));
}

TEST(IVFTraining, SphericalKmc2NormCapacityMonotonicity) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  auto cleanup =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  ASSERT_EQ(0, pool.init(32UL << 20));

  constexpr uint32_t kCount = 8192U, kDim = 256U;
  constexpr size_t kTrainingBatch = 32U;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDim);
  meta.set_metric("InnerProduct", 0, ailego::Params());
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          kDim);
  ailego::NumericalVector<float> vec(kDim);
  for (uint32_t i = 0; i < kCount; ++i) {
    vec[0] = 1.0f;
    vec[1] = static_cast<float>((i % 31U) + 1U) / 32.0f;
    input->emplace(i, vec);
  }

  const size_t row_bytes = kDim * sizeof(float);
  const size_t matrix_alloc =
      ailego::BudgetedStringAllocationBytes(kCount * row_bytes);
  const size_t batch_alloc =
      ailego::BudgetedStringAllocationBytes(kTrainingBatch * row_bytes);
  const size_t probs_alloc =
      ailego::BudgetedAllocator<float>::allocation_bytes(kCount);
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);

  struct SphericalCase {
    uint32_t k;
    uint32_t chain;
    bool assumption_free;
  };
  const std::vector<SphericalCase> cases = {
      {3U, 32U, false}, {5U, 32U, false}, {8U, 32U, false},   {8U, 32U, true},
      {9U, 32U, false}, {17U, 32U, true}, {20U, 128U, false}, {20U, 128U, true},
  };
  using SampleItem = std::pair<size_t, double>;
  for (const auto &sc : cases) {
    const size_t cent_alloc =
        ailego::BudgetedStringAllocationBytes(sc.k * row_bytes);
    const size_t benches_alloc =
        ailego::BudgetedStringAllocationBytes(sc.chain * row_bytes);
    const size_t scores_alloc =
        ailego::BudgetedAllocator<float>::allocation_bytes(sc.chain);
    const size_t norms_alloc =
        ailego::BudgetedAllocator<float>::allocation_bytes(sc.k - 1);
    const size_t context_alloc =
        turbo::NumericalInnerProductKmeansContext<float, kTrainingBatch,
                                                  true>::estimated_bytes(sc.k,
                                                                         kDim);
    size_t init_scratch =
        benches_alloc + batch_alloc + scores_alloc + norms_alloc;
    if (sc.assumption_free) {
      const size_t heap_alloc =
          ailego::BudgetedAllocator<SampleItem>::allocation_bytes(sc.chain);
      const size_t bench_probs_alloc =
          ailego::BudgetedAllocator<float>::allocation_bytes(sc.chain);
      init_scratch += probs_alloc + heap_alloc + bench_probs_alloc;
    }
    const size_t init_peak = matrix_alloc + cent_alloc + init_scratch;
    const size_t lloyd_peak =
        matrix_alloc + 2 * cent_alloc + context_alloc + batch_alloc;
    const size_t exact_peak = std::max(init_peak, lloyd_peak);

    ailego::Params level, params;
    level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
    level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, sc.chain);
    level.set(core::OPTKMEANS_CLUSTER_ASSUMPTION_FREE, sc.assumption_free);
    level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
    params.set(key, level);
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, std::to_string(sc.k));
    // Disable the default MIPS converter so IVFBuilder trains directly on the
    // spherical InnerProduct OptKmeans path.
    params.set(core::PARAM_IVF_BUILDER_CONVERTER_CLASS, "");

    for (const size_t room : {exact_peak - 1, exact_peak, exact_peak + 1}) {
      SCOPED_TRACE(::testing::Message()
                   << "spherical k=" << sc.k << " chain=" << sc.chain
                   << " af=" << sc.assumption_free << " room=" << room);
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(meta, params));
      const size_t fixed = pool.external_used() + pool.metadata_used();
      ASSERT_GT(pool.capacity(), fixed + room);
      ailego::MemoryReservation filler;
      filler.add(pool.capacity() - fixed - room);
      ASSERT_EQ(0, builder.train(threads, input));
    }
  }
}

TEST(IVFTraining, ForcedPagingStillHonorsExplicitStoragePath) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_forced_paging.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));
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
    // platform page size (4 KiB and 16 KiB).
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
    // metadata alone exceeds 1.25 MiB on both 4 KiB and 16 KiB pages.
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

TEST(IVFTraining, SecondLevelBudgetedChildrenSucceedDeterministically) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_second_level_budget_serial.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));
  constexpr uint32_t dim = 1024U, count = 512U;
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < count; ++i) {
    const float base = i < count / 2 ? 0.0f : 10000.0f;
    for (uint32_t j = 0; j < dim; ++j) row[j] = base + static_cast<float>(i);
    input->emplace(i, row);
  }
  const std::string key =
      core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "2";
  ailego::Params level, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "2*4");
  params.set(key, level);

  for (uint32_t num_threads : {1U, 2U, 4U}) {
    auto threads =
        std::make_shared<core::SingleQueueIndexThreads>(num_threads, false);
    for (size_t budget_kib : {1600UL, 2096UL, 2500UL}) {
      SCOPED_TRACE(::testing::Message() << "threads=" << num_threads
                                        << " budget_kib=" << budget_kib);
      for (int run = 0; run < 4; ++run) {
        core::IVFBuilder builder;
        ASSERT_EQ(0, builder.init(meta, params));
        const size_t room = budget_kib << 10;
        const size_t fixed = pool.external_used() + pool.metadata_used();
        ASSERT_GT(pool.capacity(), fixed + room);
        ailego::MemoryReservation filler;
        filler.add(pool.capacity() - fixed - room);
        ASSERT_EQ(0, builder.train(threads, input));
      }
    }
  }

  // Tight failure still rolls back cleanly and allows retry on the same
  // builder under a sufficient budget, followed by build/dump/search.
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(4, false);
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, params));
  {
    ailego::MemoryReservation filler;
    ASSERT_GT(pool.available(), 64UL << 10);
    filler.add(pool.available() - (64UL << 10));
    EXPECT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
  }
  {
    const size_t fixed = pool.external_used() + pool.metadata_used();
    const size_t room = 2096UL << 10;
    ailego::MemoryReservation filler;
    filler.add(pool.capacity() - fixed - room);
    ASSERT_EQ(0, builder.train(threads, input));
  }
  ASSERT_EQ(0, builder.build(threads, input));
  test_util::RemoveTestFiles(path);
  CheckTrainedIVF(builder, path, key, row.data(), query_meta, count - 1);
}

TEST(IVFTraining, NestedFirstStageReplacesChildReservations) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const auto previous = pool.capacity();
  ASSERT_EQ(0, pool.init(32UL << 20));
  auto restore =
      ailego::ScopeGuard::Make([&] { EXPECT_EQ(0, pool.init(previous)); });
  constexpr uint32_t dim = 2, parents = 16, children = 32;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < parents * children; ++i) {
    row[0] = static_cast<float>(i / children) * 10000.0f;
    row[1] = static_cast<float>(i % children) * 0.001f;
    input->emplace(i, row);
  }
  ailego::Params level, nested, options;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 1U);
  level.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, 0U);
  auto root = level;
  root.set(core::OPTKMEANS_CLUSTER_MARKOV_CHAIN_LENGTH, parents * children);
  nested.set(core::STRATIFIED_CLUSTER_FIRST_COUNT, parents);
  nested.set(core::STRATIFIED_CLUSTER_SECOND_COUNT, children);
  nested.set(core::STRATIFIED_CLUSTER_FIRST_PARAMS, root);
  nested.set(core::STRATIFIED_CLUSTER_SECOND_PARAMS, level);
  options.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "16*32");
  options.set(core::PARAM_IVF_BUILDER_CLUSTER_CLASS,
              "StratifiedCluster*OptKmeansCluster");
  options.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
              nested);
  options.set(core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "2",
              level);
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  core::IVFBuilder builder;
  ASSERT_EQ(0, builder.init(meta, options));
  // One whole tree and a child replacement fit. Two complete trees do not.
  constexpr size_t tree_bytes =
      parents * (1 + children) * sizeof(core::IndexCluster::Centroid);
  constexpr size_t room = tree_bytes * 3 / 2;
  ASSERT_GT(pool.available(), room);
  ailego::MemoryReservation filler;
  filler.add(pool.available() - room);
  EXPECT_EQ(0, builder.train(threads, input));
}

TEST(IVFTraining, SecondLevelFailureCanRetryAndReopen) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_second_level_retry.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));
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
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(2, false);
    ailego::Params params;
    params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, nested ? "3" : "1*3");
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

TEST(IVFTraining, NestedIVFOptimizerUsesWorkspaceOnlyDuringBuild) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_nested_workspace.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));
  constexpr uint32_t dim = 8;
  core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  auto input =
      std::make_shared<core::MultiPassIndexHolder<core::IndexMeta::DT_FP32>>(
          dim);
  ailego::NumericalVector<float> row(dim);
  for (uint32_t i = 0; i < 128; ++i) {
    row[0] = static_cast<float>(i);
    input->emplace(i, row);
  }
  const auto key = core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1";
  ailego::Params level, optimizer, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".training");
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  optimizer.set(key, level);
  optimizer.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_CLASS, "IVFBuilder");
  params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, optimizer);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "32");
  {
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(meta, params));
    {
      // Only the optimizer requests paging, for one full batch of centroids.
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), 4096U);
      filler.add(pool.available() - 4096U);
      ASSERT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
    }
    ASSERT_EQ(0, builder.train(threads, input));
    ASSERT_EQ(0, builder.build(threads, input));
    test_util::RemoveTestFiles(path);
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());
  }

  // A subsequent build may have no pool or temporary storage configured.
  ASSERT_EQ(0, pool.init(0));
  auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, false));
  core::IndexMeta saved;
  ASSERT_EQ(0,
            core::IndexHelper::DeserializeFromStorage(storage.get(), &saved));
  ailego::Params inner, options;
  ASSERT_TRUE(saved.builder_params().get(
      core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, &inner));
  ASSERT_TRUE(inner.get(key, &options));
  EXPECT_EQ(2U, options.get_as_uint32(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
  EXPECT_FALSE(options.has(core::CLUSTER_BUDGET_WORKSPACE));
  EXPECT_FALSE(options.has(core::CLUSTER_TRAINING_STORAGE_PATH));
  core::IVFBuilder next;
  ASSERT_EQ(0, next.init(meta, saved.builder_params()));
  auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
  EXPECT_EQ(0, next.train(threads, input));
}

TEST(IVFTraining, InvertedHeaderStripsWorkspaceAndPreservesBuilderMeta) {
  auto &pool = ailego::MemoryLimitPool::get_instance();
  const size_t previous = pool.capacity();
  const std::string path = "ivf_inverted_header_workspace.index";
  auto cleanup = ailego::ScopeGuard::Make([&] {
    test_util::RemoveTestFiles(path);
    EXPECT_EQ(0, pool.init(previous));
  });
  ASSERT_EQ(0, pool.init(32UL << 20));
  constexpr uint32_t dim = 8U, count = 128U, kCustomRevision = 7U;
  const core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, dim);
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
  ailego::Params level, optimizer, params;
  level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
  level.set(core::CLUSTER_TRAINING_STORAGE_PATH, path + ".training");
  level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
  optimizer.set(key, level);
  optimizer.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "2");
  params.set(key, level);
  params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_CLASS, "IVFBuilder");
  params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, optimizer);
  params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "32");

  auto check_clean = [&](const ailego::Params &saved_params) {
    ailego::Params saved_level, saved_opt, saved_opt_level;
    ASSERT_TRUE(saved_params.get(key, &saved_level));
    EXPECT_EQ(
        2U, saved_level.get_as_uint32(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
    EXPECT_FALSE(saved_level.has(core::CLUSTER_BUDGET_WORKSPACE));
    EXPECT_FALSE(saved_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
    ASSERT_TRUE(
        saved_params.get(core::PARAM_IVF_BUILDER_OPTIMIZER_PARAMS, &saved_opt));
    ASSERT_TRUE(saved_opt.get(key, &saved_opt_level));
    EXPECT_EQ(2U, saved_opt_level.get_as_uint32(
                      core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
    EXPECT_FALSE(saved_opt_level.has(core::CLUSTER_BUDGET_WORKSPACE));
    EXPECT_FALSE(saved_opt_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
  };

  for (const bool via_meta_builder : {false, true}) {
    SCOPED_TRACE(via_meta_builder);
    core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
    meta.set_metric("SquaredEuclidean", 0, ailego::Params());
    if (via_meta_builder) {
      meta.set_builder("IVFBuilder", kCustomRevision, params);
    }
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    core::IVFBuilder builder;
    ASSERT_EQ(0, builder.init(
                     meta, via_meta_builder ? meta.builder_params() : params));
    // Verify live workspace options stay active across a failed train + retry.
    {
      ailego::MemoryReservation filler;
      ASSERT_GT(pool.available(), 4096U);
      filler.add(pool.available() - 4096U);
      EXPECT_EQ(core::IndexError_NoMemory, builder.train(threads, input));
    }
    ASSERT_EQ(0, builder.train(threads, input));
    ASSERT_EQ(0, builder.build(threads, input));
    test_util::RemoveTestFiles(path);
    auto dumper = core::IndexFactory::CreateDumper("FileDumper");
    ASSERT_NE(nullptr, dumper);
    ASSERT_EQ(0, dumper->create(path));
    ASSERT_EQ(0, builder.dump(dumper));
    ASSERT_EQ(0, dumper->close());

    auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));

    // Check top-level IndexMeta.
    core::IndexMeta top_meta;
    ASSERT_EQ(
        0, core::IndexHelper::DeserializeFromStorage(storage.get(), &top_meta));
    check_clean(top_meta.builder_params());

    // Check ivf.inverted_header IndexMeta via IVFSearcher::posting_meta().
    core::IVFSearcher searcher;
    ailego::Params search_params;
    search_params.set(core::PARAM_IVF_SEARCHER_NPROBE, 32U);
    search_params.set(core::PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
    ASSERT_EQ(0, searcher.init(search_params));
    ASSERT_EQ(0, searcher.load(storage, nullptr));
    const auto &posting_meta = searcher.posting_meta();
    if (via_meta_builder) {
      EXPECT_EQ("IVFBuilder", posting_meta.builder_name());
      EXPECT_EQ(kCustomRevision, posting_meta.builder_revision());
      check_clean(posting_meta.builder_params());
    } else {
      EXPECT_TRUE(posting_meta.builder_params().empty());
    }
    auto context = searcher.create_context();
    ASSERT_NE(nullptr, context);
    context->set_topk(1);
    ASSERT_EQ(0, searcher.search_impl(row.data(), query_meta, context));
    const auto &matches = context->result(0);
    ASSERT_EQ(1U, matches.size());
    EXPECT_EQ(count - 1, matches[0].key());
    EXPECT_FLOAT_EQ(0.0f, matches[0].score());
  }

  // Also verify IndexMeta::set_trainer() workspace stripping across all four
  // persistence exits: top-level IndexMeta, ivf.inverted_header, embedded
  // centroid index (both centroid_index_ and searcher_centroid_index_), and
  // standalone StratifiedClusterTrainer::dump().
  const std::string trainer_path = path + ".trainer";
  const std::string marker = "ivf_unique_trainer_workspace_marker_98765";
  const std::string trainer_level_key =
      core::STRATIFIED_TRAINER_PARAMS_IN_LEVEL_PREFIX + "1";
  auto cleanup_trainer = ailego::ScopeGuard::Make(
      [&] { test_util::RemoveTestFiles(trainer_path); });
  auto file_contains = [](const std::string &file_path,
                          const std::string &needle) {
    std::ifstream in(file_path, std::ios::binary);
    std::string content((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
    return content.find(needle) != std::string::npos;
  };
  auto check_clean_trainer = [&](const core::IndexMeta &saved_meta) {
    EXPECT_EQ("StratifiedClusterTrainer", saved_meta.trainer_name());
    EXPECT_EQ(kCustomRevision, saved_meta.trainer_revision());
    ailego::Params saved_level;
    ASSERT_TRUE(
        saved_meta.trainer_params().get(trainer_level_key, &saved_level));
    EXPECT_EQ(
        2U, saved_level.get_as_uint32(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
    EXPECT_FALSE(saved_level.has(core::CLUSTER_BUDGET_WORKSPACE));
    EXPECT_FALSE(saved_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
  };

  for (const bool with_optimizer_quantizer : {false, true}) {
    SCOPED_TRACE(with_optimizer_quantizer);
    auto threads = std::make_shared<core::SingleQueueIndexThreads>(1, false);
    core::IndexMeta dumped_trainer_meta;
    {
      ASSERT_EQ(0, pool.init(32UL << 20));
      ailego::Params trainer_level, trainer_params;
      trainer_level.set(core::CLUSTER_BUDGET_WORKSPACE, true);
      trainer_level.set(core::CLUSTER_TRAINING_STORAGE_PATH, marker);
      trainer_level.set(core::OPTKMEANS_CLUSTER_MAX_ITERATIONS, 2U);
      trainer_params.set(core::STRATIFIED_TRAINER_CLUSTER_COUNT, "4");
      trainer_params.set(trainer_level_key, trainer_level);

      core::IndexMeta meta(core::IndexMeta::DT_FP32, dim);
      meta.set_metric("SquaredEuclidean", 0, ailego::Params());
      meta.set_trainer("StratifiedClusterTrainer", kCustomRevision,
                       trainer_params);
      ailego::Params meta_builder_params;
      meta_builder_params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
      meta_builder_params.set(key, trainer_level);
      meta.set_builder("IVFBuilder", kCustomRevision, meta_builder_params);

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
      ailego::Params live_builder_level;
      ASSERT_TRUE(
          trainer->meta().builder_params().get(key, &live_builder_level));
      EXPECT_TRUE(
          live_builder_level.get_as_bool(core::CLUSTER_BUDGET_WORKSPACE));
      EXPECT_EQ(marker, live_builder_level.get_as_string(
                            core::CLUSTER_TRAINING_STORAGE_PATH));

      ailego::Params ivf_params;
      ivf_params.set(core::PARAM_IVF_BUILDER_CENTROID_COUNT, "4");
      if (with_optimizer_quantizer) {
        ivf_params.set(core::PARAM_IVF_BUILDER_OPTIMIZER_QUANTIZER_CLASS,
                       "HalfFloatConverter");
      }
      core::IVFBuilder builder;
      ASSERT_EQ(0, builder.init(trainer->meta(), ivf_params));
      ASSERT_EQ(0, builder.train(trainer));
      ASSERT_EQ(0, builder.build(threads, input));
      test_util::RemoveTestFiles(path);
      auto dumper = core::IndexFactory::CreateDumper("FileDumper");
      ASSERT_NE(nullptr, dumper);
      ASSERT_EQ(0, dumper->create(path));
      ASSERT_EQ(0, builder.dump(dumper));
      ASSERT_EQ(0, dumper->close());

      // Neither the IVF artifact (top-level, inverted header, embedded centroid
      // index) nor the standalone trainer file may retain the workspace path.
      EXPECT_FALSE(file_contains(path, marker));
      EXPECT_FALSE(file_contains(trainer_path, marker));

      auto storage = core::IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init({}));
      ASSERT_EQ(0, storage->open(path, false));
      core::IndexMeta top_meta;
      ASSERT_EQ(0, core::IndexHelper::DeserializeFromStorage(storage.get(),
                                                             &top_meta));
      check_clean_trainer(top_meta);

      core::IVFSearcher searcher;
      ailego::Params search_params;
      search_params.set(core::PARAM_IVF_SEARCHER_NPROBE, 4U);
      search_params.set(core::PARAM_IVF_SEARCHER_BRUTE_FORCE_THRESHOLD, 0U);
      ASSERT_EQ(0, searcher.init(search_params));
      ASSERT_EQ(0, searcher.load(storage, nullptr));
      check_clean_trainer(searcher.posting_meta());

      auto trainer_storage =
          core::IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_NE(nullptr, trainer_storage);
      ASSERT_EQ(0, trainer_storage->init({}));
      ASSERT_EQ(0, trainer_storage->open(trainer_path, false));
      ASSERT_EQ(0, core::IndexHelper::DeserializeFromStorage(
                       trainer_storage.get(), &dumped_trainer_meta));
      check_clean_trainer(dumped_trainer_meta);
      EXPECT_EQ("IVFBuilder", dumped_trainer_meta.builder_name());
      EXPECT_EQ(kCustomRevision, dumped_trainer_meta.builder_revision());
      ailego::Params dumped_builder_level;
      ASSERT_TRUE(
          dumped_trainer_meta.builder_params().get(key, &dumped_builder_level));
      EXPECT_EQ(2U, dumped_builder_level.get_as_uint32(
                        core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
      EXPECT_FALSE(dumped_builder_level.has(core::CLUSTER_BUDGET_WORKSPACE));
      EXPECT_FALSE(
          dumped_builder_level.has(core::CLUSTER_TRAINING_STORAGE_PATH));
    }

    // Both persisted trainer and builder params from the dumped trainer must
    // train cleanly with the memory pool off.
    ASSERT_EQ(0, pool.init(0));
    auto retrain =
        core::IndexFactory::CreateTrainer("StratifiedClusterTrainer");
    ASSERT_NE(nullptr, retrain);
    ASSERT_EQ(0, retrain->init(dumped_trainer_meta,
                               dumped_trainer_meta.trainer_params()));
    EXPECT_EQ(0, retrain->train(threads, input));
    core::IVFBuilder rebuild;
    ASSERT_EQ(0, rebuild.init(dumped_trainer_meta,
                              dumped_trainer_meta.builder_params()));
    EXPECT_EQ(0, rebuild.train(threads, input));
  }
}

// Mode -1 is unquantized IVF. The bools select the PQ stage and BufferPool.
class IVFLloydStatusTest
    : public testing::TestWithParam<std::tuple<int, bool, bool>> {};

TEST_P(IVFLloydStatusTest, WorkerAllocationFailureCanRetry) {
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
  // Coarse Lloyd consumes full rows. Each posting quantizer trains on
  // one third of a row in a separate pool owned by a chunk worker.
  auto fault = AllocationProbe::LloydBatch(
      (pq_stage ? width : dim) * sizeof(float), pq_stage);
  EXPECT_EQ(core::IndexError_NoMemory,
            fault.run([&] { return index->train(); }));
  ASSERT_GT(fault.hits.load(), 0);
  if (pq_stage) ASSERT_GT(fault.outer_hits.load(), 0);
  ASSERT_EQ(0, index->train());
  ASSERT_EQ(kPqCount, index->get_doc_count());
  auto query =
      IVFQueryParamBuilder().with_nprobe(3).with_topk(kPqCount).build();
  SearchResult result;
  ASSERT_EQ(0,
            index->search(VectorData{DenseVector{row.data()}}, query, &result));
  EXPECT_EQ(kPqCount, result.doc_list_.size());
  ASSERT_EQ(0, index->close());
}

INSTANTIATE_TEST_SUITE_P(Coarse, IVFLloydStatusTest,
                         testing::Combine(testing::Values(-1, 0, 4, 8),
                                          testing::Values(false),
                                          testing::Bool()));
INSTANTIATE_TEST_SUITE_P(Posting, IVFLloydStatusTest,
                         testing::Combine(testing::Values(0, 4, 8),
                                          testing::Values(true),
                                          testing::Bool()));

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
