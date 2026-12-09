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
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_map>
#include <utility>
#include <ailego/pattern/scope_guard.h>
#include <gtest/gtest.h>
#include <turbo/quantizer/quantizer.h>
#include "mixed_reducer/merged_provider_index_holder.h"
#include "tests/test_util.h"
#include "../../ailego/buffer/pool_payload_budget.h"
#if RABITQ_SUPPORTED
#include "core/algorithm/hnsw_rabitq/rabitq_converter.h"
#include "zvec/core/framework/index_provider.h"
#endif
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/utility/float_helper.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_holder.h>
#include "algorithm/cluster/cluster_params.h"
#include "algorithm/hnsw/hnsw_entity.h"
#include "algorithm/hnsw/hnsw_params.h"
#include "algorithm/hnsw/hnsw_streamer.h"
#include "algorithm/ivf/ivf_params.h"
#include "algorithm/vamana/vamana_entity.h"
#include "algorithm/vamana/vamana_streamer.h"
#include "utility/budgeted_input_policy.h"
#include "utility/owned_vector_holder.h"
#include "utility/prefix_index_holder.h"
#include "utility/stable_vector_holder.h"
#include "utility/staged_write_segment.h"
#include "zvec/core/framework/index_error.h"
#include "zvec/core/interface/index.h"
#include "zvec/core/interface/index_factory.h"
#include "zvec/core/interface/index_param.h"
#include "zvec/core/interface/index_param_builders.h"

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

using namespace zvec::core_interface;

namespace {

std::string ReadIndexBytesForTest(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(input),
                     std::istreambuf_iterator<char>());
}

class TestableIVFIndex : public IVFIndex {
 public:
  int create_and_init_streamer_for_test(const BaseIndexParam &param) {
    return create_and_init_streamer(param);
  }

  const zvec::ailego::Params &proxima_index_params() const {
    return proxima_index_params_;
  }
};

class TestableHNSWIndex : public HNSWIndex {
 public:
  int get_coarse_search_topk(const BaseIndexQueryParam::Pointer &param) {
    return _get_coarse_search_topk(param);
  }
};

class TestableVamanaIndex : public VamanaIndex {
 public:
  int get_coarse_search_topk(const BaseIndexQueryParam::Pointer &param) {
    return _get_coarse_search_topk(param);
  }
};

class CountingHnswStreamer : public zvec::core::HnswStreamer {
 public:
  using HnswStreamer::init;

  int search_candidates_impl(
      const void *query, const zvec::core::IndexQueryMeta &meta,
      std::vector<uint64_t> &keys, Context::Pointer &context,
      std::vector<float> *scores = nullptr) const override {
    ++candidate_search_count;
    return HnswStreamer::search_candidates_impl(query, meta, keys, context,
                                                scores);
  }

  mutable size_t candidate_search_count{0};
};

class CountingHNSWIndex : public HNSWIndex {
 public:
  int init_for_test(const BaseIndexParam &param) {
    return init(param);
  }

  size_t candidate_search_count() const {
    return std::static_pointer_cast<CountingHnswStreamer>(streamer_)
        ->candidate_search_count;
  }

 protected:
  int create_and_init_streamer(const BaseIndexParam &param) override {
    int ret = HNSWIndex::create_and_init_streamer(param);
    if (ret != 0) return ret;
    auto streamer = std::make_shared<CountingHnswStreamer>();
    ret = turbo_quantizer_
              ? streamer->init(proxima_index_meta_, proxima_index_params_,
                               turbo_quantizer_)
              : streamer->init(proxima_index_meta_, proxima_index_params_);
    if (ret == 0) streamer_ = std::move(streamer);
    return ret;
  }
};

}  // namespace

TEST(IndexInterface, GraphRefineKeepsLegacyDefaultCandidateCount) {
  constexpr uint32_t kTopk = 10;
  constexpr uint32_t kHnswEf = 100;
  constexpr uint32_t kVamanaEf = 64;
  auto refiner = std::make_shared<RefinerParam>();

  auto hnsw_param = HNSWQueryParamBuilder()
                        .with_topk(kTopk)
                        .with_ef_search(kHnswEf)
                        .with_refiner_param(refiner)
                        .build();
  auto vamana_param = VamanaQueryParamBuilder()
                          .with_topk(kTopk)
                          .with_ef_search(kVamanaEf)
                          .with_refiner_param(refiner)
                          .build();
  TestableHNSWIndex hnsw;
  TestableVamanaIndex vamana;

  EXPECT_EQ(kHnswEf, hnsw.get_coarse_search_topk(hnsw_param));
  EXPECT_EQ(kVamanaEf, vamana.get_coarse_search_topk(vamana_param));

  refiner->scale_factor_ = 2.0f;
  EXPECT_EQ(kTopk * 2, hnsw.get_coarse_search_topk(hnsw_param));
  EXPECT_EQ(kTopk * 2, vamana.get_coarse_search_topk(vamana_param));
}

TEST(IndexInterface, IVFPropagatesIterationCountToClusterParams) {
  TestableIVFIndex index;
  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(8)
                   .with_n_list(4)
                   .with_n_iters(37)
                   .build();

  ASSERT_EQ(0, index.create_and_init_streamer_for_test(*param));

  zvec::ailego::Params cluster_params;
  ASSERT_TRUE(index.proxima_index_params().get(
      zvec::core::PARAM_IVF_BUILDER_CLUSTER_PARAMS_IN_LEVEL_PREFIX + "1",
      &cluster_params));
  EXPECT_EQ(37, cluster_params.get_as_int32(
                    zvec::core::KMEANS_CLUSTER_MAX_ITERATIONS));
  EXPECT_EQ(37, cluster_params.get_as_int32(
                    zvec::core::OPTKMEANS_CLUSTER_MAX_ITERATIONS));
}

TEST(IndexInterface, IndexTypeKeepsExistingValues) {
  EXPECT_EQ(5, static_cast<int>(IndexType::kDiskAnn));
  EXPECT_EQ(6, static_cast<int>(IndexType::kVamana));
  EXPECT_EQ(7, static_cast<int>(IndexType::kIVFRabitq));
}

#if DISKANN_SUPPORTED
TEST(IndexInterface, DiskAnnParamJsonRoundTrip) {
  auto param = DiskAnnIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(768)
                   .with_max_degree(48)
                   .with_list_size(80)
                   .with_pq_chunk_num(16)
                   .build();

  auto restored =
      IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json());
  auto diskann = std::dynamic_pointer_cast<DiskAnnIndexParam>(restored);
  ASSERT_NE(nullptr, diskann);
  EXPECT_EQ(48, diskann->max_degree);
  EXPECT_EQ(80, diskann->list_size);
  EXPECT_EQ(16, diskann->pq_chunk_num);
}
#endif

#if RABITQ_SUPPORTED
TEST(IndexInterface, IvfRabitqValidatesBuildParams) {
  auto make_param = [](int nlist, int sample_count) {
    return IVFRabitqIndexParamBuilder()
        .with_metric_type(MetricType::kInnerProduct)
        .with_data_type(DataType::DT_FP32)
        .with_dimension(64)
        .with_n_list(nlist)
        .with_total_bits(7)
        .with_sample_count(sample_count)
        .build();
  };

  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*make_param(0, 0)));
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*make_param(-1, 0)));
  EXPECT_EQ(nullptr, IndexFactory::CreateAndInitIndex(*make_param(32, -1)));
  EXPECT_NE(nullptr, IndexFactory::CreateAndInitIndex(*make_param(1, 0)));
  EXPECT_NE(nullptr, IndexFactory::CreateAndInitIndex(*make_param(1024, 1)));
  EXPECT_NE(nullptr, IndexFactory::CreateAndInitIndex(*make_param(1025, 0)));
}

TEST(IndexInterface, IvfRabitqFetchUnsupported) {
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"ivf_rabitq_fetch.index"};
  zvec::test_util::RemoveTestFiles(index_name);

  auto param = IVFRabitqIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_n_list(1)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(
      0, index->open(index_name, {StorageOptions::StorageType::kMMAP, true}));

  std::vector<float> vector(kDimension, 1.0f);
  VectorData vector_data{DenseVector{vector.data()}};
  ASSERT_EQ(0, index->add(vector_data, 0));

  VectorDataBuffer fetched;
  EXPECT_EQ(zvec::core::IndexError_Unsupported, index->fetch(0, &fetched));
  ASSERT_EQ(0, index->train());
  EXPECT_EQ(zvec::core::IndexError_Unsupported, index->fetch(0, &fetched));

  ASSERT_EQ(0, index->close());
  zvec::test_util::RemoveTestFiles(index_name);
}

TEST(IndexInterface, IvfRabitqSearchIgnoresFetchVector) {
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"ivf_rabitq_search_fetch_vector.index"};
  zvec::test_util::RemoveTestFiles(index_name);

  auto param = IVFRabitqIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_n_list(1)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(
      0, index->open(index_name, {StorageOptions::StorageType::kMMAP, true}));

  std::vector<float> vector(kDimension, 1.0f);
  VectorData vector_data{DenseVector{vector.data()}};
  ASSERT_EQ(0, index->add(vector_data, 0));
  ASSERT_EQ(0, index->train());

  auto query_param = std::make_shared<IVFRabitqQueryParam>();
  query_param->topk = 1;
  query_param->fetch_vector = true;
  query_param->nprobe = 1;
  SearchResult result;
  ASSERT_EQ(0, index->search(vector_data, query_param, &result));
  EXPECT_TRUE(result.reverted_vector_list_.empty());
  for (const auto &doc : result.doc_list_) {
    EXPECT_EQ(nullptr, doc.vector());
  }

  ASSERT_EQ(0, index->close());
  zvec::test_util::RemoveTestFiles(index_name);
}
#endif

class ReformerInspectableHNSWIndex : public HNSWIndex {
 public:
  int init_for_test(const BaseIndexParam &param) {
    return init(param);
  }

  int transform_for_test(const std::vector<float> &query) const {
    if (!reformer_) {
      return zvec::core::IndexError_Uninitialized;
    }
    zvec::core::IndexQueryMeta input_meta(
        zvec::core::IndexMeta::DataType::DT_FP32, query.size());
    zvec::core::IndexQueryMeta output_meta;
    std::string output;
    return reformer_->transform(query.data(), input_meta, &output,
                                &output_meta);
  }
};

TEST(IndexInterface, General) {
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"test.index"};

  auto func = [&](const BaseIndexParam::Pointer &param,
                  const BaseIndexQueryParam::Pointer &query_param) {
    zvec::test_util::RemoveTestFiles(index_name);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);


    index->open(index_name, {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(kDimension);
    vector[1] = 1.0f;
    vector[2] = 2.0f;
    VectorData vector_data;
    vector_data.vector = DenseVector{vector.data()};
    ASSERT_TRUE(0 == index->add(vector_data, 233));
    ASSERT_TRUE(0 == index->train());

    SearchResult result;
    VectorData query;
    query.vector = DenseVector{vector.data()};
    index->search(query, query_param, &result);
    ASSERT_EQ(1, result.doc_list_.size());
    ASSERT_EQ(233, result.doc_list_[0].key());
    ASSERT_FLOAT_EQ(5.0f, result.doc_list_[0].score());
    if (query_param->fetch_vector) {
      auto &doc = result.doc_list_[0];
      if (result.reverted_vector_list_.size() != 0) {
        // cosine metric or bf16 quantizer
        ASSERT_EQ(1, result.reverted_vector_list_.size());
        auto reverted_vector = reinterpret_cast<const float *>(
            result.reverted_vector_list_[0].data());
        ASSERT_FLOAT_EQ(1.0f, reverted_vector[1]);
        ASSERT_FLOAT_EQ(2.0f, reverted_vector[2]);
      } else {
        auto vector = reinterpret_cast<const float *>(doc.vector());
        ASSERT_FLOAT_EQ(1.0f, vector[1]);
        ASSERT_FLOAT_EQ(2.0f, vector[2]);
      }
    }

    vector[1] = 0;
    vector[2] = 0;
    VectorDataBuffer fetched_vector_data;
    ASSERT_TRUE(0 == index->fetch(233, &fetched_vector_data));
    float *fetched_vector = reinterpret_cast<float *>(
        std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
            .data.data());
    ASSERT_FLOAT_EQ(1.0f, fetched_vector[1]);
    ASSERT_FLOAT_EQ(2.0f, fetched_vector[2]);
    index->close();
    zvec::test_util::RemoveTestFiles(index_name);
  };


  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .build();
  func(param,
       FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
  func(FlatIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());

  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
  func(IVFIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_n_list(10)
           .build(),
       IVFQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
  func(IVFIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_n_list(10)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       IVFQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());

  func(VamanaIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_max_degree(32)
           .with_search_list_size(100)
           .with_alpha(1.2f)
           .build(),
       VamanaQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(50)
           .build());

  // Vamana with topk > ef_search to exercise _get_coarse_search_topk branch
  // that picks max(topk, ef_search).
  func(VamanaIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_max_degree(32)
           .with_search_list_size(100)
           .with_alpha(1.2f)
           .build(),
       VamanaQueryParamBuilder()
           .with_topk(100)
           .with_fetch_vector(true)
           .with_ef_search(10)
           .build());
}

TEST(IndexInterface, ReopenRestoresUniformReformer) {
  constexpr size_t kDimension = 16;
  struct TestCase {
    QuantizerType quantizer_type;
    const char *converter_name;
    const char *index_name;
  };
  const TestCase test_cases[] = {
      {QuantizerType::kUniformUint7, "UniformUint7Converter",
       "test_uniform_uint7_reopen.index"},
      {QuantizerType::kUniformUint8, "UniformUint8Converter",
       "test_uniform_uint8_reopen.index"},
      {QuantizerType::kUniformUint4, "UniformUint4Converter",
       "test_uniform_uint4_reopen.index"},
  };

  for (const auto &test_case : test_cases) {
    SCOPED_TRACE(test_case.converter_name);
    zvec::test_util::RemoveTestFiles(test_case.index_name);

    zvec::core::IndexMeta input_meta(zvec::core::IndexMeta::DataType::DT_FP32,
                                     kDimension);
    input_meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());

    auto converter =
        zvec::core::IndexFactory::CreateConverter(test_case.converter_name);
    ASSERT_NE(nullptr, converter);
    ASSERT_EQ(0, converter->init(input_meta, zvec::ailego::Params()));

    auto holder = std::make_shared<zvec::core::MultiPassIndexHolder<
        zvec::core::IndexMeta::DataType::DT_FP32>>(kDimension);
    for (uint64_t key = 0; key < 2; ++key) {
      zvec::ailego::NumericalVector<float> vector(kDimension);
      for (size_t i = 0; i < kDimension; ++i) {
        vector[i] = static_cast<float>(key * kDimension + i);
      }
      ASSERT_TRUE(holder->emplace(key, std::move(vector)));
    }
    ASSERT_EQ(0, converter->train(holder));

    zvec::ailego::Params streamer_params;
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_EFCONSTRUCTION, 100U);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_MAX_NEIGHBOR_COUNT,
                        16U);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_GET_VECTOR_ENABLE,
                        true);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_EF,
                        kDefaultHnswEfSearch);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_USE_ID_MAP, true);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_USE_CONTIGUOUS_MEMORY,
                        false);
    streamer_params.set(zvec::core::PARAM_HNSW_STREAMER_USE_EXTERNAL_VECTOR,
                        false);

    auto streamer = zvec::core::IndexFactory::CreateStreamer("HnswStreamer");
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, streamer->init(converter->meta(), streamer_params));

    auto storage = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(zvec::ailego::Params()));
    ASSERT_EQ(0, storage->open(test_case.index_name, true));
    ASSERT_EQ(0, streamer->open(storage));
    ASSERT_EQ(0, streamer->flush(0));
    ASSERT_EQ(0, storage->flush());
    ASSERT_EQ(0, streamer->cleanup());
    ASSERT_EQ(0, storage->close());

    auto param =
        HNSWIndexParamBuilder()
            .with_metric_type(MetricType::kL2sq)
            .with_data_type(DataType::DT_FP32)
            .with_dimension(kDimension)
            .with_is_sparse(false)
            .with_m(16)
            .with_ef_construction(100)
            .with_quantizer_param(QuantizerParam(test_case.quantizer_type))
            .build();
    ReformerInspectableHNSWIndex index;
    ASSERT_EQ(0, index.init_for_test(*param));

    const std::vector<float> query(kDimension, 1.0f);
    ASSERT_NE(0, index.transform_for_test(query));
    ASSERT_EQ(0, index.open(test_case.index_name,
                            {StorageOptions::StorageType::kMMAP,
                             /*create_new=*/false, /*read_only=*/true}));
    EXPECT_EQ(0, index.transform_for_test(query));
    ASSERT_EQ(0, index.close());

    zvec::test_util::RemoveTestFiles(test_case.index_name);
  }
}

TEST(IndexInterface, CopyOnWrite) {
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kNumVectors = 50;
  const std::string index_name{"test_cow.index"};

  auto make_vec = [&](uint32_t seed) {
    std::vector<float> v(kDimension, 0.0f);
    v[seed % kDimension] = 1.0f;
    return v;
  };

  auto func = [&](const BaseIndexParam::Pointer &param,
                  const BaseIndexQueryParam::Pointer &query_param) {
    zvec::test_util::RemoveTestFiles(index_name);

    // Phase 1: build the index with shared mmap (writeable shared mapping)
    // since the COW mode isn't used as the initial ingest path here.
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/true, /*read_only=*/false,
                                      /*copy_on_write=*/false}));

      std::vector<std::vector<float>> vecs;
      vecs.reserve(kNumVectors);
      for (uint32_t i = 0; i < kNumVectors; ++i) {
        vecs.emplace_back(make_vec(i));
        VectorData vd;
        vd.vector = DenseVector{vecs.back().data()};
        ASSERT_EQ(0, index->add(vd, /*key=*/100 + i));
      }
      ASSERT_EQ(0, index->train());
      ASSERT_EQ(0, index->close());
    }

    // Phase 2: reopen with COW mmap. Search and Fetch must succeed against
    // the persisted file.
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/false, /*read_only=*/true,
                                      /*copy_on_write=*/true}));

      for (uint32_t i = 0; i < kNumVectors; ++i) {
        auto target = make_vec(i);
        VectorData query;
        query.vector = DenseVector{target.data()};
        SearchResult result;
        ASSERT_EQ(0, index->search(query, query_param, &result));
        ASSERT_FALSE(result.doc_list_.empty());
        ASSERT_EQ(100u + i, result.doc_list_[0].key());

        VectorDataBuffer fetched;
        ASSERT_EQ(0, index->fetch(100 + i, &fetched));
        auto *fetched_ptr = reinterpret_cast<const float *>(
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data.data());
        ASSERT_FLOAT_EQ(1.0f, fetched_ptr[i % kDimension]);
      }
      ASSERT_EQ(0, index->close());
    }

    // Phase 3: reopen with shared mmap to confirm the file is intact after
    // the COW session.
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/false, /*read_only=*/true,
                                      /*copy_on_write=*/false}));

      auto target = make_vec(13);
      VectorData query;
      query.vector = DenseVector{target.data()};
      SearchResult result;
      ASSERT_EQ(0, index->search(query, query_param, &result));
      ASSERT_FALSE(result.doc_list_.empty());
      ASSERT_EQ(113u, result.doc_list_[0].key());
      ASSERT_EQ(0, index->close());
    }

    // Phase 4: repeated open/close under COW mmap must not lose entries.
    for (int cycle = 0; cycle < 3; ++cycle) {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/false, /*read_only=*/true,
                                      /*copy_on_write=*/true}));
      uint32_t i = static_cast<uint32_t>(cycle * 5 + 2);
      auto target = make_vec(i);
      VectorData query;
      query.vector = DenseVector{target.data()};
      SearchResult result;
      ASSERT_EQ(0, index->search(query, query_param, &result));
      ASSERT_FALSE(result.doc_list_.empty());
      ASSERT_EQ(100u + i, result.doc_list_[0].key());
      ASSERT_EQ(0, index->close());
    }

    // Phase 5: open in COW mmap (writable MAP_PRIVATE with forced flush).
    // Without performing writes the close path still exercises the pwrite
    // branch with no dirty pages, which must not corrupt the file.
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/false, /*read_only=*/true,
                                      /*copy_on_write=*/true}));

      auto target = make_vec(21);
      VectorData query;
      query.vector = DenseVector{target.data()};
      SearchResult result;
      ASSERT_EQ(0, index->search(query, query_param, &result));
      ASSERT_FALSE(result.doc_list_.empty());
      ASSERT_EQ(121u, result.doc_list_[0].key());
      ASSERT_EQ(0, index->close());
    }

    // Phase 6: reopen with shared mmap to confirm Phase 5's open/close left
    // the file intact.
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(
          0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                      /*create_new=*/false, /*read_only=*/true,
                                      /*copy_on_write=*/false}));
      for (uint32_t i = 0; i < kNumVectors; ++i) {
        auto target = make_vec(i);
        VectorData query;
        query.vector = DenseVector{target.data()};
        SearchResult result;
        ASSERT_EQ(0, index->search(query, query_param, &result));
        ASSERT_FALSE(result.doc_list_.empty());
        ASSERT_EQ(100u + i, result.doc_list_[0].key());
      }
      ASSERT_EQ(0, index->close());
    }

    zvec::test_util::RemoveTestFiles(index_name);
  };

  func(FlatIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .build(),
       FlatQueryParamBuilder().with_topk(5).with_fetch_vector(false).build());

  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(5)
           .with_fetch_vector(false)
           .with_ef_search(20)
           .build());

  func(VamanaIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_max_degree(32)
           .with_search_list_size(64)
           .with_alpha(1.2f)
           .build(),
       VamanaQueryParamBuilder()
           .with_topk(5)
           .with_fetch_vector(false)
           .with_ef_search(32)
           .build());

  // Flat-only durability check for COW mmap: writes performed under
  // MAP_PRIVATE must be pwrite-flushed back and visible after a shared-mmap
  // reopen. Flat is used because Add/Flush against a previously-built file is
  // straightforward to reason about for this storage layer.
  {
    const std::string persist_index{"test_cow_persist.index"};
    zvec::test_util::RemoveTestFiles(persist_index);
    auto persist_param = FlatIndexParamBuilder()
                             .with_metric_type(MetricType::kInnerProduct)
                             .with_data_type(DataType::DT_FP32)
                             .with_dimension(kDimension)
                             .with_is_sparse(false)
                             .build();
    auto persist_query =
        FlatQueryParamBuilder().with_topk(5).with_fetch_vector(false).build();

    {
      auto index = IndexFactory::CreateAndInitIndex(*persist_param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(persist_index,
                               {StorageOptions::StorageType::kMMAP,
                                /*create_new=*/true, /*read_only=*/false,
                                /*copy_on_write=*/false}));
      auto v0 = make_vec(0);
      VectorData vd;
      vd.vector = DenseVector{v0.data()};
      ASSERT_EQ(0, index->add(vd, /*key=*/500));
      ASSERT_EQ(0, index->train());
      ASSERT_EQ(0, index->close());
    }

    // Add a new vector through COW mmap and explicitly Flush so
    // dirty private pages are written back to the file.
    {
      auto index = IndexFactory::CreateAndInitIndex(*persist_param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(persist_index,
                               {StorageOptions::StorageType::kMMAP,
                                /*create_new=*/false, /*read_only=*/false,
                                /*copy_on_write=*/true}));
      auto v1 = make_vec(1);
      VectorData vd;
      vd.vector = DenseVector{v1.data()};
      ASSERT_EQ(0, index->add(vd, /*key=*/501));
      ASSERT_EQ(0, index->flush());
      ASSERT_EQ(0, index->close());
    }

    // Reopen with shared mmap: the entry written in COW mode must be durable
    // on disk.
    {
      auto index = IndexFactory::CreateAndInitIndex(*persist_param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(persist_index,
                               {StorageOptions::StorageType::kMMAP,
                                /*create_new=*/false, /*read_only=*/true,
                                /*copy_on_write=*/false}));
      auto target = make_vec(1);
      VectorData query;
      query.vector = DenseVector{target.data()};
      SearchResult result;
      ASSERT_EQ(0, index->search(query, persist_query, &result));
      ASSERT_FALSE(result.doc_list_.empty());
      ASSERT_EQ(501u, result.doc_list_[0].key());

      VectorDataBuffer fetched;
      ASSERT_EQ(0, index->fetch(501, &fetched));
      auto *fetched_ptr = reinterpret_cast<const float *>(
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data.data());
      ASSERT_FLOAT_EQ(1.0f, fetched_ptr[1 % kDimension]);
      ASSERT_EQ(0, index->close());
    }
    zvec::test_util::RemoveTestFiles(persist_index);
  }
}

TEST(IndexInterface, BufferGeneral) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(100 * 1024 * 1024);
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"test.index"};

  auto func = [&](const BaseIndexParam::Pointer &param,
                  const BaseIndexQueryParam::Pointer &query_param) {
    const bool is_int4 = param->quantizer_param &&
                         param->quantizer_param->type == QuantizerType::kInt4;
    const float value_tolerance = is_int4 ? 0.1f : 1e-6f;
    // INT4 reconstructs 1.0 as 14/15 for this vector.
    const float expected_score =
        is_int4 ? 4.0f + (14.0f / 15.0f) * (14.0f / 15.0f) : 5.0f;
    const float score_tolerance = is_int4 ? 1e-5f : 1e-6f;
    std::string real_index_name = index_name;
    zvec::test_util::RemoveTestFiles(index_name + "*");
    auto write_index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, write_index);

    write_index->open(real_index_name,
                      {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(kDimension);
    vector[1] = 1.0f;
    vector[2] = 2.0f;
    VectorData vector_data;
    vector_data.vector = DenseVector{vector.data()};
    ASSERT_TRUE(0 == write_index->add(vector_data, 233));
    ASSERT_TRUE(0 == write_index->train());
    write_index->close();

    auto read_index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, read_index);
    ASSERT_EQ(
        0, read_index->open(real_index_name,
                            {StorageOptions::StorageType::kBufferPool, false}));
    auto cleanup = zvec::ailego::ScopeGuard::Make([&]() {
      EXPECT_EQ(0, read_index->close());
      zvec::test_util::RemoveTestFiles(index_name + "*");
    });

    SearchResult result;
    VectorData query;
    query.vector = DenseVector{vector.data()};
    ASSERT_EQ(0, read_index->search(query, query_param, &result));
    ASSERT_EQ(1, result.doc_list_.size());
    ASSERT_EQ(233, result.doc_list_[0].key());
    ASSERT_NEAR(expected_score, result.doc_list_[0].score(), score_tolerance);
    if (query_param->fetch_vector) {
      auto &doc = result.doc_list_[0];
      if (result.reverted_vector_list_.size() != 0) {
        // cosine metric or bf16 quantizer
        ASSERT_EQ(1, result.reverted_vector_list_.size());
        auto reverted_vector = reinterpret_cast<const float *>(
            result.reverted_vector_list_[0].data());
        ASSERT_NEAR(1.0f, reverted_vector[1], value_tolerance);
        ASSERT_NEAR(2.0f, reverted_vector[2], value_tolerance);
      } else {
        auto vector = reinterpret_cast<const float *>(doc.vector());
        ASSERT_NEAR(1.0f, vector[1], value_tolerance);
        ASSERT_NEAR(2.0f, vector[2], value_tolerance);
      }
    }

    vector[1] = 0;
    vector[2] = 0;
    VectorDataBuffer fetched_vector_data;
    ASSERT_TRUE(0 == read_index->fetch(233, &fetched_vector_data));
    float *fetched_vector = reinterpret_cast<float *>(
        std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
            .data.data());
    ASSERT_NEAR(1.0f, fetched_vector[1], value_tolerance);
    ASSERT_NEAR(2.0f, fetched_vector[2], value_tolerance);
    result.doc_list_.clear();
  };


  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .build();
  func(param,
       FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
  func(FlatIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());

  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
  func(IVFIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_n_list(10)
           .build(),
       IVFQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
  func(IVFIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_n_list(10)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       IVFQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
  func(IVFIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_n_list(10)
           .with_quantizer_param(QuantizerParam(QuantizerType::kInt4))
           .build(),
       IVFQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());
}

TEST(IndexInterface, IvfBufferPoolDefersWarmupUntilReads) {
  constexpr uint32_t kDimension = 256;
  constexpr uint32_t kDocCount = 1024;
  constexpr size_t kVectorBytes = kDimension * kDocCount * sizeof(float);
  constexpr size_t kBufferBudget = 32UL * 1024UL * 1024UL;
  const std::string index_name{"test_ivf_buffer_lazy_open.index"};
  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = memory_pool.capacity();
  ASSERT_EQ(0u, memory_pool.used());
  auto cleanup = zvec::ailego::ScopeGuard::Make([&]() {
    zvec::test_util::RemoveTestFiles(index_name + "*");
    EXPECT_EQ(0u, memory_pool.used());
    EXPECT_EQ(0, memory_pool.init(previous_capacity));
  });
  zvec::test_util::RemoveTestFiles(index_name + "*");
  ASSERT_EQ(0, memory_pool.init(kBufferBudget));

  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_n_list(8)
                   .with_n_iters(4)
                   .build();
  auto verify_lazy_reads = [&](const Index::Pointer &index) {
    const size_t open_page_bytes = memory_pool.stats().page_used;
    ASSERT_GT(memory_pool.metadata_used(), 0u);
    // Opening may read headers and centroids, but not all posting-list pages.
    // The pool fits the entire index, so eviction cannot hide eager warmup.
    ASSERT_LT(open_page_bytes, kVectorBytes / 2);

    for (uint32_t id : {0U, 127U, 511U, 895U, 1023U}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, index->fetch(id, &fetched));
      const auto &buffer = std::get<DenseVectorBuffer>(fetched.vector_buffer);
      ASSERT_EQ(kDimension * sizeof(float), buffer.data.size());
      const auto *values = reinterpret_cast<const float *>(buffer.data.data());
      for (uint32_t dim = 0; dim < kDimension; ++dim) {
        ASSERT_FLOAT_EQ(static_cast<float>(id), values[dim]);
      }
    }
    EXPECT_GT(memory_pool.stats().page_used, open_page_bytes);

    std::vector<float> vector(kDimension, 511.0f);
    VectorData query{DenseVector{vector.data()}};
    auto query_param =
        IVFQueryParamBuilder().with_topk(1).with_nprobe(8).build();
    for (bool filtered : {false, true}) {
      SCOPED_TRACE(filtered);
      if (filtered) {
        query_param->filter = std::make_shared<IndexFilter>();
        query_param->filter->set([](uint64_t key) { return key != 511u; });
      }
      SearchResult result;
      ASSERT_EQ(0, index->search(query, query_param, &result));
      ASSERT_EQ(1u, result.doc_list_.size());
      EXPECT_EQ(511u, result.doc_list_[0].key());
    }
  };

  {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0,
              index->open(index_name, {StorageOptions::StorageType::kBufferPool,
                                       /*create_new=*/true}));
    std::vector<float> vector(kDimension);
    for (uint32_t id = 0; id < kDocCount; ++id) {
      std::fill(vector.begin(), vector.end(), static_cast<float>(id));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{vector.data()}}, id));
    }
    // train() dumps the file and opens its read storage before returning.
    ASSERT_EQ(0, index->train());
    verify_lazy_reads(index);
    ASSERT_EQ(0, index->close());
  }
  ASSERT_EQ(0u, memory_pool.used());

  {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(
        0, index->open(index_name, {StorageOptions::StorageType::kBufferPool,
                                    /*create_new=*/false, /*read_only=*/true}));
    verify_lazy_reads(index);
    ASSERT_EQ(0, index->close());
  }
}

TEST(IndexInterface, IvfBufferPoolSearchAfterOpenThreadExits) {
  constexpr uint32_t kDimension = 768;
  constexpr uint32_t kDocCount = 256;
  // Enough for VecBufferPool metadata plus only a fraction of this index's
  // data pages, so searches exercise real cache pressure rather than the
  // bypass-only fallback.
  constexpr size_t kBufferBudget = 1024 * 1024;
  const std::string index_name{"test_ivf_buffer_eviction.index"};
  zvec::test_util::RemoveTestFiles(index_name + "*");

  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .with_n_list(16)
                   .with_n_iters(4)
                   .build();

  {
    auto write_index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, write_index);
    ASSERT_EQ(0, write_index->open(index_name,
                                   {StorageOptions::StorageType::kMMAP, true}));

    std::vector<float> vector(kDimension);
    for (uint32_t id = 0; id < kDocCount; ++id) {
      std::fill(vector.begin(), vector.end(), static_cast<float>(id));
      VectorData vector_data{DenseVector{vector.data()}};
      ASSERT_EQ(0, write_index->add(vector_data, id));
    }
    ASSERT_EQ(0, write_index->train());
    ASSERT_EQ(0, write_index->close());
  }

  ASSERT_EQ(
      0, ::zvec::ailego::PoolPayloadBudget::get_instance().init(kBufferBudget));
  auto read_index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, read_index);

  // Load on a short-lived thread. Buffer-backed sub-indexes must own every
  // pointer they retain after Open rather than referencing that thread's TLS.
  int open_rc = -1;
  std::thread opener([&]() {
    open_rc = read_index->open(
        index_name, {StorageOptions::StorageType::kBufferPool, false, true});
  });
  opener.join();
  ASSERT_EQ(0, open_rc);

  auto query_param = IVFQueryParamBuilder()
                         .with_topk(1)
                         .with_nprobe(16)
                         .with_fetch_vector(true)
                         .build();
  auto search_one = [&](uint32_t id) {
    std::vector<float> query_vector(kDimension, static_cast<float>(id));
    VectorData query{DenseVector{query_vector.data()}};
    SearchResult result;
    if (read_index->search(query, query_param, &result) != 0 ||
        result.doc_list_.size() != 1 || result.doc_list_[0].key() != id) {
      return false;
    }
    auto vector = static_cast<const float *>(result.doc_list_[0].vector());
    return vector != nullptr && vector[0] == static_cast<float>(id);
  };

  for (uint32_t id : {0U, 63U, 127U, 191U, 255U}) {
    ASSERT_TRUE(search_one(id));
  }

  std::array<bool, 4> concurrent_ok{};
  std::array<std::thread, 4> workers;
  for (size_t i = 0; i < workers.size(); ++i) {
    workers[i] = std::thread([&, i]() {
      concurrent_ok[i] = search_one(static_cast<uint32_t>(i * 63));
    });
  }
  for (auto &worker : workers) {
    worker.join();
  }
  for (bool ok : concurrent_ok) {
    ASSERT_TRUE(ok);
  }

  auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  ASSERT_GT(memory_pool.metadata_used(), 0u);
  ASSERT_GT(memory_pool.used(), memory_pool.metadata_used());

  ASSERT_EQ(0, read_index->close());
  read_index.reset();
  ASSERT_EQ(0u, memory_pool.metadata_used());
  ASSERT_EQ(0u, memory_pool.used());
  zvec::test_util::RemoveTestFiles(index_name + "*");
  ASSERT_EQ(0, memory_pool.init(100 * 1024 * 1024));
}


#if DISKANN_SUPPORTED
TEST(IndexInterface, DiskAnnBufferPoolSearchAcrossBudgets) {
  // DiskANN owns its read workspace separately from the page cache. Both
  // dimensions must remain readable even when cache admission is impossible.
  for (const uint32_t kDimension : {1u, 64u}) {
    SCOPED_TRACE(kDimension);
    constexpr uint32_t kDocCount = 512;
    constexpr size_t kFullBudget = 8UL * 1024UL * 1024UL;
    const std::string index_name{"test_diskann_buffer_budgets.index"};
    auto &memory_pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
    const size_t previous_capacity = memory_pool.capacity();
    ASSERT_EQ(0u, memory_pool.used());
    auto cleanup = zvec::ailego::ScopeGuard::Make([&]() {
      zvec::test_util::RemoveTestFiles(index_name + "*");
      EXPECT_EQ(0u, memory_pool.used());
      EXPECT_EQ(0, memory_pool.init(previous_capacity));
    });
    zvec::test_util::RemoveTestFiles(index_name + "*");
    ASSERT_EQ(0, memory_pool.init(kFullBudget));

    std::mt19937 random(317);
    std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
    std::vector<float> values(kDocCount * kDimension);
    for (float &value : values) {
      value = uniform(random);
    }
    auto param = DiskAnnIndexParamBuilder()
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_max_degree(24)
                     .with_list_size(64)
                     .with_pq_chunk_num(kDimension == 1 ? 1 : 8)
                     .build();
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(index_name,
                               {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t id = 0; id < kDocCount; ++id) {
        ASSERT_EQ(
            0,
            index->add(VectorData{DenseVector{values.data() + id * kDimension}},
                       id));
      }
      ASSERT_EQ(0, index->train());
      ASSERT_EQ(0, index->close());
    }

    const size_t file_bytes = ReadIndexBytesForTest(index_name).size();
    const size_t page_size = zvec::ailego::kVectorPageSize;
    const size_t page_count = (file_bytes + page_size - 1) / page_size;
    const size_t metadata_bytes =
        zvec::ailego::VecBufferPool::metadata_bytes_for_page_count(page_count);
    ASSERT_GT(file_bytes, 4 * page_size);
    ASSERT_GT(metadata_bytes, 0u);

    auto query_param = std::make_shared<DiskAnnQueryParam>();
    query_param->topk = 10;
    query_param->list_size = 64;
    query_param->fetch_vector = true;
    using Result = std::vector<std::pair<uint64_t, float>>;
    std::array<Result, 8> baseline;
    auto query = [&](const Index::Pointer &index, size_t number, Result *out) {
      const auto id = static_cast<uint32_t>(number * 61);
      SearchResult result;
      ASSERT_EQ(0, index->search(
                       VectorData{DenseVector{values.data() + id * kDimension}},
                       query_param, &result));
      ASSERT_EQ(10u, result.doc_list_.size());
      out->clear();
      for (const auto &doc : result.doc_list_) {
        out->emplace_back(doc.key(), doc.score());
        ASSERT_LT(doc.key(), kDocCount);
        ASSERT_EQ(kDimension * sizeof(float), doc.vector_string().size());
        EXPECT_EQ(0, std::memcmp(doc.vector_string().data(),
                                 values.data() + doc.key() * kDimension,
                                 kDimension * sizeof(float)));
      }
    };
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_EQ(0, index->open(index_name, {StorageOptions::StorageType::kMMAP,
                                            false, true}));
      for (size_t i = 0; i < baseline.size(); ++i) {
        ASSERT_NO_FATAL_FAILURE(query(index, i, &baseline[i]));
      }
      ASSERT_EQ(0, index->close());
    }

    // Cover both bypass-only thresholds, then actual cache pressure and a pool
    // large enough for the entire index. Every mode reads the same built file.
    for (size_t budget : {page_size - 1, metadata_bytes + page_size - 1,
                          metadata_bytes + 4 * page_size, kFullBudget}) {
      SCOPED_TRACE(budget);
      ASSERT_EQ(0u, memory_pool.used());
      ASSERT_EQ(0, memory_pool.init(budget));
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      const StorageOptions read_options{
          StorageOptions::StorageType::kBufferPool, false, true};
      ASSERT_EQ(0, index->open(index_name, read_options));
      const bool cache_enabled = budget >= metadata_bytes + page_size;
      EXPECT_EQ(cache_enabled ? metadata_bytes : 0u,
                memory_pool.metadata_used());
      for (size_t repeat = 0; repeat < 2; ++repeat) {
        for (size_t i = 0; i < baseline.size(); ++i) {
          Result actual;
          ASSERT_NO_FATAL_FAILURE(query(index, i, &actual));
          EXPECT_EQ(baseline[i], actual);
          if (cache_enabled) {
            EXPECT_LE(memory_pool.stats().page_used, budget - metadata_bytes);
          } else {
            EXPECT_EQ(0u, memory_pool.metadata_used());
            EXPECT_EQ(0u, memory_pool.stats().page_used);
          }
        }
      }
      ASSERT_EQ(0, index->close());
      index.reset();
      EXPECT_EQ(0u, memory_pool.metadata_used());
      EXPECT_EQ(0u, memory_pool.stats().page_used);
      EXPECT_EQ(0u, memory_pool.used());
    }
  }
}
#endif  // DISKANN_SUPPORTED

TEST(IndexInterface, SparseGeneral) {
  constexpr uint32_t kSparseCount = 3;
  const std::string index_name{"test.index"};

  auto func = [&](const BaseIndexParam::Pointer &param,
                  const BaseIndexQueryParam::Pointer &query_param) {
    zvec::test_util::RemoveTestFiles(index_name);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);


    index->open(index_name, {StorageOptions::StorageType::kMMAP, true});

    std::vector<uint32_t> indices(kSparseCount);
    std::vector<float> values(kSparseCount);
    for (uint32_t i = 0; i < kSparseCount; ++i) {
      indices[i] = i;
      values[i] = i;
    }

    VectorData vector_data{
        SparseVector{kSparseCount, indices.data(), values.data()}};
    ASSERT_TRUE(0 == index->add(vector_data, 233));


    SearchResult result;
    VectorData query = {
        SparseVector{kSparseCount, indices.data(), values.data()}};
    index->search(query, query_param, &result);
    ASSERT_EQ(1, result.doc_list_.size());
    ASSERT_EQ(233, result.doc_list_[0].key());
    ASSERT_FLOAT_EQ(5.0f, result.doc_list_[0].score());

    if (query_param->fetch_vector) {
      auto &sparse_doc = result.doc_list_[0].sparse_doc();
      auto sparse_indices = reinterpret_cast<const uint32_t *>(
          sparse_doc.sparse_indices().data());
      for (uint32_t i = 0; i < kSparseCount; ++i) {
        ASSERT_EQ(i, sparse_indices[i]);
      }
      if (!result.reverted_sparse_values_list_.empty()) {
        ASSERT_EQ(1, result.reverted_sparse_values_list_.size());
        auto reverted_sparse_values = reinterpret_cast<const float *>(
            result.reverted_sparse_values_list_[0].data());
        for (uint32_t i = 0; i < kSparseCount; ++i) {
          ASSERT_EQ(i, reverted_sparse_values[i]);
        }
      } else {
        auto sparse_values =
            reinterpret_cast<const float *>(sparse_doc.sparse_values().data());
        for (uint32_t i = 0; i < kSparseCount; ++i) {
          ASSERT_EQ(i, sparse_values[i]);
        }
      }
    }

    values[1] = 0;
    values[2] = 0;
    VectorDataBuffer fetched_vector_data;
    ASSERT_TRUE(0 == index->fetch(233, &fetched_vector_data));
    const SparseVectorBuffer &sparse_vector_buffer =
        std::get<SparseVectorBuffer>(fetched_vector_data.vector_buffer);
    const uint32_t *fetched_indices =
        reinterpret_cast<const uint32_t *>(sparse_vector_buffer.indices.data());
    const float *fetched_values =
        reinterpret_cast<const float *>(sparse_vector_buffer.values.data());
    ASSERT_EQ(kSparseCount, sparse_vector_buffer.count);
    for (uint32_t i = 0; i < kSparseCount; ++i) {
      ASSERT_EQ(i, fetched_indices[i]);
      ASSERT_EQ(i, fetched_values[i]);
    }
    index->close();
    zvec::test_util::RemoveTestFiles(index_name);
  };


  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_data_type(DataType::DT_FP32)
                   .with_is_sparse(true)
                   .build();
  // func(param, FlatQueryParam{{.topk = 10, .fetch_vector = true}});
  func(FlatIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_is_sparse(true)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build());

  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_is_sparse(true)
           .with_ef_construction(100)
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
  func(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_is_sparse(true)
           .with_ef_construction(100)
           .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
           .build(),
       HNSWQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(true)
           .with_ef_search(20)
           .build());
}


TEST(IndexInterface, Merge) {
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"test.index"};

  auto del_index_file_func = [&](const std::string file_name) {
    zvec::test_util::RemoveTestFiles(file_name);
  };

  auto create_index_func =
      [&](const BaseIndexParam::Pointer &param,
          const std::string &index_name) -> Index::Pointer {
    del_index_file_func(index_name);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    if (index == nullptr ||
        0 != index->open(index_name,
                         {StorageOptions::StorageType::kMMAP, true})) {
      return nullptr;
    }
    return index;
  };

  auto func = [&](const BaseIndexParam::Pointer &param_target,
                  const BaseIndexParam::Pointer &param_source) {
    auto index1 = create_index_func(param_source, index_name + "1");
    ASSERT_NE(nullptr, index1);
    auto index2 = create_index_func(param_source, index_name + "2");
    ASSERT_NE(nullptr, index2);


    std::vector<float> vector(kDimension);
    vector[1] = 1.0f;
    vector[2] = 123.0f;
    VectorData vector_data{DenseVector{vector.data()}};
    ASSERT_TRUE(0 == index1->add(vector_data, 0));

    vector[1] = 2.0f;
    ASSERT_TRUE(0 == index2->add(vector_data, 0));
    vector[1] = 3.0f;
    ASSERT_TRUE(0 == index2->add(vector_data, 1));

    {
      VectorDataBuffer fetched_vector_data;
      ASSERT_TRUE(0 == index1->fetch(0, &fetched_vector_data));
      float *fetched_vector = reinterpret_cast<float *>(
          std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
              .data.data());
      ASSERT_FLOAT_EQ(1.0f, fetched_vector[1]);
      ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
    }
    {
      VectorDataBuffer fetched_vector_data;
      ASSERT_TRUE(0 == index2->fetch(0, &fetched_vector_data));
      float *fetched_vector = reinterpret_cast<float *>(
          std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
              .data.data());
      ASSERT_FLOAT_EQ(2.0f, fetched_vector[1]);
      ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
    }
    {
      VectorDataBuffer fetched_vector_data;
      ASSERT_TRUE(0 == index2->fetch(1, &fetched_vector_data));
      float *fetched_vector = reinterpret_cast<float *>(
          std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
              .data.data());
      ASSERT_FLOAT_EQ(3.0f, fetched_vector[1]);
      ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
    }

    {  // test reduce
      auto index3 = create_index_func(param_target, index_name + "3");
      ASSERT_NE(nullptr, index3);
      MergeOptions merge_options;
      merge_options.write_concurrency = (std::numeric_limits<uint32_t>::max)();
      ASSERT_TRUE(
          0 == index3->merge({index1, index2}, IndexFilter(), merge_options));
      ASSERT_TRUE(3 == index3->get_doc_count());
      {
        VectorDataBuffer fetched_vector_data;
        ASSERT_TRUE(0 == index3->fetch(0, &fetched_vector_data));
        float *fetched_vector = reinterpret_cast<float *>(
            std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
                .data.data());
        ASSERT_FLOAT_EQ(1.0f, fetched_vector[1]);
        ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
      }
      {
        VectorDataBuffer fetched_vector_data;
        ASSERT_TRUE(0 == index3->fetch(1, &fetched_vector_data));
        float *fetched_vector = reinterpret_cast<float *>(
            std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
                .data.data());
        ASSERT_FLOAT_EQ(2.0f, fetched_vector[1]);
        ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
      }
      index3->close();
      del_index_file_func(index_name + "3");
    }

    {  // test reduce with filter
      auto index3 = create_index_func(param_target, index_name + "3");
      ASSERT_NE(nullptr, index3);
      auto filter = IndexFilter();
      filter.set([](uint64_t key) { return key == 0; });  // TODO: uint32?
      zvec::ailego::ThreadPool pool(1, false);
      MergeOptions merge_options;
      merge_options.write_concurrency = (std::numeric_limits<uint32_t>::max)();
      merge_options.pool = &pool;
      ASSERT_TRUE(0 == index3->merge({index1, index2}, filter, merge_options));
      ASSERT_TRUE(2 == index3->get_doc_count());
      {
        VectorDataBuffer fetched_vector_data;
        ASSERT_TRUE(0 == index3->fetch(0, &fetched_vector_data));
        float *fetched_vector = reinterpret_cast<float *>(
            std::get<DenseVectorBuffer>(fetched_vector_data.vector_buffer)
                .data.data());
        ASSERT_FLOAT_EQ(2.0f, fetched_vector[1]);
        ASSERT_FLOAT_EQ(123.0f, fetched_vector[2]);
      }
      index3->close();
      del_index_file_func(index_name + "3");
    }

    index1->close();
    index2->close();
    del_index_file_func(index_name + "1");
    del_index_file_func(index_name + "2");
  };

  // same index
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_is_sparse(false)
                     .build();
    func(param, param);
  }
  {
    auto param = HNSWIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_is_sparse(false)
                     .build();
    func(param, param);
  }

  // different index
  {
    auto param_flat = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .build();
    auto param_hnsw = HNSWIndexParamBuilder()
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .build();
    func(param_flat, param_hnsw);
    func(param_hnsw, param_flat);
  }
}

class TurboFlatMergeTest
    : public testing::TestWithParam<std::pair<DataType, MetricType>> {};

TEST_P(TurboFlatMergeTest, MergeIntoIvfWithDenseIdRewrite) {
  constexpr uint32_t kDimension = 16;
  static constexpr uint32_t kSourceCount = 64;
  const std::string first_name{"provider_merge_ivf_source_1.index"};
  const std::string second_name{"provider_merge_ivf_source_2.index"};
  const std::string target_name{"provider_merge_ivf_target.index"};
  const auto [storage_type, metric] = GetParam();

  auto remove_files = [](const std::string &path) {
    zvec::test_util::RemoveTestFiles(path);
  };
  remove_files(first_name);
  remove_files(second_name);
  remove_files(target_name);

  auto source_param =
      FlatIndexParamBuilder()
          .with_metric_type(metric)
          .with_data_type(DataType::DT_FP32)
          .with_storage_data_type(storage_type == DataType::DT_FP16
                                      ? DataType::DT_FP16
                                      : DataType::DT_UNDEFINED)
          .with_quantizer_param(QuantizerParam(
              storage_type == DataType::DT_INT8   ? QuantizerType::kInt8
              : storage_type == DataType::DT_INT4 ? QuantizerType::kInt4
                                                  : QuantizerType::kNone))
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .build();
  auto target_param = IVFIndexParamBuilder()
                          .with_metric_type(metric)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .with_n_list(4)
                          .build();

  auto create_index = [](const BaseIndexParam::Pointer &param,
                         const std::string &path) {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    if (!index ||
        index->open(path, {StorageOptions::StorageType::kMMAP, true}) != 0) {
      return Index::Pointer();
    }
    return index;
  };

  auto first = create_index(source_param, first_name);
  auto second = create_index(source_param, second_name);
  auto target = create_index(target_param, target_name);
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  ASSERT_NE(nullptr, target);

  std::vector<float> vector(kDimension, 0.0f);
  for (uint32_t i = 0; i < kSourceCount; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vector[d] = i == 0 ? 0.0F : static_cast<float>(i + d) - 17.25F;
    }
    ASSERT_EQ(0, first->add(VectorData{DenseVector{vector.data()}}, i));
    for (auto &value : vector) value += 1000.0F;
    ASSERT_EQ(0, second->add(VectorData{DenseVector{vector.data()}}, i));
  }

  // Compare against decoded source values, including lossy storage precision.
  std::vector<std::string> expected;
  for (const auto &source : {first, second}) {
    for (uint32_t i = 0; i < kSourceCount; ++i) {
      if ((source == first && i == 3) || (source == second && i == 5)) continue;
      VectorDataBuffer fetched;
      ASSERT_EQ(0, source->fetch(i, &fetched));
      expected.push_back(
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
  }

  IndexFilter filter;
  filter.set([](uint64_t logical_id) {
    return logical_id == 3 || logical_id == kSourceCount + 5;
  });
  ASSERT_EQ(0, target->merge({first, second}, filter));
  ASSERT_EQ(kSourceCount * 2 - 2, target->get_doc_count());

  ASSERT_EQ(0, first->close());
  ASSERT_EQ(0, second->close());
  for (int pass = 0; pass < 2; ++pass) {
    for (uint32_t id = 0; id < expected.size(); ++id) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, target->fetch(id, &fetched));
      const auto &buffer =
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      ASSERT_EQ(kDimension * sizeof(float), buffer.size());
      const auto *actual = reinterpret_cast<const float *>(buffer.data());
      const auto *values = reinterpret_cast<const float *>(expected[id].data());
      for (uint32_t d = 0; d < kDimension; ++d) {
        EXPECT_NEAR(values[d], actual[d],
                    1.0e-4F * std::max(1.0F, std::abs(values[d])));
      }
    }
    ASSERT_EQ(0, target->close());
    if (pass == 0) {
      target = IndexFactory::CreateAndInitIndex(*target_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(target_name,
                                {StorageOptions::StorageType::kMMAP, false}));
    }
  }
  remove_files(first_name);
  remove_files(second_name);
  remove_files(target_name);
}

INSTANTIATE_TEST_SUITE_P(
    StorageAndMetric, TurboFlatMergeTest,
    testing::Values(
        std::make_pair(DataType::DT_FP32, MetricType::kL2sq),
        std::make_pair(DataType::DT_FP32, MetricType::kCosine),
        std::make_pair(DataType::DT_FP32, MetricType::kInnerProduct),
        std::make_pair(DataType::DT_FP16, MetricType::kL2sq),
        std::make_pair(DataType::DT_FP16, MetricType::kCosine),
        std::make_pair(DataType::DT_FP16, MetricType::kInnerProduct),
        std::make_pair(DataType::DT_INT8, MetricType::kL2sq),
        std::make_pair(DataType::DT_INT8, MetricType::kCosine),
        std::make_pair(DataType::DT_INT4, MetricType::kL2sq),
        std::make_pair(DataType::DT_INT4, MetricType::kCosine)));

TEST(IndexInterface, MergeUnquantizedFlatAndIvfSourcesWithOrdinalReads) {
  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 67;
  const std::string paths[] = {"ordinal_flat.index", "ordinal_ivf.index",
                               "ordinal_target.index"};
  auto flat_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDim)
                        .build();
  auto ivf_param = IVFIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(4)
                       .build();
  for (const auto &path : paths) zvec::test_util::RemoveTestFiles(path);
  std::vector<Index::Pointer> sources;
  std::vector<std::string> expected;
  for (uint32_t s = 0; s < 2; ++s) {
    auto source = s == 0 ? IndexFactory::CreateAndInitIndex(*flat_param)
                         : IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, source);
    ASSERT_EQ(
        0, source->open(paths[s], {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t i = 0; i < kCount; ++i) {
      std::vector<float> vec(kDim);
      for (uint32_t d = 0; d < kDim; ++d) {
        vec[d] = static_cast<float>((i * 47 + d * 29 + s * 71) % 311) - 23.25F;
      }
      ASSERT_EQ(0, source->add(VectorData{DenseVector{vec.data()}}, i));
      if (i != 3 && i != 66) {
        expected.emplace_back(reinterpret_cast<const char *>(vec.data()),
                              kDim * sizeof(float));
      }
    }
    if (s == 1) ASSERT_EQ(0, source->train());
    sources.push_back(std::move(source));
  }
  auto target = IndexFactory::CreateAndInitIndex(*ivf_param);
  ASSERT_NE(nullptr, target);
  ASSERT_EQ(0,
            target->open(paths[2], {StorageOptions::StorageType::kMMAP, true}));
  IndexFilter filter;
  filter.set([](uint64_t id) { return id % 67 == 3 || id % 67 == 66; });
  ASSERT_EQ(0, target->merge(sources, filter, {4, nullptr}));
  for (auto &source : sources) ASSERT_EQ(0, source->close());
  sources.clear();
  for (int pass = 0; pass < 2; ++pass) {
    ASSERT_EQ(expected.size(), target->get_doc_count());
    for (uint32_t id = 0; id < expected.size(); ++id) {
      VectorDataBuffer actual;
      ASSERT_EQ(0, target->fetch(id, &actual));
      EXPECT_EQ(expected[id],
                std::get<DenseVectorBuffer>(actual.vector_buffer).data);
    }
    auto query = IVFQueryParamBuilder().with_topk(1).with_nprobe(4).build();
    SearchResult result;
    ASSERT_EQ(0, target->search(VectorData{DenseVector{expected[7].data()}},
                                query, &result));
    ASSERT_EQ(1u, result.doc_list_.size());
    EXPECT_EQ(7u, result.doc_list_[0].key());
    ASSERT_EQ(0, target->close());
    if (pass == 0) {
      target = IndexFactory::CreateAndInitIndex(*ivf_param);
      ASSERT_EQ(0, target->open(paths[2],
                                {StorageOptions::StorageType::kMMAP, false}));
    }
  }
  for (const auto &path : paths) zvec::test_util::RemoveTestFiles(path);
}

TEST(IndexInterface, IvfCacheFetchRejectsMissingDocuments) {
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(16)
          .with_n_list(1)
          .build()};
  const std::string path = "builder_cache_fetch.index";
  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    zvec::test_util::RemoveTestFiles(path);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, true}));
    VectorDataBuffer fetched;
    auto expect_missing = [&](uint32_t id, int error) {
      fetched.vector_buffer = DenseVectorBuffer{"unchanged"};
      EXPECT_EQ(error, index->fetch(id, &fetched));
      EXPECT_EQ("unchanged",
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    };
    expect_missing(0, zvec::core::IndexError_OutOfRange);
    expect_missing(std::numeric_limits<uint32_t>::max(),
                   zvec::core::IndexError_OutOfRange);
    std::vector<float> vector(16, 0.125F);
    const std::string expected(reinterpret_cast<const char *>(vector.data()),
                               vector.size() * sizeof(float));
    ASSERT_EQ(0, index->add(VectorData{DenseVector{vector.data()}}, 3));
    expect_missing(0, zvec::core::IndexError_NoExist);
    expect_missing(2, zvec::core::IndexError_NoExist);
    expect_missing(4, zvec::core::IndexError_OutOfRange);
    ASSERT_EQ(0, index->fetch(3, &fetched));
    EXPECT_EQ(expected,
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    for (uint32_t id = 0; id < 3; ++id) {
      ASSERT_EQ(0, index->add(VectorData{DenseVector{vector.data()}}, id));
    }
    ASSERT_EQ(0, index->train());
    ASSERT_EQ(0, index->fetch(3, &fetched));
    EXPECT_EQ(expected,
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, index->close());
    zvec::test_util::RemoveTestFiles(path);
  }
}

TEST(IndexInterface, IvfRejectsMergeIntoReadyIndexWithoutChangingFile) {
  const std::string path = "ivf_ready_merge.index";
  const std::string source_path = "ivf_ready_merge_source.index";
  zvec::test_util::RemoveTestFiles(source_path);
  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(16)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(source_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> vector(16, 0.125F);
  for (uint32_t id = 0; id < 8; ++id) {
    ASSERT_EQ(0, source->add(VectorData{DenseVector{vector.data()}}, id));
  }
  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(16)
                   .with_n_list(1)
                   .build();
  for (bool merge : {false, true}) {
    for (bool reopen : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "merge=" << merge << " reopen=" << reopen);
      zvec::test_util::RemoveTestFiles(path);
      auto target = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0,
                target->open(path, {StorageOptions::StorageType::kMMAP, true}));
      if (merge) {
        IndexFilter filter;
        filter.set([](uint64_t id) { return id >= 4; });
        ASSERT_EQ(0, target->merge({source}, filter));
      } else {
        for (uint32_t id = 0; id < 4; ++id) {
          ASSERT_EQ(0, target->add(VectorData{DenseVector{vector.data()}}, id));
        }
        ASSERT_EQ(0, target->train());
      }
      if (reopen) {
        ASSERT_EQ(0, target->close());
        target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, target->open(path, {StorageOptions::StorageType::kMMAP,
                                         false, true}));
      }
      const auto bytes = ReadIndexBytesForTest(path);
      ASSERT_FALSE(bytes.empty());
      IndexFilter filter;
      filter.set([](uint64_t id) { return id >= 2; });
      EXPECT_EQ(zvec::core::IndexError_Unsupported,
                target->merge({source}, filter));
      EXPECT_EQ(bytes, ReadIndexBytesForTest(path));
      EXPECT_TRUE(target->is_trained());
      EXPECT_EQ(4u, target->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, target->fetch(3, &fetched));
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                            vector.size() * sizeof(float)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
      auto query = IVFQueryParamBuilder().with_topk(1).with_nprobe(1).build();
      SearchResult result;
      ASSERT_EQ(0, target->search(VectorData{DenseVector{vector.data()}}, query,
                                  &result));
      ASSERT_EQ(1u, result.doc_list_.size());
      EXPECT_FLOAT_EQ(0.0F, result.doc_list_[0].score());
      ASSERT_EQ(0, target->merge({}, {}));
      ASSERT_EQ(0, target->train());
      EXPECT_EQ(bytes, ReadIndexBytesForTest(path));
      ASSERT_EQ(0, target->close());
      zvec::test_util::RemoveTestFiles(path);
    }
  }
  ASSERT_EQ(0, source->close());
  zvec::test_util::RemoveTestFiles(source_path);
}


class InspectableIVFIndex : public IVFIndex {
 public:
  int initialize(const BaseIndexParam &param, uint32_t train_sample_count = 0) {
    proxima_index_params_.set(zvec::core::PARAM_IVF_BUILDER_TRAIN_SAMPLE_COUNT,
                              train_sample_count);
    return init(param);
  }
  std::weak_ptr<zvec::core::IndexBuilder> build_state() const {
    return builder_;
  }
  std::weak_ptr<zvec::core::IndexConverter> conversion_state() const {
    return converter_;
  }
  zvec::core::IndexHolder::Pointer converted_input() const {
    return converter_ ? converter_->result() : nullptr;
  }
  void replace_builder(zvec::core::IndexBuilder::Pointer builder) {
    builder_ = std::move(builder);
  }
  zvec::core::IndexReformer::Pointer replace_reformer(
      zvec::core::IndexReformer::Pointer reformer) {
    return std::exchange(reformer_, std::move(reformer));
  }
};

// Exercise converter/reformer lifetime on the retained legacy pipeline even
// though new FP32-input IVF indexes now select Turbo posting quantizers.
class InspectableLegacyIVFIndex : public InspectableIVFIndex {
 protected:
  int create_and_init_converter_reformer(
      const QuantizerParam &param, const BaseIndexParam &index_param) override {
    return Index::create_and_init_converter_reformer(param, index_param);
  }
};

TEST(IndexInterface, IvfPreservesBuildStateWhenDumpFails) {
  for (bool legacy : {false, true}) {
    SCOPED_TRACE(legacy);
    const std::string parent = "ivf_dump_missing_parent";
    zvec::test_util::RemoveTestFiles(parent);
    // FileDumper creates missing directories, so use a regular file as the
    // parent to make creating the output fail on every platform.
    std::ofstream blocker(parent);
    ASSERT_TRUE(blocker.good());
    blocker.close();
    auto param = IVFIndexParamBuilder()
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                     .with_dimension(16)
                     .with_n_list(1)
                     .build();
    std::shared_ptr<InspectableIVFIndex> inspected =
        legacy ? std::make_shared<InspectableLegacyIVFIndex>()
               : std::make_shared<InspectableIVFIndex>();
    ASSERT_EQ(0, inspected->initialize(*param));
    Index::Pointer target = inspected;
    auto build_state = inspected->build_state();
    ASSERT_EQ(0, target->open(parent + "/index",
                              {StorageOptions::StorageType::kMMAP, true}));
    auto conversion_state = inspected->conversion_state();
    ASSERT_EQ(!legacy, conversion_state.expired());
    std::vector<float> vector(16, 1.0F);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{vector.data()}}, 0));
    EXPECT_NE(0, target->train());
    EXPECT_FALSE(build_state.expired());
    EXPECT_EQ(!legacy, conversion_state.expired());
    EXPECT_EQ(legacy, inspected->converted_input() != nullptr);
    EXPECT_FALSE(target->is_trained());
    // The pending snapshot must not silently ignore newly added records.
    EXPECT_NE(0, target->add(VectorData{DenseVector{vector.data()}}, 1));
    auto converted_input = inspected->converted_input();
    EXPECT_NE(0, target->train());
    EXPECT_EQ(converted_input, inspected->converted_input());
    converted_input.reset();
    zvec::test_util::RemoveTestFiles(parent);
    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    EXPECT_TRUE(build_state.expired());
    EXPECT_TRUE(conversion_state.expired());
    EXPECT_EQ(nullptr, inspected->converted_input());
    EXPECT_EQ(1u, target->get_doc_count());
    VectorDataBuffer fetched;
    ASSERT_EQ(0, target->fetch(0, &fetched));
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                          vector.size() * sizeof(float)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, target->close());
    zvec::test_util::RemoveTestFiles(parent);
  }
}

class FailOnceIVFBuilder : public zvec::core::IndexBuilder {
 public:
  explicit FailOnceIVFBuilder(Pointer delegate)
      : delegate_(std::move(delegate)) {}
  int train(zvec::core::IndexThreads::Pointer threads,
            zvec::core::IndexHolder::Pointer holder) override {
    ++train_calls;
    return delegate_->train(std::move(threads), std::move(holder));
  }
  int build(zvec::core::IndexThreads::Pointer threads,
            zvec::core::IndexHolder::Pointer holder) override {
    ++build_calls;
    if (std::exchange(fail_build, false)) return zvec::core::IndexError_Runtime;
    return delegate_->build(std::move(threads), std::move(holder));
  }
  int dump(const zvec::core::IndexDumper::Pointer &dumper) override {
    ++dump_calls;
    if (std::exchange(fail_dump, false))
      return zvec::core::IndexError_WriteData;
    return delegate_->dump(dumper);
  }
  const Stats &stats() const override {
    return delegate_->stats();
  }
  int cleanup() override {
    return delegate_->cleanup();
  }
  bool fail_build{false};
  bool fail_dump{false};
  int train_calls{0};
  int build_calls{0};
  int dump_calls{0};

 private:
  Pointer delegate_;
};

TEST(IndexInterface, IvfRetriesOnlyTheIncompleteBuildStage) {
  const std::string path = "ivf_retry_build_stage.index";
  for (bool fail_build : {false, true}) {
    SCOPED_TRACE(fail_build);
    zvec::test_util::RemoveTestFiles(path);
    auto param = IVFIndexParamBuilder()
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(16)
                     .with_n_list(1)
                     .build();
    auto inspected = std::make_shared<InspectableIVFIndex>();
    ASSERT_EQ(0, inspected->initialize(*param));
    auto builder =
        std::make_shared<FailOnceIVFBuilder>(inspected->build_state().lock());
    inspected->replace_builder(builder);
    builder->fail_build = fail_build;
    builder->fail_dump = !fail_build;
    Index::Pointer target = inspected;
    ASSERT_EQ(0,
              target->open(path, {StorageOptions::StorageType::kMMAP, true}));
    std::vector<float> vector(16, 0.125F);
    ASSERT_EQ(0, target->add(VectorData{DenseVector{vector.data()}}, 0));
    EXPECT_NE(0, target->train());
    EXPECT_FALSE(target->is_trained());
    ASSERT_EQ(0, target->train());
    EXPECT_EQ(1, builder->train_calls);
    EXPECT_EQ(fail_build ? 2 : 1, builder->build_calls);
    EXPECT_EQ(fail_build ? 1 : 2, builder->dump_calls);
    EXPECT_EQ(1u, target->get_doc_count());
    ASSERT_EQ(0, target->train());
    EXPECT_EQ(1, builder->train_calls);
    ASSERT_EQ(0, target->close());
    zvec::test_util::RemoveTestFiles(path);
  }
}

TEST(IndexInterface, IvfRetriesOpeningWithoutRebuildingOrRedumping) {
  class FailingLoadReformer : public zvec::core::IndexReformer {
   public:
    int init(const zvec::ailego::Params &) override {
      return 0;
    }
    int cleanup() override {
      return 0;
    }
    int unload() override {
      return 0;
    }
    int load(zvec::core::IndexStorage::Pointer) override {
      return zvec::core::IndexError_ReadData;
    }
  };
  const std::string path = "ivf_retry_open.index";
  zvec::test_util::RemoveTestFiles(path);
  auto param = IVFIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(16)
                   .with_n_list(1)
                   .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                   .build();
  auto inspected = std::make_shared<InspectableLegacyIVFIndex>();
  ASSERT_EQ(0, inspected->initialize(*param));
  Index::Pointer target = inspected;
  auto build_state = inspected->build_state();
  auto reformer =
      inspected->replace_reformer(std::make_shared<FailingLoadReformer>());
  auto conversion_state = inspected->conversion_state();
  ASSERT_FALSE(conversion_state.expired());
  ASSERT_EQ(0, target->open(path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> vector(16, 0.125F);
  ASSERT_EQ(0, target->add(VectorData{DenseVector{vector.data()}}, 0));
  EXPECT_NE(0, target->train());
  EXPECT_FALSE(target->is_trained());
  EXPECT_TRUE(build_state.expired());
  EXPECT_TRUE(conversion_state.expired());
  EXPECT_EQ(nullptr, inspected->converted_input());
  EXPECT_TRUE(inspected->build_state().expired());
  EXPECT_EQ(1u, target->get_doc_count());
  EXPECT_EQ(nullptr, target->create_index_provider());
  VectorDataBuffer fetched;
  EXPECT_EQ(zvec::core::IndexError_NoReady, target->fetch(0, &fetched));
  EXPECT_EQ(0, target->merge({}, {}));
  {
    const std::string other_path = "ivf_retry_open_other.index";
    zvec::test_util::RemoveTestFiles(other_path);
    auto flat_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(16)
                          .build();
    auto other = IndexFactory::CreateAndInitIndex(*flat_param);
    ASSERT_NE(nullptr, other);
    ASSERT_EQ(
        0, other->open(other_path, {StorageOptions::StorageType::kMMAP, true}));
    ASSERT_EQ(0, other->add(VectorData{DenseVector{vector.data()}}, 0));
    EXPECT_EQ(zvec::core::IndexError_Unsupported, target->merge({other}, {}));
    EXPECT_EQ(zvec::core::IndexError_NoReady, other->merge({target}, {}));
    ASSERT_EQ(0, other->close());
    zvec::test_util::RemoveTestFiles(other_path);
  }
  inspected->replace_reformer(std::move(reformer));
  ASSERT_EQ(0, target->train());
  EXPECT_TRUE(inspected->build_state().expired());
  EXPECT_TRUE(conversion_state.expired());
  EXPECT_EQ(nullptr, inspected->converted_input());
  EXPECT_NE(nullptr, target->create_index_provider());
  EXPECT_EQ(1u, target->get_doc_count());
  ASSERT_EQ(0, target->fetch(0, &fetched));
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                        vector.size() * sizeof(float)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, target->close());
  zvec::test_util::RemoveTestFiles(path);
}

TEST(IndexInterface, IvfFailedMergeCanResumeDumpOrRestartWithNewInputs) {
  const std::string parent = "ivf_merge_retry_parent";
  const std::string source_path = "ivf_merge_retry_source.index";
  zvec::test_util::RemoveTestFiles(source_path);
  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(16)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(source_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> vector(16, 0.125F);
  for (uint32_t id = 0; id < 4; ++id) {
    ASSERT_EQ(0, source->add(VectorData{DenseVector{vector.data()}}, id));
  }
  for (bool restart_merge : {false, true}) {
    SCOPED_TRACE(restart_merge);
    zvec::test_util::RemoveTestFiles(parent);
    std::ofstream blocker(parent);
    ASSERT_TRUE(blocker.good());
    blocker.close();
    auto param = IVFIndexParamBuilder()
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(16)
                     .with_n_list(1)
                     .build();
    auto target = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(parent + "/index",
                              {StorageOptions::StorageType::kMMAP, true}));
    {
      // A blocked destination must not require a system scratch directory
      // to keep the built merge ready to retry.
#ifdef _WIN32
      static constexpr char kTempEnv[] = "TMP";
      auto set_temp = [](const char *value) {
        return _putenv_s(kTempEnv, value ? value : "");
      };
#else
      static constexpr char kTempEnv[] = "TMPDIR";
      auto set_temp = [](const char *value) {
        return value ? setenv(kTempEnv, value, 1) : unsetenv(kTempEnv);
      };
#endif
      const char *previous = std::getenv(kTempEnv);
      const bool had_previous = previous != nullptr;
      const std::string saved = had_previous ? previous : "";
      auto restore_temp = zvec::ailego::ScopeGuard::Make([&] {
        EXPECT_EQ(0, set_temp(had_previous ? saved.c_str() : nullptr));
      });
      ASSERT_EQ(0,
                set_temp(std::filesystem::absolute(parent).string().c_str()));
      EXPECT_EQ(zvec::core::IndexError_CreateFile, target->merge({source}, {}));
    }
    EXPECT_FALSE(target->is_trained());
    VectorDataBuffer fetched;
    EXPECT_EQ(zvec::core::IndexError_OutOfRange, target->fetch(0, &fetched));
    zvec::test_util::RemoveTestFiles(parent);
    IndexFilter filter;
    filter.set([](uint64_t id) { return id >= 2; });
    ASSERT_EQ(
        0, restart_merge ? target->merge({source}, filter) : target->train());
    EXPECT_TRUE(target->is_trained());
    EXPECT_EQ(restart_merge ? 2u : 4u, target->get_doc_count());
    ASSERT_EQ(0, target->fetch(0, &fetched));
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(vector.data()),
                          vector.size() * sizeof(float)),
              std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    ASSERT_EQ(0, target->close());
    zvec::test_util::RemoveTestFiles(parent);
  }
  ASSERT_EQ(0, source->close());
  zvec::test_util::RemoveTestFiles(source_path);
}

TEST(IndexInterface, BufferedDirectBuildRetriesAndAbandonsInput) {
  static constexpr uint32_t kDimension = 64;
  static constexpr uint32_t kCount = 64;
  const auto bp = StorageOptions::StorageType::kBufferPool;
  auto &budget = zvec::ailego::PoolPayloadBudget::get_instance();
  const auto old_budget = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, budget.init(old_budget)); });
  const std::string root = "buffered_direct_build_test";
  const auto output = root + "/output.index";
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&] { zvec::test_util::RemoveTestFiles(root); });

  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_data_type(DataType::DT_FP32)
          .with_metric_type(MetricType::kL2sq)
          .with_dimension(kDimension)
          .with_n_list(2)
          .build()};
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_data_type(DataType::DT_FP32)
                       .with_metric_type(MetricType::kL2sq)
                       .with_dimension(kDimension)
                       .with_n_list(2)
                       .build());
#endif

  for (const auto &param : params) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    zvec::test_util::RemoveTestFiles(root);
    ASSERT_TRUE(std::filesystem::create_directories(output));
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    std::array<float, kDimension> row{};

    // Abandon an unbuilt input and reopen the same handle without leaking docs.
    ASSERT_EQ(0, index->open(output, {bp, true}));
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, kCount));
    ASSERT_EQ(1u, index->get_doc_count());
    ASSERT_EQ(0, index->flush());
    ASSERT_EQ(0, index->close());
    ASSERT_EQ(0, index->open(output, {bp, true}));
    EXPECT_EQ(0u, index->get_doc_count());

    for (uint32_t id = 0; id < kCount; ++id) {
      row.fill(static_cast<float>(id + 1));
      ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, id));
    }
    row.fill(82.0f);
    ASSERT_EQ(0, index->add(VectorData{DenseVector{row.data()}}, 2));
    ASSERT_EQ(kCount, index->get_doc_count());
    ASSERT_NE(0, index->train());
    EXPECT_FALSE(index->is_trained());
    ASSERT_TRUE(std::filesystem::remove(output));
    ASSERT_EQ(0, index->train());
    // Rejecting a second open() must preserve the trained index state.
    EXPECT_NE(0, index->open(root + "/rejected", {bp, true}));
    ASSERT_TRUE(index->is_trained());
    ASSERT_EQ(kCount, index->get_doc_count());
    if (param->index_type != IndexType::kIVFRabitq) {
      VectorDataBuffer fetched;
      row.fill(82.0f);
      ASSERT_EQ(0, index->fetch(2, &fetched));
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, index->close());
  }
}

TEST(IndexInterface, IvfDumpRetryRetainsDecodedFlatInput) {
  const auto bp = StorageOptions::StorageType::kBufferPool;
  auto &budget = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const auto old_budget = budget.capacity();
  ASSERT_EQ(0, budget.init(64u << 20));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, budget.init(old_budget)); });

  const std::string root = "ivf_retry_writable_flat";
  zvec::test_util::RemoveTestFiles(root);
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&] { zvec::test_util::RemoveTestFiles(root); });
  auto flat = FlatIndexParamBuilder()
                  .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                  .with_metric_type(MetricType::kL2sq)
                  .with_data_type(DataType::DT_FP32)
                  .with_dimension(16)
                  .build();
  auto ivf = IVFIndexParamBuilder()
                 .with_metric_type(MetricType::kL2sq)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(16)
                 .with_n_list(1)
                 .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat);
  ASSERT_EQ(0, source->open(root + "/source", {bp, true}));
  std::array<float, 16> row;
  for (uint32_t id = 0; id < 8; ++id) {
    row.fill(static_cast<float>(id + 1));
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  const auto target_path = root + "/blocked";
  ASSERT_TRUE(std::filesystem::create_directory(target_path));
  auto target = IndexFactory::CreateAndInitIndex(*ivf);
  ASSERT_EQ(0, target->open(target_path, {bp, true}));
  ASSERT_NE(0, target->merge({source}, {}));
  // Mutate and append to source; retry must publish the retained decoded input.
  row.fill(99.0F);
  ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, 2));
  ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, 8));
  zvec::test_util::RemoveTestFiles(target_path);
  ASSERT_EQ(0, target->train());
  ASSERT_EQ(8u, target->get_doc_count());
  VectorDataBuffer fetched;
  row.fill(3.0F);
  ASSERT_EQ(0, target->fetch(2, &fetched));
  EXPECT_EQ(
      std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
      std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, target->close());
  ASSERT_EQ(0, source->close());
}

TEST(IndexInterface, IvfFilteredWritableFlatInputFitsBelowSourceSize) {
  static constexpr uint32_t kDimension = 512;
  static constexpr uint32_t kRowCount = 8193;
  static constexpr uint32_t kSparseStride = 31;
  static constexpr size_t kBudget = 96UL << 20;
  static constexpr size_t kHeadroom = 14UL << 20;
  static constexpr size_t kReserved = kBudget - kHeadroom;
  static_assert(kHeadroom < size_t{kRowCount} * kDimension * sizeof(float));
  const auto bp = StorageOptions::StorageType::kBufferPool;
  auto &budget = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const auto old_budget = budget.capacity();
  ASSERT_EQ(0, budget.init(kBudget));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, budget.init(old_budget)); });

  const std::string root = "ivf_filtered_writable_flat_legacy";
  zvec::test_util::RemoveTestFiles(root);
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&] { zvec::test_util::RemoveTestFiles(root); });
  auto flat = FlatIndexParamBuilder()
                  .with_metric_type(MetricType::kL2sq)
                  .with_data_type(DataType::DT_FP32)
                  .with_dimension(kDimension)
                  .build();
  auto ivf = IVFIndexParamBuilder()
                 .with_metric_type(MetricType::kL2sq)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_n_list(1)
                 .build();
  auto source = IndexFactory::CreateAndInitIndex(*flat);
  ASSERT_EQ(0, source->open(root + "/source", {bp, true}));
  auto row_at = [](uint32_t id) {
    std::array<float, kDimension> row;
    for (uint32_t dim = 0; dim < kDimension; ++dim) {
      row[dim] = static_cast<float>(2 * id + dim % 7);
    }
    return row;
  };
  for (uint32_t id = 0; id < kRowCount; ++id) {
    const auto row = row_at(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{row.data()}}, id));
  }
  ASSERT_EQ(0, source->flush());
  ASSERT_TRUE(budget.try_charge_workspace(kReserved));
  auto release = zvec::ailego::ScopeGuard::Make(
      [&] { budget.release_external(kReserved); });

  for (bool sparse : {false, true}) {
    SCOPED_TRACE(sparse);
    const auto target_path = root + "/target";
    zvec::test_util::RemoveTestFiles(target_path);
    std::array<unsigned int, kRowCount> calls{};
    const uint32_t stride = sparse ? kSparseStride : 1;
    IndexFilter filter;
    if (sparse) {
      filter.set([&](uint64_t id) {
        if (id >= kRowCount) return true;
        ++calls[id];
        return id % stride != 0;
      });
    }
    auto target = IndexFactory::CreateAndInitIndex(*ivf);
    ASSERT_EQ(0, target->open(target_path, {bp, true}));
    ASSERT_EQ(0, target->merge({source}, filter));
    if (sparse) {
      for (uint32_t id = 0; id < kRowCount; ++id) ASSERT_EQ(1u, calls[id]);
    }
    EXPECT_LE(budget.used(), budget.capacity());
    const uint32_t expected_count = 1 + (kRowCount - 1) / stride;
    ASSERT_EQ(expected_count, target->get_doc_count());
    for (uint32_t ord : {0u, expected_count / 2, expected_count - 1}) {
      const auto row = row_at(ord * stride);
      VectorDataBuffer fetched;
      ASSERT_EQ(0, target->fetch(ord, &fetched));
      EXPECT_EQ(
          std::string(reinterpret_cast<const char *>(row.data()), sizeof(row)),
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    ASSERT_EQ(0, target->close());
  }
  ASSERT_EQ(0, source->close());
}

TEST(IndexInterface, IvfReleasesBuildStateAndPreservesStoredVectors) {
  constexpr uint32_t kDimension = 16;
  constexpr uint32_t kCount = 64;
  const std::vector<std::pair<MetricType, QuantizerParam>> cases = {
      {MetricType::kL2sq, QuantizerParam(QuantizerType::kNone)},
      {MetricType::kCosine, QuantizerParam(QuantizerType::kNone)},
      {MetricType::kL2sq, QuantizerParam(QuantizerType::kFP16)},
      {MetricType::kCosine, QuantizerParam(QuantizerType::kFP16)},
      {MetricType::kL2sq, QuantizerParam(QuantizerType::kInt8)},
      {MetricType::kCosine, QuantizerParam(QuantizerType::kInt8)},
      {MetricType::kL2sq, QuantizerParam(QuantizerType::kInt8, true)},
      {MetricType::kCosine, QuantizerParam(QuantizerType::kInt8, true)},
  };
  for (const auto &[metric, quantizer] : cases) {
    for (const bool merge : {false, true}) {
      SCOPED_TRACE(::testing::Message()
                   << "metric=" << static_cast<int>(metric)
                   << " quantizer=" << static_cast<int>(quantizer.type)
                   << " rotate=" << quantizer.enable_rotate
                   << " merge=" << merge);
      const std::string path = "ivf_release_build_state.index";
      const std::string source_path = "ivf_release_build_source.index";
      zvec::test_util::RemoveTestFiles(path);
      zvec::test_util::RemoveTestFiles(source_path);
      auto param = IVFIndexParamBuilder()
                       .with_metric_type(metric)
                       .with_data_type(DataType::DT_FP32)
                       .with_quantizer_param(quantizer)
                       .with_dimension(kDimension)
                       .with_n_list(1)
                       .build();
      auto inspected = std::make_shared<InspectableIVFIndex>();
      // This tests build-state release and reformer persistence, not
      // quantized centroid arithmetic. OptKmeans currently averages INT8
      // record metadata as integer coordinates, which can corrupt scale/bias
      // with randomly rotated input. Train the single INT8 centroid from one
      // sample; all kCount distinct vectors still go through build and dump.
      const uint32_t train_sample_count =
          quantizer.type == QuantizerType::kInt8 ? 1 : 0;
      ASSERT_EQ(0, inspected->initialize(*param, train_sample_count));
      Index::Pointer target = inspected;
      auto build_state = inspected->build_state();
      auto conversion_state = inspected->conversion_state();
      EXPECT_EQ(!quantizer.enable_rotate, conversion_state.expired());
      ASSERT_EQ(0,
                target->open(path, {StorageOptions::StorageType::kMMAP, true}));
      auto source_param = FlatIndexParamBuilder()
                              .with_metric_type(metric)
                              .with_data_type(DataType::DT_FP32)
                              .with_dimension(kDimension)
                              .build();
      auto source = IndexFactory::CreateAndInitIndex(*source_param);
      ASSERT_NE(nullptr, source);
      ASSERT_EQ(0, source->open(source_path,
                                {StorageOptions::StorageType::kMMAP, true}));
      std::vector<float> vector(kDimension);
      for (uint32_t i = 0; i < kCount; ++i) {
        for (uint32_t d = 0; d < kDimension; ++d) {
          vector[d] = static_cast<float>(i + d + 1);
        }
        ASSERT_EQ(0, (merge ? source : target)
                         ->add(VectorData{DenseVector{vector.data()}}, i));
      }
      ASSERT_EQ(0, merge ? target->merge({source}, {}) : target->train());
      EXPECT_TRUE(build_state.expired());
      EXPECT_TRUE(conversion_state.expired());
      EXPECT_EQ(nullptr, inspected->converted_input());
      // Releasing the caller's source must also release its streamer, without
      // needing to destroy the successfully built target index.
      std::weak_ptr<zvec::core::IndexStreamer> source_state =
          source->index_searcher();
      ASSERT_EQ(0, source->close());
      source.reset();
      EXPECT_TRUE(source_state.expired());
      ASSERT_EQ(kCount, target->get_doc_count());
      ASSERT_EQ(0, target->merge({}, {}));
      // Calling train after the successful build must not try to rebuild
      // from the input cache that has already been released.
      ASSERT_EQ(0, target->train());

      VectorDataBuffer before;
      ASSERT_EQ(0, target->fetch(7, &before));
      const auto &before_data =
          std::get<DenseVectorBuffer>(before.vector_buffer).data;
      ASSERT_EQ(kDimension * sizeof(float), before_data.size());
      float squared_error = 0.0f;
      float squared_norm = 0.0f;
      for (uint32_t d = 0; d < kDimension; ++d) {
        const float expected = static_cast<float>(8 + d);
        const float actual =
            reinterpret_cast<const float *>(before_data.data())[d];
        squared_error += (expected - actual) * (expected - actual);
        squared_norm += expected * expected;
        if (quantizer.type != QuantizerType::kInt8) {
          EXPECT_NEAR(expected, actual,
                      quantizer.type == QuantizerType::kFP16 ? 0.02F : 0.3F);
        }
      }
      if (quantizer.type == QuantizerType::kInt8) {
        // Rounding contributes at most half a quantization step per
        // coordinate. Rotation preserves the error norm, but its coordinate
        // range can grow to sqrt(2) times the original vector norm.
        const float range = quantizer.enable_rotate
                                ? std::sqrt(2.0f * squared_norm)
                                : static_cast<float>(kDimension - 1);
        const float max_error =
            std::sqrt(static_cast<float>(kDimension)) * range / (2.0f * 254.0f);
        EXPECT_LE(std::sqrt(squared_error), max_error + 1e-4f);
      }
      auto query_param =
          IVFQueryParamBuilder().with_topk(4).with_nprobe(1).build();
      SearchResult result;
      ASSERT_EQ(0, target->search(VectorData{DenseVector{vector.data()}},
                                  query_param, &result));
      ASSERT_EQ(4u, result.doc_list_.size());
      for (const auto &doc : result.doc_list_) {
        EXPECT_TRUE(std::isfinite(doc.score()));
      }
      ASSERT_EQ(0, target->close());
      auto reopened = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(
          0, reopened->open(path, {StorageOptions::StorageType::kMMAP, false}));
      VectorDataBuffer after;
      ASSERT_EQ(0, reopened->fetch(7, &after));
      EXPECT_EQ(before_data,
                std::get<DenseVectorBuffer>(after.vector_buffer).data);
      SearchResult reopened_result;
      ASSERT_EQ(0, reopened->search(VectorData{DenseVector{vector.data()}},
                                    query_param, &reopened_result));
      ASSERT_EQ(result.doc_list_.size(), reopened_result.doc_list_.size());
      for (size_t i = 0; i < result.doc_list_.size(); ++i) {
        EXPECT_EQ(result.doc_list_[i].key(),
                  reopened_result.doc_list_[i].key());
        EXPECT_FLOAT_EQ(result.doc_list_[i].score(),
                        reopened_result.doc_list_[i].score());
      }
      ASSERT_EQ(0, reopened->close());
      zvec::test_util::RemoveTestFiles(path);
      zvec::test_util::RemoveTestFiles(source_path);
    }
  }
}

TEST(IndexInterface, FlatStorageDataTypeConvertsFp32InputAndQuery) {
  constexpr uint32_t kDimension = 17;
  constexpr uint32_t kVectorCount = 8;
  constexpr uint32_t kTopk = 4;
  const std::string source_name{"native_flat_refine_source.index"};
  zvec::test_util::RemoveTestFiles(source_name);

  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(source_name, {StorageOptions::StorageType::kMMAP, true}));

  std::vector<std::vector<float>> vectors(kVectorCount,
                                          std::vector<float>(kDimension));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vectors[i][d] = static_cast<float>((i * 47 + d * 29) % 311) - 23.25F;
    }
    ASSERT_EQ(0, source->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }

  auto to_native = [](const std::vector<float> &input, DataType target_type) {
    std::vector<float> output(input.size());
    if (target_type == DataType::DT_FP16) {
      std::vector<uint16_t> fp16(input.size());
      zvec::ailego::FloatHelper::ToFP16(input.data(), input.size(),
                                        fp16.data());
      zvec::ailego::FloatHelper::ToFP32(fp16.data(), fp16.size(),
                                        output.data());
    } else {
      for (size_t i = 0; i < input.size(); ++i) {
        const float value = input[i];
        output[i] = !(value > 0.0F) ? 0.0F
                    : value >= 255.0F
                        ? 255.0F
                        : static_cast<float>(static_cast<uint8_t>(value));
      }
    }
    return output;
  };

  for (const auto target_type : {DataType::DT_FP16, DataType::DT_UINT8}) {
    for (const bool use_contiguous : {false, true}) {
      const std::string target_name =
          std::string("native_flat_refine_") +
          (target_type == DataType::DT_FP16 ? "fp16_" : "uint8_") +
          (use_contiguous ? "contiguous.index" : "generic.index");
      zvec::test_util::RemoveTestFiles(target_name);

      auto target_param = FlatIndexParamBuilder()
                              .with_metric_type(MetricType::kL2sq)
                              .with_data_type(DataType::DT_FP32)
                              .with_storage_data_type(target_type)
                              .with_dimension(kDimension)
                              .with_is_sparse(false)
                              .with_use_contiguous_memory(use_contiguous)
                              .build();
      auto target = IndexFactory::CreateAndInitIndex(*target_param);
      ASSERT_NE(nullptr, target);
      ASSERT_EQ(0, target->open(target_name,
                                {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t i = 0; i < kVectorCount; ++i) {
        ASSERT_EQ(0,
                  target->add(VectorData{DenseVector{vectors[i].data()}}, i));
      }

      auto refiner_param = std::make_shared<RefinerParam>();
      refiner_param->scale_factor_ = kVectorCount;
      refiner_param->reference_index = target;
      auto query_param = FlatQueryParamBuilder()
                             .with_topk(kTopk)
                             .with_fetch_vector(true)
                             .with_refiner_param(refiner_param)
                             .build();

      constexpr uint32_t kQueryId = 3;
      SearchResult result;
      ASSERT_EQ(
          0, source->search(VectorData{DenseVector{vectors[kQueryId].data()}},
                            query_param, &result));

      auto direct_query_param = FlatQueryParamBuilder()
                                    .with_topk(kTopk)
                                    .with_fetch_vector(true)
                                    .build();
      SearchResult direct_result;
      ASSERT_EQ(
          0, target->search(VectorData{DenseVector{vectors[kQueryId].data()}},
                            direct_query_param, &direct_result));
      ASSERT_EQ(
          0, source->search(VectorData{DenseVector{vectors[kQueryId].data()}},
                            query_param, &result));

      const auto native_query = to_native(vectors[kQueryId], target_type);
      std::vector<std::pair<float, uint64_t>> expected;
      expected.reserve(kVectorCount);
      for (uint32_t i = 0; i < kVectorCount; ++i) {
        const auto native_vector = to_native(vectors[i], target_type);
        float distance = 0.0F;
        for (uint32_t d = 0; d < kDimension; ++d) {
          const float delta = native_vector[d] - native_query[d];
          distance += delta * delta;
        }
        expected.emplace_back(distance, i);
      }
      std::sort(expected.begin(), expected.end());

      ASSERT_EQ(kTopk, result.doc_list_.size());
      ASSERT_EQ(kTopk, result.reverted_vector_list_.size());
      ASSERT_EQ(kTopk, direct_result.doc_list_.size());
      ASSERT_EQ(kTopk, direct_result.reverted_vector_list_.size());
      for (size_t i = 0; i < kTopk; ++i) {
        EXPECT_EQ(expected[i].second, result.doc_list_[i].key());
        EXPECT_NEAR(expected[i].first, result.doc_list_[i].score(), 1e-3F);
        EXPECT_EQ(result.doc_list_[i].key(), direct_result.doc_list_[i].key());
        EXPECT_FLOAT_EQ(result.doc_list_[i].score(),
                        direct_result.doc_list_[i].score());

        const auto expected_vector =
            to_native(vectors[expected[i].second], target_type);
        const auto *restored = reinterpret_cast<const float *>(
            result.reverted_vector_list_[i].data());
        const auto *direct_restored = reinterpret_cast<const float *>(
            direct_result.reverted_vector_list_[i].data());
        for (uint32_t d = 0; d < kDimension; ++d) {
          EXPECT_FLOAT_EQ(expected_vector[d], restored[d]);
          EXPECT_FLOAT_EQ(restored[d], direct_restored[d]);
        }
      }

      ASSERT_EQ(0, target->close());
      zvec::test_util::RemoveTestFiles(target_name);
    }
  }

  ASSERT_EQ(0, source->close());
  zvec::test_util::RemoveTestFiles(source_name);
}

static Index::Pointer CreateFp16CosineTestIndex(bool storage, bool contiguous) {
  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kCosine)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(3)
                   .with_storage_data_type(storage ? DataType::DT_FP16
                                                   : DataType::DT_UNDEFINED)
                   .with_quantizer_param(QuantizerParam(
                       storage ? QuantizerType::kNone : QuantizerType::kFP16))
                   .with_use_contiguous_memory(contiguous)
                   .build();
  return IndexFactory::CreateAndInitIndex(*param);
}

TEST(IndexInterface, Fp16CosineReopenPreservesStoredEncoding) {
  const std::vector<float> vector{0.25371F, 0.27084F, 0.28797F};
  const VectorData query{DenseVector{vector.data()}};
  auto query_param =
      FlatQueryParamBuilder().with_topk(2).with_fetch_vector(true).build();
  const std::string path = "fp16_cosine_reopen.index";
  const std::string fresh_path = "fp16_cosine_reopen_fresh.index";
  for (bool stored_raw : {false, true}) {
    for (bool contiguous : {false, true}) {
      SCOPED_TRACE(testing::Message() << stored_raw << ", " << contiguous);
      zvec::test_util::RemoveTestFiles(path);
      zvec::test_util::RemoveTestFiles(fresh_path);
      auto writer = CreateFp16CosineTestIndex(stored_raw, contiguous);
      ASSERT_NE(nullptr, writer);
      ASSERT_EQ(0,
                writer->open(path, {StorageOptions::StorageType::kMMAP, true}));
      ASSERT_EQ(0, writer->add(query, 0));
      SearchResult original;
      ASSERT_EQ(0, writer->search(query, query_param, &original));
      ASSERT_EQ(1U, original.doc_list_.size());
      ASSERT_EQ(1U, original.reverted_vector_list_.size());
      ASSERT_EQ(0, writer->close());

      // Direct streamer opens reject an encoding mismatch; FlatIndex restores
      // it.
      auto wrong_mode = CreateFp16CosineTestIndex(!stored_raw, contiguous);
      auto storage = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_NE(nullptr, wrong_mode);
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init(zvec::ailego::Params{}));
      ASSERT_EQ(0, storage->open(path, false));
      EXPECT_EQ(zvec::core::IndexError_Mismatch,
                wrong_mode->index_searcher()->open(storage));
      wrong_mode.reset();
      ASSERT_EQ(0, storage->close());

      auto reopened = CreateFp16CosineTestIndex(true, contiguous);
      ASSERT_NE(nullptr, reopened);
      ASSERT_EQ(
          0, reopened->open(path, {StorageOptions::StorageType::kMMAP, false}));
      ASSERT_EQ(0, reopened->add(query, 1));
      SearchResult actual;
      ASSERT_EQ(0, reopened->search(query, query_param, &actual));
      ASSERT_EQ(2U, actual.doc_list_.size());
      ASSERT_EQ(2U, actual.reverted_vector_list_.size());
      for (size_t i = 0; i < 2; ++i) {
        EXPECT_FLOAT_EQ(original.doc_list_[0].score(),
                        actual.doc_list_[i].score());
        EXPECT_EQ(original.reverted_vector_list_[0],
                  actual.reverted_vector_list_[i]);
      }
      ASSERT_EQ(0, reopened->close());

      // A new file on this object must use the configured physical FP16 mode.
      ASSERT_EQ(0, reopened->open(fresh_path,
                                  {StorageOptions::StorageType::kMMAP, true}));
      int32_t storage_type = zvec::core::IndexMeta::DT_UNDEFINED;
      ASSERT_TRUE(reopened->index_searcher()->meta().quantizer_params().get(
          zvec::turbo::QUANTIZER_STORAGE_DATA_TYPE, &storage_type));
      EXPECT_EQ(zvec::core::IndexMeta::DT_FP16, storage_type);
      ASSERT_EQ(0, reopened->add(query, 0));
      SearchResult fresh;
      ASSERT_EQ(0, reopened->search(query, query_param, &fresh));
      ASSERT_EQ(1U, fresh.doc_list_.size());
      if (stored_raw) {
        EXPECT_FLOAT_EQ(original.doc_list_[0].score(),
                        fresh.doc_list_[0].score());
      } else {
        EXPECT_NE(original.doc_list_[0].score(), fresh.doc_list_[0].score());
      }
      ASSERT_EQ(0, reopened->close());
      zvec::test_util::RemoveTestFiles(path);
      zvec::test_util::RemoveTestFiles(fresh_path);
    }
  }
}

TEST(IndexInterface, Fp16CosineMergePreservesOrConvertsStoredEncoding) {
  const std::vector<std::vector<float>> vectors{{0.25371F, 0.27084F, 0.28797F},
                                                {-0.21317F, 0.73343F, 0.01237F},
                                                {0.63017F, -0.26331F, 0.61757F},
                                                {0.02334F, 0.65663F, 0.14325F}};
  const std::string source_path = "fp16_cosine_merge_source.index";
  const std::string target_path = "fp16_cosine_merge_target.index";
  const std::string reference_path = "fp16_cosine_merge_reference.index";
  for (bool source_raw : {false, true}) {
    for (bool target_raw : {false, true}) {
      for (bool contiguous : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << source_raw << ", " << target_raw << ", " << contiguous);
        auto source = CreateFp16CosineTestIndex(source_raw, !contiguous);
        auto target = CreateFp16CosineTestIndex(target_raw, contiguous);
        ASSERT_NE(nullptr, source);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0, source->open(source_path,
                                  {StorageOptions::StorageType::kMMAP, true}));
        ASSERT_EQ(0, target->open(target_path,
                                  {StorageOptions::StorageType::kMMAP, true}));
        for (uint32_t i = 0; i < vectors.size(); ++i) {
          ASSERT_EQ(0,
                    source->add(VectorData{DenseVector{vectors[i].data()}}, i));
        }

        // Same-mode merges must retain bytes; cross-mode merges must match
        // fetching the source vectors and inserting them into the target mode.
        auto reference = source;
        if (source_raw != target_raw) {
          reference = CreateFp16CosineTestIndex(target_raw, contiguous);
          ASSERT_NE(nullptr, reference);
          ASSERT_EQ(
              0, reference->open(reference_path,
                                 {StorageOptions::StorageType::kMMAP, true}));
          for (uint32_t i = 0; i < vectors.size(); ++i) {
            VectorDataBuffer fetched;
            ASSERT_EQ(0, source->fetch(i, &fetched));
            const auto &data =
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
            ASSERT_EQ(0,
                      reference->add(VectorData{DenseVector{data.data()}}, i));
          }
        }
        MergeOptions options;
        options.write_concurrency = 1;
        ASSERT_EQ(0, target->merge({source}, IndexFilter(), options));
        ASSERT_EQ(vectors.size(), target->get_doc_count());
        auto expected = reference->create_index_provider();
        auto actual = target->create_index_provider();
        ASSERT_NE(nullptr, expected);
        ASSERT_NE(nullptr, actual);
        ASSERT_EQ(expected->element_size(), actual->element_size());
        for (uint32_t i = 0; i < vectors.size(); ++i) {
          ASSERT_NE(nullptr, expected->get_vector(i));
          ASSERT_NE(nullptr, actual->get_vector(i));
          EXPECT_EQ(0,
                    std::memcmp(expected->get_vector(i), actual->get_vector(i),
                                expected->element_size()));
        }
        if (reference != source) {
          ASSERT_EQ(0, reference->close());
        }
        ASSERT_EQ(0, target->close());
        ASSERT_EQ(0, source->close());
        for (const auto &path : {source_path, target_path, reference_path}) {
          zvec::test_util::RemoveTestFiles(path);
        }
      }
    }
  }
}

TEST(IndexInterface, Fp16CosineRefinementMatchesFp16Storage) {
  constexpr uint32_t kDimension = 33;
  constexpr uint32_t kVectorCount = 40;
  constexpr uint32_t kTopk = 16;
  const std::string source_name{"fp16_cosine_refine_source.index"};
  zvec::test_util::RemoveTestFiles(source_name);

  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kCosine)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(source_name, {StorageOptions::StorageType::kMMAP, true}));

  // Documents must stay far apart in FP16 space: vectors spaced more finely
  // than the FP16 resolution quantize to (nearly) the same codes and their
  // cosine scores tie. Tied scores leave the top-k order up to the
  // enumeration order of each search path (full scan vs brute force over
  // refiner candidates), which makes the key/vector comparisons below depend
  // on the SIMD kernel in use. Integer-valued components are exact in FP16
  // and keep neighboring scores well separated.
  std::vector<std::vector<float>> vectors(kVectorCount,
                                          std::vector<float>(kDimension));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      const int32_t value =
          static_cast<int32_t>((i * 37U + d * 19U) % 97U) - 48;
      vectors[i][d] = static_cast<float>(value);
    }
    ASSERT_EQ(0, source->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }

  std::vector<float> query = vectors[7];
  for (uint32_t d = 0; d < kDimension; ++d) {
    query[d] += static_cast<float>(static_cast<int32_t>(d % 5) - 2) * 0.01F;
  }

  for (const bool use_contiguous : {false, true}) {
    const std::string target_name = use_contiguous
                                        ? "fp16_cosine_refine_contiguous.index"
                                        : "fp16_cosine_refine_generic.index";
    zvec::test_util::RemoveTestFiles(target_name);
    auto target_param = FlatIndexParamBuilder()
                            .with_metric_type(MetricType::kCosine)
                            .with_data_type(DataType::DT_FP32)
                            .with_storage_data_type(DataType::DT_FP16)
                            .with_dimension(kDimension)
                            .with_is_sparse(false)
                            .with_use_contiguous_memory(use_contiguous)
                            .build();
    {
      auto writer = IndexFactory::CreateAndInitIndex(*target_param);
      ASSERT_NE(nullptr, writer);
      ASSERT_EQ(0, writer->open(target_name,
                                {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t i = 0; i < kVectorCount; ++i) {
        ASSERT_EQ(0,
                  writer->add(VectorData{DenseVector{vectors[i].data()}}, i));
      }
      ASSERT_EQ(0, writer->close());
    }

    auto target = IndexFactory::CreateAndInitIndex(*target_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(target_name,
                              {StorageOptions::StorageType::kMMAP, false}));
    int32_t storage_type = zvec::core::IndexMeta::DT_UNDEFINED;
    ASSERT_TRUE(target->index_searcher()->meta().quantizer_params().get(
        zvec::turbo::QUANTIZER_STORAGE_DATA_TYPE, &storage_type));
    EXPECT_EQ(zvec::core::IndexMeta::DT_FP16, storage_type);

    auto query_param = FlatQueryParamBuilder()
                           .with_topk(kTopk)
                           .with_fetch_vector(true)
                           .build();
    SearchResult direct_result;
    ASSERT_EQ(0, target->search(VectorData{DenseVector{query.data()}},
                                query_param, &direct_result));

    auto refiner_param = std::make_shared<RefinerParam>();
    refiner_param->scale_factor_ = kVectorCount;
    refiner_param->reference_index = target;
    auto refine_param = FlatQueryParamBuilder()
                            .with_topk(kTopk)
                            .with_fetch_vector(true)
                            .with_refiner_param(refiner_param)
                            .build();
    SearchResult refined_result;
    ASSERT_EQ(0, source->search(VectorData{DenseVector{query.data()}},
                                refine_param, &refined_result));

    ASSERT_EQ(direct_result.doc_list_.size(), refined_result.doc_list_.size());
    ASSERT_EQ(direct_result.doc_list_.size(),
              direct_result.reverted_vector_list_.size());
    ASSERT_EQ(direct_result.reverted_vector_list_.size(),
              refined_result.reverted_vector_list_.size());
    for (size_t i = 0; i < direct_result.doc_list_.size(); ++i) {
      EXPECT_EQ(direct_result.doc_list_[i].key(),
                refined_result.doc_list_[i].key());
      EXPECT_NEAR(direct_result.doc_list_[i].score(),
                  refined_result.doc_list_[i].score(), 1e-6F);

      ASSERT_EQ(kDimension * sizeof(float),
                refined_result.reverted_vector_list_[i].size());
      ASSERT_EQ(kDimension * sizeof(float),
                direct_result.reverted_vector_list_[i].size());
      const auto *restored = reinterpret_cast<const float *>(
          refined_result.reverted_vector_list_[i].data());
      const auto *direct_restored = reinterpret_cast<const float *>(
          direct_result.reverted_vector_list_[i].data());
      for (uint32_t d = 0; d < kDimension; ++d) {
        EXPECT_FLOAT_EQ(direct_restored[d], restored[d]);
      }
    }

    ASSERT_EQ(0, target->close());
    zvec::test_util::RemoveTestFiles(target_name);
  }

  ASSERT_EQ(0, source->close());
  zvec::test_util::RemoveTestFiles(source_name);
}

TEST(IndexInterface, FlatCandidateHandoffPreservesModesAndContextReuse) {
  constexpr uint32_t kDimension = 16;
  const std::string coarse_path = "flat_handoff_coarse.index";
  const std::string fine_path = "flat_handoff_fine.index";
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);
  auto coarse_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .build();
  auto fine_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_storage_data_type(DataType::DT_FP16)
                        .with_dimension(kDimension)
                        .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
  ASSERT_TRUE(coarse);
  ASSERT_TRUE(fine);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  ASSERT_EQ(0,
            fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> vector(kDimension, 0.0f);
  for (uint64_t key = 0; key < 12; ++key) {
    vector[0] = float(key);
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vector.data()}}, key));
    vector[0] = float(key) + 10.0f;
    ASSERT_EQ(0, fine->add(VectorData{DenseVector{vector.data()}}, key));
  }
  vector[0] = 0.25f;
  const VectorData query{DenseVector{vector.data()}};
  auto refiner = std::make_shared<RefinerParam>();
  refiner->scale_factor_ = 2.0f;
  refiner->reference_index = fine;
  SearchResult actual;
  // Reusing a Flat context must not carry a previous request's radius into
  // an unrestricted search, or lose the radius when it is enabled again.
  for (float radius : {1.0f, 0.0f, 1.0f, 0.0f}) {
    SCOPED_TRACE(radius);
    auto param =
        FlatQueryParamBuilder().with_topk(12).with_radius(radius).build();
    ASSERT_EQ(0, coarse->search(query, param, &actual));
    ASSERT_EQ(radius > 0.0f ? 2U : 12U, actual.doc_list_.size());
    for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
      EXPECT_EQ(i, actual.doc_list_[i].key());
    }
  }
  for (int mode : {0, 1, 2, 3, 4, 5, 0}) {
    SCOPED_TRACE(mode);
    auto make_param = [&](uint32_t topk) {
      auto param = FlatQueryParamBuilder().with_topk(topk).build();
      if (mode == 1) param->is_linear = true;
      if (mode == 2) {
        param->bf_pks = std::make_shared<std::vector<uint64_t>>(
            std::initializer_list<uint64_t>{9, 7, 5, 3, 1, 999});
      }
      if (mode == 3) param->bf_pks = std::make_shared<std::vector<uint64_t>>();
      if (mode == 4) {
        param->filter = std::make_shared<IndexFilter>();
        param->filter->set([](uint64_t key) { return key >= 4; });
      }
      if (mode == 5) param->radius = 1.0f;
      return param;
    };
    auto candidate_param = make_param(6);
    SearchResult candidates;
    ASSERT_EQ(0, coarse->search(query, candidate_param, &candidates));
    auto explicit_param =
        FlatQueryParamBuilder().with_topk(3).with_fetch_vector(true).build();
    explicit_param->bf_pks = std::make_shared<std::vector<uint64_t>>();
    for (const auto &doc : candidates.doc_list_) {
      explicit_param->bf_pks->push_back(doc.key());
    }
    SearchResult expected;
    ASSERT_EQ(0, fine->search(query, explicit_param, &expected));
    auto refine_param = make_param(3);
    refine_param->refiner_param = refiner;
    refine_param->fetch_vector = true;
    ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
    ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
    for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
      EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
      EXPECT_FLOAT_EQ(expected.doc_list_[i].score(),
                      actual.doc_list_[i].score());
    }
    EXPECT_EQ(expected.reverted_vector_list_, actual.reverted_vector_list_);
  }
  // A failed request must not leak its coarse radius into the next search.
  auto failed_param = FlatQueryParamBuilder()
                          .with_topk(3)
                          .with_radius(0.01f)
                          .with_refiner_param(refiner)
                          .build();
  refiner->reference_index.reset();
  EXPECT_NE(0, coarse->search(query, failed_param, &actual));
  refiner->reference_index = fine;
  auto valid_param =
      FlatQueryParamBuilder().with_topk(3).with_refiner_param(refiner).build();
  ASSERT_EQ(0, coarse->search(query, valid_param, &actual));
  EXPECT_EQ(3U, actual.doc_list_.size());
  ASSERT_EQ(0, coarse->close());
  ASSERT_EQ(0, fine->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);
}

TEST(IndexInterface, HnswNativeRefineMatchesExplicitCandidates) {
  constexpr uint32_t kDimension = 17;
  // Keep the data set just above the streamer's BF fallback threshold so both
  // the explicit candidate search and the refine handoff exercise HNSW search.
  constexpr uint32_t kCount =
      zvec::core::HnswEntity::kDefaultBruteForceThreshold + 1;
  constexpr uint32_t kTopk = 5;
  constexpr uint32_t kCandidates = 20;
  const std::string coarse_path = "hnsw_handoff_coarse.index";
  const std::string fine_path = "hnsw_handoff_fine.index";
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto coarse_param =
      HNSWIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
          .with_m(16)
          .with_ef_construction(kCount)
          .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_TRUE(coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<std::vector<float>> vectors(kCount,
                                          std::vector<float>(kDimension));
  for (uint32_t id = 0; id < kCount; ++id) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vectors[id][d] = float((id * 37 + d * 13) % 251) + 0.37f;
    }
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vectors[id].data()}}, id));
  }
  // Reuse the Flat context across native types and layouts, including a
  // switch back. Its query storage must survive any context refresh.
  for (auto type : {DataType::DT_FP16, DataType::DT_UINT8, DataType::DT_FP16}) {
    for (bool contiguous : {false, true}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(contiguous);
      zvec::test_util::RemoveTestFiles(fine_path);
      auto fine_param = FlatIndexParamBuilder()
                            .with_metric_type(MetricType::kL2sq)
                            .with_data_type(DataType::DT_FP32)
                            .with_storage_data_type(type)
                            .with_dimension(kDimension)
                            .with_use_contiguous_memory(contiguous)
                            .build();
      auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
      ASSERT_TRUE(fine);
      ASSERT_EQ(
          0, fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
      for (uint32_t id = 0; id < kCount; ++id) {
        ASSERT_EQ(0,
                  fine->add(VectorData{DenseVector{vectors[id].data()}}, id));
      }
      auto refiner = std::make_shared<RefinerParam>();
      refiner->scale_factor_ = float(kCandidates) / kTopk;
      refiner->reference_index = fine;
      auto refine_param = HNSWQueryParamBuilder()
                              .with_topk(kTopk)
                              .with_ef_search(kCount)
                              .with_fetch_vector(true)
                              .with_refiner_param(refiner)
                              .build();
      SearchResult actual;
      for (uint32_t query_id : {7U, 23U, 7U}) {
        const VectorData query{DenseVector{vectors[query_id].data()}};
        auto candidate_param = HNSWQueryParamBuilder()
                                   .with_topk(kCandidates)
                                   .with_ef_search(kCount)
                                   .build();
        SearchResult candidates;
        ASSERT_EQ(0, coarse->search(query, candidate_param, &candidates));
        auto explicit_param = FlatQueryParamBuilder()
                                  .with_topk(kTopk)
                                  .with_fetch_vector(true)
                                  .build();
        explicit_param->bf_pks = std::make_shared<std::vector<uint64_t>>();
        for (const auto &doc : candidates.doc_list_) {
          explicit_param->bf_pks->push_back(doc.key());
        }
        SearchResult expected;
        ASSERT_EQ(0, fine->search(query, explicit_param, &expected));
        ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
        ASSERT_EQ(kTopk, actual.doc_list_.size());
        ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
        for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
          EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
          EXPECT_FLOAT_EQ(expected.doc_list_[i].score(),
                          actual.doc_list_[i].score());
        }
        EXPECT_EQ(expected.reverted_vector_list_, actual.reverted_vector_list_);
      }
      const VectorData query{DenseVector{vectors[7].data()}};
      for (float invalid :
           {-1.0f, (std::numeric_limits<float>::infinity)(),
            std::numeric_limits<float>::quiet_NaN(),
            (std::numeric_limits<float>::max)(),
            static_cast<float>((std::numeric_limits<int>::max)())}) {
        SCOPED_TRACE(invalid);
        refiner->scale_factor_ = invalid;
        EXPECT_EQ(int(zvec::core::IndexError_InvalidArgument),
                  coarse->search(query, refine_param, &actual));
      }
      refiner->scale_factor_ = 0.5f;
      ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
      EXPECT_EQ(kTopk, actual.doc_list_.size());
      refiner->scale_factor_ = 0.0f;
      ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
      EXPECT_EQ(kTopk, actual.doc_list_.size());
      refiner->scale_factor_ = float(kCandidates) / kTopk;
      ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
      EXPECT_EQ(kTopk, actual.doc_list_.size());
      ASSERT_EQ(0, fine->close());
      zvec::test_util::RemoveTestFiles(fine_path);
    }
  }
  ASSERT_EQ(0, coarse->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
}

TEST(IndexInterface, VamanaNativeRefineMatchesExplicitCandidates) {
  constexpr uint32_t kDimension = 17;
  // Keep the data set just above the streamer's BF fallback threshold so both
  // candidate searches exercise the contiguous Vamana graph path.
  constexpr uint32_t kCount =
      zvec::core::VamanaEntity::kDefaultBruteForceThreshold + 1;
  constexpr uint32_t kTopk = 5;
  constexpr uint32_t kCandidates = 20;
  constexpr uint32_t kEfSearch = 64;
  const std::string coarse_path = "vamana_handoff_coarse.index";
  const std::string fine_path = "vamana_handoff_fine.index";
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);

  auto coarse_param =
      VamanaIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_quantizer_param(QuantizerParam(QuantizerType::kInt8))
          .with_max_degree(16)
          .with_search_list_size(32)
          .with_alpha(1.2f)
          .with_use_contiguous_memory(true)
          .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_TRUE(coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));

  std::vector<std::vector<float>> vectors(kCount,
                                          std::vector<float>(kDimension));
  for (uint32_t id = 0; id < kCount; ++id) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vectors[id][d] = float((id * 37 + d * 13) % 251) + 0.37f;
    }
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vectors[id].data()}}, id));
  }
  ASSERT_EQ(0, coarse->train());

  auto fine_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_use_contiguous_memory(true)
                        .build();
  auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
  ASSERT_TRUE(fine);
  ASSERT_EQ(0,
            fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    ASSERT_EQ(0, fine->add(VectorData{DenseVector{vectors[id].data()}}, id));
  }

  auto refiner = std::make_shared<RefinerParam>();
  refiner->scale_factor_ = float(kCandidates) / kTopk;
  refiner->reference_index = fine;
  auto refine_param = VamanaQueryParamBuilder()
                          .with_topk(kTopk)
                          .with_ef_search(kEfSearch)
                          .with_fetch_vector(true)
                          .with_refiner_param(refiner)
                          .build();
  auto candidate_param = VamanaQueryParamBuilder()
                             .with_topk(kCandidates)
                             .with_ef_search(kEfSearch)
                             .build();

  for (uint32_t query_id : {7U, 23U, 7U}) {
    SCOPED_TRACE(query_id);
    const VectorData query{DenseVector{vectors[query_id].data()}};
    SearchResult candidates;
    ASSERT_EQ(0, coarse->search(query, candidate_param, &candidates));
    ASSERT_EQ(kCandidates, candidates.doc_list_.size());

    auto explicit_param = FlatQueryParamBuilder()
                              .with_topk(kTopk)
                              .with_fetch_vector(true)
                              .build();
    explicit_param->bf_pks = std::make_shared<std::vector<uint64_t>>();
    for (const auto &doc : candidates.doc_list_) {
      explicit_param->bf_pks->push_back(doc.key());
    }

    SearchResult expected;
    SearchResult actual;
    ASSERT_EQ(0, fine->search(query, explicit_param, &expected));
    ASSERT_EQ(0, coarse->search(query, refine_param, &actual));
    ASSERT_EQ(kTopk, actual.doc_list_.size());
    ASSERT_EQ(expected.doc_list_.size(), actual.doc_list_.size());
    for (size_t i = 0; i < actual.doc_list_.size(); ++i) {
      EXPECT_EQ(expected.doc_list_[i].key(), actual.doc_list_[i].key());
      EXPECT_FLOAT_EQ(expected.doc_list_[i].score(),
                      actual.doc_list_[i].score());
    }
    EXPECT_EQ(expected.reverted_vector_list_, actual.reverted_vector_list_);
  }

  // Default refine scale uses graph-specific query parameters to determine
  // the candidate count. Validate their type before accessing those fields.
  auto wrong_refiner = std::make_shared<RefinerParam>();
  wrong_refiner->reference_index = fine;
  auto wrong_param = HNSWQueryParamBuilder()
                         .with_topk(kTopk)
                         .with_refiner_param(wrong_refiner)
                         .build();
  std::array<int64_t, kTopk> ids{};
  const VectorData invalid_query{DenseVector{vectors[7].data()}};
  SearchResult invalid_result;
  const int expected_error =
      coarse->search(invalid_query, wrong_param, &invalid_result);
  ASSERT_NE(0, expected_error);
  EXPECT_EQ(expected_error,
            coarse->search_internal_ids(invalid_query, wrong_param, ids.data(),
                                        nullptr));

  ASSERT_EQ(0, coarse->close());
  ASSERT_EQ(0, fine->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);
}

TEST(IndexInterface, VamanaTwoPassFinalizeOnMerge) {
  constexpr uint32_t kDimension = 16;
  constexpr uint32_t kVectorCount = 64;
  const std::string source_name{"vamana_two_pass_source.index"};
  const std::string target_name{"vamana_two_pass_target.index"};

  auto remove_files = [](const std::string &path) {
    zvec::test_util::RemoveTestFiles(path);
  };
  remove_files(source_name);
  remove_files(target_name);

  auto source_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .build();
  auto source = IndexFactory::CreateAndInitIndex(*source_param);
  ASSERT_NE(nullptr, source);
  ASSERT_EQ(
      0, source->open(source_name, {StorageOptions::StorageType::kMMAP, true}));

  std::vector<std::vector<float>> vectors(kVectorCount,
                                          std::vector<float>(kDimension));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vectors[i][d] = static_cast<float>((i * 17 + d * 13) % 101);
    }
    VectorData data{DenseVector{vectors[i].data()}};
    ASSERT_EQ(0, source->add(data, i));
  }

  auto run_merge = [&](bool two_pass_build, bool use_default = false) {
    remove_files(target_name);
    auto target_param = VamanaIndexParamBuilder()
                            .with_metric_type(MetricType::kL2sq)
                            .with_data_type(DataType::DT_FP32)
                            .with_dimension(kDimension)
                            .with_is_sparse(false)
                            .with_max_degree(16)
                            .with_search_list_size(32)
                            .with_alpha(1.5f)
                            .build();
    ASSERT_TRUE(target_param->two_pass_build);
    if (!use_default) {
      target_param->two_pass_build = two_pass_build;
    }
    auto target = IndexFactory::CreateAndInitIndex(*target_param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(0, target->open(target_name,
                              {StorageOptions::StorageType::kMMAP, true}));
    ASSERT_EQ(0, target->merge({source}, IndexFilter()));
    ASSERT_EQ(kVectorCount, target->get_doc_count());

    const uint32_t expected_refine_passes = two_pass_build ? 1U : 0U;
    const uint32_t expected_build_passes = two_pass_build ? 2U : 1U;
    const float expected_initial_alpha = two_pass_build ? 1.0f : 1.5f;

    uint32_t refine_pass_count = (std::numeric_limits<uint32_t>::max)();
    ASSERT_TRUE(target->index_searcher()->stats().get_attribute(
        "vamana_refine_pass_count", &refine_pass_count));
    EXPECT_EQ(expected_refine_passes, refine_pass_count);

    uint32_t build_pass_count = (std::numeric_limits<uint32_t>::max)();
    ASSERT_TRUE(target->index_searcher()->stats().get_attribute(
        "vamana_build_pass_count", &build_pass_count));
    EXPECT_EQ(expected_build_passes, build_pass_count);

    float initial_build_alpha = 0.0f;
    ASSERT_TRUE(target->index_searcher()->stats().get_attribute(
        "vamana_initial_build_alpha", &initial_build_alpha));
    EXPECT_FLOAT_EQ(expected_initial_alpha, initial_build_alpha);

    // Finalization is idempotent: persistence must not rerun the second pass.
    auto *vamana_streamer = dynamic_cast<zvec::core::VamanaStreamer *>(
        target->index_searcher().get());
    ASSERT_NE(nullptr, vamana_streamer);
    ASSERT_EQ(0, vamana_streamer->finalize_build());
    ASSERT_TRUE(target->index_searcher()->stats().get_attribute(
        "vamana_refine_pass_count", &refine_pass_count));
    EXPECT_EQ(expected_refine_passes, refine_pass_count);
    ASSERT_TRUE(target->index_searcher()->stats().get_attribute(
        "vamana_build_pass_count", &build_pass_count));
    EXPECT_EQ(expected_build_passes, build_pass_count);

    ASSERT_EQ(0, target->flush());
    ASSERT_EQ(0, target->close());

    auto reopened = IndexFactory::CreateAndInitIndex(*target_param);
    ASSERT_NE(nullptr, reopened);
    ASSERT_EQ(0, reopened->open(target_name,
                                {StorageOptions::StorageType::kMMAP, false}));
    auto query_param = VamanaQueryParamBuilder()
                           .with_topk(10)
                           .with_fetch_vector(false)
                           .with_ef_search(64)
                           .build();
    VectorData query{DenseVector{vectors[7].data()}};
    SearchResult result;
    ASSERT_EQ(0, reopened->search(query, query_param, &result));
    ASSERT_FALSE(result.doc_list_.empty());
    EXPECT_TRUE(std::any_of(result.doc_list_.begin(), result.doc_list_.end(),
                            [](const auto &doc) { return doc.key() == 7U; }));
    ASSERT_EQ(0, reopened->close());
  };

  run_merge(false);
  run_merge(true);
  run_merge(true, true);

  ASSERT_EQ(0, source->close());
  remove_files(source_name);
  remove_files(target_name);
}

TEST(IndexInterface, VamanaTwoPassSerialization) {
  VamanaIndexParam param;
  EXPECT_TRUE(param.two_pass_build);
  for (bool two_pass_build : {false, true}) {
    param.two_pass_build = two_pass_build;
    for (bool omit_empty_value : {false, true}) {
      const auto json = param.serialize_to_json(omit_empty_value);
      EXPECT_EQ(json.find("\"two_pass_build\"") != std::string::npos,
                !omit_empty_value || two_pass_build);
      VamanaIndexParam restored;
      ASSERT_TRUE(restored.deserialize_from_json(json));
      EXPECT_EQ(two_pass_build, restored.two_pass_build);
    }
  }
}

TEST(IndexInterface, Serialize) {
  {
    std::cout << "\n\n----flat index----" << std::endl;
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_storage_data_type(DataType::DT_FP16)
                     .build();

    std::cout << "flat index -- omit=true: " << param->serialize_to_json(true)
              << std::endl;
    std::cout << "omit=false: " << param->serialize_to_json() << std::endl;

    auto deserialized_param =
        IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json());
    ASSERT_NE(nullptr, deserialized_param.get());
    auto flat_param =
        std::dynamic_pointer_cast<FlatIndexParam>(deserialized_param);
    ASSERT_NE(nullptr, flat_param);
    EXPECT_EQ(DataType::DT_FP16, flat_param->storage_data_type);

    std::cout << "serialize then de then se:"
              << deserialized_param->serialize_to_json() << std::endl;

    ASSERT_TRUE(deserialized_param->serialize_to_json() ==
                param->serialize_to_json());
    ASSERT_TRUE(deserialized_param->serialize_to_json(true) ==
                param->serialize_to_json(true));
  }

  {
    std::cout << "\n\n----hnsw index----" << std::endl;
    auto param = HNSWIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_quantizer_param(QuantizerParam{QuantizerType::kFP16})
                     .build();

    std::cout << "hnsw index -- omit=true: " << param->serialize_to_json(true)
              << std::endl;
    std::cout << "hnsw index -- omit=false: " << param->serialize_to_json()
              << std::endl;

    auto deserialized_param =
        IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json());
    ASSERT_NE(nullptr, deserialized_param.get());

    std::cout << "serialize then de then se:"
              << deserialized_param->serialize_to_json() << std::endl;


    ASSERT_TRUE(deserialized_param->serialize_to_json() ==
                param->serialize_to_json());
    ASSERT_TRUE(deserialized_param->serialize_to_json(true) ==
                param->serialize_to_json(true));
  }

  {
    std::cout << "\n\n----flat query----" << std::endl;
    auto param =
        FlatQueryParamBuilder().with_topk(10).with_fetch_vector(true).build();
    std::cout << "flat query -- omit=true: "
              << IndexFactory::QueryParamSerializeToJson(*param, true)
              << std::endl;
    std::cout << "flat query -- omit=false: "
              << IndexFactory::QueryParamSerializeToJson(*param) << std::endl;

    auto deserialized_param =
        IndexFactory::QueryParamDeserializeFromJson<FlatQueryParam>(
            IndexFactory::QueryParamSerializeToJson(*param));
    ASSERT_NE(nullptr, deserialized_param.get());

    std::cout << "serialize then de then se:"
              << IndexFactory::QueryParamSerializeToJson(*deserialized_param)
              << std::endl;

    ASSERT_TRUE(IndexFactory::QueryParamSerializeToJson(*deserialized_param) ==
                IndexFactory::QueryParamSerializeToJson(*param));
  }

  {
    std::cout << "\n\n----hnsw query----" << std::endl;
    auto param = HNSWQueryParamBuilder()
                     .with_topk(10)
                     .with_fetch_vector(true)
                     .with_ef_search(20)
                     .build();
    std::cout << "hnsw query -- omit=true: "
              << IndexFactory::QueryParamSerializeToJson(*param, true)
              << std::endl;
    std::cout << "hnsw query -- omit=false: "
              << IndexFactory::QueryParamSerializeToJson(*param, false)
              << std::endl;

    auto deserialized_param =
        IndexFactory::QueryParamDeserializeFromJson<HNSWQueryParam>(
            IndexFactory::QueryParamSerializeToJson(*param));
    ASSERT_NE(nullptr, deserialized_param.get());

    std::cout << "serialize then de then se:"
              << IndexFactory::QueryParamSerializeToJson(*deserialized_param)
              << std::endl;

    ASSERT_TRUE(IndexFactory::QueryParamSerializeToJson(*deserialized_param) ==
                IndexFactory::QueryParamSerializeToJson(*param));
  }

  {
    std::cout << "\n\n----vamana index----" << std::endl;
    auto param = VamanaIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_max_degree(32)
                     .with_search_list_size(100)
                     .with_alpha(1.2f)
                     .build();

    std::cout << "vamana index -- omit=true: " << param->serialize_to_json(true)
              << std::endl;
    std::cout << "vamana index -- omit=false: " << param->serialize_to_json()
              << std::endl;

    auto deserialized_param =
        IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json());
    ASSERT_NE(nullptr, deserialized_param.get());

    std::cout << "serialize then de then se:"
              << deserialized_param->serialize_to_json() << std::endl;

    ASSERT_TRUE(deserialized_param->serialize_to_json() ==
                param->serialize_to_json());
    ASSERT_TRUE(deserialized_param->serialize_to_json(true) ==
                param->serialize_to_json(true));
  }

  {
    std::cout << "\n\n----hnsw index with use_contiguous_memory----"
              << std::endl;
    auto param = std::make_shared<HNSWIndexParam>();
    param->metric_type = MetricType::kL2sq;
    param->data_type = DataType::DT_FP32;
    param->dimension = 64;
    param->use_contiguous_memory = true;

    auto json_str = param->serialize_to_json();
    std::cout << "hnsw contiguous -- json: " << json_str << std::endl;
    ASSERT_TRUE(json_str.find("use_contiguous_memory") != std::string::npos);

    auto deserialized_param =
        IndexFactory::DeserializeIndexParamFromJson(json_str);
    ASSERT_NE(nullptr, deserialized_param.get());
    auto hnsw_param =
        std::dynamic_pointer_cast<HNSWIndexParam>(deserialized_param);
    ASSERT_NE(nullptr, hnsw_param.get());
    ASSERT_TRUE(hnsw_param->use_contiguous_memory);

    ASSERT_TRUE(deserialized_param->serialize_to_json() == json_str);
  }

  {
    std::cout << "\n\n----vamana index with use_contiguous_memory----"
              << std::endl;
    auto param = std::make_shared<VamanaIndexParam>();
    param->metric_type = MetricType::kL2sq;
    param->data_type = DataType::DT_FP32;
    param->dimension = 64;
    param->max_degree = 48;
    param->search_list_size = 200;
    param->alpha = 1.5f;
    param->use_contiguous_memory = true;
    param->two_pass_build = true;

    auto json_str = param->serialize_to_json();
    std::cout << "vamana contiguous -- json: " << json_str << std::endl;
    ASSERT_TRUE(json_str.find("use_contiguous_memory") != std::string::npos);
    ASSERT_TRUE(json_str.find("two_pass_build") != std::string::npos);

    auto deserialized_param =
        IndexFactory::DeserializeIndexParamFromJson(json_str);
    ASSERT_NE(nullptr, deserialized_param.get());
    auto vamana_param =
        std::dynamic_pointer_cast<VamanaIndexParam>(deserialized_param);
    ASSERT_NE(nullptr, vamana_param.get());
    ASSERT_TRUE(vamana_param->use_contiguous_memory);
    ASSERT_TRUE(vamana_param->two_pass_build);
    ASSERT_EQ(48, vamana_param->max_degree);
    ASSERT_EQ(200, vamana_param->search_list_size);
    ASSERT_FLOAT_EQ(1.5f, vamana_param->alpha);

    ASSERT_TRUE(deserialized_param->serialize_to_json() == json_str);
  }

  {
    std::cout << "\n\n----vamana query----" << std::endl;
    auto param = VamanaQueryParamBuilder()
                     .with_topk(10)
                     .with_fetch_vector(true)
                     .with_ef_search(50)
                     .build();
    std::cout << "vamana query -- omit=true: "
              << IndexFactory::QueryParamSerializeToJson(*param, true)
              << std::endl;
    std::cout << "vamana query -- omit=false: "
              << IndexFactory::QueryParamSerializeToJson(*param) << std::endl;

    auto deserialized_param =
        IndexFactory::QueryParamDeserializeFromJson<VamanaQueryParam>(
            IndexFactory::QueryParamSerializeToJson(*param));
    ASSERT_NE(nullptr, deserialized_param.get());

    std::cout << "serialize then de then se:"
              << IndexFactory::QueryParamSerializeToJson(*deserialized_param)
              << std::endl;

    ASSERT_TRUE(IndexFactory::QueryParamSerializeToJson(*deserialized_param) ==
                IndexFactory::QueryParamSerializeToJson(*param));
  }
#if DISKANN_SUPPORTED
  {
    DiskAnnQueryParam param;
    param.topk = 12;
    param.list_size = 80;
    const auto json = IndexFactory::QueryParamSerializeToJson(param);
    const auto parsed =
        IndexFactory::QueryParamDeserializeFromJson<DiskAnnQueryParam>(json);
    ASSERT_NE(nullptr, parsed);
    EXPECT_EQ(param.topk, parsed->topk);
    EXPECT_EQ(param.list_size, parsed->list_size);
  }
#endif
}

TEST(IndexInterface, Failure) {
  // Test unsupported index type
  {
    auto param = std::make_shared<BaseIndexParam>(IndexType::kIVF);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(nullptr, index);
  }

  // Test unsupported metric type
  {
    auto param =
        FlatIndexParamBuilder()
            .with_metric_type(MetricType::kNone)  // L2 not supported for sparse
            .with_data_type(DataType::DT_FP32)
            .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(nullptr, index);
  }

  // Test unsupported metric type for sparse index
  {
    auto param =
        FlatIndexParamBuilder()
            .with_metric_type(MetricType::kL2sq)  // L2 not supported for sparse
            .with_data_type(DataType::DT_FP32)
            .with_is_sparse(true)
            .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(nullptr, index);
  }

  // // Test unsupported quantizer type
  // {
  //   auto param = FlatIndexParamBuilder()
  //                    .with_metric_type(MetricType::kInnerProduct)
  //                    .with_data_type(DataType::DT_INT4)
  //                    .with_dimension(64)
  //                    .with_is_sparse(false)
  //                    .with_quantizer_param(
  //                        QuantizerParam(QuantizerType::kInt8))  //
  //                        Unsupported
  //                    .build();
  //   auto index = IndexFactory::CreateAndInitIndex(*param);
  //   ASSERT_EQ(nullptr, index);
  // }
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(true)
                     .with_quantizer_param(
                         QuantizerParam(QuantizerType::kInt8))  // Unsupported
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(nullptr, index);
  }

  // Test unsupported data type for cosine metric
  {
    auto param =
        FlatIndexParamBuilder()
            .with_metric_type(MetricType::kCosine)
            .with_data_type(DataType::DT_INT8)  // Unsupported for cosine
            .with_dimension(64)
            .with_is_sparse(false)
            .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(nullptr, index);
  }

  // Test invalid storage type
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    StorageOptions invalid_storage;
    invalid_storage.type = StorageOptions::StorageType::kNone;  // Unsupported
    int ret = index->open("test.index", invalid_storage);
    ASSERT_NE(0, ret);
  }

  // Test invalid vector data type for dense operations
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    // Try to add sparse vector to dense index
    std::vector<uint32_t> indices = {0, 1, 2};
    std::vector<float> values = {1.0f, 2.0f, 3.0f};
    VectorData sparse_vector_data{
        SparseVector{3, indices.data(), values.data()}};

    int ret = index->add(sparse_vector_data, 1);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test invalid vector data type for sparse operations
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_is_sparse(true)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    // Try to add dense vector to sparse index
    std::vector<float> vector(64, 1.0f);
    VectorData dense_vector_data{DenseVector{vector.data()}};

    int ret = index->add(dense_vector_data, 1);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test fetch non-existent document
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    VectorDataBuffer fetched_vector_data;
    int ret = index->fetch(999, &fetched_vector_data);  // Non-existent doc_id
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test search with invalid vector data
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    // Add a vector first
    std::vector<float> vector(64, 1.0f);
    VectorData vector_data{DenseVector{vector.data()}};
    ASSERT_EQ(0, index->add(vector_data, 1));

    // Try to search with sparse vector in dense index
    std::vector<uint32_t> indices = {0, 1, 2};
    std::vector<float> values = {1.0f, 2.0f, 3.0f};
    VectorData sparse_query{SparseVector{3, indices.data(), values.data()}};

    SearchResult result;
    FlatQueryParam::Pointer query_param =
        FlatQueryParamBuilder().with_topk(10).with_fetch_vector(false).build();
    int ret = index->search(sparse_query, query_param, &result);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test merge with invalid write concurrency
  {
    auto param1 = FlatIndexParamBuilder()
                      .with_metric_type(MetricType::kInnerProduct)
                      .with_data_type(DataType::DT_FP32)
                      .with_dimension(64)
                      .with_is_sparse(false)
                      .build();
    auto index1 = IndexFactory::CreateAndInitIndex(*param1);
    ASSERT_NE(nullptr, index1);
    index1->open("test1.index", {StorageOptions::StorageType::kMMAP, true});

    auto param2 = FlatIndexParamBuilder()
                      .with_metric_type(MetricType::kInnerProduct)
                      .with_data_type(DataType::DT_FP32)
                      .with_dimension(64)
                      .with_is_sparse(false)
                      .build();
    auto index2 = IndexFactory::CreateAndInitIndex(*param2);
    ASSERT_NE(nullptr, index2);
    index2->open("test2.index", {StorageOptions::StorageType::kMMAP, true});

    auto param3 = FlatIndexParamBuilder()
                      .with_metric_type(MetricType::kInnerProduct)
                      .with_data_type(DataType::DT_FP32)
                      .with_dimension(64)
                      .with_is_sparse(false)
                      .build();
    auto index3 = IndexFactory::CreateAndInitIndex(*param3);
    ASSERT_NE(nullptr, index3);
    index3->open("test3.index", {StorageOptions::StorageType::kMMAP, true});

    MergeOptions invalid_options;
    invalid_options.write_concurrency = 0;  // Invalid: must be > 0

    int ret = index3->merge({index1, index2}, IndexFilter(), invalid_options);
    ASSERT_NE(0, ret);

    index1->close();
    index2->close();
    index3->close();
    zvec::test_util::RemoveTestFiles("test1.index");
    zvec::test_util::RemoveTestFiles("test2.index");
    zvec::test_util::RemoveTestFiles("test3.index");
  }

  // Test Vamana search with ef_search == 0 (invalid, ef_search must be > 0)
  {
    auto param = VamanaIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_max_degree(32)
                     .with_search_list_size(100)
                     .with_alpha(1.2f)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(64, 1.0f);
    VectorData vector_data{DenseVector{vector.data()}};
    ASSERT_EQ(0, index->add(vector_data, 1));

    VectorData query{DenseVector{vector.data()}};
    auto query_param = VamanaQueryParamBuilder()
                           .with_topk(10)
                           .with_fetch_vector(false)
                           .with_ef_search(0)
                           .build();
    SearchResult result;
    int ret = index->search(query, query_param, &result);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test Vamana search with ef_search > 2048 (invalid upper bound)
  {
    auto param = VamanaIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_max_degree(32)
                     .with_search_list_size(100)
                     .with_alpha(1.2f)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(64, 1.0f);
    VectorData vector_data{DenseVector{vector.data()}};
    ASSERT_EQ(0, index->add(vector_data, 1));

    VectorData query{DenseVector{vector.data()}};
    auto query_param = VamanaQueryParamBuilder()
                           .with_topk(10)
                           .with_fetch_vector(false)
                           .with_ef_search(4096)
                           .build();
    SearchResult result;
    int ret = index->search(query, query_param, &result);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }

  // Test Vamana search with wrong query param type (HNSWQueryParam instead of
  // VamanaQueryParam)
  {
    auto param = VamanaIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(64)
                     .with_is_sparse(false)
                     .with_max_degree(32)
                     .with_search_list_size(100)
                     .with_alpha(1.2f)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open("test.index", {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(64, 1.0f);
    VectorData vector_data{DenseVector{vector.data()}};
    ASSERT_EQ(0, index->add(vector_data, 1));

    VectorData query{DenseVector{vector.data()}};
    // Intentionally pass an HNSWQueryParam to a Vamana index
    auto wrong_query_param = HNSWQueryParamBuilder()
                                 .with_topk(10)
                                 .with_fetch_vector(false)
                                 .with_ef_search(50)
                                 .build();
    SearchResult result;
    int ret = index->search(query, wrong_query_param, &result);
    ASSERT_NE(0, ret);

    index->close();
    zvec::test_util::RemoveTestFiles("test.index");
  }
}

TEST(IndexInterface, SerializeFailure) {
  // Test invalid JSON deserialization
  {
    std::string invalid_json = "invalid json string";
    auto param = IndexFactory::DeserializeIndexParamFromJson(invalid_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test JSON with invalid enum value
  {
    std::string invalid_enum_json = R"({
      "index_type": "kInvalidType",
      "metric_type": "kL2",
      "dimension": 64,
      "is_sparse": false,
      "data_type": "DT_FP32"
    })";
    auto param = IndexFactory::DeserializeIndexParamFromJson(invalid_enum_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test JSON with invalid field type
  {
    std::string invalid_type_json = R"({
      "index_type": "kFlat",
      "metric_type": "kL2",
      "dimension": "not_a_number",
      "is_sparse": false,
      "data_type": "DT_FP32"
    })";
    auto param = IndexFactory::DeserializeIndexParamFromJson(invalid_type_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test JSON with invalid field type
  {
    std::string invalid_type_json = R"({
      "index_type": "kHNSW",
      "metric_type": "kL2",
      "dimension": 1,
      "is_sparse": "false",
      "data_type": "DT_FP32"
    })";
    auto param = IndexFactory::DeserializeIndexParamFromJson(invalid_type_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test unsupported index_type
  {
    std::string wrong_type_json = R"({
      "index_type": "kNone",
      "metric_type": "kL2",
      "dimension": 64,
      "is_sparse": false,
      "data_type": "DT_FP32"
    })";
    auto param = IndexFactory::DeserializeIndexParamFromJson(wrong_type_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test QueryParam deserialization with invalid JSON
  {
    std::string invalid_json = "invalid json";
    auto param = IndexFactory::QueryParamDeserializeFromJson<FlatQueryParam>(
        invalid_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test QueryParam deserialization with invalid enum
  {
    std::string invalid_enum_json = R"({
      "index_type": "kInvalidType",
      "topk": 10,
      "fetch_vector": false,
      "radius": 0.0,
      "is_linear": false
    })";
    auto param = IndexFactory::QueryParamDeserializeFromJson<FlatQueryParam>(
        invalid_enum_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test QueryParam deserialization with invalid field type
  {
    std::string invalid_type_json = R"({
      "index_type": "kFlat",
      "topk": "not_a_number",
      "fetch_vector": false,
      "radius": 0.0,
      "is_linear": false
    })";
    auto param = IndexFactory::QueryParamDeserializeFromJson<FlatQueryParam>(
        invalid_type_json);
    ASSERT_EQ(nullptr, param);
  }

  // Test HNSWQueryParam deserialization with invalid field type
  {
    std::string invalid_type_json = R"({
      "index_type": "kHNSW",
      "topk": 10,
      "fetch_vector": false,
      "radius": 0.0,
      "is_linear": false,
      "ef_search": "not_a_number"
    })";
    auto param = IndexFactory::QueryParamDeserializeFromJson<HNSWQueryParam>(
        invalid_type_json);
    ASSERT_EQ(nullptr, param);
  }
}

TEST(IndexInterface, Score) {
  const std::string index_file_path = "test_indexer.index";
  const int kTopk = 10;
  constexpr uint32_t kDocId1 = 2345;
  constexpr uint32_t kDocId2 = 5432;
  auto vector1 = std::vector<float>{3.0f, 4.0f, 5.0f};
  auto vector2 = std::vector<float>{1.0f, 20.0f, 3.0f};
  auto vector_id_map = std::unordered_map<uint32_t, std::vector<float>>{
      {kDocId1, vector1},
      {kDocId2, vector2},
  };
  auto sparse_indices = std::vector<uint32_t>{0, 1, 2};
  auto query_vector = std::vector<float>{1.0f, 2.0f, 3.0f};

  zvec::test_util::RemoveTestFiles(index_file_path);

  auto check_score = [&](const SearchResult &result, MetricType metric_type) {
    ASSERT_EQ(result.doc_list_.size(), 2);

    auto inner_produce_score_func = [&](const std::vector<float> &v1,
                                        const std::vector<float> &v2) {
      return v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    };

    auto cosine_score_func = [&](const std::vector<float> &v1,
                                 const std::vector<float> &v2) {
      return 1 - inner_produce_score_func(v1, v2) /
                     (std::sqrt(inner_produce_score_func(v1, v1)) *
                      std::sqrt(inner_produce_score_func(v2, v2)));
    };

    // SquaredEuclidean
    auto l2_score_func = [&](const std::vector<float> &v1,
                             const std::vector<float> &v2) {
      assert(v1.size() == 3);
      assert(v2.size() == 3);
      float ret = 0.0f;
      for (size_t i = 0; i < v1.size(); ++i) {
        ret += (v1[i] - v2[i]) * (v1[i] - v2[i]);
      }
      return ret;
    };

    std::function<float(const std::vector<float> &, const std::vector<float> &)>
        score_func;

    switch (metric_type) {
      case MetricType::kInnerProduct:
        score_func = inner_produce_score_func;
        break;
      case MetricType::kCosine:
        score_func = cosine_score_func;
        break;
      case MetricType::kL2sq:
        score_func = l2_score_func;
        break;
      default:
        ASSERT_TRUE(false);
    }

    // Iterate over doc_list_ and check scores
    ASSERT_GE(result.doc_list_.size(), 2);
    printf("result.doc_list_[0].score() top1: %f\n",
           result.doc_list_[0].score());
    printf(
        "score_func(vector_id_map[result.doc_list_[0].key()], query_vector): "
        "%f\n",
        score_func(vector_id_map[result.doc_list_[0].key()], query_vector));
    ASSERT_TRUE(std::abs(result.doc_list_[0].score() -
                         score_func(vector_id_map[result.doc_list_[0].key()],
                                    query_vector)) < 1e-2);
    printf("result.doc_list_[1].score() top2: %f\n",
           result.doc_list_[1].score());
    printf(
        "score_func(vector_id_map[result.doc_list_[1].key()], query_vector): "
        "%f\n",
        score_func(vector_id_map[result.doc_list_[1].key()], query_vector));
    ASSERT_TRUE(std::abs(result.doc_list_[1].score() -
                         score_func(vector_id_map[result.doc_list_[1].key()],
                                    query_vector)) < 1e-2);
  };

  auto dense_func = [&](const BaseIndexParam::Pointer &param,
                        const BaseIndexQueryParam::Pointer query_param,
                        MetricType metric_type) {
    zvec::test_util::RemoveTestFiles(index_file_path);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open(index_file_path, {StorageOptions::StorageType::kMMAP, true});

    VectorData vector_data1;
    vector_data1.vector = DenseVector{vector1.data()};
    ASSERT_EQ(0, index->add(vector_data1, kDocId1));

    VectorData vector_data2;
    vector_data2.vector = DenseVector{vector2.data()};
    ASSERT_EQ(0, index->add(vector_data2, kDocId2));

    SearchResult result;
    VectorData query;
    query.vector = DenseVector{query_vector.data()};
    index->search(query, query_param, &result);

    check_score(result, metric_type);

    index->close();
    zvec::test_util::RemoveTestFiles(index_file_path);
  };

  auto sparse_func = [&](const BaseIndexParam::Pointer &param,
                         const BaseIndexQueryParam::Pointer query_param,
                         MetricType metric_type) {
    zvec::test_util::RemoveTestFiles(index_file_path);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open(index_file_path, {StorageOptions::StorageType::kMMAP, true});

    VectorData vector_data1;
    vector_data1.vector =
        SparseVector{3, reinterpret_cast<const void *>(sparse_indices.data()),
                     vector1.data()};
    ASSERT_EQ(0, index->add(vector_data1, kDocId1));

    VectorData vector_data2;
    vector_data2.vector =
        SparseVector{3, reinterpret_cast<const void *>(sparse_indices.data()),
                     vector2.data()};
    ASSERT_EQ(0, index->add(vector_data2, kDocId2));

    SearchResult result;
    VectorData query;
    query.vector =
        SparseVector{3, reinterpret_cast<const void *>(sparse_indices.data()),
                     query_vector.data()};
    index->search(query, query_param, &result);

    check_score(result, metric_type);

    index->close();
    zvec::test_util::RemoveTestFiles(index_file_path);
  };

  constexpr uint32_t kDimension = 3;

  LOG_INFO("Test DenseVector, MetricType::kInnerProduct");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kInnerProduct)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kInnerProduct);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kInnerProduct)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kInnerProduct);

  dense_func(VamanaIndexParamBuilder()
                 .with_metric_type(MetricType::kInnerProduct)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_max_degree(32)
                 .with_search_list_size(100)
                 .with_alpha(1.2f)
                 .build(),
             VamanaQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(50)
                 .build(),
             MetricType::kInnerProduct);

  LOG_INFO("Test DenseVector, MetricType::kInnerProduct, QuantizerType::kFP16");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kInnerProduct)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kInnerProduct);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kInnerProduct)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kInnerProduct);

  LOG_INFO("Test DenseVector, MetricType::kCosine");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kCosine)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kCosine);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kCosine)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kCosine);

  LOG_INFO("Test DenseVector, MetricType::kCosine, QuantizerType::kFP16");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kCosine)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kCosine);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kCosine)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kCosine);

  LOG_INFO("Test DenseVector, MetricType::kL2sq");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kL2sq);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kL2sq)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kL2sq);

  LOG_INFO("Test DenseVector, MetricType::kL2sq, QuantizerType::kFP16");
  dense_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_dimension(kDimension)
          .with_is_sparse(false)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kL2sq);
  dense_func(HNSWIndexParamBuilder()
                 .with_metric_type(MetricType::kL2sq)
                 .with_data_type(DataType::DT_FP32)
                 .with_dimension(kDimension)
                 .with_is_sparse(false)
                 .with_ef_construction(100)
                 .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                 .build(),
             HNSWQueryParamBuilder()
                 .with_topk(kTopk)
                 .with_fetch_vector(true)
                 .with_ef_search(20)
                 .build(),
             MetricType::kL2sq);

  LOG_INFO("Test SparseVector, MetricType::kInnerProduct");
  sparse_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kInnerProduct)
          .with_data_type(DataType::DT_FP32)
          .with_is_sparse(true)
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kInnerProduct);
  sparse_func(HNSWIndexParamBuilder()
                  .with_metric_type(MetricType::kInnerProduct)
                  .with_data_type(DataType::DT_FP32)
                  .with_is_sparse(true)
                  .with_ef_construction(100)
                  .build(),
              HNSWQueryParamBuilder()
                  .with_topk(kTopk)
                  .with_fetch_vector(true)
                  .with_ef_search(20)
                  .build(),
              MetricType::kInnerProduct);

  LOG_INFO(
      "Test SparseVector, MetricType::kInnerProduct, QuantizerType::kFP16");
  sparse_func(
      FlatIndexParamBuilder()
          .with_metric_type(MetricType::kInnerProduct)
          .with_data_type(DataType::DT_FP32)
          .with_is_sparse(true)
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build(),
      FlatQueryParamBuilder().with_topk(kTopk).with_fetch_vector(true).build(),
      MetricType::kInnerProduct);
  sparse_func(HNSWIndexParamBuilder()
                  .with_metric_type(MetricType::kInnerProduct)
                  .with_data_type(DataType::DT_FP32)
                  .with_is_sparse(true)
                  .with_ef_construction(100)
                  .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
                  .build(),
              HNSWQueryParamBuilder()
                  .with_topk(kTopk)
                  .with_fetch_vector(true)
                  .with_ef_search(20)
                  .build(),
              MetricType::kInnerProduct);
}

#if RABITQ_SUPPORTED
TEST(IndexInterface, HNSWRabitqGeneral) {
  constexpr uint32_t kDimension = 64;
  const std::string index_name{"test_rabitq.index"};
  const std::string cleanup_pattern = index_name + "*";

  auto func = [&](const BaseIndexParam::Pointer &param,
                  const BaseIndexQueryParam::Pointer &query_param) {
    zvec::test_util::RemoveTestFiles(cleanup_pattern);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);

    index->open(index_name, {StorageOptions::StorageType::kMMAP, true});

    std::vector<float> vector(kDimension);
    vector[1] = 1.0f;
    vector[2] = 2.0f;
    VectorData vector_data;
    vector_data.vector = DenseVector{vector.data()};
    ASSERT_TRUE(0 == index->add(vector_data, 233));
    ASSERT_TRUE(0 == index->train());

    SearchResult result;
    VectorData query;
    query.vector = DenseVector{vector.data()};
    index->search(query, query_param, &result);
    ASSERT_EQ(1, result.doc_list_.size());
    ASSERT_EQ(233, result.doc_list_[0].key());

    // Fetch is meaningless for HNSWRabitq
    index->close();
    zvec::test_util::RemoveTestFiles(cleanup_pattern);
  };

  using namespace zvec::core;
  using namespace zvec::ailego;
  auto holder = std::make_shared<
      zvec::core::MultiPassIndexProvider<IndexMeta::DataType::DT_FP32>>(
      kDimension);
  size_t doc_cnt = 500UL;
  for (size_t i = 0; i < doc_cnt; i++) {
    NumericalVector<float> vec(kDimension);
    for (size_t j = 0; j < kDimension; ++j) {
      vec[j] = static_cast<float>(i);
    }
    ASSERT_TRUE(holder->emplace(i, vec));
  }
  std::shared_ptr<IndexMeta> index_meta_ptr;
  index_meta_ptr.reset(new (std::nothrow)
                           IndexMeta(IndexMeta::DataType::DT_FP32, kDimension));
  index_meta_ptr->set_metric("SquaredEuclidean", 0, Params());

  RabitqConverter converter;
  converter.init(*index_meta_ptr, Params());
  ASSERT_EQ(converter.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer;
  ASSERT_EQ(converter.to_reformer(&index_reformer), 0);

  // HNSWRabitq with default total_bits
  func(HNSWRabitqIndexParamBuilder()
           .with_metric_type(MetricType::kL2sq)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .with_provider(holder)
           .with_reformer(index_reformer)
           .build(),
       HNSWRabitqQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(false)
           .with_ef_search(50)
           .build());

  // HNSWRabitq with InnerProduct metric
  func(HNSWRabitqIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .with_provider(holder)
           .with_reformer(index_reformer)
           .build(),
       HNSWRabitqQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(false)
           .with_ef_search(50)
           .build());

  // HNSWRabitq with custom total_bits
  // Reformer must be re-created with matching total_bits to keep ex_bits
  // consistent between reformer and entity.
  RabitqConverter converter2;
  Params converter2_params;
  converter2_params.set(PARAM_RABITQ_TOTAL_BITS, 2u);
  converter2.init(*index_meta_ptr, converter2_params);
  ASSERT_EQ(converter2.train(holder), 0);
  std::shared_ptr<IndexReformer> index_reformer2;
  ASSERT_EQ(converter2.to_reformer(&index_reformer2), 0);

  func(HNSWRabitqIndexParamBuilder()
           .with_metric_type(MetricType::kL2sq)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .with_total_bits(2)
           .with_provider(holder)
           .with_reformer(index_reformer2)
           .build(),
       HNSWRabitqQueryParamBuilder()
           .with_topk(10)
           .with_fetch_vector(false)
           .with_ef_search(50)
           .build());
}
#endif

// Verify that enabling use_contiguous_memory on HNSW / Vamana index params at
// the interface layer is correctly propagated to the underlying streamer and
// yields a working build -> close -> reopen-for-search pipeline. This guards
// the interface -> streamer param binding introduced for contiguous memory
// mode.
TEST(IndexInterface, ContiguousMemoryEndToEnd) {
  constexpr uint32_t kDimension = 32;
  constexpr uint32_t kNumDocs = 1200;
  static constexpr int kTopk = 10;
  const std::string index_name{"test_contiguous.index"};

  // build_then_search builds an index from scratch (with use_contiguous_memory
  // possibly enabled), closes it, then reopens with the same params and runs a
  // search for each inserted vector, asserting top-1 is itself.
  auto build_then_search =
      [&](const BaseIndexParam::Pointer &param,
          const BaseIndexQueryParam::Pointer &query_param) {
        zvec::test_util::RemoveTestFiles(index_name);

        // Phase 1: build & persist.
        {
          auto index = IndexFactory::CreateAndInitIndex(*param);
          ASSERT_NE(nullptr, index);
          ASSERT_EQ(0, index->open(index_name,
                                   {StorageOptions::StorageType::kMMAP, true}));

          std::vector<float> vec(kDimension);
          for (uint32_t i = 0; i < kNumDocs; ++i) {
            for (uint32_t d = 0; d < kDimension; ++d) {
              vec[d] = static_cast<float>(i);
            }
            VectorData data{DenseVector{vec.data()}};
            ASSERT_EQ(0, index->add(data, i));
          }
          ASSERT_EQ(0, index->train());
          ASSERT_EQ(0, index->close());
        }

        // Phase 2: reopen with same params (contiguous memory takes effect
        // here) and search.
        {
          auto index = IndexFactory::CreateAndInitIndex(*param);
          ASSERT_NE(nullptr, index);
          ASSERT_EQ(0, index->open(index_name,
                                   {StorageOptions::StorageType::kMMAP, false,
                                    /*read_only=*/true}));

          std::vector<float> q(kDimension);
          for (uint32_t i = 0; i < kNumDocs; i += 50) {
            for (uint32_t d = 0; d < kDimension; ++d) {
              q[d] = static_cast<float>(i);
            }
            VectorData query{DenseVector{q.data()}};
            SearchResult result;
            ASSERT_EQ(0, index->search(query, query_param, &result));
            ASSERT_GT(result.doc_list_.size(), 0UL);
            ASSERT_EQ(i, result.doc_list_[0].key());

            std::array<int64_t, kTopk> ids;
            std::array<float, kTopk> scores;
            ASSERT_EQ(0, index->search_internal_ids(query, query_param,
                                                    ids.data(), scores.data()));
            ASSERT_EQ(kTopk, result.doc_list_.size());
            for (size_t rank = 0; rank < result.doc_list_.size(); ++rank) {
              EXPECT_EQ(static_cast<int64_t>(result.doc_list_[rank].key()),
                        ids[rank]);
              EXPECT_FLOAT_EQ(result.doc_list_[rank].score(), scores[rank]);
            }

            std::array<int64_t, kTopk> ids_without_scores;
            ASSERT_EQ(
                0, index->search_internal_ids(
                       query, query_param, ids_without_scores.data(), nullptr));
            EXPECT_EQ(ids, ids_without_scores);
          }
          ASSERT_EQ(0, index->close());
        }

        zvec::test_util::RemoveTestFiles(index_name);
      };

  // HNSW + use_contiguous_memory=true
  build_then_search(HNSWIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_is_sparse(false)
                        .with_m(16)
                        .with_ef_construction(64)
                        .with_use_contiguous_memory(true)
                        .build(),
                    HNSWQueryParamBuilder()
                        .with_topk(kTopk)
                        .with_fetch_vector(false)
                        .with_ef_search(64)
                        .build());

  // HNSW + use_contiguous_memory=false (baseline, same harness)
  build_then_search(HNSWIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_is_sparse(false)
                        .with_m(16)
                        .with_ef_construction(64)
                        .with_use_contiguous_memory(false)
                        .build(),
                    HNSWQueryParamBuilder()
                        .with_topk(kTopk)
                        .with_fetch_vector(false)
                        .with_ef_search(64)
                        .build());

  // Vamana + use_contiguous_memory=true
  build_then_search(VamanaIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_is_sparse(false)
                        .with_max_degree(32)
                        .with_search_list_size(100)
                        .with_alpha(1.2f)
                        .with_use_contiguous_memory(true)
                        .build(),
                    VamanaQueryParamBuilder()
                        .with_topk(kTopk)
                        .with_fetch_vector(false)
                        .with_ef_search(64)
                        .build());

  // Vamana + use_contiguous_memory=false (baseline, same harness)
  build_then_search(VamanaIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_is_sparse(false)
                        .with_max_degree(32)
                        .with_search_list_size(100)
                        .with_alpha(1.2f)
                        .with_use_contiguous_memory(false)
                        .build(),
                    VamanaQueryParamBuilder()
                        .with_topk(kTopk)
                        .with_fetch_vector(false)
                        .with_ef_search(64)
                        .build());
}

class TestVectorSource : public zvec::core::VectorSource {
 public:
  TestVectorSource(const float *base, uint32_t dim) : base_(base), dim_(dim) {}

  const void *get_vector(uint32_t node_id) const override {
    return base_ + static_cast<size_t>(node_id) * dim_;
  }

 private:
  const float *base_;
  uint32_t dim_;
};

TEST(IndexInterface, ExternalVectorEndToEnd) {
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kNumVectors = 100;
  const std::string index_name{"test_external.index"};

  std::vector<float> all_vectors(kDimension * kNumVectors);
  for (uint32_t i = 0; i < kNumVectors; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      all_vectors[i * kDimension + d] =
          static_cast<float>(i * kDimension + d) * 0.01f;
    }
  }

  TestVectorSource source(all_vectors.data(), kDimension);

  zvec::test_util::RemoveTestFiles(index_name + "*");

  auto param = HNSWIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .with_ef_construction(100)
                   .with_use_external_vector(true)
                   .build();

  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);

  index->open(index_name, {StorageOptions::StorageType::kMMAP, true});

  for (uint32_t i = 0; i < kNumVectors; ++i) {
    VectorData vector_data;
    vector_data.vector = DenseVector{all_vectors.data() + i * kDimension};
    int ret = index->add_with_source(vector_data, i, source);
    ASSERT_EQ(0, ret) << "AddWithSource failed for doc_id=" << i;
  }

  auto query_param = HNSWQueryParamBuilder()
                         .with_topk(5)
                         .with_fetch_vector(false)
                         .with_ef_search(50)
                         .build();

  VectorData query;
  query.vector = DenseVector{all_vectors.data()};
  SearchResult result;
  int ret = index->search_with_source(query, query_param, source, &result);
  ASSERT_EQ(0, ret);
  ASSERT_GE(result.doc_list_.size(), 1u);
  ASSERT_EQ(0u, result.doc_list_[0].key());
  ASSERT_FLOAT_EQ(0.0f, result.doc_list_[0].score());

  VectorData query2;
  query2.vector = DenseVector{all_vectors.data() + 50 * kDimension};
  SearchResult result2;
  ret = index->search_with_source(query2, query_param, source, &result2);
  ASSERT_EQ(0, ret);
  ASSERT_GE(result2.doc_list_.size(), 1u);
  ASSERT_EQ(50u, result2.doc_list_[0].key());
  ASSERT_FLOAT_EQ(0.0f, result2.doc_list_[0].score());

  index->close();

  auto index2 = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index2);
  index2->open(index_name, {StorageOptions::StorageType::kMMAP, false});

  SearchResult result3;
  ret = index2->search_with_source(query, query_param, source, &result3);
  ASSERT_EQ(0, ret);
  ASSERT_GE(result3.doc_list_.size(), 1u);
  ASSERT_EQ(0u, result3.doc_list_[0].key());
  ASSERT_FLOAT_EQ(0.0f, result3.doc_list_[0].score());

  index2->close();
  zvec::test_util::RemoveTestFiles(index_name + "*");
}

TEST(IndexInterface, ExternalVectorInnerProduct) {
  constexpr uint32_t kDimension = 16;
  constexpr uint32_t kNumVectors = 10;
  const std::string index_name{"test_external_ip.index"};

  std::vector<float> all_vectors(kDimension * kNumVectors, 0.0f);
  for (uint32_t i = 0; i < kNumVectors; ++i) {
    all_vectors[i * kDimension + i % kDimension] = static_cast<float>(i + 1);
  }

  TestVectorSource source(all_vectors.data(), kDimension);

  zvec::test_util::RemoveTestFiles(index_name + "*");

  auto param = HNSWIndexParamBuilder()
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .with_ef_construction(100)
                   .with_use_external_vector(true)
                   .build();

  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  index->open(index_name, {StorageOptions::StorageType::kMMAP, true});

  for (uint32_t i = 0; i < kNumVectors; ++i) {
    VectorData vector_data;
    vector_data.vector = DenseVector{all_vectors.data() + i * kDimension};
    ASSERT_EQ(0, index->add_with_source(vector_data, i, source));
  }

  std::vector<float> query_vec(kDimension, 0.0f);
  query_vec[0] = 1.0f;
  VectorData query;
  query.vector = DenseVector{query_vec.data()};

  auto query_param = HNSWQueryParamBuilder()
                         .with_topk(1)
                         .with_fetch_vector(false)
                         .with_ef_search(50)
                         .build();

  SearchResult result;
  ASSERT_EQ(0, index->search_with_source(query, query_param, source, &result));
  ASSERT_EQ(1u, result.doc_list_.size());
  ASSERT_EQ(0u, result.doc_list_[0].key());
  ASSERT_FLOAT_EQ(1.0f, result.doc_list_[0].score());

  index->close();
  zvec::test_util::RemoveTestFiles(index_name + "*");
}

TEST(IndexInterface, ExternalVectorInternalIdSearchRecallRegression) {
  constexpr uint32_t kDimension = 64;
  constexpr uint32_t kNumVectors = 2000;
  constexpr uint32_t kTopk = 20;
  const std::string index_name{"test_external_internal_id_search.index"};

  std::mt19937 generator(42);
  std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
  std::vector<float> all_vectors(kDimension * kNumVectors);
  for (uint32_t i = 0; i < kNumVectors; ++i) {
    float *vector = all_vectors.data() + i * kDimension;
    float squared_norm = 0.0f;
    for (uint32_t d = 0; d < kDimension; ++d) {
      vector[d] = distribution(generator);
      squared_norm += vector[d] * vector[d];
    }
    const float norm = std::sqrt(squared_norm);
    for (uint32_t d = 0; d < kDimension; ++d) {
      vector[d] /= norm;
    }
  }

  std::vector<float> query_vector(kDimension);
  float query_squared_norm = 0.0f;
  for (float &value : query_vector) {
    value = distribution(generator);
    query_squared_norm += value * value;
  }
  const float query_norm = std::sqrt(query_squared_norm);
  for (float &value : query_vector) {
    value /= query_norm;
  }

  std::vector<std::pair<float, uint32_t>> exact_results;
  exact_results.reserve(kNumVectors);
  for (uint32_t i = 0; i < kNumVectors; ++i) {
    const float *vector = all_vectors.data() + i * kDimension;
    const float score = std::inner_product(query_vector.begin(),
                                           query_vector.end(), vector, 0.0f);
    exact_results.emplace_back(score, i);
  }
  std::sort(exact_results.begin(), exact_results.end(),
            [](const auto &lhs, const auto &rhs) {
              if (lhs.first != rhs.first) {
                return lhs.first > rhs.first;
              }
              return lhs.second < rhs.second;
            });

  TestVectorSource source(all_vectors.data(), kDimension);
  zvec::test_util::RemoveTestFiles(index_name + "*");

  auto param = HNSWIndexParamBuilder()
                   .with_metric_type(MetricType::kInnerProduct)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDimension)
                   .with_is_sparse(false)
                   .with_m(16)
                   .with_ef_construction(200)
                   .with_use_external_vector(true)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(
      0, index->open(index_name, {StorageOptions::StorageType::kMMAP, true}));

  for (uint32_t i = 0; i < kNumVectors; ++i) {
    VectorData vector_data{DenseVector{all_vectors.data() + i * kDimension}};
    ASSERT_EQ(0, index->add_with_source(vector_data, i, source));
  }

  auto query_param = HNSWQueryParamBuilder()
                         .with_topk(kTopk)
                         .with_fetch_vector(true)
                         .with_ef_search(500)
                         .build();
  VectorData query{DenseVector{query_vector.data()}};
  SearchResult result;
  ASSERT_EQ(0, index->search_with_source(query, query_param, source, &result));
  ASSERT_EQ(kTopk, result.doc_list_.size());

  uint32_t recall_count = 0;
  for (const auto &doc : result.doc_list_) {
    const uint32_t key = doc.key();
    ASSERT_LT(key, kNumVectors);
    const float *vector = all_vectors.data() + key * kDimension;
    const float exact_score = std::inner_product(
        query_vector.begin(), query_vector.end(), vector, 0.0f);
    EXPECT_NEAR(exact_score, doc.score(), 1e-5f) << "key=" << key;

    for (uint32_t i = 0; i < kTopk; ++i) {
      if (exact_results[i].second == key) {
        ++recall_count;
        break;
      }
    }
  }
  EXPECT_GE(recall_count, 18u);

  index->close();
  zvec::test_util::RemoveTestFiles(index_name + "*");
}

TEST(IndexInterface, IsDirty) {
  constexpr uint32_t kDimension = 16;
  const std::string index_name{"test_is_dirty.index"};

  auto test = [&](const BaseIndexParam::Pointer &param) {
    zvec::test_util::RemoveTestFiles(index_name);

    // Before open: not dirty (no storage)
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      ASSERT_NE(nullptr, index);
      ASSERT_FALSE(index->is_dirty());
    }

    // Create the index file: dirty from initial metadata writes
    {
      auto index = IndexFactory::CreateAndInitIndex(*param);
      index->open(index_name, {StorageOptions::StorageType::kMMAP, true});
      ASSERT_TRUE(index->is_dirty());
      ASSERT_EQ(0, index->flush());
      ASSERT_FALSE(index->is_dirty());
      index->close();
    }

    // Reopen existing file: should be clean
    auto index = IndexFactory::CreateAndInitIndex(*param);
    index->open(index_name, {StorageOptions::StorageType::kMMAP, false});
    ASSERT_FALSE(index->is_dirty());

    // Add a vector: should become dirty
    std::vector<float> vec(kDimension, 1.0f);
    VectorData vd;
    vd.vector = DenseVector{vec.data()};
    ASSERT_EQ(0, index->add(vd, 1));
    ASSERT_TRUE(index->is_dirty());

    // Flush: should become clean
    ASSERT_EQ(0, index->flush());
    ASSERT_FALSE(index->is_dirty());

    // Add another vector: dirty again
    ASSERT_EQ(0, index->add(vd, 2));
    ASSERT_TRUE(index->is_dirty());

    // Close flushes implicitly, verify no crash
    index->close();
    zvec::test_util::RemoveTestFiles(index_name);
  };

  test(FlatIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .build());

  test(HNSWIndexParamBuilder()
           .with_metric_type(MetricType::kInnerProduct)
           .with_data_type(DataType::DT_FP32)
           .with_dimension(kDimension)
           .with_is_sparse(false)
           .with_ef_construction(100)
           .build());
}

TEST(IndexInterface, IsDirtyBufferPool) {
  constexpr uint32_t kDimension = 16;
  const std::string index_name{"test_is_dirty_bp.index"};
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  zvec::test_util::RemoveTestFiles(index_name);

  // First create and populate the index with MMAP storage
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(
        0, index->open(index_name, {StorageOptions::StorageType::kMMAP, true}));
    std::vector<float> vec(kDimension, 1.0f);
    VectorData vd;
    vd.vector = DenseVector{vec.data()};
    ASSERT_EQ(0, index->add(vd, 1));
    ASSERT_EQ(0, index->close());
  }

  // Reopen an existing file for writing without permitting file creation.
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0,
              index->open(index_name, {StorageOptions::StorageType::kBufferPool,
                                       false, false}));

    ASSERT_FALSE(index->is_dirty());

    std::vector<float> vec(kDimension, 2.0f);
    VectorData vd;
    vd.vector = DenseVector{vec.data()};
    ASSERT_EQ(0, index->add(vd, 2));
    ASSERT_TRUE(index->is_dirty());

    ASSERT_EQ(0, index->flush());
    ASSERT_FALSE(index->is_dirty());

    ASSERT_EQ(0, index->close());
  }

  // Both the original and appended vectors must survive another reopen.
  {
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kInnerProduct)
                     .with_data_type(DataType::DT_FP32)
                     .with_dimension(kDimension)
                     .with_is_sparse(false)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0,
              index->open(index_name, {StorageOptions::StorageType::kBufferPool,
                                       false, true}));
    for (uint32_t id : {1U, 2U}) {
      VectorDataBuffer fetched;
      ASSERT_EQ(0, index->fetch(id, &fetched));
      const auto &data =
          std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
      const std::vector<float> expected(kDimension, static_cast<float>(id));
      ASSERT_EQ(expected.size() * sizeof(float), data.size());
      EXPECT_EQ(0, std::memcmp(expected.data(), data.data(), data.size()));
    }
    ASSERT_EQ(0, index->close());
  }

  zvec::test_util::RemoveTestFiles(index_name);
}

TEST(IndexInterface, BufferPoolOpenPreservesCreationAndMemoryErrors) {
  using zvec::core::IndexError_NoMemory;
  using zvec::core::IndexError_OpenFile;
  const std::string path = "buffer_pool_open_errors.index";
  zvec::test_util::RemoveTestFiles(path);
  auto remove = zvec::ailego::ScopeGuard::Make(
      [&]() { zvec::test_util::RemoveTestFiles(path); });
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(16)
                   .with_is_sparse(false)
                   .build();
  {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    EXPECT_EQ(IndexError_OpenFile,
              index->open(path, {StorageOptions::StorageType::kBufferPool,
                                 false, false}));
    EXPECT_FALSE(zvec::ailego::File::IsExist(path));
  }
  {
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(
        0, index->open(path, {StorageOptions::StorageType::kBufferPool, true}));
    ASSERT_EQ(0, index->close());
  }
  ASSERT_EQ(0, pool.init(zvec::ailego::kVectorPageSize));
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  EXPECT_EQ(IndexError_NoMemory,
            index->open(path, {StorageOptions::StorageType::kBufferPool, false,
                               false}));
}

TEST(IndexInterface, BuilderSetsAllBaseFields) {
  auto param =
      FlatIndexParamBuilder()
          .with_version(42)
          .with_index_type(IndexType::kFlat)
          .with_metric_type(MetricType::kInnerProduct)
          .with_dimension(128)
          .with_data_type(DataType::DT_FP32)
          .with_is_sparse(true)
          .with_use_id_map(false)
          .with_use_external_vector(true)
          .with_preprocess_param(PreprocessorParam(PreprocessorType::kPCA))
          .with_quantizer_param(QuantizerParam(QuantizerType::kFP16))
          .build();

  ASSERT_NE(nullptr, param);
  EXPECT_EQ(42, param->version);
  EXPECT_EQ(IndexType::kFlat, param->index_type);
  EXPECT_EQ(MetricType::kInnerProduct, param->metric_type);
  EXPECT_EQ(128, param->dimension);
  EXPECT_EQ(DataType::DT_FP32, param->data_type);
  EXPECT_TRUE(param->is_sparse);
  EXPECT_FALSE(param->use_id_map);
  EXPECT_TRUE(param->use_external_vector);
  EXPECT_EQ(PreprocessorType::kPCA, param->preprocess_param.type);
  EXPECT_EQ(QuantizerType::kFP16, param->quantizer_param->type);
}

TEST(IndexInterface, QuantizerParamDefaultIsNull) {
  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(64)
                   .build();

  ASSERT_NE(nullptr, param);
  EXPECT_EQ(nullptr, param->quantizer_param);
}

TEST(IndexInterface, QuantizerParamPqFields) {
  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(128)
                   .with_quantizer_param(PqQuantizerParam(16, 8))
                   .build();

  ASSERT_NE(nullptr, param);
  ASSERT_NE(nullptr, param->quantizer_param);
  EXPECT_EQ(QuantizerType::kPQ, param->quantizer_param->type);

  // the builder must keep the concrete type instead of slicing it
  auto pq_param =
      std::dynamic_pointer_cast<PqQuantizerParam>(param->quantizer_param);
  ASSERT_NE(nullptr, pq_param);
  EXPECT_EQ(16, pq_param->num_chunk);
  EXPECT_EQ(8, pq_param->num_bits);

  // enable_rotate is a common field, setting it keeps the concrete type
  auto rotated_param = FlatIndexParamBuilder()
                           .with_quantizer_param(PqQuantizerParam(16, 8))
                           .with_enable_rotate(true)
                           .build();
  ASSERT_NE(nullptr, rotated_param->quantizer_param);
  EXPECT_TRUE(rotated_param->quantizer_param->enable_rotate);
  EXPECT_NE(nullptr, std::dynamic_pointer_cast<PqQuantizerParam>(
                         rotated_param->quantizer_param));
}

TEST(IndexInterface, QuantizerParamPqJsonRoundTrip) {
  auto param = FlatIndexParamBuilder()
                   .with_index_type(IndexType::kFlat)
                   .with_metric_type(MetricType::kL2sq)
                   .with_dimension(128)
                   .with_data_type(DataType::DT_FP32)
                   .with_quantizer_param(PqQuantizerParam(32, 4))
                   .build();

  auto deserialized_param =
      IndexFactory::DeserializeIndexParamFromJson(param->serialize_to_json());
  ASSERT_NE(nullptr, deserialized_param);
  EXPECT_EQ(param->serialize_to_json(),
            deserialized_param->serialize_to_json());
  EXPECT_EQ(param->serialize_to_json(true),
            deserialized_param->serialize_to_json(true));

  auto pq_param = std::dynamic_pointer_cast<PqQuantizerParam>(
      deserialized_param->quantizer_param);
  ASSERT_NE(nullptr, pq_param);
  EXPECT_EQ(QuantizerType::kPQ, pq_param->type);
  EXPECT_EQ(32, pq_param->num_chunk);
  EXPECT_EQ(4, pq_param->num_bits);
}

TEST(IndexInterface, QuantizerParamLegacyJsonCompat) {
  // legacy json only carries the common fields
  const std::string json_str =
      R"({"index_type":"kFlat","metric_type":"kL2sq","dimension":128,)"
      R"("data_type":"DT_FP32",)"
      R"("quantizer_param":{"type":"kInt8","enable_rotate":true}})";

  auto param = IndexFactory::DeserializeIndexParamFromJson(json_str);
  ASSERT_NE(nullptr, param);
  ASSERT_NE(nullptr, param->quantizer_param);
  EXPECT_EQ(QuantizerType::kInt8, param->quantizer_param->type);
  EXPECT_TRUE(param->quantizer_param->enable_rotate);
  EXPECT_EQ(nullptr, std::dynamic_pointer_cast<PqQuantizerParam>(
                         param->quantizer_param));
}

TEST(IndexInterface, RefineOversizedScaleFactorDoesNotCrash) {
  // Regression: floor(topk * SF) below INT_MAX passes validation, but the
  // coarse result heap allocation throws std::bad_alloc (e.g. topk=50 with
  // SF=10M reserves a ~40GB heap). The query must return an error code
  // instead of terminating the process. On hosts with enough RAM the
  // allocation succeeds and the query legitimately returns results; both
  // outcomes are acceptable, a crash is not.
  constexpr uint32_t kDimension = 17;
  constexpr uint32_t kVectorCount = 64;
  constexpr uint32_t kTopk = 50;
  const std::string coarse_path{"refine_huge_sf_coarse.index"};
  const std::string fine_path{"refine_huge_sf_fine.index"};
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);

  std::vector<std::vector<float>> vectors(kVectorCount,
                                          std::vector<float>(kDimension));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    for (uint32_t d = 0; d < kDimension; ++d) {
      vectors[i][d] = static_cast<float>((i * 47 + d * 29) % 311) - 23.25F;
    }
  }

  auto coarse_param = IVFIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_is_sparse(false)
                          .with_n_list(4)
                          .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_NE(nullptr, coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }
  ASSERT_EQ(0, coarse->train());

  auto fine_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDimension)
                        .with_is_sparse(false)
                        .build();
  auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
  ASSERT_NE(nullptr, fine);
  ASSERT_EQ(0,
            fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t i = 0; i < kVectorCount; ++i) {
    ASSERT_EQ(0, fine->add(VectorData{DenseVector{vectors[i].data()}}, i));
  }
  ASSERT_EQ(0, fine->train());

  auto refiner = std::make_shared<RefinerParam>();
  refiner->scale_factor_ = 10000000.0f;  // topk * SF = 500M candidates
  refiner->reference_index = fine;
  auto huge_param = IVFQueryParamBuilder()
                        .with_nprobe(4)
                        .with_topk(kTopk)
                        .with_refiner_param(refiner)
                        .build();
  SearchResult result;
  const int rc = coarse->search(VectorData{DenseVector{vectors[0].data()}},
                                huge_param, &result);
  if (rc != 0) {
    EXPECT_EQ(static_cast<int>(zvec::core::IndexError_NoMemory), rc);
  } else {
    EXPECT_EQ(kTopk, result.doc_list_.size());
  }

  // The index must stay usable after a failed oversized allocation.
  refiner->scale_factor_ = 4.0f;
  auto valid_param = IVFQueryParamBuilder()
                         .with_nprobe(4)
                         .with_topk(kTopk)
                         .with_refiner_param(refiner)
                         .build();
  ASSERT_EQ(0, coarse->search(VectorData{DenseVector{vectors[0].data()}},
                              valid_param, &result));
  EXPECT_EQ(kTopk, result.doc_list_.size());

  ASSERT_EQ(0, coarse->close());
  ASSERT_EQ(0, fine->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
  zvec::test_util::RemoveTestFiles(fine_path);
}

TEST(IndexInterface, BuilderChainingReturnsCorrectType) {
  HNSWIndexParamBuilder builder;
  auto &ref = builder.with_version(1)
                  .with_metric_type(MetricType::kL2sq)
                  .with_dimension(64)
                  .with_m(16)
                  .with_ef_construction(200);
  auto param = ref.build();

  ASSERT_NE(nullptr, param);
  EXPECT_EQ(1, param->version);
  EXPECT_EQ(MetricType::kL2sq, param->metric_type);
  EXPECT_EQ(64, param->dimension);
  EXPECT_EQ(16, param->m);
  EXPECT_EQ(200, param->ef_construction);
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif

namespace {

void ExpectRefinedIdsMatchSearch(const SearchResult &expected,
                                 const int64_t *ids, const float *scores,
                                 bool tied, int64_t candidate_begin,
                                 int64_t candidate_end) {
  // The fixtures below have unique coarse distances. All fine scores in a
  // tied fixture are 1, so different selectors may choose different subsets
  // at the top-k boundary, but every ID must be a distinct coarse candidate.
  for (size_t rank = 0; rank < expected.doc_list_.size(); ++rank) {
    SCOPED_TRACE(rank);
    const auto expected_id =
        static_cast<int64_t>(expected.doc_list_[rank].key());
    EXPECT_GE(expected_id, candidate_begin);
    EXPECT_LT(expected_id, candidate_end);
    for (size_t previous = 0; previous < rank; ++previous) {
      EXPECT_NE(expected.doc_list_[previous].key(),
                expected.doc_list_[rank].key());
    }
    EXPECT_GE(ids[rank], candidate_begin);
    EXPECT_LT(ids[rank], candidate_end);
    EXPECT_EQ(ids + rank, std::find(ids, ids + rank, ids[rank]));
    if (tied) {
      EXPECT_FLOAT_EQ(1.0f, expected.doc_list_[rank].score());
    } else {
      EXPECT_EQ(expected_id, ids[rank]);
    }
    if (scores) {
      EXPECT_FLOAT_EQ(expected.doc_list_[rank].score(), scores[rank]);
    }
  }
}

}  // namespace


TEST(IndexInterface, RefineInternalIdsMatchesSearchAcrossStorageModes) {
  constexpr uint32_t kDimension = 128;
  const std::string coarse_path = "docids_refine_coarse.index";
  const std::string fine_path = "docids_refine_fine.index";
  std::vector<float> values(kDimension, 0.0f);
  auto coarse_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .build();
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_TRUE(coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t key = 0; key < 8; ++key) {
    values[0] = static_cast<float>(key);
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{values.data()}}, key));
  }
  values[0] = 0.0f;
  const VectorData query{DenseVector{values.data()}};
  for (auto type : {DataType::DT_FP32, DataType::DT_FP16, DataType::DT_UINT8}) {
    for (bool contiguous : {false, true}) {
      for (bool tied : {false, true}) {
        SCOPED_TRACE(static_cast<int>(type));
        SCOPED_TRACE(contiguous);
        SCOPED_TRACE(tied);
        zvec::test_util::RemoveTestFiles(fine_path);
        auto fine_param = FlatIndexParamBuilder()
                              .with_metric_type(MetricType::kL2sq)
                              .with_data_type(DataType::DT_FP32)
                              .with_storage_data_type(type)
                              .with_dimension(kDimension)
                              .with_use_contiguous_memory(contiguous)
                              .build();
        auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
        ASSERT_TRUE(fine);
        ASSERT_EQ(0, fine->open(fine_path,
                                {StorageOptions::StorageType::kMMAP, true}));
        std::vector<float> fine_values(kDimension, 0.0f);
        for (uint32_t key = 0; key < 8; ++key) {
          fine_values[0] = tied ? 1.0f : float(8 - key);
          ASSERT_EQ(
              0, fine->add(VectorData{DenseVector{fine_values.data()}}, key));
        }
        // The contiguous reference is built on reopen, not on add().
        ASSERT_EQ(0, fine->close());
        fine = IndexFactory::CreateAndInitIndex(*fine_param);
        ASSERT_TRUE(fine);
        ASSERT_EQ(0, fine->open(fine_path,
                                {StorageOptions::StorageType::kMMAP, false}));
        auto refiner = std::make_shared<RefinerParam>();
        refiner->reference_index = fine;
        refiner->scale_factor_ = 2.0f;
        auto param = FlatQueryParamBuilder()
                         .with_topk(3)
                         .with_refiner_param(refiner)
                         .build();
        SearchResult expected;
        ASSERT_EQ(0, coarse->search(query, param, &expected));
        ASSERT_EQ(3U, expected.doc_list_.size());
        std::array<int64_t, 3> ids{{-2, -2, -2}};
        for (int repeat = 0; repeat < 3; ++repeat) {
          ASSERT_EQ(0, coarse->search_internal_ids(query, param, ids.data(),
                                                   nullptr));
          ExpectRefinedIdsMatchSearch(expected, ids.data(), nullptr, tied, 0,
                                      6);
        }
        std::array<int64_t, 3> scored_ids{{-2, -2, -2}};
        std::array<float, 3> scores;
        ASSERT_EQ(0, coarse->search_internal_ids(
                         query, param, scored_ids.data(), scores.data()));
        EXPECT_EQ(ids, scored_ids);
        ExpectRefinedIdsMatchSearch(expected, scored_ids.data(), scores.data(),
                                    tied, 0, 6);
        const auto saved_ids = scored_ids;
        const auto saved_scores = scores;
        auto expect_current_param_matches = [&](int64_t candidate_end) {
          SearchResult current_expected;
          ASSERT_EQ(0, coarse->search(query, param, &current_expected));
          const size_t topk = param->topk;
          const size_t count = current_expected.doc_list_.size();
          ASSERT_LE(count, topk);
          // Alternate score requests and keep a guard beyond the caller's
          // output range, including when a query returns fewer than topk.
          for (bool return_scores : {true, false, true}) {
            std::vector<int64_t> current_ids(topk + 1, -2);
            std::vector<float> current_scores(topk + 1, -123.0f);
            ASSERT_EQ(0, coarse->search_internal_ids(
                             query, param, current_ids.data(),
                             return_scores ? current_scores.data() : nullptr));
            ExpectRefinedIdsMatchSearch(
                current_expected, current_ids.data(),
                return_scores ? current_scores.data() : nullptr, tied, 0,
                candidate_end);
            for (size_t rank = count; rank < topk; ++rank) {
              EXPECT_EQ(-1, current_ids[rank]);
              if (return_scores) {
                EXPECT_TRUE(std::isnan(current_scores[rank]));
              }
            }
            EXPECT_EQ(-2, current_ids[topk]);
            EXPECT_FLOAT_EQ(-123.0f, current_scores[topk]);
          }
        };
        // Fewer coarse candidates than k use the ordinary refiner, which must
        // fill the remainder instead of exposing stale output.
        param->radius = 0.5f;
        ASSERT_EQ(
            0, coarse->search_internal_ids(query, param, ids.data(), nullptr));
        EXPECT_EQ((std::array<int64_t, 3>{{0, -1, -1}}), ids);
        expect_current_param_matches(1);
        param->radius = 0.0f;
        param->filter = std::make_shared<IndexFilter>();
        param->filter->set([](uint64_t key) { return key >= 2; });
        ASSERT_EQ(
            0, coarse->search_internal_ids(query, param, ids.data(), nullptr));
        EXPECT_EQ(-1, ids[2]);
        std::array<int64_t, 2> filtered{{ids[0], ids[1]}};
        std::sort(filtered.begin(), filtered.end());
        EXPECT_EQ((std::array<int64_t, 2>{{0, 1}}), filtered);
        expect_current_param_matches(2);
        param->filter.reset();
        ASSERT_EQ(
            0, coarse->search_internal_ids(query, param, ids.data(), nullptr));
        if (!tied) {
          EXPECT_EQ((std::array<int64_t, 3>{{5, 4, 3}}), ids);
        }
        // Grow beyond the document count, then shrink on the same thread.
        // Neither candidate scratch nor a preceding fallback may leak into
        // the next refined query or overwrite an earlier caller's result.
        for (uint32_t topk : {11U, 1U, 3U}) {
          param->topk = topk;
          expect_current_param_matches(std::min(8U, 2 * topk));
        }
        EXPECT_EQ(saved_ids, scored_ids);
        EXPECT_EQ(saved_scores, scores);
        ASSERT_EQ(0, fine->close());
        zvec::test_util::RemoveTestFiles(fine_path);
      }
    }
  }
  ASSERT_EQ(0, coarse->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
}

TEST(IndexInterface, RefineInternalIdsFallbackReusesCoarseCandidates) {
  constexpr uint32_t kDimension = 128;
  constexpr uint32_t kCoarseCount = 8;
  const std::string coarse_path = "refine_once_coarse.index";
  const std::string fine_path = "refine_once_fine.index";
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto coarse_param = HNSWIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_m(8)
                          .with_ef_construction(32)
                          .build();
  auto coarse = std::make_shared<CountingHNSWIndex>();
  ASSERT_EQ(0, coarse->init_for_test(*coarse_param));
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> values(kDimension, 0.0f);
  for (uint32_t key = 0; key < kCoarseCount; ++key) {
    values[0] = static_cast<float>(key);
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{values.data()}}, key));
  }
  const std::vector<float> query_values(kDimension, 0.0f);
  const VectorData query{DenseVector{query_values.data()}};
  struct Case {
    const char *name;
    bool contiguous;
    uint32_t reference_count;
    uint32_t topk;
  };
  const std::array<Case, 4> cases{{
      {"non_contiguous", false, kCoarseCount, 3},
      {"too_few_candidates", true, kCoarseCount, kCoarseCount + 1},
      {"missing_reference_keys", true, 2, 3},
      {"direct_output", true, kCoarseCount, 3},
  }};
  for (const auto &test_case : cases) {
    SCOPED_TRACE(test_case.name);
    zvec::test_util::RemoveTestFiles(fine_path);
    auto fine_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .with_use_contiguous_memory(test_case.contiguous)
                          .build();
    auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
    ASSERT_TRUE(fine);
    ASSERT_EQ(
        0, fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t key = 0; key < test_case.reference_count; ++key) {
      values[0] = static_cast<float>(kCoarseCount - key);
      ASSERT_EQ(0, fine->add(VectorData{DenseVector{values.data()}}, key));
    }
    ASSERT_EQ(0, fine->close());
    fine = IndexFactory::CreateAndInitIndex(*fine_param);
    ASSERT_TRUE(fine);
    ASSERT_EQ(
        0, fine->open(fine_path, {StorageOptions::StorageType::kMMAP, false}));
    auto refiner = std::make_shared<RefinerParam>();
    refiner->reference_index = fine;
    refiner->scale_factor_ = 2.0f;
    auto param = HNSWQueryParamBuilder()
                     .with_topk(test_case.topk)
                     .with_ef_search(32)
                     .with_refiner_param(refiner)
                     .build();
    SearchResult expected;
    ASSERT_EQ(0, coarse->search(query, param, &expected));
    ASSERT_EQ(std::min(test_case.reference_count, test_case.topk),
              expected.doc_list_.size());
    for (bool return_scores : {true, false, true}) {
      const size_t count_before = coarse->candidate_search_count();
      std::vector<int64_t> ids(test_case.topk + 1, -2);
      std::vector<float> scores(test_case.topk + 1, -123.0f);
      ASSERT_EQ(0, coarse->search_internal_ids(
                       query, param, ids.data(),
                       return_scores ? scores.data() : nullptr));
      // Falling back after candidate generation must only rerun refinement,
      // never the coarse search that produced those candidates.
      EXPECT_EQ(count_before + 1, coarse->candidate_search_count());
      for (size_t i = 0; i < expected.doc_list_.size(); ++i) {
        EXPECT_EQ(static_cast<int64_t>(expected.doc_list_[i].key()), ids[i]);
        if (return_scores) {
          EXPECT_FLOAT_EQ(expected.doc_list_[i].score(), scores[i]);
        }
      }
      for (size_t i = expected.doc_list_.size(); i < test_case.topk; ++i) {
        EXPECT_EQ(-1, ids[i]);
        if (return_scores) {
          EXPECT_TRUE(std::isnan(scores[i]));
        }
      }
      EXPECT_EQ(-2, ids.back());
      EXPECT_FLOAT_EQ(-123.0f, scores.back());
    }
    ASSERT_EQ(0, fine->close());
    zvec::test_util::RemoveTestFiles(fine_path);
  }
  ASSERT_EQ(0, coarse->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
}

TEST(IndexInterface, RefineInternalIdsInnerProductMatchesSearch) {
  constexpr uint32_t kDimension = 128;
  const std::string coarse_path = "docids_ip_coarse.index";
  const std::string fine_path = "docids_ip_fine.index";
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto coarse_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kInnerProduct)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDimension)
                          .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_TRUE(coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  std::vector<float> values(kDimension, 0.0f);
  for (uint32_t key = 0; key < 8; ++key) {
    values[0] = float(key);
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{values.data()}}, key));
  }
  values[0] = 1.0f;
  const VectorData query{DenseVector{values.data()}};
  for (auto type : {DataType::DT_FP32, DataType::DT_FP16}) {
    for (bool tied : {false, true}) {
      SCOPED_TRACE(static_cast<int>(type));
      SCOPED_TRACE(tied);
      zvec::test_util::RemoveTestFiles(fine_path);
      auto fine_param = FlatIndexParamBuilder()
                            .with_metric_type(MetricType::kInnerProduct)
                            .with_data_type(DataType::DT_FP32)
                            .with_storage_data_type(type)
                            .with_dimension(kDimension)
                            .with_use_contiguous_memory(true)
                            .build();
      auto fine = IndexFactory::CreateAndInitIndex(*fine_param);
      ASSERT_TRUE(fine);
      ASSERT_EQ(
          0, fine->open(fine_path, {StorageOptions::StorageType::kMMAP, true}));
      std::vector<float> fine_values(kDimension, 0.0f);
      for (uint32_t key = 0; key < 8; ++key) {
        fine_values[0] = tied ? 1.0f : float(8 - key);
        ASSERT_EQ(0,
                  fine->add(VectorData{DenseVector{fine_values.data()}}, key));
      }
      ASSERT_EQ(0, fine->close());
      fine = IndexFactory::CreateAndInitIndex(*fine_param);
      ASSERT_TRUE(fine);
      ASSERT_EQ(0, fine->open(fine_path,
                              {StorageOptions::StorageType::kMMAP, false}));
      auto refiner = std::make_shared<RefinerParam>();
      refiner->reference_index = fine;
      refiner->scale_factor_ = 2.0f;
      auto param = FlatQueryParamBuilder()
                       .with_topk(3)
                       .with_refiner_param(refiner)
                       .build();
      std::array<int64_t, 3> ids{{-2, -2, -2}};
      std::array<float, 3> scores;
      SearchResult expected;
      ASSERT_EQ(0, coarse->search(query, param, &expected));
      ASSERT_EQ(3U, expected.doc_list_.size());
      ASSERT_EQ(0, coarse->search_internal_ids(query, param, ids.data(),
                                               scores.data()));
      ExpectRefinedIdsMatchSearch(expected, ids.data(), scores.data(), tied, 2,
                                  8);
      // search_param owns topk; the index writes exactly that many entries.
      std::array<int64_t, 4> larger{{-2, -2, -2, -2}};
      ASSERT_EQ(
          0, coarse->search_internal_ids(query, param, larger.data(), nullptr));
      EXPECT_EQ(-2, larger[3]);
      ASSERT_EQ(0, fine->close());
      zvec::test_util::RemoveTestFiles(fine_path);
    }
  }
  ASSERT_EQ(0, coarse->close());
  zvec::test_util::RemoveTestFiles(coarse_path);
}

TEST(IndexInterface, NativeFp16CandidateBatchAroundTwelveIsExact) {
  const std::string path = "flat_fp16_twelve_batch.index";
  for (uint32_t dimension : {128U, 960U}) {
    SCOPED_TRACE(dimension);
    zvec::test_util::RemoveTestFiles(path);
    auto param = FlatIndexParamBuilder()
                     .with_metric_type(MetricType::kL2sq)
                     .with_data_type(DataType::DT_FP32)
                     .with_storage_data_type(DataType::DT_FP16)
                     .with_dimension(dimension)
                     .with_use_contiguous_memory(true)
                     .build();
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_TRUE(index);
    ASSERT_EQ(0, index->open(path, {StorageOptions::StorageType::kMMAP, true}));
    std::vector<float> values(dimension, 0.0f);
    for (uint32_t key = 0; key < 14; ++key) {
      values[0] = float(14 - key);
      ASSERT_EQ(0, index->add(VectorData{DenseVector{values.data()}}, key));
    }
    ASSERT_EQ(0, index->close());
    index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_TRUE(index);
    ASSERT_EQ(0,
              index->open(path, {StorageOptions::StorageType::kMMAP, false}));
    values[0] = 0.0f;
    for (uint32_t candidates : {11U, 12U, 13U, 12U}) {
      SCOPED_TRACE(candidates);
      auto query_param = FlatQueryParamBuilder().with_topk(10).build();
      query_param->bf_pks = std::make_shared<std::vector<uint64_t>>();
      for (uint32_t key = 0; key < candidates; ++key) {
        query_param->bf_pks->push_back(key);
      }
      SearchResult result;
      ASSERT_EQ(0, index->search(VectorData{DenseVector{values.data()}},
                                 query_param, &result));
      ASSERT_EQ(10U, result.doc_list_.size());
      for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t key = candidates - 1 - i;
        EXPECT_EQ(key, result.doc_list_[i].key());
        EXPECT_FLOAT_EQ(float((14 - key) * (14 - key)),
                        result.doc_list_[i].score());
      }
    }
    ASSERT_EQ(0, index->close());
    zvec::test_util::RemoveTestFiles(path);
  }
}

namespace {

struct PausingStorageHooks {
  std::function<void()> before_read;
  std::function<void()> before_commit_write;
  std::atomic<bool> fail_read{false};
};

class PausingPreparedWrite
    : public zvec::core::IndexStorage::Segment::PreparedWrite {
 public:
  PausingPreparedWrite(
      std::unique_ptr<zvec::core::IndexStorage::Segment::PreparedWrite> inner,
      std::shared_ptr<PausingStorageHooks> hooks)
      : inner_(std::move(inner)), hooks_(std::move(hooks)) {}

  void commit() noexcept override {
    if (hooks_->before_commit_write) hooks_->before_commit_write();
    inner_->commit();
  }

 private:
  std::unique_ptr<zvec::core::IndexStorage::Segment::PreparedWrite> inner_;
  std::shared_ptr<PausingStorageHooks> hooks_;
};

class PausingSegment : public zvec::core::IndexStorage::Segment,
                       public zvec::core::StagedWriteSegment {
 public:
  PausingSegment(Pointer inner, std::shared_ptr<PausingStorageHooks> hooks)
      : inner_(std::move(inner)), hooks_(std::move(hooks)) {}

  size_t data_size() const override {
    return inner_->data_size();
  }
  size_t data_offset() const override {
    return inner_->data_offset();
  }
  uint32_t data_crc() const override {
    return inner_->data_crc();
  }
  size_t padding_size() const override {
    return inner_->padding_size();
  }
  size_t capacity() const override {
    return inner_->capacity();
  }
  size_t fetch(size_t offset, void *data, size_t length) const override {
    if (hooks_->fail_read.load(std::memory_order_acquire)) {
      last_read_error_ = zvec::core::IndexError_ReadData;
      return 0;
    }
    last_read_error_ = 0;
    return inner_->fetch(offset, data, length);
  }
  size_t read(size_t offset, zvec::core::IndexStorage::MemoryBlock &block,
              size_t length) override {
    if (hooks_->fail_read.load(std::memory_order_acquire)) {
      block.reset();
      last_read_error_ = zvec::core::IndexError_ReadData;
      return 0;
    }
    last_read_error_ = 0;
    if (hooks_->before_read) hooks_->before_read();
    return inner_->read(offset, block, length);
  }
  int read_error() const override {
    return last_read_error_ != 0 ? last_read_error_ : inner_->read_error();
  }
  size_t write(size_t offset, const void *data, size_t length) override {
    return inner_->write(offset, data, length);
  }
  int write_error() const override {
    return inner_->write_error();
  }
  bool write_batch(const zvec::core::IndexStorage::SegmentData *writes,
                   size_t count) override {
    return inner_->write_batch(writes, count);
  }
  bool write_batch_staged(const zvec::core::IndexStorage::SegmentData *writes,
                          size_t count,
                          const std::function<void()> &on_prepared) override {
    return zvec::core::WriteSegmentBatchStaged(inner_.get(), writes, count, [&] {
      if (on_prepared) on_prepared();
      if (hooks_->before_commit_write) hooks_->before_commit_write();
    });
  }
  int prepare_write_batch(const zvec::core::IndexStorage::SegmentData *writes,
                          size_t count,
                          std::unique_ptr<PreparedWrite> *out) override {
    std::unique_ptr<PreparedWrite> inner;
    const int status = inner_->prepare_write_batch(writes, count, &inner);
    if (status != 0) return status;
    *out = std::make_unique<PausingPreparedWrite>(std::move(inner), hooks_);
    return 0;
  }
  size_t resize(size_t size) override {
    return inner_->resize(size);
  }
  void update_data_crc(uint32_t crc) override {
    inner_->update_data_crc(crc);
  }
  Pointer clone() override {
    auto cloned = inner_->clone();
    return cloned ? std::make_shared<PausingSegment>(std::move(cloned), hooks_)
                  : nullptr;
  }

 private:
  Pointer inner_;
  std::shared_ptr<PausingStorageHooks> hooks_;
  mutable int last_read_error_{0};
};

class PausingStorage : public zvec::core::IndexStorage {
 public:
  explicit PausingStorage(zvec::core::IndexStorage::Pointer inner)
      : inner_(std::move(inner)),
        hooks_(std::make_shared<PausingStorageHooks>()) {}

  int init(const zvec::ailego::Params &params) override {
    return inner_->init(params);
  }
  int cleanup() override {
    return inner_->cleanup();
  }
  int open(const std::string &path, bool create) override {
    return inner_->open(path, create);
  }
  int flush() override {
    return inner_->flush();
  }
  int close() override {
    return inner_->close();
  }
  int append(const std::string &id, size_t size) override {
    return inner_->append(id, size);
  }
  void refresh(uint64_t checkpoint) override {
    inner_->refresh(checkpoint);
  }
  uint64_t check_point() const override {
    return inner_->check_point();
  }
  Segment::Pointer get(const std::string &id, int level = -1) override {
    auto seg = inner_->get(id, level);
    return seg ? std::make_shared<PausingSegment>(std::move(seg), hooks_)
               : nullptr;
  }
  bool has(const std::string &id) const override {
    return inner_->has(id);
  }
  uint32_t magic() const override {
    return inner_->magic();
  }
  MemoryBlock::MemoryBlockType memory_block_type() const override {
    return inner_->memory_block_type();
  }
  std::shared_ptr<zvec::ailego::VecBufferPool> vec_buffer_pool()
      const override {
    return inner_->vec_buffer_pool();
  }
  std::string file_path() const override {
    return inner_->file_path();
  }
  std::shared_ptr<PausingStorageHooks> hooks() const {
    return hooks_;
  }

 private:
  zvec::core::IndexStorage::Pointer inner_;
  std::shared_ptr<PausingStorageHooks> hooks_;
};

class PausableOverwriteFlatIndex : public FlatIndex {
 public:
  int initialize(const BaseIndexParam &param) {
    return init(param);
  }
  std::shared_ptr<PausingStorageHooks> hooks() const {
    return pausing_storage_ ? pausing_storage_->hooks() : nullptr;
  }

 protected:
  int prepare_streamer_open(const StorageOptions &options) override {
    int ret = FlatIndex::prepare_streamer_open(options);
    if (ret != 0) return ret;
    pausing_storage_ = std::make_shared<PausingStorage>(storage_);
    storage_ = pausing_storage_;
    return 0;
  }

 private:
  std::shared_ptr<PausingStorage> pausing_storage_;
};

}  // namespace

TEST(IndexInterface, IvfAndDiskAnnMergeDumpBusyRetriesViaTrain) {
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 32;
  auto make_vec = [](uint32_t id) {
    std::vector<float> v(kDim, 0.0F);
    for (uint32_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>((id + 1) * (d + 1)) * 0.01F;
    }
    return v;
  };

  enum class RetryCase { kRetry, kMutateCount, kReopenSession };

  auto run_target = [&](const std::string &label, const BaseIndexParam &param,
                        RetryCase retry_case) {
    const char *suffix = retry_case == RetryCase::kRetry
                             ? "_retry"
                             : (retry_case == RetryCase::kMutateCount
                                    ? "_mutate"
                                    : "_reopen_session");
    SCOPED_TRACE(label + suffix);
    const std::string source_path = "merge_busy_" + label + "_src.index";
    const std::string target_path = "merge_busy_" + label + "_dst.index";
    zvec::test_util::RemoveTestFiles(source_path);
    zvec::test_util::RemoveTestFiles(target_path);

    auto flat_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDim)
                          .build();
    auto source = std::make_shared<PausableOverwriteFlatIndex>();
    ASSERT_EQ(0, source->initialize(*flat_param));
    ASSERT_EQ(0, source->open(source_path,
                              {StorageOptions::StorageType::kBufferPool, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      auto vec = make_vec(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{vec.data()}}, id));
    }

    auto target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(
        0, target->open(target_path, {StorageOptions::StorageType::kMMAP, true}));

    std::mutex mu;
    std::condition_variable cv;
    bool trigger_overwrite = false;
    bool overwrite_paused = false;
    bool release_overwrite = false;
    bool aborted = false;
    std::atomic<bool> fired{false};
    int overwrite_ret = -1;

    auto hooks = source->hooks();
    ASSERT_NE(nullptr, hooks);
    hooks->before_commit_write = [&] {
      std::unique_lock<std::mutex> lock(mu);
      overwrite_paused = true;
      cv.notify_all();
      cv.wait(lock, [&] { return release_overwrite; });
    };
    auto dump_started = [&] {
      if (std::filesystem::exists(target_path)) return true;
      auto parent = std::filesystem::path(target_path).parent_path();
      if (parent.empty()) parent = ".";
      std::error_code ec;
      for (const auto &entry :
           std::filesystem::directory_iterator(parent, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind(".zvec-publish-", 0) == 0) return true;
      }
      return false;
    };
    hooks->before_read = [&] {
      if (!dump_started()) return;
      if (fired.exchange(true)) return;
      std::unique_lock<std::mutex> lock(mu);
      trigger_overwrite = true;
      cv.notify_all();
      cv.wait(lock, [&] { return overwrite_paused || aborted; });
    };

    const auto row0 = make_vec(0);
    std::thread writer([&] {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return trigger_overwrite || aborted; });
        if (aborted) return;
      }
      overwrite_ret = source->add(VectorData{DenseVector{row0.data()}}, 0);
    });

    const int merge_ret = target->merge({source}, {});
    {
      std::lock_guard<std::mutex> lock(mu);
      aborted = true;
      release_overwrite = true;
      cv.notify_all();
    }
    writer.join();
    hooks->before_read = nullptr;
    hooks->before_commit_write = nullptr;

    ASSERT_TRUE(fired.load());
    ASSERT_EQ(0, overwrite_ret);
    EXPECT_EQ(zvec::core::IndexError_Busy, merge_ret);
    EXPECT_FALSE(target->is_trained());

    if (retry_case == RetryCase::kMutateCount) {
      // Mutating the source doc count after planning must still fail retry
      // permanently with IndexError_Mismatch.
      const auto extra = make_vec(kCount);
      ASSERT_EQ(0,
                source->add(VectorData{DenseVector{extra.data()}}, kCount));
      EXPECT_EQ(zvec::core::IndexError_Mismatch, target->train());
      EXPECT_FALSE(target->is_trained());
    } else if (retry_case == RetryCase::kReopenSession) {
      // Closing and reopening the source invalidates its merge session and
      // must reject dump retry with IndexError_NoReady per #86's contract.
      ASSERT_EQ(0, source->close());
      ASSERT_EQ(
          0, source->open(source_path,
                          {StorageOptions::StorageType::kBufferPool, false}));
      EXPECT_EQ(zvec::core::IndexError_NoReady, target->train());
      EXPECT_FALSE(target->is_trained());
    } else {
      ASSERT_EQ(0, target->train());
      EXPECT_TRUE(target->is_trained());
      EXPECT_EQ(kCount, target->get_doc_count());
      VectorDataBuffer fetched;
      ASSERT_EQ(0, target->fetch(0, &fetched));
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(row0.data()),
                            row0.size() * sizeof(float)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }

    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());
    zvec::test_util::RemoveTestFiles(target_path);
    zvec::test_util::RemoveTestFiles(source_path);
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(1)
                       .build();
  run_target("ivf", *ivf_param, RetryCase::kRetry);
  run_target("ivf", *ivf_param, RetryCase::kMutateCount);
  run_target("ivf", *ivf_param, RetryCase::kReopenSession);

#if DISKANN_SUPPORTED
  auto diskann_param = DiskAnnIndexParamBuilder()
                           .with_metric_type(MetricType::kL2sq)
                           .with_data_type(DataType::DT_FP32)
                           .with_dimension(kDim)
                           .with_pq_chunk_num(4)
                           .build();
  run_target("diskann", *diskann_param, RetryCase::kRetry);
  run_target("diskann", *diskann_param, RetryCase::kMutateCount);
  run_target("diskann", *diskann_param, RetryCase::kReopenSession);
#endif
}

TEST(IndexInterface, FlatGroupSearchDisabledIdMapUnorderedKeysMatchesBaseline) {
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr uint32_t kDim = 16;
  const std::string path = "flat_group_noidmap_unordered_compat.index";
  zvec::test_util::RemoveTestFiles(path);
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&]() { zvec::test_util::RemoveTestFiles(path); });

  // Write unordered keys {2, 0, 1} sequentially at physical rows {0, 1, 2}.
  // Under baseline (#86) with use_id_map=false, group_by_search_impl visits
  // each live row's stored key and resolves its vector via get_vector_by_key
  // (key as position), returning both groups rather than dropping all rows.
  std::array<std::vector<float>, 3> rows = {
      std::vector<float>(kDim, 1.0F),
      std::vector<float>(kDim, 2.0F),
      std::vector<float>(kDim, 4.0F),
  };
  const std::array<uint64_t, 3> stored_keys = {2u, 0u, 1u};
  {
    zvec::core::IndexMeta meta(zvec::core::IndexMeta::DT_FP32, kDim);
    meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());
    zvec::core::IndexQueryMeta qmeta(zvec::core::IndexMeta::DT_FP32, kDim);
    auto storage = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
    auto streamer = zvec::core::IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, storage);
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, true));
    zvec::ailego::Params params;
    params.set("proxima.flat.streamer.use_id_map", false);
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto ctx = streamer->create_context();
    ASSERT_NE(nullptr, ctx);
    for (size_t i = 0; i < stored_keys.size(); ++i) {
      ASSERT_EQ(0,
                streamer->add_impl(stored_keys[i], rows[i].data(), qmeta, ctx));
    }
    ASSERT_EQ(0, streamer->flush(0));
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDim)
                   .with_use_id_map(false)
                   .build();

  for (const auto storage_type : {StorageOptions::StorageType::kMMAP,
                                  StorageOptions::StorageType::kBufferPool}) {
    SCOPED_TRACE(static_cast<int>(storage_type));
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, index);
    ASSERT_EQ(0, index->open(path, {storage_type, false, false}));

    auto query_param = FlatQueryParamBuilder()
                           .with_topk(4)
                           .with_fetch_vector(true)
                           .build();
    auto group_param = std::make_shared<GroupByParam>();
    group_param->group_count = 4;
    group_param->group_topk = 4;
    group_param->group_by = [](uint64_t key) {
      return (key % 2 == 0) ? "even" : "odd";
    };
    query_param->group_by_param = group_param;

    SearchResult result;
    ASSERT_EQ(0, index->search(VectorData{DenseVector{rows[0].data()}},
                               query_param, &result));
    ASSERT_EQ(2u, result.group_doc_list_.size());

    std::unordered_map<uint64_t, std::pair<float, std::vector<float>>> got;
    std::vector<std::string> group_ids;
    for (const auto &group : result.group_doc_list_) {
      group_ids.push_back(group.group_id());
      for (const auto &doc : group.docs()) {
        ASSERT_NE(nullptr, doc.vector());
        const auto *fv = static_cast<const float *>(doc.vector());
        got[doc.key()] = {doc.score(), std::vector<float>(fv, fv + kDim)};
      }
    }
    std::sort(group_ids.begin(), group_ids.end());
    EXPECT_EQ((std::vector<std::string>{"even", "odd"}), group_ids);
    ASSERT_EQ(3u, got.size());
    for (uint64_t key : {uint64_t{0}, uint64_t{1}, uint64_t{2}}) {
      auto it = got.find(key);
      ASSERT_NE(got.end(), it);
      const float expected_val = rows[key][0];
      const float diff = expected_val - rows[0][0];
      EXPECT_NEAR(diff * diff * kDim, it->second.first, 1e-4F);
      EXPECT_EQ(rows[key], it->second.second);
    }
    ASSERT_EQ(0, index->close());
  }
}

TEST(IndexInterface, IvfAndDiskAnnMergeBusyDropsFilterAndKeepsPlanOnTrain) {
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 32;
  auto make_vec = [](uint32_t id) {
    std::vector<float> v(kDim, 0.0F);
    for (uint32_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>((id + 1) * (d + 1)) * 0.01F;
    }
    return v;
  };

  auto run_target = [&](const std::string &label, const BaseIndexParam &param) {
    SCOPED_TRACE(label);
    const std::string source_path = "merge_filter_life_" + label + "_src.index";
    const std::string target_path = "merge_filter_life_" + label + "_dst.index";
    zvec::test_util::RemoveTestFiles(source_path);
    zvec::test_util::RemoveTestFiles(target_path);

    auto flat_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDim)
                          .build();
    auto source = std::make_shared<PausableOverwriteFlatIndex>();
    ASSERT_EQ(0, source->initialize(*flat_param));
    ASSERT_EQ(0, source->open(source_path,
                              {StorageOptions::StorageType::kBufferPool, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      auto vec = make_vec(id);
      ASSERT_EQ(0, source->add(VectorData{DenseVector{vec.data()}}, id));
    }

    auto target = IndexFactory::CreateAndInitIndex(param);
    ASSERT_NE(nullptr, target);
    ASSERT_EQ(
        0, target->open(target_path, {StorageOptions::StorageType::kMMAP, true}));

    std::mutex mu;
    std::condition_variable cv;
    bool trigger_overwrite = false;
    bool overwrite_paused = false;
    bool release_overwrite = false;
    bool aborted = false;
    std::atomic<bool> fired{false};
    int overwrite_ret = -1;

    auto hooks = source->hooks();
    ASSERT_NE(nullptr, hooks);
    hooks->before_commit_write = [&] {
      std::unique_lock<std::mutex> lock(mu);
      overwrite_paused = true;
      cv.notify_all();
      cv.wait(lock, [&] { return release_overwrite; });
    };
    auto dump_started = [&] {
      if (std::filesystem::exists(target_path)) return true;
      auto parent = std::filesystem::path(target_path).parent_path();
      if (parent.empty()) parent = ".";
      std::error_code ec;
      for (const auto &entry :
           std::filesystem::directory_iterator(parent, ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind(".zvec-publish-", 0) == 0) return true;
      }
      return false;
    };
    hooks->before_read = [&] {
      if (!dump_started()) return;
      if (fired.exchange(true)) return;
      std::unique_lock<std::mutex> lock(mu);
      trigger_overwrite = true;
      cv.notify_all();
      cv.wait(lock, [&] { return overwrite_paused || aborted; });
    };

    const auto row0 = make_vec(0);
    std::thread writer([&] {
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return trigger_overwrite || aborted; });
        if (aborted) return;
      }
      overwrite_ret = source->add(VectorData{DenseVector{row0.data()}}, 0);
    });

    std::weak_ptr<int> filter_capture;
    int merge_ret = 0;
    {
      auto token = std::make_shared<int>(7);
      filter_capture = token;
      IndexFilter filter;
      filter.set([token](uint64_t id) {
        (void)*token;
        return (id % 2) != 0;
      });
      merge_ret = target->merge({source}, filter);
    }
    // Filter capture must be released as soon as merge() returns, before
    // train() resumes dump_and_open().
    EXPECT_TRUE(filter_capture.expired());

    {
      std::lock_guard<std::mutex> lock(mu);
      aborted = true;
      release_overwrite = true;
      cv.notify_all();
    }
    writer.join();
    hooks->before_read = nullptr;
    hooks->before_commit_write = nullptr;

    ASSERT_TRUE(fired.load());
    ASSERT_EQ(0, overwrite_ret);
    EXPECT_EQ(zvec::core::IndexError_Busy, merge_ret);
    EXPECT_FALSE(target->is_trained());

    ASSERT_EQ(0, target->train());
    EXPECT_TRUE(target->is_trained());
    ASSERT_EQ(kCount / 2, target->get_doc_count());
    VectorDataBuffer fetched;
    for (uint32_t i = 0; i < kCount / 2; ++i) {
      const auto expected = make_vec(i * 2);
      ASSERT_EQ(0, target->fetch(i, &fetched));
      EXPECT_EQ(std::string(reinterpret_cast<const char *>(expected.data()),
                            expected.size() * sizeof(float)),
                std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
    }
    EXPECT_NE(0, target->fetch(kCount / 2, &fetched));

    ASSERT_EQ(0, target->close());
    ASSERT_EQ(0, source->close());
    zvec::test_util::RemoveTestFiles(target_path);
    zvec::test_util::RemoveTestFiles(source_path);
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(1)
                       .build();
  run_target("ivf", *ivf_param);

#if DISKANN_SUPPORTED
  auto diskann_param = DiskAnnIndexParamBuilder()
                           .with_metric_type(MetricType::kL2sq)
                           .with_data_type(DataType::DT_FP32)
                           .with_dimension(kDim)
                           .with_pq_chunk_num(4)
                           .build();
  run_target("diskann", *diskann_param);
#endif
}

TEST(IndexInterface, FlatPublicReadEntrypointsPreserveBusyAndRecover) {
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 8;
  const std::string bp_path = "flat_public_busy_bp.index";
  const std::string coarse_path = "flat_public_busy_coarse.index";
  zvec::test_util::RemoveTestFiles(bp_path);
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto cleanup = zvec::ailego::ScopeGuard::Make([&]() {
    zvec::test_util::RemoveTestFiles(bp_path);
    zvec::test_util::RemoveTestFiles(coarse_path);
  });

  auto make_vec = [](uint32_t id) {
    return std::vector<float>(kDim, static_cast<float>(id + 1));
  };

  auto flat_param = FlatIndexParamBuilder()
                        .with_metric_type(MetricType::kL2sq)
                        .with_data_type(DataType::DT_FP32)
                        .with_dimension(kDim)
                        .build();
  auto source = std::make_shared<PausableOverwriteFlatIndex>();
  ASSERT_EQ(0, source->initialize(*flat_param));
  ASSERT_EQ(
      0, source->open(bp_path, {StorageOptions::StorageType::kBufferPool, true}));

  auto coarse = IndexFactory::CreateAndInitIndex(*flat_param);
  ASSERT_NE(nullptr, coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));

  for (uint32_t id = 0; id < kCount; ++id) {
    auto vec = make_vec(id);
    ASSERT_EQ(0, source->add(VectorData{DenseVector{vec.data()}}, id));
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vec.data()}}, id));
  }

  std::mutex mu;
  std::condition_variable cv;
  bool paused = false;
  bool release = false;
  int overwrite_ret = -1;
  auto hooks = source->hooks();
  ASSERT_NE(nullptr, hooks);
  hooks->before_commit_write = [&] {
    std::unique_lock<std::mutex> lock(mu);
    paused = true;
    cv.notify_all();
    cv.wait(lock, [&] { return release; });
  };

  const auto row0 = make_vec(0);
  std::thread writer([&] {
    overwrite_ret = source->add(VectorData{DenseVector{row0.data()}}, 0);
  });
  {
    std::unique_lock<std::mutex> lock(mu);
    cv.wait(lock, [&] { return paused; });
  }

  auto make_pk_param = []() {
    auto p = FlatQueryParamBuilder().with_topk(4).build();
    p->bf_pks = std::make_shared<std::vector<uint64_t>>(
        std::initializer_list<uint64_t>{0u, 1u});
    return p;
  };
  auto make_linear_param = []() {
    return FlatQueryParamBuilder().with_topk(4).with_is_linear(true).build();
  };
  auto make_group_param = []() {
    auto p = FlatQueryParamBuilder().with_topk(4).build();
    auto g = std::make_shared<GroupByParam>();
    g->group_count = 2;
    g->group_topk = 4;
    g->group_by = [](uint64_t key) { return (key % 2 == 0) ? "even" : "odd"; };
    p->group_by_param = g;
    return p;
  };
  auto make_refine_param = [&]() {
    auto p = FlatQueryParamBuilder().with_topk(4).build();
    auto r = std::make_shared<RefinerParam>();
    r->scale_factor_ = 2.0F;
    r->reference_index = source;
    p->refiner_param = r;
    return p;
  };

  const VectorData query{DenseVector{row0.data()}};
  VectorDataBuffer fetched;
  SearchResult res;
  std::array<int64_t, 4> ids{};
  std::array<float, 4> scores{};

  // Every public read entrypoint must preserve IndexError_Busy during conflict.
  EXPECT_EQ(zvec::core::IndexError_Busy, source->fetch(0, &fetched));
  EXPECT_EQ(zvec::core::IndexError_Busy,
            source->search(query, make_pk_param(), &res));
  EXPECT_EQ(zvec::core::IndexError_Busy,
            source->search(query, make_linear_param(), &res));
  EXPECT_EQ(zvec::core::IndexError_Busy,
            source->search(query, make_group_param(), &res));
  EXPECT_EQ(zvec::core::IndexError_Busy,
            source->search_internal_ids(
                query, FlatQueryParamBuilder().with_topk(4).build(), ids.data(),
                scores.data()));
  EXPECT_EQ(zvec::core::IndexError_Busy,
            coarse->search(query, make_refine_param(), &res));
  // Buffer Pool Flat reference index exercises the ordinary refiner fallback
  // inside search_internal_ids().
  EXPECT_EQ(zvec::core::IndexError_Busy,
            coarse->search_internal_ids(query, make_refine_param(), ids.data(),
                                        scores.data()));

  {
    std::lock_guard<std::mutex> lock(mu);
    release = true;
    cv.notify_all();
  }
  writer.join();
  hooks->before_commit_write = nullptr;
  ASSERT_EQ(0, overwrite_ret);

  // Every public read entrypoint must recover cleanly after overwrite finishes.
  ASSERT_EQ(0, source->fetch(0, &fetched));
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(row0.data()),
                        row0.size() * sizeof(float)),
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);

  ASSERT_EQ(0, source->search(query, make_pk_param(), &res));
  ASSERT_FALSE(res.doc_list_.empty());
  EXPECT_EQ(0u, res.doc_list_[0].key());

  ASSERT_EQ(0, source->search(query, make_linear_param(), &res));
  ASSERT_FALSE(res.doc_list_.empty());
  EXPECT_EQ(0u, res.doc_list_[0].key());

  ASSERT_EQ(0, source->search(query, make_group_param(), &res));
  EXPECT_EQ(2u, res.group_doc_list_.size());

  ASSERT_EQ(0, source->search_internal_ids(
                   query, FlatQueryParamBuilder().with_topk(4).build(),
                   ids.data(), scores.data()));
  EXPECT_EQ(0, ids[0]);

  ASSERT_EQ(0, coarse->search(query, make_refine_param(), &res));
  ASSERT_FALSE(res.doc_list_.empty());
  EXPECT_EQ(0u, res.doc_list_[0].key());

  ASSERT_EQ(0, coarse->search_internal_ids(query, make_refine_param(),
                                           ids.data(), scores.data()));
  EXPECT_EQ(0, ids[0]);

  ASSERT_EQ(0, coarse->close());
  ASSERT_EQ(0, source->close());
}

TEST(IndexInterface,
     FlatPublicCrossPageOverwriteNoMemoryPreservesOldVectorAndReopen) {
  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  // 24 KiB vector (> 16 KiB page) guarantees cross-page overwrite.
  constexpr uint32_t kDim = 6144;
  const std::string path = "flat_public_cross_page_nomem.index";
  zvec::test_util::RemoveTestFiles(path);
  auto cleanup = zvec::ailego::ScopeGuard::Make(
      [&]() { zvec::test_util::RemoveTestFiles(path); });

  auto param = FlatIndexParamBuilder()
                   .with_metric_type(MetricType::kL2sq)
                   .with_data_type(DataType::DT_FP32)
                   .with_dimension(kDim)
                   .build();
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  ASSERT_EQ(
      0, index->open(path, {StorageOptions::StorageType::kBufferPool, true}));

  const std::vector<float> old_vec(kDim, 1.25F);
  const std::vector<float> new_vec(kDim, 9.75F);
  ASSERT_EQ(0, index->add(VectorData{DenseVector{old_vec.data()}}, 0));
  ASSERT_EQ(0, index->flush());

  for (int i = 0; i < 16; ++i) {
    zvec::ailego::BlockEvictionQueue::get_instance().reclaim_for_allocation(
        64UL << 20);
  }
  {
    const size_t headroom = zvec::ailego::kVectorPageSize;
    const size_t available = pool.available();
    ASSERT_GT(available, headroom);
    const size_t held = available - headroom;
    ASSERT_TRUE(pool.try_charge_external(held));
    auto release =
        zvec::ailego::ScopeGuard::Make([&]() { pool.release_external(held); });
    EXPECT_EQ(zvec::core::IndexError_NoMemory,
              index->add(VectorData{DenseVector{new_vec.data()}}, 0));
  }

  const std::string expected_old(
      reinterpret_cast<const char *>(old_vec.data()),
      old_vec.size() * sizeof(float));
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(0, &fetched));
  EXPECT_EQ(expected_old,
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, index->close());

  auto reopened = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, reopened);
  ASSERT_EQ(
      0,
      reopened->open(path, {StorageOptions::StorageType::kBufferPool, false}));
  ASSERT_EQ(0, reopened->fetch(0, &fetched));
  EXPECT_EQ(expected_old,
            std::get<DenseVectorBuffer>(fetched.vector_buffer).data);
  ASSERT_EQ(0, reopened->close());
}

TEST(IndexInterface,
     IvfRefinerShortReadPreservesReadDataAcrossSearchEntrypoints) {
  class ShortReadIvfIndex : public IVFIndex {
   public:
    using IVFIndex::open;
    int initialize(const BaseIndexParam &param) {
      return init(param);
    }
    int wrap_storage_for_short_read() {
      pausing_storage_ = std::make_shared<PausingStorage>(storage_);
      storage_ = pausing_storage_;
      int ret = streamer_->close();
      if (ret != 0) return ret;
      return streamer_->open(storage_);
    }
    std::shared_ptr<PausingStorageHooks> hooks() const {
      return pausing_storage_ ? pausing_storage_->hooks() : nullptr;
    }

   private:
    std::shared_ptr<PausingStorage> pausing_storage_;
  };

  auto &pool = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = pool.capacity();
  ASSERT_EQ(0, pool.init(64UL * 1024UL * 1024UL));
  auto restore = zvec::ailego::ScopeGuard::Make(
      [&]() { EXPECT_EQ(0, pool.init(previous_capacity)); });

  constexpr uint32_t kDim = 16;
  constexpr uint32_t kCount = 8;
  const std::string ivf_path = "ivf_refiner_short_read.index";
  const std::string coarse_path = "ivf_refiner_short_read_coarse.index";
  zvec::test_util::RemoveTestFiles(ivf_path);
  zvec::test_util::RemoveTestFiles(coarse_path);
  auto cleanup = zvec::ailego::ScopeGuard::Make([&]() {
    zvec::test_util::RemoveTestFiles(ivf_path);
    zvec::test_util::RemoveTestFiles(coarse_path);
  });

  auto make_vec = [](uint32_t id) {
    return std::vector<float>(kDim, static_cast<float>(id + 1));
  };

  auto ivf_param = IVFIndexParamBuilder()
                       .with_metric_type(MetricType::kL2sq)
                       .with_data_type(DataType::DT_FP32)
                       .with_dimension(kDim)
                       .with_n_list(1)
                       .build();
  {
    auto builder = IndexFactory::CreateAndInitIndex(*ivf_param);
    ASSERT_NE(nullptr, builder);
    ASSERT_EQ(
        0, builder->open(ivf_path, {StorageOptions::StorageType::kMMAP, true}));
    for (uint32_t id = 0; id < kCount; ++id) {
      auto vec = make_vec(id);
      ASSERT_EQ(0, builder->add(VectorData{DenseVector{vec.data()}}, id));
    }
    ASSERT_EQ(0, builder->train());
    ASSERT_EQ(0, builder->close());
  }

  auto ivf_ref = std::make_shared<ShortReadIvfIndex>();
  ASSERT_EQ(0, ivf_ref->initialize(*ivf_param));
  ASSERT_EQ(0, ivf_ref->open(
                   ivf_path, {StorageOptions::StorageType::kBufferPool, false}));
  ASSERT_EQ(0, ivf_ref->wrap_storage_for_short_read());
  auto hooks = ivf_ref->hooks();
  ASSERT_NE(nullptr, hooks);

  auto coarse_param = FlatIndexParamBuilder()
                          .with_metric_type(MetricType::kL2sq)
                          .with_data_type(DataType::DT_FP32)
                          .with_dimension(kDim)
                          .build();
  auto coarse = IndexFactory::CreateAndInitIndex(*coarse_param);
  ASSERT_NE(nullptr, coarse);
  ASSERT_EQ(
      0, coarse->open(coarse_path, {StorageOptions::StorageType::kMMAP, true}));
  for (uint32_t id = 0; id < kCount; ++id) {
    auto vec = make_vec(id);
    ASSERT_EQ(0, coarse->add(VectorData{DenseVector{vec.data()}}, id));
  }

  auto make_refine_param = [&]() {
    auto p = FlatQueryParamBuilder().with_topk(4).build();
    auto r = std::make_shared<RefinerParam>();
    r->scale_factor_ = 2.0F;
    r->reference_index = ivf_ref;
    p->refiner_param = r;
    return p;
  };

  const auto qvec = make_vec(0);
  const VectorData query{DenseVector{qvec.data()}};
  SearchResult res;
  std::array<int64_t, 4> ids{};
  std::array<float, 4> scores{};

  hooks->fail_read.store(true, std::memory_order_release);
  EXPECT_EQ(zvec::core::IndexError_ReadData,
            coarse->search(query, make_refine_param(), &res));
  EXPECT_EQ(zvec::core::IndexError_ReadData,
            coarse->search_internal_ids(query, make_refine_param(), ids.data(),
                                        scores.data()));

  hooks->fail_read.store(false, std::memory_order_release);
  ASSERT_EQ(0, coarse->search(query, make_refine_param(), &res));
  ASSERT_FALSE(res.doc_list_.empty());
  EXPECT_EQ(0u, res.doc_list_[0].key());
  ASSERT_EQ(0, coarse->search_internal_ids(query, make_refine_param(),
                                           ids.data(), scores.data()));
  EXPECT_EQ(0, ids[0]);

  ASSERT_EQ(0, coarse->close());
  ASSERT_EQ(0, ivf_ref->close());
}

TEST(IndexInterface, FlatOverwriteConflictIsRetryableBusyAndCloseIsNoReady) {
  auto &budget = ::zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget = ::zvec::ailego::ScopeGuard::Make(
      [&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr uint32_t kDim = 4;
  const std::filesystem::path index_path =
      std::filesystem::temp_directory_path() /
      "index_interface_flat_overwrite_busy.index";
  std::error_code ec;
  std::filesystem::remove(index_path, ec);
  const auto cleanup_file = ::zvec::ailego::ScopeGuard::Make([&] {
    std::error_code rm_ec;
    std::filesystem::remove(index_path, rm_ec);
  });

  zvec::core::IndexMeta meta(zvec::core::IndexMeta::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());
  const zvec::core::IndexQueryMeta qmeta(zvec::core::IndexMeta::DT_FP32, kDim);

  auto storage = zvec::core::IndexFactory::CreateStorage("BufferStorage");
  auto streamer = zvec::core::IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, storage);
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(index_path.string(), true));
  ASSERT_EQ(0, streamer->init(meta, {}));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);

  std::vector<float> v1(kDim, 1.0F);
  std::vector<float> v9(kDim, 9.0F);
  ASSERT_EQ(0, streamer->add_impl(42u, v1.data(), qmeta, ctx));

  auto session = std::make_shared<std::atomic<bool>>(true);
  zvec::core::MergedProviderIndexHolder::Source source;
  source.owner = streamer;
  source.provider_meta = qmeta;
  source.session_active = session;

  zvec::core::MergedProviderIndexHolder holder(
      qmeta, {source}, {}, /*prefer_ordinal_reads=*/false);
  ASSERT_EQ(0, holder.init(zvec::core::IndexFilter()));
  ASSERT_EQ(1u, holder.count());
  ASSERT_EQ(0u, holder.filtered_count());

  // Iterator reads key 42 during seek_to_kept(), then row 0 is overwritten in
  // the same open session with key 0 and vector 9. data() must report Busy
  // without poisoning the holder with NoReady.
  zvec::core::IndexHolder::Iterator::Pointer iter1;
  ASSERT_EQ(0, holder.create_sequential_iterator(&iter1));
  ASSERT_NE(nullptr, iter1);
  ASSERT_TRUE(iter1->is_valid());
  EXPECT_EQ(0u, iter1->key());

  ASSERT_EQ(0, streamer->add_with_id_impl(0u, v9.data(), qmeta, ctx));
  EXPECT_EQ(nullptr, iter1->data());
  EXPECT_EQ(zvec::core::IndexError_Busy, iter1->status());
  EXPECT_EQ(0, holder.status());
  iter1.reset();

  // Creating a fresh sequential iterator succeeds on the unpoisoned holder,
  // reads the updated row, and surfaces IndexError_Mismatch when the changed
  // key sequence invalidates the old filter plan.
  zvec::core::IndexHolder::Iterator::Pointer iter2;
  ASSERT_EQ(0, holder.create_sequential_iterator(&iter2));
  ASSERT_NE(nullptr, iter2);
  ASSERT_TRUE(iter2->is_valid());
  const void *data2 = iter2->data();
  ASSERT_NE(nullptr, data2);
  EXPECT_FLOAT_EQ(9.0F, static_cast<const float *>(data2)[0]);
  iter2->next();
  EXPECT_FALSE(iter2->is_valid());
  EXPECT_EQ(zvec::core::IndexError_Mismatch, iter2->status());
  EXPECT_EQ(zvec::core::IndexError_Mismatch, holder.status());
  iter2.reset();

  // Re-planning on the same open session cleanly reads the updated row.
  zvec::core::MergedProviderIndexHolder replanned(
      qmeta, {source}, {}, /*prefer_ordinal_reads=*/false);
  ASSERT_EQ(0, replanned.init(zvec::core::IndexFilter()));
  auto iter_replanned = replanned.create_iterator();
  ASSERT_NE(nullptr, iter_replanned);
  ASSERT_TRUE(iter_replanned->is_valid());
  EXPECT_EQ(0u, iter_replanned->key());
  ASSERT_NE(nullptr, iter_replanned->data());
  EXPECT_FLOAT_EQ(9.0F, static_cast<const float *>(iter_replanned->data())[0]);
  iter_replanned->next();
  EXPECT_FALSE(iter_replanned->is_valid());
  EXPECT_EQ(0, iter_replanned->status());
  EXPECT_EQ(0, replanned.status());
  iter_replanned.reset();

  // Explicit close/reopen of the source session invalidates the open session
  // token and must permanently fail both active and new iterators with NoReady.
  {
    zvec::core::IndexHolder::Iterator::Pointer active_iter;
    ASSERT_EQ(0, replanned.create_sequential_iterator(&active_iter));
    ASSERT_NE(nullptr, active_iter);
    ASSERT_TRUE(active_iter->is_valid());

    session->store(false, std::memory_order_release);
    ctx.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
    EXPECT_EQ(nullptr, active_iter->data());
    EXPECT_EQ(zvec::core::IndexError_NoReady, active_iter->status());
    EXPECT_EQ(zvec::core::IndexError_NoReady, replanned.status());
    active_iter.reset();

    zvec::core::IndexHolder::Iterator::Pointer after_close;
    EXPECT_EQ(zvec::core::IndexError_NoReady,
              replanned.create_sequential_iterator(&after_close));
    EXPECT_EQ(nullptr, after_close);
  }

  // Session invalidation (e.g. reopen) also reports NoReady.
  zvec::core::MergedProviderIndexHolder session_holder(
      qmeta, {source}, {}, /*prefer_ordinal_reads=*/false);
  session->store(false, std::memory_order_release);
  EXPECT_EQ(zvec::core::IndexError_NoReady,
            session_holder.init(zvec::core::IndexFilter()));
  EXPECT_EQ(zvec::core::IndexError_NoReady, session_holder.status());
}

TEST(IndexInterface, CrossIndexColumnMajorExportBudgetPolicyMatrix) {
  auto &actual_pool = zvec::ailego::MemoryLimitPool::get_instance();
  auto &budget = zvec::ailego::PoolPayloadBudget::get_instance();
  const size_t prev_cap = actual_pool.capacity();
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("zvec_cross_index_col_budget_matrix_" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::filesystem::create_directories(dir);
  struct CleanupGuard {
    std::filesystem::path path;
    size_t prev_cap;
    ~CleanupGuard() {
      zvec::ailego::MemoryLimitPool::get_instance().init(prev_cap);
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  } cleanup_guard{dir, prev_cap};

  // 40 vectors: one full 32-row column-major batch plus an 8-row tail.
  // dim=1024 fp32 -> element_size=4 KiB, block_size=128 KiB, 2*block_size=256 KiB.
  constexpr size_t kCount = 40;
  constexpr uint32_t kDim = 1024;
  constexpr size_t kBatchSize = 32;
  constexpr size_t kElementSize = kDim * sizeof(float);
  constexpr size_t kBlockSize = kBatchSize * kElementSize;
  constexpr uint64_t kFullBatchKey = 17;
  constexpr uint64_t kTailBatchKey = 35;

  zvec::core::IndexMeta meta(zvec::core::IndexMeta::DataType::DT_FP32, kDim);
  meta.set_metric("SquaredEuclidean", 0, zvec::ailego::Params());
  zvec::core::IndexQueryMeta qmeta(zvec::core::IndexMeta::DataType::DT_FP32,
                                   kDim);

  auto make_vector = [](uint64_t key) {
    std::vector<float> v(kDim);
    for (uint32_t d = 0; d < kDim; ++d) {
      v[d] = static_cast<float>(key + 1) + static_cast<float>(d) * 0.001f;
    }
    return v;
  };

  auto check_vector_equal = [&](const std::string &label, uint64_t key,
                                const void *data) {
    ASSERT_NE(nullptr, data) << label << " key=" << key;
    const auto expected = make_vector(key);
    const auto *actual = static_cast<const float *>(data);
    for (uint32_t d = 0; d < kDim; ++d) {
      ASSERT_FLOAT_EQ(expected[d], actual[d])
          << label << " key=" << key << " dim=" << d;
    }
  };

  auto base_holder =
      std::make_shared<zvec::core::MultiPassIndexHolder<zvec::core::IndexMeta::DT_FP32>>(
          kDim);
  for (uint64_t k = 0; k < kCount; ++k) {
    auto v = make_vector(k);
    zvec::ailego::NumericalVector<float> nv(kDim);
    std::memcpy(nv.data(), v.data(), kElementSize);
    ASSERT_TRUE(base_holder->emplace(k, std::move(nv)));
  }

  ASSERT_EQ(0, budget.init(64UL << 20));

  auto verify_exported_column_flat = [&](const std::string &label,
                                         const std::string &path) {
    auto storage = zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_NE(nullptr, storage) << label;
    ASSERT_EQ(0, storage->init(zvec::ailego::Params())) << label;
    ASSERT_EQ(0, storage->open(path, false)) << label;
    auto searcher = zvec::core::IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_NE(nullptr, searcher) << label;
    ASSERT_EQ(0, searcher->init(zvec::ailego::Params())) << label;
    ASSERT_EQ(0, searcher->load(storage, nullptr)) << label;
    EXPECT_EQ(zvec::core::IndexMeta::MO_COLUMN, searcher->meta().major_order())
        << label;
    auto provider = searcher->create_provider();
    ASSERT_NE(nullptr, provider) << label;
    EXPECT_EQ(kCount, provider->count()) << label;
    check_vector_equal(label + "/full_batch", kFullBatchKey,
                       searcher->get_vector(kFullBatchKey));
    check_vector_equal(label + "/tail_batch", kTailBatchKey,
                       searcher->get_vector(kTailBatchKey));
    ASSERT_EQ(0, searcher->unload()) << label;
    ASSERT_EQ(0, storage->close()) << label;
  };

  auto dump_flat = [&](const zvec::core::IndexHolder::Pointer &input,
                       const std::string &out_path,
                       bool column_major) -> int {
    auto builder = zvec::core::IndexFactory::CreateBuilder("FlatBuilder");
    if (!builder) return zvec::core::IndexError_Runtime;
    zvec::ailego::Params params;
    params.set("proxima.flat.column_major_order", column_major);
    int ret = builder->init(meta, params);
    if (ret != 0) return ret;
    ret = builder->build(input);
    if (ret != 0) return ret;
    auto dumper = zvec::core::IndexFactory::CreateDumper("FileDumper");
    if (!dumper) return zvec::core::IndexError_Runtime;
    ret = dumper->init(zvec::ailego::Params());
    if (ret != 0) return ret;
    ret = dumper->create(out_path);
    if (ret != 0) return ret;
    ret = builder->dump(dumper);
    if (ret == 0) {
      ret = dumper->close();
    } else {
      dumper->close();
    }
    return ret;
  };

  auto dump_column_flat = [&](const zvec::core::IndexHolder::Pointer &input,
                              const std::string &out_path) -> int {
    return dump_flat(input, out_path, /*column_major=*/true);
  };

  auto drain_evictable_pages = [&]() {
    auto &queue = zvec::ailego::BlockEvictionQueue::get_instance();
    for (int pass = 0; pass < 8; ++pass) {
      const size_t reclaimed =
          queue.reclaim_for_allocation(actual_pool.capacity());
      if (reclaimed == 0 && pass > 0) break;
    }
  };

  auto verify_unbudgeted_zero_budget =
      [&](const std::string &label,
          const zvec::core::IndexHolder::Pointer &input,
          const std::string &out_path) {
        EXPECT_FALSE(zvec::core::ShouldBudgetWorkspace(input.get())) << label;
        drain_evictable_pages();
        zvec::ailego::MemoryReservation hold;
        hold.add(actual_pool.available());
        ASSERT_EQ(0u, actual_pool.available()) << label;
        ASSERT_EQ(0, dump_column_flat(input, out_path)) << label;
        hold = zvec::ailego::MemoryReservation();
        verify_exported_column_flat(label, out_path);
      };

  auto verify_budgeted_workspace_oom_then_retry =
      [&](const std::string &label,
          const zvec::core::IndexHolder::Pointer &input,
          const std::string &oom_path, const std::string &ok_path) {
        EXPECT_TRUE(zvec::core::ShouldBudgetWorkspace(input.get())) << label;
        // Leave strictly less than 2 * kBlockSize (256 KiB) so the transpose
        // workspace (block1 + block2) cannot fit, while leaving ample headroom
        // (224 KiB) for the source provider's iterator and full 40-row read.
        constexpr size_t kTightHeadroom = 2 * kBlockSize - (32UL << 10);
        drain_evictable_pages();
        const size_t avail = actual_pool.available();
        ASSERT_GT(avail, kTightHeadroom) << label;
        zvec::ailego::MemoryReservation hold;
        hold.add(avail - kTightHeadroom);
        ASSERT_EQ(kTightHeadroom, actual_pool.available()) << label;

        // Proof step 1: Under this exact budget, the source iterator itself
        // can be created and read all 40 rows without hitting NoMemory.
        {
          auto iter = input->create_iterator();
          ASSERT_NE(nullptr, iter) << label;
          size_t seen = 0;
          bool saw_full = false;
          bool saw_tail = false;
          for (; iter->is_valid(); iter->next()) {
            ASSERT_EQ(0, iter->status()) << label << " row=" << seen;
            const uint64_t k = iter->key();
            ASSERT_EQ(0, iter->status()) << label << " row=" << seen;
            const void *data = iter->data();
            ASSERT_EQ(0, iter->status()) << label << " row=" << seen;
            ASSERT_NE(nullptr, data) << label << " row=" << seen;
            if (k == kFullBatchKey) {
              check_vector_equal(label + "/src_iter_full", k, data);
              saw_full = true;
            } else if (k == kTailBatchKey) {
              check_vector_equal(label + "/src_iter_tail", k, data);
              saw_tail = true;
            }
            ++seen;
          }
          ASSERT_EQ(0, iter->status()) << label;
          ASSERT_EQ(kCount, seen) << label;
          EXPECT_TRUE(saw_full) << label;
          EXPECT_TRUE(saw_tail) << label;
        }

        // Proof step 2: Under the exact same held budget, FlatBuilder::dump
        // fails with NoMemory on its 2 * kBlockSize transpose workspace.
        EXPECT_EQ(zvec::core::IndexError_NoMemory,
                  dump_column_flat(input, oom_path))
            << label;

        // Proof step 3: Releasing the held budget lets retry succeed cleanly.
        hold = zvec::ailego::MemoryReservation();
        ASSERT_EQ(0, dump_column_flat(input, ok_path)) << label;
        verify_exported_column_flat(label, ok_path);
      };

  // --- 1. FlatSearcherProvider (mmap vs BufferReadStorage) ---
  {
    const std::string flat_path = (dir / "src_flat.idx").string();
    ASSERT_EQ(0, dump_flat(base_holder, flat_path, /*column_major=*/false));

    auto mmap_stg =
        zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_stg->open(flat_path, false));
    auto mmap_searcher = zvec::core::IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, mmap_searcher->init(zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_searcher->load(mmap_stg, nullptr));
    auto mmap_provider = mmap_searcher->create_provider();
    ASSERT_NE(nullptr, mmap_provider);
    EXPECT_EQ(nullptr,
              dynamic_cast<zvec::core::StableVectorHolder *>(mmap_provider.get()));
    verify_unbudgeted_zero_budget("FlatSearcherProvider/mmap", mmap_provider,
                                  (dir / "out_flat_searcher_mmap.idx").string());
    ASSERT_EQ(0, mmap_searcher->unload());
    ASSERT_EQ(0, mmap_stg->close());

    auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_stg->open(flat_path, false));
    auto bp_searcher = zvec::core::IndexFactory::CreateSearcher("FlatSearcher");
    ASSERT_EQ(0, bp_searcher->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_searcher->load(bp_stg, nullptr));
    auto bp_provider = bp_searcher->create_provider();
    ASSERT_NE(nullptr, bp_provider);
    verify_budgeted_workspace_oom_then_retry(
        "FlatSearcherProvider/bp", bp_provider,
        (dir / "out_flat_searcher_bp_oom.idx").string(),
        (dir / "out_flat_searcher_bp_ok.idx").string());
    ASSERT_EQ(0, bp_searcher->unload());
    ASSERT_EQ(0, bp_stg->close());
  }

  // --- 2. FlatStreamerProvider (MMapFileStorage vs BufferStorage) ---
  {
    const std::string flat_stream_path = (dir / "src_flat_stream.idx").string();
    {
      auto stg = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_EQ(0, stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, stg->open(flat_stream_path, true));
      auto streamer = zvec::core::IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_EQ(0, streamer->init(meta, zvec::ailego::Params()));
      ASSERT_EQ(0, streamer->open(stg));
      auto ctx = streamer->create_context();
      for (uint64_t k = 0; k < kCount; ++k) {
        auto v = make_vector(k);
        ASSERT_EQ(0, streamer->add_impl(k, v.data(), qmeta, ctx));
      }
      ASSERT_EQ(0, streamer->flush(0));
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, stg->close());
    }

    auto mmap_stg =
        zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_stg->open(flat_stream_path, false));
    auto mmap_streamer = zvec::core::IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, mmap_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_streamer->open(mmap_stg));
    auto mmap_provider = mmap_streamer->create_provider();
    ASSERT_NE(nullptr, mmap_provider);
    verify_unbudgeted_zero_budget("FlatStreamerProvider/mmap", mmap_provider,
                                  (dir / "out_flat_streamer_mmap.idx").string());
    ASSERT_EQ(0, mmap_streamer->close());
    ASSERT_EQ(0, mmap_stg->close());

    auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_stg->open(flat_stream_path, false));
    auto bp_streamer = zvec::core::IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, bp_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, bp_streamer->open(bp_stg));
    auto bp_provider = bp_streamer->create_provider();
    ASSERT_NE(nullptr, bp_provider);
    verify_budgeted_workspace_oom_then_retry(
        "FlatStreamerProvider/bp", bp_provider,
        (dir / "out_flat_streamer_bp_oom.idx").string(),
        (dir / "out_flat_streamer_bp_ok.idx").string());
    ASSERT_EQ(0, bp_streamer->close());
    ASSERT_EQ(0, bp_stg->close());
  }

  // --- 3. HnswIndexProvider + PrefixIndexHolder + OwnedVectorHolder ---
  {
    const std::string hnsw_path = (dir / "src_hnsw.idx").string();
    {
      auto stg = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_EQ(0, stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, stg->open(hnsw_path, true));
      auto streamer = zvec::core::IndexFactory::CreateStreamer("HnswStreamer");
      ASSERT_EQ(0, streamer->init(meta, zvec::ailego::Params()));
      ASSERT_EQ(0, streamer->open(stg));
      auto ctx = streamer->create_context();
      for (uint64_t k = 0; k < kCount; ++k) {
        auto v = make_vector(k);
        ASSERT_EQ(0, streamer->add_impl(k, v.data(), qmeta, ctx));
      }
      ASSERT_EQ(0, streamer->flush(0));
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, stg->close());
    }

    auto mmap_stg =
        zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_stg->open(hnsw_path, false));
    auto mmap_streamer = zvec::core::IndexFactory::CreateStreamer("HnswStreamer");
    ASSERT_EQ(0, mmap_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_streamer->open(mmap_stg));
    auto mmap_provider = mmap_streamer->create_provider();
    ASSERT_NE(nullptr, mmap_provider);
    auto *mmap_stable =
        dynamic_cast<const zvec::core::StableVectorHolder *>(mmap_provider.get());
    ASSERT_NE(nullptr, mmap_stable);
    EXPECT_FALSE(mmap_stable->budget_borrowed_tables());
    verify_unbudgeted_zero_budget("HnswIndexProvider/mmap", mmap_provider,
                                  (dir / "out_hnsw_mmap.idx").string());

    // PrefixIndexHolder forwards mmap policy.
    auto mmap_prefix =
        std::make_shared<zvec::core::PrefixIndexHolder>(mmap_provider, kCount, meta);
    EXPECT_FALSE(mmap_prefix->budget_borrowed_tables());
    verify_unbudgeted_zero_budget("PrefixIndexHolder/mmap", mmap_prefix,
                                  (dir / "out_prefix_mmap.idx").string());

    // OwnedVectorHolder explicit policies (plain heap vs explicit budgeted).
    zvec::core::OwnedVectorHolder::Pointer owned_heap;
    ASSERT_EQ(0, zvec::core::OwnedVectorHolder::CopyFrom(mmap_provider,
                                                         &owned_heap, false));
    EXPECT_FALSE(owned_heap->budget_borrowed_tables());
    verify_unbudgeted_zero_budget("OwnedVectorHolder/unbudgeted", owned_heap,
                                  (dir / "out_owned_unbudgeted.idx").string());

    zvec::core::OwnedVectorHolder::Pointer owned_budgeted;
    ASSERT_EQ(0, zvec::core::OwnedVectorHolder::CopyFrom(mmap_provider,
                                                         &owned_budgeted, true));
    EXPECT_TRUE(owned_budgeted->budget_borrowed_tables());
    verify_budgeted_workspace_oom_then_retry(
        "OwnedVectorHolder/budgeted", owned_budgeted,
        (dir / "out_owned_budgeted_oom.idx").string(),
        (dir / "out_owned_budgeted_ok.idx").string());

    ASSERT_EQ(0, mmap_streamer->close());
    ASSERT_EQ(0, mmap_stg->close());

    auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_stg->open(hnsw_path, false));
    auto bp_streamer = zvec::core::IndexFactory::CreateStreamer("HnswStreamer");
    ASSERT_EQ(0, bp_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, bp_streamer->open(bp_stg));
    auto bp_provider = bp_streamer->create_provider();
    ASSERT_NE(nullptr, bp_provider);
    auto *bp_stable =
        dynamic_cast<const zvec::core::StableVectorHolder *>(bp_provider.get());
    ASSERT_NE(nullptr, bp_stable);
    EXPECT_TRUE(bp_stable->budget_borrowed_tables());
    verify_budgeted_workspace_oom_then_retry(
        "HnswIndexProvider/bp", bp_provider,
        (dir / "out_hnsw_bp_oom.idx").string(),
        (dir / "out_hnsw_bp_ok.idx").string());

    // PrefixIndexHolder forwards BufferPool policy.
    auto bp_prefix =
        std::make_shared<zvec::core::PrefixIndexHolder>(bp_provider, kCount, meta);
    EXPECT_TRUE(bp_prefix->budget_borrowed_tables());
    verify_budgeted_workspace_oom_then_retry(
        "PrefixIndexHolder/bp", bp_prefix,
        (dir / "out_prefix_bp_oom.idx").string(),
        (dir / "out_prefix_bp_ok.idx").string());

    ASSERT_EQ(0, bp_streamer->close());
    ASSERT_EQ(0, bp_stg->close());
  }

  // --- 4. IVFIndexProvider (IVFSearcher & IVFStreamer, mmap vs BufferPool) ---
  {
    const std::string ivf_path = (dir / "src_ivf.idx").string();
    {
      auto builder = zvec::core::IndexFactory::CreateBuilder("IVFBuilder");
      ASSERT_NE(nullptr, builder);
      zvec::ailego::Params params;
      params.set("proxima.ivf.builder.centroid_count", "4");
      params.set("proxima.ivf.builder.thread_count", 1u);
      ASSERT_EQ(0, builder->init(meta, params));
      ASSERT_EQ(0, builder->train(base_holder));
      ASSERT_EQ(0, builder->build(base_holder));
      auto dumper = zvec::core::IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, dumper->init(zvec::ailego::Params()));
      ASSERT_EQ(0, dumper->create(ivf_path));
      ASSERT_EQ(0, builder->dump(dumper));
      ASSERT_EQ(0, dumper->close());
    }

    // IVFSearcher mmap vs BufferReadStorage
    {
      auto mmap_stg =
          zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, mmap_stg->open(ivf_path, false));
      auto searcher = zvec::core::IndexFactory::CreateSearcher("IVFSearcher");
      ASSERT_EQ(0, searcher->init(zvec::ailego::Params()));
      ASSERT_EQ(0, searcher->load(mmap_stg, nullptr));
      auto provider = searcher->create_provider();
      ASSERT_NE(nullptr, provider);
      verify_unbudgeted_zero_budget("IVFSearcher/mmap", provider,
                                    (dir / "out_ivf_searcher_mmap.idx").string());
      ASSERT_EQ(0, searcher->unload());
      ASSERT_EQ(0, mmap_stg->close());

      auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
      ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, bp_stg->open(ivf_path, false));
      auto bp_searcher = zvec::core::IndexFactory::CreateSearcher("IVFSearcher");
      ASSERT_EQ(0, bp_searcher->init(zvec::ailego::Params()));
      ASSERT_EQ(0, bp_searcher->load(bp_stg, nullptr));
      auto bp_provider = bp_searcher->create_provider();
      ASSERT_NE(nullptr, bp_provider);
      verify_budgeted_workspace_oom_then_retry(
          "IVFSearcher/bp", bp_provider,
          (dir / "out_ivf_searcher_bp_oom.idx").string(),
          (dir / "out_ivf_searcher_bp_ok.idx").string());
      ASSERT_EQ(0, bp_searcher->unload());
      ASSERT_EQ(0, bp_stg->close());
    }

    // IVFStreamer mmap vs BufferReadStorage
    {
      auto mmap_stg =
          zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
      ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, mmap_stg->open(ivf_path, false));
      auto streamer = zvec::core::IndexFactory::CreateStreamer("IVFStreamer");
      ASSERT_EQ(0, streamer->init(meta, zvec::ailego::Params()));
      ASSERT_EQ(0, streamer->open(mmap_stg));
      auto provider = streamer->create_provider();
      ASSERT_NE(nullptr, provider);
      verify_unbudgeted_zero_budget("IVFStreamer/mmap", provider,
                                    (dir / "out_ivf_streamer_mmap.idx").string());
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, mmap_stg->close());

      auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
      ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, bp_stg->open(ivf_path, false));
      auto bp_streamer = zvec::core::IndexFactory::CreateStreamer("IVFStreamer");
      ASSERT_EQ(0, bp_streamer->init(meta, zvec::ailego::Params()));
      ASSERT_EQ(0, bp_streamer->open(bp_stg));
      auto bp_provider = bp_streamer->create_provider();
      ASSERT_NE(nullptr, bp_provider);
      verify_budgeted_workspace_oom_then_retry(
          "IVFStreamer/bp", bp_provider,
          (dir / "out_ivf_streamer_bp_oom.idx").string(),
          (dir / "out_ivf_streamer_bp_ok.idx").string());
      ASSERT_EQ(0, bp_streamer->close());
      ASSERT_EQ(0, bp_stg->close());
    }
  }

#if DISKANN_SUPPORTED
  // --- 5. DiskAnnIndexProvider (FileReadStorage vs BufferReadStorage) ---
  {
    const std::string diskann_path = (dir / "src_diskann.idx").string();
    {
      auto builder = zvec::core::IndexFactory::CreateBuilder("DiskAnnBuilder");
      ASSERT_NE(nullptr, builder);
      zvec::ailego::Params params;
      params.set("zvec.diskann.builder.threads", 1u);
      params.set("zvec.diskann.builder.pq_chunk_num", 16u);
      ASSERT_EQ(0, builder->init(meta, params));
      ASSERT_EQ(0, builder->train(base_holder));
      ASSERT_EQ(0, builder->build(base_holder));
      auto dumper = zvec::core::IndexFactory::CreateDumper("FileDumper");
      ASSERT_EQ(0, dumper->init(zvec::ailego::Params()));
      ASSERT_EQ(0, dumper->create(diskann_path));
      ASSERT_EQ(0, builder->dump(dumper));
      ASSERT_EQ(0, dumper->close());
    }

    auto file_stg = zvec::core::IndexFactory::CreateStorage("FileReadStorage");
    ASSERT_EQ(0, file_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, file_stg->open(diskann_path, false));
    auto file_streamer =
        zvec::core::IndexFactory::CreateStreamer("DiskAnnStreamer");
    ASSERT_EQ(0, file_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, file_streamer->open(file_stg));
    auto file_provider = file_streamer->create_provider();
    ASSERT_NE(nullptr, file_provider);
    verify_unbudgeted_zero_budget("DiskAnnIndexProvider/file", file_provider,
                                  (dir / "out_diskann_file.idx").string());
    ASSERT_EQ(0, file_streamer->close());
    ASSERT_EQ(0, file_stg->close());

    auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_stg->open(diskann_path, false));
    auto bp_streamer =
        zvec::core::IndexFactory::CreateStreamer("DiskAnnStreamer");
    ASSERT_EQ(0, bp_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, bp_streamer->open(bp_stg));
    auto bp_provider = bp_streamer->create_provider();
    ASSERT_NE(nullptr, bp_provider);
    verify_budgeted_workspace_oom_then_retry(
        "DiskAnnIndexProvider/bp", bp_provider,
        (dir / "out_diskann_bp_oom.idx").string(),
        (dir / "out_diskann_bp_ok.idx").string());
    ASSERT_EQ(0, bp_streamer->close());
    ASSERT_EQ(0, bp_stg->close());
  }
#endif

  // --- 6. VamanaIndexProvider (MMapFileReadStorage vs BufferReadStorage) ---
  {
    const std::string vamana_path = (dir / "src_vamana.idx").string();
    {
      auto stg = zvec::core::IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_EQ(0, stg->init(zvec::ailego::Params()));
      ASSERT_EQ(0, stg->open(vamana_path, true));
      auto streamer = zvec::core::IndexFactory::CreateStreamer("VamanaStreamer");
      ASSERT_EQ(0, streamer->init(meta, zvec::ailego::Params()));
      ASSERT_EQ(0, streamer->open(stg));
      auto ctx = streamer->create_context();
      for (uint64_t k = 0; k < kCount; ++k) {
        auto v = make_vector(k);
        ASSERT_EQ(0, streamer->add_impl(k, v.data(), qmeta, ctx));
      }
      ASSERT_EQ(0, streamer->flush(0));
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, stg->close());
    }

    auto mmap_stg =
        zvec::core::IndexFactory::CreateStorage("MMapFileReadStorage");
    ASSERT_EQ(0, mmap_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_stg->open(vamana_path, false));
    auto mmap_streamer =
        zvec::core::IndexFactory::CreateStreamer("VamanaStreamer");
    ASSERT_EQ(0, mmap_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, mmap_streamer->open(mmap_stg));
    auto mmap_provider = mmap_streamer->create_provider();
    ASSERT_NE(nullptr, mmap_provider);
    verify_unbudgeted_zero_budget("VamanaIndexProvider/mmap", mmap_provider,
                                  (dir / "out_vamana_mmap.idx").string());
    ASSERT_EQ(0, mmap_streamer->close());
    ASSERT_EQ(0, mmap_stg->close());

    auto bp_stg = zvec::core::IndexFactory::CreateStorage("BufferReadStorage");
    ASSERT_EQ(0, bp_stg->init(zvec::ailego::Params()));
    ASSERT_EQ(0, bp_stg->open(vamana_path, false));
    auto bp_streamer =
        zvec::core::IndexFactory::CreateStreamer("VamanaStreamer");
    ASSERT_EQ(0, bp_streamer->init(meta, zvec::ailego::Params()));
    ASSERT_EQ(0, bp_streamer->open(bp_stg));
    auto bp_provider = bp_streamer->create_provider();
    ASSERT_NE(nullptr, bp_provider);
    verify_budgeted_workspace_oom_then_retry(
        "VamanaIndexProvider/bp", bp_provider,
        (dir / "out_vamana_bp_oom.idx").string(),
        (dir / "out_vamana_bp_ok.idx").string());
    ASSERT_EQ(0, bp_streamer->close());
    ASSERT_EQ(0, bp_stg->close());
  }
}
