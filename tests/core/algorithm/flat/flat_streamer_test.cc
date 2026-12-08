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

#include "algorithm/flat/flat_streamer.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <ailego/utility/math_helper.h>
#include <ailego/utility/memory_helper.h>
#include <gtest/gtest.h>
#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/encoding/json/mod_json.h>
#include <zvec/core/framework/index_framework.h>
#include <zvec/core/framework/index_streamer.h>
#include "ailego/pattern/scope_guard.h"
#include "algorithm/flat/flat_streamer_context.h"
#include "algorithm/flat/flat_utility.h"
#include "tests/test_util.h"
#include "../../../ailego/buffer/pool_payload_budget.h"

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-result"
#endif

using namespace zvec::core;
using namespace zvec::ailego;
using namespace std;

constexpr size_t static dim = 16;

namespace zvec {
namespace {

// Exercise the generic Flat contract with multi-byte query preprocessing and
// with a metric that supplies only a pair-distance function.
template <bool HasBatch>
class FlatQueryCopyTestMetric : public IndexMetric {
 public:
  int init(const IndexMeta &meta, const Params &params) override {
    metric_ = IndexFactory::CreateMetric("SquaredEuclidean");
    return metric_->init(meta, params);
  }
  int cleanup() override {
    return metric_->cleanup();
  }
  bool is_matched(const IndexMeta &meta) const override {
    return metric_->is_matched(meta);
  }
  bool is_matched(const IndexMeta &meta,
                  const IndexQueryMeta &query_meta) const override {
    return metric_->is_matched(meta, query_meta);
  }
  MatrixDistance distance() const override {
    return metric_->distance();
  }
  MatrixDistance distance_matrix(size_t m, size_t n) const override {
    return metric_->distance_matrix(m, n);
  }
  const Params &params() const override {
    return metric_->params();
  }
  Pointer query_metric() const override {
    return nullptr;
  }
  MatrixBatchDistance batch_distance() const override {
    if constexpr (!HasBatch) return nullptr;
    return [](const void **rows, const void *query, size_t count,
              size_t dimension, float *distances, const void **) {
      const auto *prepared_query = static_cast<const float *>(query);
      for (size_t i = 0; i < count; ++i) {
        EXPECT_EQ(
            0U, reinterpret_cast<uintptr_t>(rows[i]) % AILEGO_CACHE_LINE_SIZE);
        const auto *row = static_cast<const float *>(rows[i]);
        double sum = 0;
        for (size_t d = 0; d < dimension; ++d) {
          const double delta = row[d] - prepared_query[d] * 0.5;
          sum += delta * delta;
        }
        distances[i] = static_cast<float>(sum);
      }
    };
  }
  DistanceBatchQueryPreprocessFunc get_query_preprocess_func() const override {
    return [](void *query, size_t dimension) {
      auto *values = static_cast<float *>(query);
      for (size_t d = 0; d < dimension; ++d) values[d] *= 2.0f;
    };
  }

 private:
  Pointer metric_;
};

INDEX_FACTORY_REGISTER_METRIC_ALIAS(FlatPreprocessedQueryTest,
                                    FlatQueryCopyTestMetric<true>);
INDEX_FACTORY_REGISTER_METRIC_ALIAS(FlatScalarOnlyTest,
                                    FlatQueryCopyTestMetric<false>);

}  // namespace
}  // namespace zvec

std::string EncodeUniformUint8Record(size_t dimension, uint32_t seed) {
  std::string record(dimension + sizeof(uint32_t), '\0');
  uint32_t sum_squared = 0;
  for (size_t d = 0; d < dimension; ++d) {
    const uint8_t code =
        static_cast<uint8_t>((seed * 73U + d * 29U + d * seed * 3U) & 0xffU);
    record[d] = static_cast<char>(static_cast<int>(code) - 128);
    sum_squared += static_cast<uint32_t>(code) * code;
  }
  std::memcpy(record.data() + dimension, &sum_squared, sizeof(sum_squared));
  return record;
}

class FlatStreamerTest : public testing::Test {
 protected:
  void SetUp() override;
  void TearDown() override;
  void hybrid_scale(std::vector<float> &dense_value,
                    std::vector<float> &sparse_value, float alpha_scale);

  static std::string dir_;
  static std::shared_ptr<IndexMeta> index_meta_ptr_;
};

std::string FlatStreamerTest::dir_("flat_streamer_test_dir/");
std::shared_ptr<IndexMeta> FlatStreamerTest::index_meta_ptr_;

void FlatStreamerTest::SetUp() {
  index_meta_ptr_.reset(new (std::nothrow)
                            IndexMeta(IndexMeta::DataType::DT_FP32, dim));
  index_meta_ptr_->set_metric("SquaredEuclidean", 0, Params());

  zvec::test_util::RemoveTestPath(dir_);
}

void FlatStreamerTest::TearDown() {
  zvec::test_util::RemoveTestPath(dir_);
}

TEST_F(FlatStreamerTest, TestAddVector) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/AddVector", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto ctx = streamer->create_context();
  auto provider = streamer->create_provider();
  ASSERT_TRUE(!!ctx);

  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < 1000UL; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
    const float *data = (float *)provider->get_vector(i);
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], i);
    }
  }

  std::vector<uint64_t> keys{3, 127, 999};
  std::vector<IndexStorage::MemoryBlock> blocks;
  ASSERT_EQ(0, provider->get_vectors(
                   keys.data(), static_cast<uint32_t>(keys.size()), blocks));
  ASSERT_EQ(keys.size(), blocks.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    const float *data = static_cast<const float *>(blocks[i].data());
    ASSERT_NE(nullptr, data);
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(data[j], keys[i]);
    }
  }

  streamer->flush(0UL);
  streamer.reset();
}

// The entity creates its own metric during open(). Its distance callbacks
// must remain valid after open() returns, including after a storage reopen.
TEST_F(FlatStreamerTest, MipsDistanceCallbacksSurviveOpen) {
  constexpr uint32_t kDimension = 20;
  constexpr uint32_t kCount = 20;
  for (auto type : {IndexMeta::DT_FP32, IndexMeta::DT_FP16}) {
    for (bool contiguous : {false, true}) {
      SCOPED_TRACE(type);
      SCOPED_TRACE(contiguous);
      IndexMeta meta(type, kDimension);
      meta.set_metric("MipsSquaredEuclidean", 0, Params());
      Params params;
      params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, contiguous);
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_TRUE(streamer);
      ASSERT_EQ(0, streamer->init(meta, params));
      auto storage = IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_TRUE(storage);
      ASSERT_EQ(0, storage->init(Params()));
      const std::string path = dir_ + "mips_callbacks_" + std::to_string(type) +
                               "_" + std::to_string(contiguous);
      ASSERT_EQ(0, storage->open(path, true));
      ASSERT_EQ(0, streamer->open(storage));
      auto context = streamer->create_context();
      const IndexQueryMeta qmeta(type, kDimension);
      for (uint32_t id = 0; id < kCount; ++id) {
        std::vector<float> fp32(kDimension, float(id + 1));
        std::vector<uint16_t> fp16(kDimension,
                                   FloatHelper::ToFP16(float(id + 1)));
        const void *data = type == IndexMeta::DT_FP32
                               ? static_cast<const void *>(fp32.data())
                               : static_cast<const void *>(fp16.data());
        ASSERT_EQ(0, streamer->add_with_id_impl(id, data, qmeta, context));
      }
      const std::vector<float> query_fp32(kDimension, 1.0f);
      const std::vector<uint16_t> query_fp16(kDimension,
                                             FloatHelper::ToFP16(1.0f));
      const void *query = type == IndexMeta::DT_FP32
                              ? static_cast<const void *>(query_fp32.data())
                              : static_cast<const void *>(query_fp16.data());
      std::vector<std::vector<uint64_t>> keys(1);
      for (uint32_t id = kCount; id > 0; --id) keys[0].push_back(id - 1);
      for (bool reopen : {false, true}) {
        SCOPED_TRACE(reopen);
        if (reopen) {
          ASSERT_EQ(0, streamer->flush(0));
          ASSERT_EQ(0, streamer->close());
          ASSERT_EQ(0, streamer->open(storage));
          context = streamer->create_context();
        }
        context->set_topk(kCount);
        ASSERT_EQ(0, streamer->search_impl(query, qmeta, 1, context));
        ASSERT_EQ(kCount, context->result().size());
        ASSERT_EQ(
            0, streamer->search_bf_by_p_keys_impl(query, keys, qmeta, context));
        ASSERT_EQ(kCount, context->result().size());
        for (uint32_t id = 0; id < kCount; ++id) {
          EXPECT_EQ(id, context->result()[id].key());
          EXPECT_NEAR(2.0f - 2.0f / float(id + 1),
                      context->result()[id].score(), 1e-6f);
        }
      }
      ASSERT_EQ(0, streamer->close());
    }
  }
}

TEST_F(FlatStreamerTest,
       CandidateResultTransfersHeapBufferWithoutChangingOrder) {
  IndexMeta meta(IndexMeta::DT_FP32, 4);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer);
  ASSERT_EQ(0, streamer->init(meta, Params()));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_TRUE(storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(dir_ + "candidate_result_buffer.index", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  auto *flat = dynamic_cast<FlatStreamerContext<32> *>(context.get());
  ASSERT_NE(nullptr, flat);
  for (uint32_t topk : {0U, 1U, 3U, 4U}) {
    for (float threshold : {1.0f, 100.0f}) {
      SCOPED_TRACE(topk);
      SCOPED_TRACE(threshold);
      flat->set_topk(topk);
      flat->set_threshold(threshold);
      auto fill_heap = [&]() {
        flat->reset_results(1);
        auto *heap = flat->result_heap();
        heap->emplace(100, 3.0f);
        heap->emplace(103, 1.0f);
        heap->emplace(101, 1.0f);
        heap->emplace(102, 2.0f);
      };
      fill_heap();
      ASSERT_EQ(0, flat->topk_to_result(0));
      const auto expected = flat->result();
      fill_heap();
      const auto *buffer = flat->result_heap()->container().data();
      ASSERT_EQ(0, flat->take_topk_result(0));
      EXPECT_EQ(buffer, flat->result().data());
      EXPECT_TRUE(flat->result_heap()->empty());
      ASSERT_EQ(expected.size(), flat->result().size());
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].key(), flat->result()[i].key());
        EXPECT_FLOAT_EQ(expected[i].score(), flat->result()[i].score());
        EXPECT_EQ(expected[i].index(), flat->result()[i].index());
        EXPECT_EQ(nullptr, flat->result()[i].vector());
      }
    }
  }
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, CandidateSearchKeepsMetricBatchAndReusesScratch) {
  constexpr uint32_t kCount = 65;
  const std::pair<IndexMeta::DataType, std::string> cases[] = {
      {IndexMeta::DT_FP16, "SquaredEuclidean"},
      {IndexMeta::DT_UINT8, "SquaredEuclidean"},
      {IndexMeta::DT_FP32, "SquaredEuclidean"},
      {IndexMeta::DT_INT8, "SquaredEuclidean"},
      {IndexMeta::DT_INT8, "UniformUint7"},
      {IndexMeta::DT_FP32, "Euclidean"},
      {IndexMeta::DT_FP32, "InnerProduct"},
      {IndexMeta::DT_FP32, "FlatPreprocessedQueryTest"},
      {IndexMeta::DT_FP32, "FlatScalarOnlyTest"}};
  for (const auto &[type, metric_name] : cases) {
    for (uint32_t dimension : {17U, 128U, 960U}) {
      if (dimension == 17 && metric_name != "FlatPreprocessedQueryTest") {
        continue;
      }
      SCOPED_TRACE(type);
      SCOPED_TRACE(metric_name);
      SCOPED_TRACE(dimension);
      IndexMeta meta(type, dimension);
      Params metric_params;
      if (metric_name == "UniformUint7") {
        metric_params.set("proxima.uniform_uint7.metric.origin_metric_name",
                          std::string("SquaredEuclidean"));
      }
      meta.set_metric(metric_name, 0, metric_params);
      IndexQueryMeta qmeta(type, dimension);
      const std::string path = dir_ + "candidate_" + metric_name + "_" +
                               std::to_string(type) + "_" +
                               std::to_string(dimension);
      Params params;
      params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
      auto storage = IndexFactory::CreateStorage("MMapFileStorage");
      ASSERT_TRUE(storage);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(path, true));
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_TRUE(streamer);
      ASSERT_EQ(0, streamer->init(meta, params));
      ASSERT_EQ(0, streamer->open(storage));
      auto context = streamer->create_context();
      for (uint32_t id = 0; id < kCount; ++id) {
        std::vector<uint16_t> fp16(dimension, FloatHelper::ToFP16(float(id)));
        std::vector<uint8_t> uint8(dimension, static_cast<uint8_t>(id));
        std::vector<float> fp32(dimension, float(id));
        const void *vector = uint8.data();
        if (type == IndexMeta::DT_FP16) vector = fp16.data();
        if (type == IndexMeta::DT_FP32) vector = fp32.data();
        ASSERT_EQ(0, streamer->add_with_id_impl(id, vector, qmeta, context));
      }
      ASSERT_EQ(0, streamer->flush(0));
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, streamer->open(storage));
      auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
      ASSERT_NE(nullptr, flat);
      const auto *entity =
          dynamic_cast<const FlatContiguousStreamerEntity *>(&flat->entity());
      ASSERT_NE(nullptr, entity);
      ASSERT_TRUE(entity->is_contiguous());
      context = streamer->create_context();
      context->set_topk(kCount);
      auto *flat_context =
          dynamic_cast<FlatStreamerContext<32> *>(context.get());
      ASSERT_NE(nullptr, flat_context);
      const bool inner_product = metric_name == "InnerProduct";
      const bool query_copy_test = metric_name == "FlatPreprocessedQueryTest" ||
                                   metric_name == "FlatScalarOnlyTest";
      // Zero bytes also encode zero for the FP16 and integer cases.
      const float query_value =
          inner_product ? 1.0f : (query_copy_test ? 0.25f : 0.0f);
      const std::vector<float> query(dimension, query_value);
      for (bool filtered : {false, true}) {
        SCOPED_TRACE(filtered);
        context->set_filter(
            [filtered](uint64_t key) { return filtered && key == 7; });
        for (uint32_t count : {0,  1,  2,  3,  4,  7,  8,  9,  10, 11, 12, 13,
                               16, 19, 20, 21, 31, 32, 33, 40, 65, 12, 0}) {
          SCOPED_TRACE(count);
          std::vector<std::vector<uint64_t>> keys(1);
          // Descending candidates exercise ordering as well as batch tails.
          for (uint32_t id = count; id > 0; --id) keys[0].push_back(id - 1);
          keys[0].push_back(999);  // Missing keys must not enter the batch.
          ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(query.data(), keys,
                                                          qmeta, 1, context));
          const auto batch_result = context->result();
          ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(query.data(), keys,
                                                          qmeta, context));
          ASSERT_EQ(batch_result.size(), context->result().size());
          for (size_t i = 0; i < batch_result.size(); ++i) {
            EXPECT_EQ(batch_result[i].key(), context->result()[i].key());
            EXPECT_FLOAT_EQ(batch_result[i].score(),
                            context->result()[i].score());
          }
          EXPECT_EQ(std::vector<float>(dimension, query_value), query);
          if (query_copy_test) {
            EXPECT_EQ(qmeta.element_size(),
                      flat_context->search_scratch()->query_buffer.size());
          }
          const size_t valid_count = count - (filtered && count > 7 ? 1 : 0);
          ASSERT_EQ(valid_count, context->result().size());
          if (valid_count) {
            // A 40/65-row refine must reach the kernel as one candidate set,
            // not be split into 32-row storage batches and a final remainder.
            EXPECT_EQ(valid_count,
                      flat_context->search_scratch()->distances.size());
          }
          size_t pos = 0;
          for (uint32_t i = 0; i < count; ++i) {
            const uint32_t id = inner_product ? count - i - 1 : i;
            if (filtered && id == 7) continue;
            EXPECT_EQ(id, context->result()[pos].key());
            float expected = float(dimension * id * id);
            if (metric_name == "Euclidean") expected = std::sqrt(expected);
            if (inner_product) expected = -float(dimension * id);
            if (query_copy_test) {
              const float delta = float(id) - query_value;
              expected = float(dimension) * delta * delta;
            }
            EXPECT_FLOAT_EQ(expected, context->result()[pos].score());
            ++pos;
          }
        }
      }

      // Batched queries must not retain the previous query's heap entries.
      const std::vector<std::vector<uint64_t>> batch_keys{{0, 1}, {3, 4}};
      std::vector<IndexDocumentList> expected_batch;
      for (const auto &key_set : batch_keys) {
        ASSERT_EQ(0,
                  streamer->search_bf_by_p_keys_impl(
                      query.data(), std::vector<std::vector<uint64_t>>{key_set},
                      qmeta, context));
        expected_batch.push_back(context->result());
      }
      std::string batch_query(reinterpret_cast<const char *>(query.data()),
                              qmeta.element_size());
      batch_query += batch_query;
      ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(
                       batch_query.data(), batch_keys, qmeta, 2, context));
      for (size_t q = 0; q < batch_keys.size(); ++q) {
        ASSERT_EQ(expected_batch[q].size(), context->result(q).size());
        for (size_t i = 0; i < expected_batch[q].size(); ++i) {
          EXPECT_EQ(expected_batch[q][i].key(), context->result(q)[i].key());
          EXPECT_FLOAT_EQ(expected_batch[q][i].score(),
                          context->result(q)[i].score());
        }
      }

      // The entity's explicit batch limit remains independent of the
      // streamer's whole-candidate policy; full scans also remain bounded.
      std::vector<uint64_t> keys;
      for (uint64_t id = 0; id < 13; ++id) keys.push_back(id);
      FlatSearchScratch scratch;
      IndexDocumentHeap heap(kCount);
      ASSERT_EQ(0, entity->search_by_p_keys(query.data(), keys, IndexFilter(),
                                            &heap, &scratch, 5));
      EXPECT_EQ(keys.size(), heap.size());
      EXPECT_EQ(3U, scratch.distances.size());
      uint32_t scan_count = 0;
      IndexContext::Stats stats;
      heap.clear();
      ASSERT_EQ(0, entity->search(query.data(), IndexFilter(), &scan_count,
                                  &heap, &stats, &scratch, 32));
      EXPECT_EQ(kCount, scan_count);
      EXPECT_EQ(kCount, heap.size());
      EXPECT_EQ(1U, scratch.distances.size());
      ASSERT_EQ(0, streamer->close());
    }
  }
}

TEST_F(FlatStreamerTest, KeyLookupPreservesStatusAfterReopen) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(64UL * 1024 * 1024);
  for (const char *backend : {"MMapFileStorage", "BufferStorage"}) {
    for (bool use_id_map : {false, true}) {
      SCOPED_TRACE(backend);
      SCOPED_TRACE(use_id_map);
      auto storage = IndexFactory::CreateStorage(backend);
      ASSERT_NE(nullptr, storage);
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(
          0, storage->open(dir_ + backend + std::to_string(use_id_map), true));

      IndexStreamer::Stats stats;
      FlatStreamerEntity entity(stats);
      *entity.mutable_meta() = *index_meta_ptr_;
      entity.set_use_key_info_map(use_id_map);
      entity.set_linear_list_count(1);
      entity.set_block_vector_count(4);
      ASSERT_EQ(0, entity.open(storage, *index_meta_ptr_));
      std::vector<float> vector(dim, 2.0f);
      if (use_id_map) {
        ASSERT_EQ(0, entity.add(42, vector.data(), dim * sizeof(float)));
      } else {
        ASSERT_EQ(0, entity.add_vector_with_id(2, vector.data(),
                                               dim * sizeof(float)));
      }
      ASSERT_EQ(0, entity.flush(0));
      ASSERT_EQ(0, entity.close());
      ASSERT_EQ(0, entity.open(storage, *index_meta_ptr_));

      const uint32_t id = use_id_map ? 0 : 2;
      const uint64_t expected_key = use_id_map ? 42 : 2;
      uint64_t key = kInvalidKey;
      ASSERT_EQ(0, entity.get_key(id, &key));
      EXPECT_EQ(expected_key, key);
      EXPECT_NE(0, entity.get_key(id, nullptr));
      EXPECT_NE(0, entity.get_key(id + 1, &key));
      if (!use_id_map) {
        ASSERT_EQ(0, entity.get_key(0, &key));
        EXPECT_EQ(kInvalidKey, key);
      }
      ASSERT_EQ(0, entity.close());
      ASSERT_EQ(0, storage->close());
    }
  }
}

TEST_F(FlatStreamerTest, ContiguousBuildDistinguishesKeyReadErrorsFromHoles) {
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(dir_ + "key_read_error", true));

  IndexStreamer::Stats stats;
  FlatContiguousStreamerEntity entity(stats);
  *entity.mutable_meta() = *index_meta_ptr_;
  entity.set_use_key_info_map(false);
  entity.set_linear_list_count(1);
  entity.set_block_vector_count(4);
  ASSERT_EQ(0, entity.open(storage, *index_meta_ptr_));
  std::vector<float> vector(dim, 2.0f);
  ASSERT_EQ(0,
            entity.add_vector_with_id(2, vector.data(), dim * sizeof(float)));
  ASSERT_EQ(0, entity.flush(0));
  ASSERT_EQ(0, entity.close());
  ASSERT_EQ(0, entity.open(storage, *index_meta_ptr_));
  uint64_t key = 0;
  ASSERT_EQ(0, entity.get_key(0, &key));
  ASSERT_EQ(kInvalidKey, key);
  ASSERT_EQ(0, entity.build_contiguous_memory());
  ASSERT_TRUE(entity.is_contiguous());

  auto segment =
      storage->get(StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, 1));
  ASSERT_NE(nullptr, segment);
  const size_t original_size = segment->data_size();
  const size_t key_offset = entity.block_vector_count() * dim * sizeof(float);
  // Truncate only the keys: vectors remain readable, while the first key
  // returns either no bytes or a short read. Neither is a legitimate hole.
  for (size_t bytes : {size_t{0}, sizeof(uint64_t) - 1}) {
    SCOPED_TRACE(bytes);
    ASSERT_EQ(key_offset + bytes, segment->resize(key_offset + bytes));
    std::array<float, dim> feature{};
    ASSERT_EQ(sizeof(feature),
              segment->fetch(0, feature.data(), sizeof(feature)));
    EXPECT_NE(0, entity.get_key(0, &key));
    EXPECT_EQ(IndexError_ReadData, entity.build_contiguous_memory());
    EXPECT_FALSE(entity.is_contiguous());
  }
  ASSERT_EQ(original_size, segment->resize(original_size));
  EXPECT_EQ(0, entity.build_contiguous_memory());
  EXPECT_TRUE(entity.is_contiguous());
  ASSERT_EQ(0, entity.close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, TestContiguousCandidateSearchAndInsertFallback) {
  const std::string path = dir_ + "Test/ContiguousEntity";
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);

  {
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(path, true));

    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    for (uint32_t id = 0; id < 64; ++id) {
      NumericalVector<float> vec(dim);
      for (size_t d = 0; d < dim; ++d) {
        vec[d] = static_cast<float>(id);
      }
      ASSERT_EQ(0, streamer->add_with_id_impl(id, vec.data(), qmeta, context));
    }
    ASSERT_EQ(0, streamer->flush(0));
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(path, false));

  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
  ASSERT_NE(nullptr, flat);
  auto *contiguous_entity =
      dynamic_cast<const FlatContiguousStreamerEntity *>(&flat->entity());
  ASSERT_NE(nullptr, contiguous_entity);
  ASSERT_TRUE(contiguous_entity->is_contiguous());

  auto context = streamer->create_context();
  context->set_topk(2);
  NumericalVector<float> query(dim);
  for (size_t d = 0; d < dim; ++d) {
    query[d] = 17.0F;
  }
  ASSERT_EQ(0, streamer->search_bf_impl(query.data(), qmeta, 1, context));
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(17, context->result()[0].key());

  std::vector<std::vector<uint64_t>> keys{{5, 17, 31}};
  ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(query.data(), keys, qmeta, 1,
                                                  context));
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(17, context->result()[0].key());

  IndexStorage::MemoryBlock contiguous_block;
  ASSERT_EQ(0, streamer->get_vector_by_id(17, contiguous_block));
  ASSERT_NE(nullptr, contiguous_block.data());
  EXPECT_FLOAT_EQ(17.0F,
                  static_cast<const float *>(contiguous_block.data())[0]);

  NumericalVector<float> appended(dim);
  for (size_t d = 0; d < dim; ++d) {
    appended[d] = 64.0F;
  }

  std::promise<void> search_started;
  std::promise<void> resume_search;
  auto resume_search_future = resume_search.get_future().share();
  std::atomic_bool search_paused{false};
  context->set_filter([&](uint64_t) {
    if (!search_paused.exchange(true)) {
      search_started.set_value();
      resume_search_future.wait();
    }
    return false;
  });
  auto search_future = std::async(std::launch::async, [&]() {
    return streamer->search_bf_impl(query.data(), qmeta, 1, context);
  });
  search_started.get_future().wait();

  auto add_context = streamer->create_context();
  int add_ret =
      streamer->add_with_id_impl(64, appended.data(), qmeta, add_context);
  resume_search.set_value();
  EXPECT_EQ(0, add_ret);
  ASSERT_EQ(0, search_future.get());
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(17, context->result()[0].key());
  context->reset_filter();

  EXPECT_FALSE(contiguous_entity->is_contiguous());
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, streamer->get_vector_by_id(64, block));
  ASSERT_NE(nullptr, block.data());
  EXPECT_FLOAT_EQ(64.0F, static_cast<const float *>(block.data())[0]);

  ASSERT_EQ(0, streamer->search_bf_impl(appended.data(), qmeta, 1, context));
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(64, context->result()[0].key());

  NumericalVector<float> updated(dim);
  for (size_t d = 0; d < dim; ++d) {
    updated[d] = 80.0F;
  }
  ASSERT_EQ(0, streamer->add_with_id_impl(17, updated.data(), qmeta, context));
  keys = {{17, 64}};
  ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(updated.data(), keys, qmeta,
                                                  1, context));
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(17, context->result()[0].key());

  keys = {{17, 64}};
  ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(appended.data(), keys, qmeta,
                                                  1, context));
  ASSERT_EQ(2, context->result().size());
  EXPECT_EQ(64, context->result()[0].key());

  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, TestContiguousUniformUint8ExtraValues) {
  constexpr size_t kOriginalDimension = 128;
  constexpr size_t kEncodedDimension = kOriginalDimension + sizeof(uint32_t);
  constexpr size_t kCount = 65;
  const std::string path = dir_ + "Test/ContiguousUniformUint8";

  Params metric_params;
  metric_params.set("proxima.uniform_uint8.metric.origin_metric_name",
                    std::string("SquaredEuclidean"));
  IndexMeta meta(IndexMeta::DataType::DT_INT8, kEncodedDimension);
  meta.set_metric("UniformUint8", 0, metric_params);

  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  IndexQueryMeta query_meta(IndexMeta::DataType::DT_INT8, kEncodedDimension);

  {
    auto storage = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(path, true));

    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, streamer);
    ASSERT_EQ(0, streamer->init(meta, params));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    for (uint32_t id = 0; id < kCount; ++id) {
      const auto record = EncodeUniformUint8Record(kOriginalDimension, id);
      ASSERT_EQ(0, streamer->add_with_id_impl(id, record.data(), query_meta,
                                              context));
    }
    ASSERT_EQ(0, streamer->flush(0));
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(path, false));

  params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
  ASSERT_NE(nullptr, flat);
  auto *contiguous_entity =
      dynamic_cast<const FlatContiguousStreamerEntity *>(&flat->entity());
  ASSERT_NE(nullptr, contiguous_entity);
  ASSERT_TRUE(contiguous_entity->is_contiguous());

  constexpr uint32_t kProbe = 37;
  const auto query = EncodeUniformUint8Record(kOriginalDimension, kProbe);
  auto context = streamer->create_context();
  context->set_topk(1);
  ASSERT_EQ(0, streamer->search_bf_impl(query.data(), query_meta, 1, context));
  ASSERT_EQ(1U, context->result().size());
  EXPECT_EQ(kProbe, context->result()[0].key());
  EXPECT_FLOAT_EQ(0.0F, context->result()[0].score());

  // Whole-candidate batching must preserve the metric's query preprocessing
  // and per-row norm pointers, not only work for native FP16/UINT8 rows.
  auto metric = IndexFactory::CreateMetric("UniformUint8");
  ASSERT_TRUE(metric);
  ASSERT_EQ(0, metric->init(meta, metric_params));
  const auto pair_distance = metric->distance();
  ASSERT_TRUE(pair_distance);
  auto *flat_context = dynamic_cast<FlatStreamerContext<32> *>(context.get());
  ASSERT_NE(nullptr, flat_context);
  context->set_topk(kCount);
  const auto original_query = query;
  for (bool filtered : {false, true}) {
    context->set_filter(
        [filtered](uint64_t key) { return filtered && key == 7; });
    for (uint32_t count : {0, 1, 2, 3, 4, 11, 12, 13, 31, 32, 33, 40, 65}) {
      SCOPED_TRACE(filtered);
      SCOPED_TRACE(count);
      std::vector<std::vector<uint64_t>> keys(1);
      IndexDocumentHeap expected(kCount);
      for (uint32_t id = count; id > 0; --id) {
        const uint64_t key = id - 1;
        keys[0].push_back(key);
        if (filtered && key == 7) continue;
        const auto record = EncodeUniformUint8Record(kOriginalDimension, key);
        float distance = 0;
        pair_distance(record.data(), query.data(), kEncodedDimension,
                      &distance);
        expected.emplace(key, distance);
      }
      keys[0].push_back(999);
      expected.sort();
      ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(query.data(), keys,
                                                      query_meta, 1, context));
      EXPECT_EQ(original_query, query);
      ASSERT_EQ(expected.size(), context->result().size());
      if (!expected.empty()) {
        EXPECT_EQ(expected.size(),
                  flat_context->search_scratch()->distances.size());
      }
      for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i].key(), context->result()[i].key());
        EXPECT_FLOAT_EQ(expected[i].score(), context->result()[i].score());
      }
    }
  }

  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, TestLinearSearch) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "Test/AddVector", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto ctx = streamer->create_context();
  auto provider = streamer->create_provider();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 1000UL;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
  }

  size_t topk = 3;
  for (size_t i = 0; i < cnt; i += 1) {
    NumericalVector<float> vec(dim);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result1 = ctx->result();
    ASSERT_EQ(topk, result1.size());
    for (size_t j = 0; j < dim; ++j) {
      const float *data = (float *)provider->get_vector(result1[0].key());
      ASSERT_FLOAT_EQ(data[j], i);
    }
    ASSERT_EQ(i, result1[0].key());

    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ctx->set_topk(topk);
    ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
    auto &result2 = ctx->result();
    ASSERT_EQ(topk, result2.size());
    ASSERT_EQ(i, result2[0].key());
    ASSERT_EQ(i == cnt - 1 ? i - 1 : i + 1, result2[1].key());
    ASSERT_EQ(i == 0 ? 2 : (i == cnt - 1 ? i - 2 : i - 1), result2[2].key());
  }

  ctx->set_topk(100U);
  NumericalVector<float> vec(dim);
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 10.1f;
  }
  ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &result = ctx->result();
  ASSERT_EQ(100U, result.size());
  ASSERT_EQ(10, result[0].key());
  ASSERT_EQ(11, result[1].key());
  ASSERT_EQ(5, result[10].key());
  ASSERT_EQ(0, result[20].key());
  ASSERT_EQ(30, result[30].key());
  ASSERT_EQ(35, result[35].key());
  ASSERT_EQ(99, result[99].key());

  streamer->flush(0UL);
  streamer.reset();
}

TEST_F(FlatStreamerTest, TestAddAndSearch) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  Params stg_params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestAddAndSearch.index", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));

  const size_t topk = 200U, cnt = 2000U;
  NumericalVector<float> vec(dim);
  auto ctx = streamer->create_context();
  ctx->set_topk(topk);
  ASSERT_TRUE(!!ctx);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
    auto &knn_result = ctx->result();
    ASSERT_EQ(std::min(i + 1, topk), knn_result.size());
  }
}

TEST_F(FlatStreamerTest, TestAddAndSearcherSearch) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  Params stg_params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestAddAndSearcherSearch.index", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));

  const size_t topk = 200U, cnt = 2000U;
  NumericalVector<float> vec(dim);
  auto ctx = streamer->create_context();
  ctx->set_topk(topk);
  ASSERT_TRUE(!!ctx);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
  }

  std::string path1 = dir_ + "TestAddAndSearcherSearchDump";
  auto dumper = IndexFactory::CreateDumper("FileDumper");
  ASSERT_EQ(0, dumper->init(Params()));
  ASSERT_EQ(0, dumper->create(path1));
  ASSERT_EQ(0, streamer->dump(dumper));
  ASSERT_EQ(0, dumper->close());

  auto container = IndexFactory::CreateStorage("MMapFileReadStorage");
  ASSERT_EQ(0, container->init(Params()));
  ASSERT_EQ(0, container->open(path1, false));
  IndexSearcher::Pointer searcher =
      IndexFactory::CreateSearcher("FlatSearcher");
  ASSERT_EQ(0, searcher->init(Params()));
  ASSERT_EQ(0, searcher->load(container, IndexMetric::Pointer()));

  auto linear_ctx = searcher->create_context();
  linear_ctx->set_topk(topk);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    ASSERT_EQ(0, searcher->search_impl(vec.data(), qmeta, linear_ctx));
    auto &knn_result = linear_ctx->result();
    ASSERT_EQ(topk, knn_result.size());
  }
}

TEST_F(FlatStreamerTest, TestLinearSearchRandomData) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  constexpr size_t static dim = 128;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  Params params;

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestKnnSearchRandomData", true));
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, streamer->open(storage));

  auto ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);
  NumericalVector<float> vec(dim);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  size_t cnt = 1500;
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }
    streamer->add_impl(i + cnt, vec.data(), qmeta, ctx);
  }

  auto linear_ctx = streamer->create_context();
  auto knn_ctx = streamer->create_context();
  size_t topk = 100;
  linear_ctx->set_topk(topk);
  knn_ctx->set_topk(topk);
  uint64_t knn_total_time = 0;
  uint64_t linear_total_time = 0;
  int total_hits = 0;
  int total_cnts = 0;
  int topk1_hits = 0;
  cnt = 500;
  for (size_t i = 0; i < cnt; i += 1) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
    }
    auto t1 = Realtime::MicroSeconds();
    ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, linear_ctx));
    auto t2 = Realtime::MicroSeconds();
    ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, knn_ctx));
    auto t3 = Realtime::MicroSeconds();
    knn_total_time += t3 - t2;
    linear_total_time += t2 - t1;

    auto &knn_result = knn_ctx->result();
    ASSERT_EQ(topk, knn_result.size());
    auto &linear_result = linear_ctx->result();
    ASSERT_EQ(topk, linear_result.size());

    topk1_hits += linear_result[0].key() == knn_result[0].key();

    for (size_t k = 0; k < topk; ++k) {
      total_cnts++;
      for (size_t j = 0; j < topk; ++j) {
        if (linear_result[j].key() == knn_result[k].key()) {
          total_hits++;
          break;
        }
      }
    }
  }
  float recall = total_hits * 1.0f / total_cnts;
  float topk1_recall = topk1_hits * 1.0f / cnt;
#if 1
  printf(
      "knnTotalTime=%zu linearTotalTime=%zu totalHits=%d totalCnts=%d "
      "R@%zd=%f R@1=%f\n",
      (size_t)knn_total_time, (size_t)linear_total_time, total_hits, total_cnts,
      topk, recall, topk1_recall);
#endif
  EXPECT_GT(recall, 0.50f);
  EXPECT_GT(topk1_recall, 0.80f);
}

TEST_F(FlatStreamerTest, TestOpenClose) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  constexpr size_t static dim = 2048;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  Params params;
  // params.set(PARAM_FLAT_COLUMN_MAJOR_ORDER, false);
  auto storage1 = IndexFactory::CreateStorage("MMapFileStorage");
  auto storage2 = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage1);
  ASSERT_NE(nullptr, storage2);
  Params stg_params;
  ASSERT_EQ(0, storage1->init(stg_params));
  ASSERT_EQ(0, storage1->open(dir_ + "TestOpenAndClose1", true));
  ASSERT_EQ(0, storage2->init(stg_params));
  ASSERT_EQ(0, storage2->open(dir_ + "TestOpenAndClose2", true));
  ASSERT_EQ(0, streamer->init(meta, params));
  auto check_iter = [](size_t base, size_t total,
                       IndexStreamer::Pointer &streamer) {
    auto provider = streamer->create_provider();
    auto iter = provider->create_iterator();
    ASSERT_TRUE(!!iter);
    size_t cur = base;
    size_t cnt = 0;
    while (iter->is_valid()) {
      float *data = (float *)provider->get_vector(cur);
      for (size_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ((float)cur, data[d]);
      }
      iter->next();
      cur += 2;
      cnt++;
    }
    ASSERT_EQ(cnt, total);
  };

  size_t test_cnt = 200;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < test_cnt; i += 2) {
    float v1 = (float)i;
    ASSERT_EQ(0, streamer->open(storage1));
    auto ctx = streamer->create_context();
    ASSERT_TRUE(!!ctx);
    std::vector<float> vec1(dim);
    for (size_t d = 0; d < dim; ++d) {
      vec1[d] = v1;
    }
    ASSERT_EQ(0, streamer->add_impl(i, vec1.data(), qmeta, ctx));
    check_iter(0, i / 2 + 1, streamer);
    ASSERT_EQ(0, streamer->flush(0UL));
    ASSERT_EQ(0, streamer->close());

    float v2 = (float)(i + 1);
    std::vector<float> vec2(dim);
    for (size_t d = 0; d < dim; ++d) {
      vec2[d] = v2;
    }
    ASSERT_EQ(0, streamer->open(storage2));
    ctx = streamer->create_context();
    ASSERT_TRUE(!!ctx);
    ASSERT_EQ(0, streamer->add_impl(i + 1, vec2.data(), qmeta, ctx));
    check_iter(1, i / 2 + 1, streamer);
    ASSERT_EQ(0, streamer->flush(0UL));
    ASSERT_EQ(0, streamer->close());
  }

  IndexStreamer::Pointer streamer1 =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);
  ASSERT_EQ(0, streamer1->init(meta, params));
  ASSERT_EQ(0, streamer1->open(storage1));

  IndexStreamer::Pointer streamer2 =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);
  ASSERT_EQ(0, streamer2->init(meta, params));
  ASSERT_EQ(0, streamer2->open(storage2));

  check_iter(0, test_cnt / 2, streamer1);
  check_iter(1, test_cnt / 2, streamer2);
}

TEST_F(FlatStreamerTest, TestNoInit) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  streamer->cleanup();
}

TEST_F(FlatStreamerTest, TestForceFlush) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  stg_params.set("proxima.mmap_file.storage.copy_on_write", true);
  stg_params.set("proxima.mmap_file.storage.force_flush", true);
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestForceFlush", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));

  auto check_iter = [](size_t total, IndexStreamer::Pointer &streamer) {
    auto provider = streamer->create_provider();
    auto iter = provider->create_iterator();
    ASSERT_TRUE(!!iter);
    size_t cur = 0;
    while (iter->is_valid()) {
      float *data = (float *)provider->get_vector(cur);
      for (size_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ((float)cur, data[d]);
      }
      iter->next();
      cur++;
    }
    ASSERT_EQ(cur, total);
  };

  NumericalVector<float> vec(dim);
  size_t cnt = 200;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  auto ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
    check_iter(i + 1, streamer);
  }

  streamer->flush(0UL);
  streamer->close();
  storage->close();

  storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestForceFlush", true));
  ASSERT_EQ(0, streamer->open(storage));
  check_iter(cnt, streamer);

  // check getVector
  auto provider = streamer->create_provider();
  for (size_t i = 0; i < cnt; i++) {
    const float *data = (const float *)provider->get_vector(i);
    ASSERT_NE(data, nullptr);
    for (size_t j = 0; j < dim; ++j) {
      ASSERT_FLOAT_EQ(i, data[j]);
    }
  }
}

TEST_F(FlatStreamerTest, TestMultiThread) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  constexpr size_t static dim = 32;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, streamer->init(meta, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TessKnnMultiThread", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto add_vector = [&streamer](int base_key, size_t add_cnt) {
    NumericalVector<float> vec(dim);
    IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    size_t succ_add = 0;
    auto ctx = streamer->create_context();
    for (size_t i = 0; i < add_cnt; i++) {
      for (size_t j = 0; j < dim; ++j) {
        vec[j] = (float)i + base_key;
      }
      succ_add += !streamer->add_impl(base_key + i, vec.data(), qmeta, ctx);
    }
    streamer->flush(0UL);
    return succ_add;
  };
  auto t2 = std::async(std::launch::async, add_vector, 1000, 1000);
  auto t3 = std::async(std::launch::async, add_vector, 2000, 1000);
  auto t1 = std::async(std::launch::async, add_vector, 0, 1000);
  ASSERT_EQ(1000U, t1.get());
  ASSERT_EQ(1000U, t2.get());
  ASSERT_EQ(1000U, t3.get());
  streamer->close();

  // checking data
  ASSERT_EQ(0, streamer->open(storage));
  auto provider = streamer->create_provider();
  auto iter = provider->create_iterator();
  ASSERT_TRUE(!!iter);
  size_t total = 0;
  uint64_t min = 1000;
  uint64_t max = 0;
  while (iter->is_valid()) {
    float *data = (float *)iter->data();
    for (size_t d = 0; d < dim; ++d) {
      ASSERT_FLOAT_EQ((float)iter->key(), data[d]);
    }
    total++;
    min = std::min(min, iter->key());
    max = std::max(max, iter->key());
    iter->next();
  }
  ASSERT_EQ(3000, total);
  ASSERT_EQ(0, min);
  ASSERT_EQ(2999, max);

  // ====== multi thread search
  size_t topk = 100;
  size_t cnt = 3000;
  auto knn_search = [&]() {
    NumericalVector<float> vec(dim);
    auto linear_ctx = streamer->create_context();
    auto linear_by_pkeys_ctx = streamer->create_context();
    auto ctx = streamer->create_context();
    IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    linear_ctx->set_topk(topk);
    linear_by_pkeys_ctx->set_topk(topk);
    ctx->set_topk(topk);
    size_t total_cnts = 0;
    size_t total_hits = 0;
    for (size_t i = 0; i < cnt; i += 1) {
      for (size_t j = 0; j < dim; ++j) {
        vec[j] = i + 0.1f;
      }
      ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
      ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, linear_ctx));
      auto &r1 = ctx->result();
      ASSERT_EQ(topk, r1.size());
      auto &r2 = linear_ctx->result();
      ASSERT_EQ(topk, r2.size());
      ASSERT_EQ(i, r2[0].key());
#if 0
            printf("linear: %zd => %zd %zd %zd %zd %zd\n", i, r2[0].key,
                   r2[1].key, r2[2].key, r2[3].key, r2[4].key);
            printf("knn: %zd => %zd %zd %zd %zd %zd\n", i, r1[0].key, r1[1].key,
                   r1[2].key, r1[3].key, r1[4].key);
#endif
      for (size_t k = 0; k < topk; ++k) {
        total_cnts++;
        for (size_t j = 0; j < topk; ++j) {
          if (r2[j].key() == r1[k].key()) {
            total_hits++;
            break;
          }
        }
      }
    }
    // printf("%f\n", totalHits * 1.0f / totalCnts);
    ASSERT_TRUE((total_hits * 1.0f / total_cnts) > 0.80f);
  };
  auto s1 = std::async(std::launch::async, knn_search);
  auto s2 = std::async(std::launch::async, knn_search);
  auto s3 = std::async(std::launch::async, knn_search);
  s1.wait();
  s2.wait();
  s3.wait();
}

TEST_F(FlatStreamerTest, TestConcurrentAddAndSearch) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  constexpr size_t static dim = 32;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, streamer->init(meta, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TessKnnConcurrentAddAndSearch", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto add_vector = [&streamer](int base_key, size_t add_cnt) {
    NumericalVector<float> vec(dim);
    IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    auto ctx = streamer->create_context();
    size_t succ_add = 0;
    for (size_t i = 0; i < add_cnt; i++) {
      for (size_t j = 0; j < dim; ++j) {
        vec[j] = (float)i + base_key;
      }
      succ_add += !streamer->add_impl(base_key + i, vec.data(), qmeta, ctx);
    }
    streamer->flush(0UL);
    return succ_add;
  };

  // ====== multi thread search
  auto knn_search = [&]() {
    size_t topk = 100;
    size_t cnt = 3000;
    NumericalVector<float> vec(dim);
    auto linear_ctx = streamer->create_context();
    auto linear_by_p_keys_ctx = streamer->create_context();
    auto ctx = streamer->create_context();
    linear_ctx->set_topk(topk);
    linear_by_p_keys_ctx->set_topk(topk);
    ctx->set_topk(topk);
    size_t total_cnts = 0;
    size_t total_hits = 0;
    IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    for (size_t i = 0; i < cnt; i += 1) {
      for (size_t j = 0; j < dim; ++j) {
        vec[j] = i + 0.1f;
      }
      ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
      ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, linear_ctx));
      std::vector<std::vector<uint64_t>> p_keys = {{0, 1, 2}};
      auto &r1 = ctx->result();
      ASSERT_EQ(topk, r1.size());
      auto &r2 = linear_ctx->result();
      ASSERT_EQ(topk, r2.size());
#if 0
      printf("linear: %zd => %zd %zd %zd %zd %zd\n", i, r2[0].key,
              r2[1].key, r2[2].key, r2[3].key, r2[4].key);
      printf("knn: %zd => %zd %zd %zd %zd %zd\n", i, r1[0].key, r1[1].key,
              r1[2].key, r1[3].key, r1[4].key);
#endif
      for (size_t k = 0; k < topk; ++k) {
        total_cnts++;
        for (size_t j = 0; j < topk; ++j) {
          if (r2[j].key() == r1[k].key()) {
            total_hits++;
            break;
          }
        }
      }
    }
    //        printf("%f\n", totalHits * 1.0f / totalCnts);
    ASSERT_TRUE((total_hits * 1.0f / total_cnts) > 0.80f);
  };
  auto t0 = std::async(std::launch::async, add_vector, 0, 1000);
  ASSERT_EQ(1000, t0.get());
  auto t1 = std::async(std::launch::async, add_vector, 1000, 1000);
  auto t2 = std::async(std::launch::async, add_vector, 2000, 1000);
  auto s1 = std::async(std::launch::async, knn_search);
  auto s2 = std::async(std::launch::async, knn_search);
  ASSERT_EQ(1000, t1.get());
  ASSERT_EQ(1000, t2.get());
  s1.wait();
  s2.wait();

  // checking data
  auto provider = streamer->create_provider();
  auto iter = provider->create_iterator();
  ASSERT_TRUE(!!iter);
  size_t total = 0;
  uint64_t min = 1000;
  uint64_t max = 0;
  while (iter->is_valid()) {
    float *data = (float *)iter->data();
    for (size_t d = 0; d < dim; ++d) {
      ASSERT_FLOAT_EQ((float)iter->key(), data[d]);
    }
    total++;
    min = std::min(min, iter->key());
    max = std::max(max, iter->key());
    iter->next();
  }
  ASSERT_EQ(3000, total);
  ASSERT_EQ(0, min);
  ASSERT_EQ(2999, max);
}

TEST_F(FlatStreamerTest, TestConcurrentSegmentGrowthAndFetch) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(64 * 1024UL * 1024UL);
  for (const char *storage_name : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(storage_name);
    auto storage = IndexFactory::CreateStorage(storage_name);
    ASSERT_NE(nullptr, storage);
    ASSERT_EQ(0, storage->init(Params()));
    ASSERT_EQ(0, storage->open(dir_ + storage_name, true));

    IndexStreamer::Stats stats;
    FlatStreamerEntity entity(stats);
    *entity.mutable_meta() = *index_meta_ptr_;
    entity.set_block_vector_count(32);
    entity.set_linear_list_count(1);
    // Force repeated cache reallocations with a small dataset.
    entity.set_segment_size(MemoryHelper::PageSize());
    ASSERT_EQ(0, entity.open(storage, *index_meta_ptr_));
    std::vector<float> vec(dim, 0.0f);
    ASSERT_EQ(0, entity.add(0, vec.data(), vec.size() * sizeof(float)));

    std::atomic<uint32_t> published{0};
    std::atomic<unsigned> ready{0};
    std::atomic<bool> start{false};
    std::atomic<bool> done{false};
    std::vector<std::future<bool>> readers;
    for (unsigned reader = 0; reader < 3; ++reader) {
      readers.push_back(std::async(std::launch::async, [&]() {
        ready.fetch_add(1);
        while (!start.load()) std::this_thread::yield();
        unsigned rounds = 0;
        do {
          const uint32_t newest = published.load();
          // Read an old segment and a newly published one during growth.
          for (uint32_t key : {0U, newest}) {
            IndexStorage::MemoryBlock block;
            if (entity.get_vector_by_key(key, block) != 0 || !block.data()) {
              return false;
            }
            const auto *data = static_cast<const float *>(block.data());
            for (size_t d = 0; d < dim; ++d) {
              if (data[d] != static_cast<float>(key)) return false;
            }
          }
          ++rounds;
        } while (!done.load() || rounds < 64);
        return true;
      }));
    }
    while (ready.load() != readers.size()) std::this_thread::yield();
    start.store(true);
    constexpr uint32_t count = 4096;
    for (uint32_t key = 1; key < count; ++key) {
      std::fill(vec.begin(), vec.end(), static_cast<float>(key));
      const int ret = entity.add(key, vec.data(), vec.size() * sizeof(float));
      EXPECT_EQ(0, ret);
      if (ret != 0) break;
      published.store(key);
    }
    done.store(true);
    for (auto &reader : readers) EXPECT_TRUE(reader.get());
    ASSERT_EQ(count - 1, published.load());
    ASSERT_TRUE(
        storage->has(StringHelper::Concat(FLAT_SEGMENT_FEATURES_SEG_ID, 8)));

    // Verify that each allocated block kept the correct segment ID.
    for (uint32_t key = 0; key < count; ++key) {
      IndexStorage::MemoryBlock block;
      ASSERT_EQ(0, entity.get_vector_by_key(key, block));
      ASSERT_NE(nullptr, block.data());
      const auto *data = static_cast<const float *>(block.data());
      for (size_t d = 0; d < dim; ++d) {
        ASSERT_FLOAT_EQ(static_cast<float>(key), data[d]);
      }
    }
    ASSERT_EQ(0, entity.flush(0));
    ASSERT_EQ(0, entity.close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, BufferPoolIteratorReadsVectorsOnDemand) {
  auto &budget = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, budget.init(64UL << 20));
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, streamer);
  ASSERT_NE(nullptr, storage);
  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(dir_ + "iterator", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  constexpr uint32_t row_count = 70;
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> row{};
  for (uint32_t id = 0; id < row_count; ++id) {
    row.front() = static_cast<float>(id);
    ASSERT_EQ(0, streamer->add_with_id_impl(id, row.data(), qmeta, context));
  }

  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  const size_t before = budget.external_used();
  auto iter = provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  const size_t iterator_metadata = budget.external_used();
  for (uint32_t id = 0; id < row_count; ++id, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    ASSERT_EQ(id, iter->key());
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(iterator_metadata, budget.external_used());
  iter.reset();
  EXPECT_EQ(before, budget.external_used());

  iter = provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  const size_t second_iterator_metadata = budget.external_used();
  for (uint32_t id = 0; id < row_count; ++id, iter->next()) {
    ASSERT_TRUE(iter->is_valid());
    const auto *data = static_cast<const float *>(iter->data());
    ASSERT_NE(nullptr, data);
    EXPECT_FLOAT_EQ(static_cast<float>(id), data[0]);
    EXPECT_EQ(data, iter->data());
    EXPECT_GE(budget.external_used(), second_iterator_metadata + sizeof(row));
    EXPECT_LE(budget.external_used(), second_iterator_metadata + 64 * 1024);
  }
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(second_iterator_metadata, budget.external_used());
  iter.reset();
  EXPECT_EQ(before, budget.external_used());

  iter = provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  ASSERT_NE(nullptr, iter->data());
  const auto feature_segment = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, feature_segment);
  IndexStorage::MemoryBlock resident;
  // Keep the requested rows resident while forcing the optional window to
  // give way to the iterator's already admitted single-row buffer.
  ASSERT_EQ(sizeof(row) * 2,
            feature_segment->read_immutable(0, resident, sizeof(row) * 2));
  const size_t single_row_charge = budget.external_used();
  ASSERT_GT(budget.available(), sizeof(row));
  const size_t held = budget.available() - sizeof(row);
  ASSERT_TRUE(budget.try_charge_external(held));
  iter->next();
  const auto *second = static_cast<const float *>(iter->data());
  const size_t read_charge = budget.external_used() - held;
  budget.release_external(held);
  ASSERT_NE(nullptr, second);
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(1u, iter->key());
  EXPECT_FLOAT_EQ(1.0f, second[0]);
  EXPECT_EQ(single_row_charge, read_charge);
}

TEST_F(FlatStreamerTest, BufferPoolIteratorKeepsKeysAndVectorsConsistent) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, streamer);
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, {}));
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "iterator-overwrite", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  std::array<float, dim> row;
  for (uint64_t key : {0u, 42u, 43u}) {
    row.fill(static_cast<float>(key));
    ASSERT_EQ(0, streamer->add_impl(key, row.data(), query_meta, context));
  }

  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  auto prefetched = provider->create_iterator();
  auto key_observed = provider->create_iterator();
  auto windowed = provider->create_iterator();
  ASSERT_NE(nullptr, prefetched);
  ASSERT_NE(nullptr, key_observed);
  ASSERT_NE(nullptr, windowed);
  ASSERT_TRUE(prefetched->is_valid());
  ASSERT_TRUE(key_observed->is_valid());
  ASSERT_TRUE(windowed->is_valid());
  key_observed->next();
  ASSERT_TRUE(key_observed->is_valid());
  EXPECT_EQ(42u, key_observed->key());

  // Two consecutive reads load a payload window ahead of the current row.
  ASSERT_NE(nullptr, windowed->data());
  windowed->next();
  ASSERT_NE(nullptr, windowed->data());

  for (uint32_t id : {1u, 2u}) {
    row.fill(static_cast<float>(id));
    ASSERT_EQ(0,
              streamer->add_with_id_impl(id, row.data(), query_meta, context));
  }

  const auto expect_consistent = [](const auto &iterator, uint64_t old_key,
                                    uint64_t new_key) {
    ASSERT_TRUE(iterator->is_valid());
    const uint64_t key = iterator->key();
    ASSERT_TRUE(key == old_key || key == new_key) << key;
    const auto *data = static_cast<const float *>(iterator->data());
    ASSERT_NE(nullptr, data);
    for (size_t i = 0; i < dim; ++i) {
      EXPECT_FLOAT_EQ(static_cast<float>(key), data[i]);
    }
    EXPECT_EQ(0, iterator->status());
  };

  prefetched->next();
  expect_consistent(prefetched, 42, 1);
  windowed->next();
  ASSERT_NE(nullptr, windowed->data());
  expect_consistent(windowed, 43, 2);

  if (const auto *data = static_cast<const float *>(key_observed->data())) {
    EXPECT_EQ(42u, key_observed->key());
    for (size_t i = 0; i < dim; ++i) {
      EXPECT_FLOAT_EQ(42.0f, data[i]);
    }
    EXPECT_EQ(0, key_observed->status());
  } else {
    EXPECT_NE(0, key_observed->status());
    EXPECT_FALSE(key_observed->is_valid());
  }

  auto fresh = provider->create_iterator();
  ASSERT_NE(nullptr, fresh);
  ASSERT_TRUE(fresh->is_valid());
  fresh->next();
  expect_consistent(fresh, 1, 1);
  fresh->next();
  expect_consistent(fresh, 2, 2);
}

TEST_F(FlatStreamerTest, MappedProviderReadsLargeBatchesInRequestOrder) {
  auto &budget = PoolPayloadBudget::get_instance();
  const auto previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr uint32_t kCount = 255;
  const IndexQueryMeta query_meta(IndexMeta::DT_FP32, dim);
  const auto path = dir_ + "mapped_batch";
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  for (const bool read_only : {false, true}) {
    SCOPED_TRACE(read_only);
    const auto *backend = read_only ? "MMapFileReadStorage" : "MMapFileStorage";
    auto storage = IndexFactory::CreateStorage(backend);
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, !read_only));
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
    ASSERT_EQ(0, streamer->open(storage));
    if (!read_only) {
      auto context = streamer->create_context();
      std::array<float, dim> row{};
      for (uint32_t id = 0; id < kCount; ++id) {
        row.fill(static_cast<float>(id));
        ASSERT_EQ(
            0, streamer->add_with_id_impl(id, row.data(), query_meta, context));
      }
    }

    {
      auto provider = streamer->create_provider();
      std::array<uint64_t, kCount> keys;
      for (uint32_t i = 0; i < kCount; ++i) keys[i] = kCount - 1 - i;
      keys[1] = keys[0];
      ASSERT_GT(budget.available(), 1024u);
      const auto held = budget.available() - 1024;
      ASSERT_TRUE(budget.try_charge_external(held));
      const auto release =
          ScopeGuard::Make([&] { budget.release_external(held); });
      const auto waits = budget.stats().capacity_waits;
      for (const uint32_t count : {128u, 129u, kCount}) {
        SCOPED_TRACE(count);
        std::vector<IndexStorage::MemoryBlock> blocks;
        ASSERT_EQ(0, provider->get_vectors(keys.data(), count, blocks));
        ASSERT_EQ(count, blocks.size());
        for (uint32_t i = 0; i < count; ++i) {
          EXPECT_EQ(IndexStorage::MemoryBlock::MBT_MMAP, blocks[i].type_);
          ASSERT_NE(nullptr, blocks[i].data());
          EXPECT_FLOAT_EQ(static_cast<float>(keys[i]),
                          static_cast<const float *>(blocks[i].data())[0]);
        }
      }
      EXPECT_EQ(waits, budget.stats().capacity_waits);
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, BufferPoolProviderDropsFailedBatchResults) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64UL << 20));
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, streamer);
  ASSERT_NE(nullptr, storage);
  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, storage->init(params));
  ASSERT_EQ(0, storage->open(dir_ + "provider", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  const std::array<float, dim> row{};
  ASSERT_EQ(0, streamer->add_impl(0, row.data(), qmeta, context));
  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);

  const uint64_t keys[] = {0, 1};
  std::vector<IndexStorage::MemoryBlock> blocks;
  ASSERT_EQ(0, provider->get_vectors(keys, 1, blocks));
  ASSERT_EQ(1u, blocks.size());
  EXPECT_EQ(IndexError_NoExist, provider->get_vectors(keys, 2, blocks));
  EXPECT_TRUE(blocks.empty());
  EXPECT_EQ(0, provider->get_vectors(keys, 1, blocks));
}

TEST_F(FlatStreamerTest, ProviderTracksKeysAcrossOverwriteAndReopen) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64UL << 20));
  for (const char *backend : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    const std::string path = dir_ + backend;
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    auto storage = IndexFactory::CreateStorage(backend);
    Params params;
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    std::array<float, dim> row{};
    row[0] = 42.0f;
    ASSERT_EQ(0, streamer->add_impl(42, row.data(), qmeta, context));
    row[0] = 2.0f;
    ASSERT_EQ(0, streamer->add_with_id_impl(2, row.data(), qmeta, context));

    auto provider = streamer->create_provider();
    ASSERT_NE(nullptr, provider);
    IndexStorage::MemoryBlock single;
    const uint64_t keys[] = {2, 42};
    std::vector<IndexStorage::MemoryBlock> batch;
    ASSERT_EQ(0, provider->get_vector(42, single));
    ASSERT_EQ(0, provider->get_vectors(keys, 2, batch));
    ASSERT_EQ(2U, batch.size());
    EXPECT_FLOAT_EQ(2.0f, static_cast<const float *>(batch[0].data())[0]);
    IndexStorage::MemoryBlock absent;
    EXPECT_FLOAT_EQ(42.0f, static_cast<const float *>(single.data())[0]);
    EXPECT_FLOAT_EQ(42.0f, static_cast<const float *>(batch[1].data())[0]);
    single.reset();
    batch.clear();

    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
    EXPECT_EQ(IndexError_NoReady, provider->get_vector(42, absent));
    std::vector<IndexStorage::MemoryBlock> closed;
    EXPECT_EQ(IndexError_NoReady, provider->get_vectors(keys, 2, closed));
    EXPECT_TRUE(closed.empty());
    EXPECT_EQ(nullptr, provider->create_iterator());

    // With the legacy bool API, BufferStorage would reopen read-only on false.
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->open(storage));
    ASSERT_EQ(0, provider->get_vector(42, single));
    ASSERT_EQ(0, provider->get_vectors(keys, 2, batch));
    ASSERT_EQ(2u, batch.size());
    EXPECT_FLOAT_EQ(42.0f, static_cast<const float *>(single.data())[0]);
    single.reset();
    batch.clear();
    context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    row[0] = 7.0f;
    ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), qmeta, context));
    EXPECT_EQ(IndexError_NoExist, provider->get_vector(42, absent));
    ASSERT_EQ(0, provider->get_vector(0, absent));
    EXPECT_FLOAT_EQ(7.0f, static_cast<const float *>(absent.data())[0]);
    std::vector<IndexStorage::MemoryBlock> replaced;
    EXPECT_EQ(IndexError_NoExist, provider->get_vectors(keys, 2, replaced));
    EXPECT_TRUE(replaced.empty());
    absent.reset();
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, DefaultKeyMapKeepsPositionalOverwritesAfterReopen) {
  ASSERT_EQ(0, PoolPayloadBudget::get_instance().init(64UL << 20));
  const struct {
    const char *backend;
    bool contiguous;
  } configurations[] = {
      {"MMapFileStorage", false},
      {"MMapFileStorage", true},
      {"BufferStorage", false},
  };
  for (const auto &[backend, contiguous] : configurations) {
    SCOPED_TRACE(backend);
    SCOPED_TRACE(contiguous);
    const std::string path = dir_ + backend + (contiguous ? "-contiguous" : "");
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    auto storage = IndexFactory::CreateStorage(backend);
    ASSERT_NE(nullptr, streamer);
    ASSERT_NE(nullptr, storage);
    Params params;
    params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, contiguous);
    ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
    ASSERT_EQ(0, storage->init(params));
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->open(storage));
    auto context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
    constexpr uint32_t kRowsPerBlock = 32;
    const uint64_t keys[] = {0, kRowsPerBlock + 1};
    std::array<float, dim> row{};
    for (uint32_t i = 0; i < kRowsPerBlock; ++i) {
      ASSERT_EQ(0, streamer->add_impl(100 + i, row.data(), qmeta, context));
    }
    row.fill(11.0f);
    ASSERT_EQ(0, streamer->add_impl(keys[0], row.data(), qmeta, context));
    ASSERT_EQ(0, streamer->add_impl(200, row.data(), qmeta, context));
    ASSERT_EQ(0, streamer->add_impl(keys[1], row.data(), qmeta, context));
    ASSERT_TRUE(storage->has(FLAT_SEGMENT_FEATURES_SEG_ID + "1"));
    ASSERT_FALSE(storage->has(FLAT_SEGMENT_FEATURES_SEG_ID + "2"));

    row.fill(22.0f);
    for (auto key : keys) {
      ASSERT_EQ(0, streamer->add_with_id_impl(key, row.data(), qmeta, context));
    }
    const auto check_reads = [&] {
      auto provider = streamer->create_provider();
      ASSERT_NE(nullptr, provider);
      std::vector<IndexStorage::MemoryBlock> batch;
      ASSERT_EQ(0, provider->get_vectors(keys, std::size(keys), batch));
      ASSERT_EQ(std::size(keys), batch.size());
      context->set_topk(1);
      for (size_t i = 0; i < std::size(keys); ++i) {
        IndexStorage::MemoryBlock single;
        ASSERT_EQ(0, provider->get_vector(keys[i], single));
        EXPECT_EQ(0, std::memcmp(row.data(), single.data(), sizeof(row)));
        EXPECT_EQ(0, std::memcmp(row.data(), batch[i].data(), sizeof(row)));
        const std::vector<std::vector<uint64_t>> candidates{{keys[i]}};
        ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(row.data(), candidates,
                                                        qmeta, context));
        ASSERT_EQ(1u, context->result().size());
        EXPECT_EQ(keys[i], context->result()[0].key());
        EXPECT_FLOAT_EQ(0.0f, context->result()[0].score());
      }
    };
    ASSERT_NO_FATAL_FAILURE(check_reads());
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
    ASSERT_EQ(0, storage->open(path, true));
    ASSERT_EQ(0, streamer->open(storage));
    context = streamer->create_context();
    ASSERT_NE(nullptr, context);
    ASSERT_NO_FATAL_FAILURE(check_reads());
    if (contiguous) {
      auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
      ASSERT_NE(nullptr, flat);
      const auto *entity =
          dynamic_cast<const FlatContiguousStreamerEntity *>(&flat->entity());
      ASSERT_NE(nullptr, entity);
      ASSERT_TRUE(entity->is_contiguous());
      std::array<float, dim> old_row;
      old_row.fill(11.0f);
      context->set_topk(2);
      for (const auto key : keys) {
        context->set_filter(
            [key](uint64_t candidate) { return candidate != key; });
        const std::vector<std::vector<uint64_t>> candidates{{key}};
        ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(
                         old_row.data(), candidates, qmeta, context));
        ASSERT_EQ(1u, context->result().size());
        const float candidate_score = context->result()[0].score();
        EXPECT_FLOAT_EQ(121.0f * dim, candidate_score);

        ASSERT_EQ(0, streamer->search_bf_impl(old_row.data(), qmeta, context));
        ASSERT_EQ(1u, context->result().size());
        EXPECT_EQ(key, context->result()[0].key());
        EXPECT_FLOAT_EQ(candidate_score, context->result()[0].score());
      }
    }
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, storage->close());
  }
}

TEST_F(FlatStreamerTest, GroupSearchPreservesWidePrimaryKeys) {
  const std::array<uint64_t, 3> keys{10, (1ULL << 32) + 11, 11};
  IndexMeta meta(IndexMeta::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  const std::array<float, dim> query{};
  std::array<float, dim> row;
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, streamer);
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, streamer->init(meta, Params()));
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(dir_ + "wide_group_keys", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  context->set_group_params(1, 3);
  context->set_group_by([](uint64_t) { return std::string("group"); });

  const auto check_searches = [&](size_t count) {
    SCOPED_TRACE(count);
    const std::vector<std::vector<uint64_t>> candidates{
        std::vector<uint64_t>(keys.begin(), keys.begin() + count)};
    for (bool by_candidates : {false, true}) {
      SCOPED_TRACE(by_candidates);
      for (bool fetch_vector : {false, true}) {
        SCOPED_TRACE(fetch_vector);
        context->set_fetch_vector(fetch_vector);
        const int ret =
            by_candidates
                ? streamer->search_bf_by_p_keys_impl(query.data(), candidates,
                                                     qmeta, context)
                : streamer->search_bf_impl(query.data(), qmeta, context);
        EXPECT_EQ(0, ret);
        if (ret != 0) continue;
        ASSERT_EQ(1U, context->group_result().size());
        const auto &docs = context->group_result()[0].docs();
        ASSERT_EQ(count, docs.size());
        for (size_t i = 0; i < count; ++i) {
          EXPECT_EQ(keys[i], docs[i].key());
          const float value = static_cast<float>(i + 1);
          EXPECT_FLOAT_EQ(dim * value * value, docs[i].score());
          if (fetch_vector) {
            ASSERT_NE(nullptr, docs[i].vector());
            const auto *feature = static_cast<const float *>(docs[i].vector());
            EXPECT_TRUE(std::all_of(feature, feature + dim,
                                    [value](float v) { return v == value; }));
          } else {
            EXPECT_EQ(nullptr, docs[i].vector());
          }
        }
      }
    }
  };

  for (size_t i = 0; i < 2; ++i) {
    row.fill(static_cast<float>(i + 1));
    ASSERT_EQ(0, streamer->add_impl(keys[i], row.data(), qmeta, context));
  }
  ASSERT_NO_FATAL_FAILURE(check_searches(2));
  // The low 32 bits of the last two keys match. Their results must stay
  // distinct.
  row.fill(3.0f);
  ASSERT_EQ(0, streamer->add_impl(keys[2], row.data(), qmeta, context));
  ASSERT_NO_FATAL_FAILURE(check_searches(3));
  context->reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BufferPoolGroupDoesNotPublishOnReadFailure) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr size_t kDimension = 512;
  constexpr size_t kRowBytes = kDimension * sizeof(float);
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);
  const std::vector<float> queries(2 * kDimension, 2.0f);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(dir_ + "group_batch_snapshot", true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, queries.data(), qmeta, context));
  context->set_group_params(1, 1);
  size_t grouped = 0;
  context->set_group_by([&](uint64_t) {
    ++grouped;
    EXPECT_TRUE(context->group_result(0).empty());
    EXPECT_TRUE(context->group_result(1).empty());
    return std::string("group");
  });
  context->set_fetch_vector(true);
  const std::vector<std::vector<uint64_t>> candidates{{0}, {0}};
  const auto search = [&] {
    return streamer->search_bf_by_p_keys_impl(queries.data(), candidates, qmeta,
                                              2, context);
  };

  auto segment = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, segment);
  const size_t size = segment->data_size();
  size_t visited = 0;
  context->set_filter([&](uint64_t) {
    // Leave the first result intact in the working batch, then force a short
    // read of the same vector while processing the second query.
    if (++visited == 2)
      EXPECT_EQ(kRowBytes - 1, segment->resize(kRowBytes - 1));
    return false;
  });
  EXPECT_EQ(IndexError_ReadData, search());
  EXPECT_EQ(1u, grouped);
  EXPECT_TRUE(context->group_result(0).empty());
  EXPECT_TRUE(context->group_result(1).empty());
  ASSERT_EQ(size, segment->resize(size));
  segment.reset();
  context->reset_filter();

  ASSERT_EQ(0, search());
  for (size_t q : {0u, 1u}) {
    const auto &groups = context->group_result(q);
    ASSERT_EQ(1u, groups.size());
    const auto &docs = groups[0].docs();
    ASSERT_EQ(1u, docs.size());
    EXPECT_EQ(0u, docs[0].key());
    ASSERT_NE(nullptr, docs[0].vector());
    EXPECT_EQ(0, std::memcmp(docs[0].vector(), queries.data(), kRowBytes));
  }
  context.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BufferPoolFullGroupSearchPropagatesKeyReadFailure) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = kVectorPageSize / (8 * sizeof(float));
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  const std::vector<float> row(dimension, 2.0f);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, streamer);
  ASSERT_NE(nullptr, storage);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, true);
  const std::string path = dir_ + "cold_group_key";
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);

  constexpr uint64_t kResultKey = 10;
  ASSERT_EQ(0, streamer->add_impl(kResultKey, row.data(), qmeta, context));
  // Leave position 1 empty and exclude the row at position 2 from the group.
  ASSERT_EQ(0, streamer->add_with_id_impl(2, row.data(), qmeta, context));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  context->set_group_params(1, 3);
  context->set_group_by([](uint64_t) { return std::string("group"); });
  context->set_filter([](uint64_t key) {
    EXPECT_NE(kInvalidKey, key);
    return key != kResultKey;
  });
  for (int i = 0; i < 4; ++i) {
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  }

  // Pin the vector at position 0 and leave its separate key page cold.
  const auto segment = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, segment);
  const size_t row_bytes = meta.element_size();
  IndexStorage::MemoryBlock vector;
  ASSERT_EQ(row_bytes, segment->read_immutable(0, vector, row_bytes));
  {
    const size_t headroom = kVectorPageSize / 2;
    const size_t available = budget.available();
    ASSERT_GT(available, headroom);
    const size_t held = available - headroom;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    EXPECT_EQ(IndexError_NoMemory,
              streamer->search_bf_impl(row.data(), qmeta, context));
  }

  ASSERT_EQ(0, streamer->search_bf_impl(row.data(), qmeta, context));
  ASSERT_EQ(1U, context->group_result().size());
  const auto &docs = context->group_result()[0].docs();
  ASSERT_EQ(1U, docs.size());
  EXPECT_EQ(kResultKey, docs[0].key());
  EXPECT_FLOAT_EQ(0.0f, docs[0].score());
  vector.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, FullGroupSearchVisitsOnlyVisibleKeys) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  constexpr size_t kDimension = 16;
  constexpr uint64_t kOtherKey = 0;
  constexpr uint64_t kAliasKey = 2;
  constexpr uint64_t kOnlyDeletedKey = 3;
  const std::vector<uint64_t> keys{kOtherKey, kAliasKey};
  const std::vector<float> other(kDimension, 1.0f);
  const std::vector<float> alias(kDimension, 3.0f);
  const std::vector<float> positional(kDimension, 4.0f);
  IndexMeta meta(IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, kDimension);

  for (const char *backend : {"MMapFileStorage", "BufferStorage"}) {
    SCOPED_TRACE(backend);
    // Exercise a stale live alias, a deleted alias, and a deleted
    // positional owner whose alias is still live.
    for (uint32_t deleted_slot : {0u, 1u, 2u}) {
      SCOPED_TRACE(deleted_slot);
      auto storage = IndexFactory::CreateStorage(backend);
      auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
      ASSERT_NE(nullptr, storage);
      ASSERT_NE(nullptr, streamer);
      auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
      ASSERT_NE(nullptr, flat);
      const auto path = dir_ + "group_live_keys_" + backend + "_" +
                        std::to_string(deleted_slot);
      ASSERT_EQ(0, streamer->init(meta, {}));
      ASSERT_EQ(0, storage->init(Params()));
      ASSERT_EQ(0, storage->open(path, true));
      ASSERT_EQ(0, streamer->open(storage));
      auto context = streamer->create_context();
      ASSERT_NE(nullptr, context);
      ASSERT_EQ(0, streamer->add_impl(kOtherKey, other.data(), qmeta, context));
      ASSERT_EQ(0, streamer->add_impl(kAliasKey, alias.data(), qmeta, context));
      ASSERT_EQ(0, streamer->add_with_id_impl(kAliasKey, positional.data(),
                                              qmeta, context));
      ASSERT_EQ(0, streamer->add_with_id_impl(kOnlyDeletedKey, other.data(),
                                              qmeta, context));
      {
        auto segment = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
        ASSERT_NE(nullptr, segment);
        DeletionMap deleted;
        deleted.set(kOnlyDeletedKey);
        if (deleted_slot != 0) deleted.set(deleted_slot);
        const size_t offset = flat->entity().linear_block_size() -
                              sizeof(BlockHeader) - sizeof(DeletionMap);
        ASSERT_EQ(sizeof(deleted),
                  segment->write(offset, &deleted, sizeof(deleted)));
      }
      ASSERT_EQ(0, streamer->flush(0));
      context.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
      ASSERT_EQ(0, storage->open(path, false));
      ASSERT_EQ(0, streamer->open(storage));
      {
        IndexStorage::MemoryBlock deleted_vector;
        EXPECT_EQ(IndexError_NoExist,
                  flat->get_vector(kOnlyDeletedKey, deleted_vector));
        EXPECT_EQ(nullptr, deleted_vector.data());
      }

      std::vector<uint64_t> filtered_keys;
      std::vector<uint64_t> grouped_keys;
      context = streamer->create_context();
      ASSERT_NE(nullptr, context);
      context->set_filter([&](uint64_t key) {
        filtered_keys.push_back(key);
        return false;
      });
      context->set_group_by([&](uint64_t key) {
        grouped_keys.push_back(key);
        return std::string("group");
      });
      context->set_group_params(1, 2);
      context->set_fetch_vector(true);
      const auto &query = deleted_slot == 2 ? alias : positional;
      ASSERT_EQ(0, streamer->search_bf_impl(query.data(), qmeta, context));
      EXPECT_EQ(keys, filtered_keys);
      EXPECT_EQ(keys, grouped_keys);
      ASSERT_EQ(1U, context->group_result().size());
      const auto &docs = context->group_result()[0].docs();
      ASSERT_EQ(2U, docs.size());
      EXPECT_EQ(kAliasKey, docs[0].key());
      EXPECT_FLOAT_EQ(0.0f, docs[0].score());
      ASSERT_NE(nullptr, docs[0].vector());
      EXPECT_EQ(0, std::memcmp(docs[0].vector(), query.data(),
                               kDimension * sizeof(float)));
      EXPECT_EQ(kOtherKey, docs[1].key());

      if (deleted_slot != 0) {
        filtered_keys.clear();
        context->set_group_params(0, 0);
        context->set_fetch_vector(false);
        context->set_topk(4);
        ASSERT_EQ(0, streamer->search_bf_impl(query.data(), qmeta, context));
        EXPECT_EQ(keys, filtered_keys);
      }
      context.reset();
      ASSERT_EQ(0, streamer->close());
      ASSERT_EQ(0, storage->close());
    }
  }
}

TEST_F(FlatStreamerTest, BufferPoolCandidateSearchDoesNotReadPositionalKeys) {
  auto &budget = PoolPayloadBudget::get_instance();
  const size_t previous_capacity = budget.capacity();
  ASSERT_EQ(0, budget.init(64UL << 20));
  const auto restore_budget =
      ScopeGuard::Make([&] { EXPECT_EQ(0, budget.init(previous_capacity)); });

  const size_t dimension = kVectorPageSize / (8 * sizeof(float));
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  const std::vector<float> row(dimension, 2.0f);
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  ASSERT_NE(nullptr, storage);
  Params params;
  params.set(PARAM_FLAT_USE_ID_MAP, false);
  const std::string path = dir_ + "cold_candidate_key";
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  ASSERT_EQ(0, streamer->add_with_id_impl(2, row.data(), qmeta, context));
  context.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  context = streamer->create_context();
  auto grouped = streamer->create_context();
  ASSERT_NE(nullptr, context);
  ASSERT_NE(nullptr, grouped);
  context->set_topk(3);
  grouped->set_group_params(1, 3);
  grouped->set_group_by([](uint64_t) { return std::string("group"); });
  for (int i = 0; i < 4; ++i) {
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);
  }

  // Pin just the vector page and leave the separate key page cold.
  const auto segment = storage->get(FLAT_SEGMENT_FEATURES_SEG_ID + "1");
  ASSERT_NE(nullptr, segment);
  const size_t row_bytes = meta.element_size();
  IndexStorage::MemoryBlock vector;
  ASSERT_EQ(row_bytes,
            segment->read_immutable(2 * row_bytes, vector, row_bytes));
  const std::vector<std::vector<uint64_t>> candidates{{3, 2, 1}};
  {
    const size_t headroom = kVectorPageSize / 2;
    const size_t available = budget.available();
    ASSERT_GT(available, headroom);
    const size_t held = available - headroom;
    ASSERT_TRUE(budget.try_charge_external(held));
    const auto release =
        ScopeGuard::Make([&] { budget.release_external(held); });
    const auto pool = storage->vec_buffer_pool();
    ASSERT_NE(nullptr, pool);
    const auto misses = pool->stats().miss;
    ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(row.data(), candidates,
                                                    qmeta, context));
    ASSERT_EQ(2U, context->result().size());
    EXPECT_EQ(2U, context->result()[0].key());
    EXPECT_FLOAT_EQ(0.0f, context->result()[0].score());
    EXPECT_EQ(1U, context->result()[1].key());
    ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(row.data(), candidates,
                                                    qmeta, grouped));
    ASSERT_EQ(1U, grouped->group_result().size());
    const auto &docs = grouped->group_result()[0].docs();
    ASSERT_EQ(2U, docs.size());
    EXPECT_EQ(2U, docs[0].key());
    EXPECT_FLOAT_EQ(0.0f, docs[0].score());
    EXPECT_EQ(1U, docs[1].key());
    EXPECT_EQ(misses, pool->stats().miss);
  }
  vector.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, BufferPoolWideAppendFitsTwoPages) {
  auto &budget = PoolPayloadBudget::get_instance();
  ASSERT_EQ(0, budget.init(64UL << 20));
  constexpr size_t dimension = 16384;
  IndexMeta meta(IndexMeta::DT_FP32, dimension);
  meta.set_metric("SquaredEuclidean", 0, Params());
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  auto storage = IndexFactory::CreateStorage("BufferStorage");
  Params params;
  ASSERT_EQ(0, streamer->init(meta, params));
  ASSERT_EQ(0, storage->init(params));
  const auto path = dir_ + "wide_writes";
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  const IndexQueryMeta qmeta(IndexMeta::DT_FP32, dimension);
  std::vector<float> row(dimension, 1.0f);
  ASSERT_EQ(0, streamer->add_with_id_impl(0, row.data(), qmeta, context));
  ASSERT_EQ(0, streamer->flush(0));
  for (int i = 0; i < 4; ++i)
    BlockEvictionQueue::get_instance().reclaim_for_allocation(1UL << 20);

  const size_t available = budget.available();
  const size_t headroom = 2 * kVectorPageSize;
  ASSERT_GT(available, headroom);
  const size_t held = available - headroom;
  ASSERT_TRUE(budget.try_charge_external(held));
  row[0] = 2.0f;
  const int append_result = streamer->add_impl(1, row.data(), qmeta, context);
  budget.release_external(held);
  ASSERT_EQ(0, append_result);

  auto provider = streamer->create_provider();
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(2U, provider->count());
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, provider->get_vector(1, block));
  EXPECT_EQ(0,
            std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
  block.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  ASSERT_EQ(0, provider->get_vector(1, block));
  EXPECT_EQ(0,
            std::memcmp(row.data(), block.data(), row.size() * sizeof(float)));
  block.reset();
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());
}

TEST_F(FlatStreamerTest, TestFilter) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TessFilter", true));
  ASSERT_EQ(0, streamer->open(storage));


  NumericalVector<float> vec(dim);
  size_t cnt = 2000;
  auto ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);
  ctx->set_topk(10U);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  std::vector<std::vector<uint64_t>> p_keys;
  p_keys.resize(1);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
    p_keys[0].push_back(i);
  }

  for (size_t j = 0; j < dim; ++j) {
    vec[j] = 100.1;
  }
  ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
  auto &results = ctx->result();
  ASSERT_EQ(10, results.size());
  ASSERT_EQ(100, results[0].key());
  ASSERT_EQ(101, results[1].key());
  ASSERT_EQ(99, results[2].key());

  auto filter_func = [](uint64_t key) {
    if (key == 100UL || key == 101UL) {
      return true;
    }
    return false;
  };
  ctx->set_filter(filter_func);

  // after set filter
  ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
  auto &results1 = ctx->result();
  ASSERT_EQ(10, results1.size());
  ASSERT_EQ(99, results1[0].key());
  ASSERT_EQ(102, results1[1].key());
  ASSERT_EQ(98, results1[2].key());

  // linear
  ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, ctx));
  auto &results2 = ctx->result();
  ASSERT_EQ(10, results2.size());
  ASSERT_EQ(99, results2[0].key());
  ASSERT_EQ(102, results2[1].key());
  ASSERT_EQ(98, results2[2].key());

  auto &results3 = ctx->result();
  ASSERT_EQ(10, results3.size());
  ASSERT_EQ(99, results3[0].key());
  ASSERT_EQ(102, results3[1].key());
  ASSERT_EQ(98, results3[2].key());
}

TEST_F(FlatStreamerTest, TestMaxIndexSize) {
  GTEST_SKIP();
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  Params params;
  constexpr size_t static dim = 128;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, dim);
  meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(0, streamer->init(meta, params));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TessMaxIndexSize", true));
  ASSERT_EQ(0, streamer->open(storage));

  size_t vsz0 = 0;
  size_t rss0 = 0;
  if (!MemoryHelper::SelfUsage(&vsz0, &rss0)) {
    // do not check if get mem usage failed
    return;
  }
  if (vsz0 > 1024 * 1024 * 1024 * 1024UL) {
    // asan mode
    return;
  }

  NumericalVector<float> vec(dim);
  size_t write_cnt1 = 10000;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  auto ctx = streamer->create_context();
  for (size_t i = 0; i < write_cnt1; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
  }
  size_t vsz1 = 0;
  size_t rss1 = 0;
  MemoryHelper::SelfUsage(&vsz1, &rss1);
  size_t increment1 = rss1 - rss0;
  // data + key + block_header
  size_t expect_size =
      write_cnt1 * 128 * 4 + write_cnt1 * 8 + write_cnt1 * 28 / 32;
  LOG_INFO("increment1: %lu, expect_size: %lu", increment1, expect_size);

  ASSERT_GT(expect_size, increment1 * 0.75f);
  ASSERT_LT(expect_size, increment1 * 1.25f);

  streamer->flush(0UL);
  streamer.reset();
}

TEST_F(FlatStreamerTest, TestCleanUp) {
  for (bool use_quantizer : {false, true}) {
    SCOPED_TRACE(use_quantizer);
    const std::string suffix = use_quantizer ? "turbo" : "legacy";
    auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
    ASSERT_NE(nullptr, streamer);

    auto storage1 = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage1);
    ASSERT_EQ(0, storage1->init(Params()));
    ASSERT_EQ(0, storage1->open(dir_ + "cleanup1_" + suffix, true));
    constexpr size_t dim1 = 32;
    IndexMeta meta1(IndexMeta::DT_FP32, dim1);
    meta1.set_metric(use_quantizer ? "InnerProduct" : "SquaredEuclidean", 0,
                     Params());
    std::vector<float> vec1(dim1, 1.0f);
    IndexQueryMeta qmeta1(IndexMeta::DT_FP32, dim1);
    std::string encoded;
    const void *data1 = vec1.data();
    std::weak_ptr<zvec::turbo::Quantizer> weak_quantizer;
    if (use_quantizer) {
      auto quantizer = IndexFactory::CreateQuantizer("Fp16Quantizer");
      ASSERT_NE(nullptr, quantizer);
      ASSERT_EQ(0, quantizer->init(meta1, Params()));
      IndexQueryMeta input_meta(IndexMeta::DT_FP32, dim1);
      ASSERT_EQ(
          0, quantizer->quantize(vec1.data(), input_meta, &encoded, &qmeta1));
      data1 = encoded.data();
      meta1 = quantizer->meta();
      meta1.set_quantizer("Fp16Quantizer", 0, Params());
      ASSERT_EQ(0, streamer->init(meta1, Params(), quantizer));
      weak_quantizer = quantizer;
    } else {
      ASSERT_EQ(0, streamer->init(meta1, Params()));
    }
    ASSERT_EQ(0, streamer->open(storage1));
    auto ctx1 = streamer->create_context();
    ASSERT_NE(nullptr, ctx1);
    ctx1->set_topk(1);
    ctx1->set_threshold(16.0f);
    ASSERT_EQ(0, streamer->add_impl(1, data1, qmeta1, ctx1));

    // close/open keeps the encoding and the existing records usable.
    ASSERT_EQ(0, streamer->close());
    EXPECT_EQ(IndexError_NoReady, streamer->search_impl(data1, qmeta1, ctx1));
    ASSERT_EQ(0, streamer->open(storage1));
    if (use_quantizer) EXPECT_FALSE(weak_quantizer.expired());
    ASSERT_EQ(0, streamer->search_impl(data1, qmeta1, ctx1));
    ASSERT_EQ(1u, ctx1->result().size());
    EXPECT_EQ(1u, ctx1->result()[0].key());
    EXPECT_FLOAT_EQ(use_quantizer ? -32.0f : 0.0f, ctx1->result()[0].score());
    EXPECT_FLOAT_EQ(use_quantizer ? -16.0f : 16.0f, ctx1->threshold());

    // Cover cleanup both after close and while the streamer is still open.
    if (!use_quantizer) ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, streamer->cleanup());
    // The test no longer owns the quantizer; neither the streamer nor its
    // closed entity should keep it alive after cleanup.
    EXPECT_TRUE(weak_quantizer.expired());
    EXPECT_EQ(!use_quantizer, ctx1->threshold_is_valid());
    EXPECT_EQ(IndexError_NoReady, streamer->search_impl(data1, qmeta1, ctx1));

    auto storage2 = IndexFactory::CreateStorage("MMapFileStorage");
    ASSERT_NE(nullptr, storage2);
    ASSERT_EQ(0, storage2->init(Params()));
    ASSERT_EQ(0, storage2->open(dir_ + "cleanup2_" + suffix, true));
    constexpr size_t dim2 = 64;
    IndexMeta meta2(IndexMeta::DT_FP32, dim2);
    meta2.set_metric("SquaredEuclidean", 0, Params());
    std::vector<float> vec2(dim2, 0.0f), query2(dim2, 0.0f);
    // The old 32-dimensional quantizer would miss this component entirely.
    vec2.back() = 4.0f;
    ASSERT_EQ(0, streamer->init(meta2, Params()));
    ASSERT_EQ(0, streamer->open(storage2));
    IndexQueryMeta qmeta2(IndexMeta::DT_FP32, dim2);
    auto ctx2 = streamer->create_context();
    ASSERT_NE(nullptr, ctx2);
    ctx2->set_topk(1);
    ASSERT_EQ(0, streamer->add_impl(2, vec2.data(), qmeta2, ctx2));
    ASSERT_EQ(0, streamer->search_impl(query2.data(), qmeta2, ctx2));
    ASSERT_EQ(1u, ctx2->result().size());
    EXPECT_EQ(2u, ctx2->result()[0].key());
    EXPECT_FLOAT_EQ(16.0f, ctx2->result()[0].score());
    // An old context can be rebound even after its quantizer expired. Its raw
    // radius is retained but is now interpreted by the legacy L2 metric.
    ASSERT_EQ(0, streamer->search_impl(query2.data(), qmeta2, ctx1));
    EXPECT_TRUE(ctx1->threshold_is_valid());
    EXPECT_FLOAT_EQ(16.0f, ctx1->raw_threshold());
    EXPECT_FLOAT_EQ(16.0f, ctx1->threshold());
    ASSERT_EQ(1u, ctx1->result().size());
    EXPECT_EQ(2u, ctx1->result()[0].key());
    ASSERT_EQ(0, streamer->close());
    ASSERT_EQ(0, streamer->cleanup());
  }
}

TEST_F(FlatStreamerTest, TestBloomFilter) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_TRUE(streamer != nullptr);

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  Params stg_params;
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestBloomFilter", true));
  Params params;
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));

  NumericalVector<float> vec(dim);
  auto ctx = streamer->create_context();
  ASSERT_NE(nullptr, ctx);
  ctx->set_topk(10U);
  size_t cnt = 5000;
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
    if ((i + 1) % 10 == 0) {
      ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, ctx));
      auto &results = ctx->result();
      ASSERT_EQ(10, results.size());
    }
  }
}

TEST_F(FlatStreamerTest, TestGroup) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(streamer, nullptr);

  Params params;
  Params stg_params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestGroup.index", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t doc_cnt = 5000U;
  NumericalVector<float> vec(dim);
  IndexQueryMeta qmeta(IndexMeta::DT_FP32, dim);

  for (size_t i = 0; i < doc_cnt; i++) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i / 10.0;
    }
    streamer->add_impl(i, vec.data(), qmeta, ctx);
  }

  size_t group_topk = 20;
  uint64_t total_time = 0;

  auto groupby_func = [](uint64_t key) {
    uint32_t group_id = key / 10 % 10;

    // std::cout << "key: " << key << ", group id: " << group_id << std::endl;

    return std::string("g_") + std::to_string(group_id);
  };

  size_t group_num = 5;

  ctx->set_group_params(group_num, group_topk);
  ctx->set_group_by(groupby_func);

  size_t query_value = doc_cnt / 2;
  for (size_t j = 0; j < dim; ++j) {
    vec[j] = query_value * 1.0 / 10 + 0.1f;
  }

  auto t1 = Realtime::MicroSeconds();
  ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, 1, ctx));
  auto t2 = Realtime::MicroSeconds();

  total_time += t2 - t1;
  std::cout << "Total time: " << total_time << std::endl;

  auto &group_result = ctx->group_result();

  for (uint32_t i = 0; i < group_result.size(); ++i) {
    const std::string &group_id = group_result[i].group_id();
    auto &result = group_result[i].docs();

    ASSERT_GT(result.size(), 0);
    std::cout << "Group ID: " << group_id << std::endl;

    for (uint32_t j = 0; j < result.size(); ++j) {
      std::cout << "\tKey: " << result[j].key() << std::fixed
                << std::setprecision(3) << ", Score: " << result[j].score()
                << std::endl;
    }
  }

  // do linear search by p_keys test
  auto groupby_func_linear = [](uint64_t key) {
    uint32_t group_id = key % 10;

    return std::string("g_") + std::to_string(group_id);
  };

  auto linear_pk_ctx = streamer->create_context();

  linear_pk_ctx->set_group_params(group_num, group_topk);
  linear_pk_ctx->set_group_by(groupby_func_linear);

  std::vector<std::vector<uint64_t>> p_keys;
  p_keys.resize(1);
  p_keys[0] = {4, 3, 2, 1, 5, 6, 7, 8, 9, 10};

  ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(vec.data(), p_keys, qmeta,
                                                  linear_pk_ctx));
  auto &linear_by_pkeys_group_result = linear_pk_ctx->group_result();
  ASSERT_EQ(linear_by_pkeys_group_result.size(), group_num);

  for (uint32_t i = 0; i < linear_by_pkeys_group_result.size(); ++i) {
    const std::string &group_id = linear_by_pkeys_group_result[i].group_id();
    auto &result = linear_by_pkeys_group_result[i].docs();

    ASSERT_GT(result.size(), 0);
    std::cout << "Group ID: " << group_id << std::endl;

    for (uint32_t j = 0; j < result.size(); ++j) {
      std::cout << "\tKey: " << result[j].key() << std::fixed
                << std::setprecision(3) << ", Score: " << result[j].score()
                << std::endl;
    }

    ASSERT_EQ(10 - i, result[0].key());
  }
}

TEST_F(FlatStreamerTest, TestAddAndSearchWithID) {
  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(streamer, nullptr);

  Params params;
  Params stg_params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestGroup.index", true));
  ASSERT_EQ(0, streamer->init(*index_meta_ptr_, params));
  ASSERT_EQ(0, streamer->open(storage));
  auto ctx = streamer->create_context();
  auto linear_ctx = streamer->create_context();
  auto knn_ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 20000U;
  NumericalVector<float> vec(dim);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i += 2) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_with_id_impl(i, vec.data(), qmeta, ctx);
  }
  for (size_t i = 1; i < cnt; i += 2) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    streamer->add_with_id_impl(i, vec.data(), qmeta, ctx);
  }
  // streamer->print_debug_info();
  size_t topk = 200;
  linear_ctx->set_topk(topk);
  knn_ctx->set_topk(topk);
  uint64_t knn_total_time = 0;
  uint64_t linear_total_time = 0;
  int total_hits = 0;
  int total_cnts = 0;
  int topk1_hits = 0;
  for (size_t i = 0; i < cnt; i += 100) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    auto t1 = Realtime::MicroSeconds();
    ASSERT_EQ(0, streamer->search_impl(vec.data(), qmeta, knn_ctx));
    auto t2 = Realtime::MicroSeconds();
    ASSERT_EQ(0, streamer->search_bf_impl(vec.data(), qmeta, linear_ctx));
    auto t3 = Realtime::MicroSeconds();
    knn_total_time += t2 - t1;
    linear_total_time += t3 - t2;
    auto &knn_result = knn_ctx->result();
    ASSERT_EQ(topk, knn_result.size());
    topk1_hits += i == knn_result[0].key();
    auto &linear_result = linear_ctx->result();
    ASSERT_EQ(topk, linear_result.size());
    ASSERT_EQ(i, linear_result[0].key());
    for (size_t k = 0; k < topk; ++k) {
      total_cnts++;
      for (size_t j = 0; j < topk; ++j) {
        if (linear_result[j].key() == knn_result[k].key()) {
          total_hits++;
          break;
        }
      }
    }
  }
  float recall = total_hits * 1.0f / total_cnts;
  float topk1_recall = topk1_hits * 100.0f / cnt;
#if 1
  printf(
      "knnTotalTime=%zu linearTotalTime=%zu totalHits=%d totalCnts=%d "
      "R@%zd=%f R@1=%f\n",
      (size_t)knn_total_time, (size_t)linear_total_time, total_hits, total_cnts,
      topk, recall, topk1_recall);
#endif
  EXPECT_GT(recall, 0.80f);
  EXPECT_GT(topk1_recall, 0.80f);
}

TEST_F(FlatStreamerTest, TestAddAndSearchWithID2) {
  IndexStreamer::Pointer write_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(write_streamer, nullptr);

  Params write_params;
  Params write_stg_params;
  auto write_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, write_storage->init(write_stg_params));
  ASSERT_EQ(0, write_storage->open(dir_ + "TestGroup.index", true));
  ASSERT_EQ(0, write_streamer->init(*index_meta_ptr_, write_params));
  ASSERT_EQ(0, write_streamer->open(write_storage));
  auto ctx = write_streamer->create_context();
  ASSERT_TRUE(!!ctx);

  size_t cnt = 20000U;
  NumericalVector<float> vec(dim);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, dim);
  for (size_t i = 0; i < cnt; i += 2) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_with_id_impl(i, vec.data(), qmeta, ctx);
  }
  for (size_t i = 1; i < cnt; i += 2) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i;
    }
    write_streamer->add_with_id_impl(i, vec.data(), qmeta, ctx);
  }
  write_streamer->flush(0UL);
  write_streamer->close();
  write_streamer.reset();
  write_storage->close();

  IndexStreamer::Pointer read_streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  Params read_params;
  read_params.set(PARAM_FLAT_USE_ID_MAP, false);
  Params read_stg_params;
  auto read_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_EQ(0, read_storage->init(read_stg_params));
  ASSERT_EQ(0, read_storage->open(dir_ + "TestGroup.index", true));
  ASSERT_EQ(0, read_streamer->init(*index_meta_ptr_, read_params));
  ASSERT_EQ(0, read_streamer->open(read_storage));
  auto linear_ctx = read_streamer->create_context();
  auto knn_ctx = read_streamer->create_context();
  size_t topk = 200;
  linear_ctx->set_topk(topk);
  knn_ctx->set_topk(topk);
  uint64_t knn_total_time = 0;
  uint64_t linear_total_time = 0;
  int total_hits = 0;
  int total_cnts = 0;
  int topk1_hits = 0;
  for (size_t i = 0; i < cnt; i += 100) {
    for (size_t j = 0; j < dim; ++j) {
      vec[j] = i + 0.1f;
    }
    auto t1 = Realtime::MicroSeconds();
    ASSERT_EQ(0, read_streamer->search_impl(vec.data(), qmeta, knn_ctx));
    auto t2 = Realtime::MicroSeconds();
    ASSERT_EQ(0, read_streamer->search_bf_impl(vec.data(), qmeta, linear_ctx));
    auto t3 = Realtime::MicroSeconds();
    knn_total_time += t2 - t1;
    linear_total_time += t3 - t2;
    auto &knn_result = knn_ctx->result();
    ASSERT_EQ(topk, knn_result.size());
    topk1_hits += i == knn_result[0].key();
    auto &linear_result = linear_ctx->result();
    ASSERT_EQ(topk, linear_result.size());
    ASSERT_EQ(i, linear_result[0].key());
    for (size_t k = 0; k < topk; ++k) {
      total_cnts++;
      for (size_t j = 0; j < topk; ++j) {
        if (linear_result[j].key() == knn_result[k].key()) {
          total_hits++;
          break;
        }
      }
    }
  }
  std::cout << "knnTotalTime: " << knn_total_time << std::endl;
  std::cout << "linearTotalTime: " << linear_total_time << std::endl;
  float recall = total_hits * 1.0f / total_cnts;
  float topk1_recall = topk1_hits * 100.0f / cnt;
#if 0
    printf("knnTotalTime=%zd linearTotalTime=%zd totalHits=%d totalCnts=%d "
           "R@%zd=%f R@1=%f cost=%f\n",
           knnTotalTime, linearTotalTime, totalHits, totalCnts, topk, recall,
           topk1Recall, cost);
#endif
  EXPECT_GT(recall, 0.80f);
  EXPECT_GT(topk1_recall, 0.80f);
}

// Test Flat + INT8 quantization + rotation end-to-end
TEST_F(FlatStreamerTest, TestInt8WithRotate) {
  constexpr size_t kTestDim = 128;
  constexpr size_t kCnt = 2000U;
  constexpr size_t kTopk = 10;

  IndexStreamer::Pointer streamer =
      IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);

  Params params;

  IndexMeta index_meta_raw(IndexMeta::DataType::DT_FP32, kTestDim);
  index_meta_raw.set_metric("SquaredEuclidean", 0, Params());

  // Create INT8 converter with rotation enabled
  Params converter_params;
  converter_params.set("integer_streaming.converter.enable_rotate", true);
  auto converter = IndexFactory::CreateConverter("Int8StreamingConverter");
  ASSERT_NE(nullptr, converter);
  ASSERT_EQ(0, converter->init(index_meta_raw, converter_params));

  IndexMeta index_meta = converter->meta();

  auto reformer = IndexFactory::CreateReformer(index_meta.reformer_name());
  ASSERT_NE(nullptr, reformer);
  ASSERT_EQ(0, reformer->init(index_meta.reformer_params()));

  Params stg_params;
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(stg_params));
  ASSERT_EQ(0, storage->open(dir_ + "TestInt8WithRotate.index", true));
  ASSERT_EQ(0, streamer->init(index_meta, params));
  ASSERT_EQ(0, streamer->open(storage));

  // Add 2000 vectors
  auto ctx = streamer->create_context();
  ASSERT_TRUE(!!ctx);
  IndexQueryMeta qmeta(IndexMeta::DataType::DT_FP32, kTestDim);

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (size_t i = 0; i < kCnt; i++) {
    NumericalVector<float> vec(kTestDim);
    for (size_t j = 0; j < kTestDim; ++j) vec[j] = dist(gen);

    std::string new_vec;
    IndexQueryMeta new_meta;
    ASSERT_EQ(0, reformer->convert(vec.data(), qmeta, &new_vec, &new_meta));
    ASSERT_EQ(0, streamer->add_impl(i, new_vec.data(), new_meta, ctx));
  }

  streamer->flush(0UL);
  streamer.reset();
  storage.reset();

  // Reopen: reformer should auto-detect rotator from storage
  auto storage2 = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage2);
  ASSERT_EQ(0, storage2->init(stg_params));
  ASSERT_EQ(0, storage2->open(dir_ + "TestInt8WithRotate.index", false));

  auto streamer2 = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer2);
  ASSERT_EQ(0, streamer2->init(index_meta, params));
  ASSERT_EQ(0, streamer2->open(storage2));

  auto reformer2 = IndexFactory::CreateReformer(index_meta.reformer_name());
  ASSERT_NE(nullptr, reformer2);
  ASSERT_EQ(0, reformer2->init(index_meta.reformer_params()));
  ASSERT_EQ(0, reformer2->load(storage2));

  // Search: verify results are non-empty
  auto knn_ctx = streamer2->create_context();
  knn_ctx->set_topk(kTopk);
  auto linear_ctx = streamer2->create_context();
  linear_ctx->set_topk(kTopk);

  NumericalVector<float> query(kTestDim);
  for (size_t j = 0; j < kTestDim; ++j) query[j] = dist(gen);

  std::string new_query;
  IndexQueryMeta new_qmeta;
  ASSERT_EQ(0,
            reformer2->transform(query.data(), qmeta, &new_query, &new_qmeta));
  ASSERT_EQ(0, streamer2->search_impl(new_query.data(), new_qmeta, knn_ctx));
  ASSERT_EQ(0,
            streamer2->search_bf_impl(new_query.data(), new_qmeta, linear_ctx));

  EXPECT_EQ(kTopk, knn_ctx->result().size());
  EXPECT_EQ(kTopk, linear_ctx->result().size());
}

TEST_F(FlatStreamerTest, TurboCandidateDirectOutputMatchesOrdinarySearch) {
  constexpr size_t kCount = 32;
  constexpr size_t kTopk = 10;
  for (const char *name : {"Fp16Quantizer", "Fp32Quantizer"}) {
    for (const char *metric : {"SquaredEuclidean", "InnerProduct"}) {
      for (size_t dimension : {128U, 960U}) {
        SCOPED_TRACE(name);
        SCOPED_TRACE(metric);
        SCOPED_TRACE(dimension);
        IndexMeta raw_meta(IndexMeta::DT_FP32, dimension);
        raw_meta.set_metric(metric, 0, Params());
        auto quantizer = IndexFactory::CreateQuantizer(name);
        ASSERT_NE(nullptr, quantizer);
        ASSERT_EQ(0, quantizer->init(raw_meta, Params()));
        IndexMeta meta = quantizer->meta();
        meta.set_quantizer(name, 0, Params());
        Params params;
        params.set(PARAM_FLAT_USE_CONTIGUOUS_MEMORY, true);
        auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
        ASSERT_NE(nullptr, streamer);
        ASSERT_EQ(0, streamer->init(meta, params, quantizer));
        auto storage = IndexFactory::CreateStorage("MMapFileStorage");
        ASSERT_NE(nullptr, storage);
        ASSERT_EQ(0, storage->init(Params()));
        const std::string path =
            dir_ + "direct_" + name + metric + std::to_string(dimension);
        ASSERT_EQ(0, storage->open(path, true));
        ASSERT_EQ(0, streamer->open(storage));
        auto context = streamer->create_context();
        ASSERT_NE(nullptr, context);
        std::vector<float> query(dimension, 0.371f);
        std::string query_code;
        IndexQueryMeta qmeta;
        ASSERT_EQ(
            0, quantizer->quantize(
                   query.data(), IndexQueryMeta(IndexMeta::DT_FP32, dimension),
                   &query_code, &qmeta));
        std::vector<float> row(dimension);
        std::string code(quantizer->quantized_datapoint_vector_length(), '\0');
        std::vector<std::string> row_codes(kCount);
        for (size_t id = 0; id < kCount; ++id) {
          // Duplicate pairs exercise ties, including the selection cutoff.
          for (size_t d = 0; d < dimension; ++d) {
            row[d] = float(((id / 2) * 37 + d * 13) % 251) / 129.3f;
          }
          quantizer->quantize_data(row.data(), code.data());
          row_codes[id] = code;
          ASSERT_EQ(
              0, streamer->add_with_id_impl(id, code.data(), qmeta, context));
        }
        ASSERT_EQ(0, streamer->flush(0));
        ASSERT_EQ(0, streamer->close());
        ASSERT_EQ(0, streamer->open(storage));
        auto *flat = dynamic_cast<FlatStreamer<32> *>(streamer.get());
        ASSERT_NE(nullptr, flat);
        ASSERT_NE(nullptr, flat->quantizer());
        const auto *entity =
            dynamic_cast<const FlatContiguousStreamerEntity *>(&flat->entity());
        ASSERT_NE(nullptr, entity);
        ASSERT_TRUE(entity->is_contiguous());
        context = streamer->create_context();
        ASSERT_NE(nullptr, context);
        context->set_topk(kTopk);
        for (size_t count : {11U, 14U, 26U, 32U}) {
          SCOPED_TRACE(count);
          std::vector<uint64_t> keys(count);
          for (size_t i = 0; i < count; ++i) keys[i] = (i * 7) % kCount;
          std::vector<const void *> pointers(count);
          std::vector<float> distances(count), score_by_key(kCount);
          for (size_t i = 0; i < count; ++i) {
            pointers[i] = row_codes[keys[i]].data();
          }
          flat->quantizer()->calc_distance_dp_query_batch(
              pointers.data(), static_cast<int>(count), query_code.data(),
              distances.data());
          for (size_t i = 0; i < count; ++i) {
            score_by_key[keys[i]] = distances[i];
          }
          std::sort(distances.begin(), distances.end());
          ASSERT_EQ(0, streamer->search_bf_by_p_keys_impl(
                           query_code.data(), {keys}, qmeta, 1, context));
          const auto expected = context->result();
          ASSERT_EQ(kTopk, expected.size());
          std::vector<bool> ordinary_seen(kCount, false);
          for (size_t rank = 0; rank < kTopk; ++rank) {
            const uint64_t key = expected[rank].key();
            ASSERT_LT(key, kCount);
            ASSERT_NE(keys.end(), std::find(keys.begin(), keys.end(), key));
            EXPECT_FALSE(ordinary_seen[key]);
            ordinary_seen[key] = true;
            EXPECT_FLOAT_EQ(distances[rank], expected[rank].score());
            EXPECT_FLOAT_EQ(score_by_key[key], expected[rank].score());
          }
          for (bool return_scores : {false, true, false}) {
            std::vector<int64_t> ids(kTopk + 1, -2);
            std::vector<float> scores(kTopk + 1, -123.0f);
            // Call the direct operation itself: an Index-level fallback
            // must not make this regression test pass accidentally.
            ASSERT_EQ(0, flat->search_by_p_keys_fast(
                             query_code.data(), keys, ids.data(),
                             return_scores ? scores.data() : nullptr, kTopk,
                             qmeta, context));
            std::vector<bool> seen(kCount, false);
            for (size_t rank = 0; rank < kTopk; ++rank) {
              ASSERT_GE(ids[rank], 0);
              ASSERT_LT(static_cast<uint64_t>(ids[rank]), kCount);
              const uint64_t key = static_cast<uint64_t>(ids[rank]);
              ASSERT_NE(keys.end(), std::find(keys.begin(), keys.end(), key));
              EXPECT_FALSE(seen[key]);
              seen[key] = true;
              // Equal-score IDs may differ between collectors. Check each
              // returned ID's actual distance and rank, even without scores.
              EXPECT_FLOAT_EQ(distances[rank], score_by_key[key]);
              if (return_scores) {
                EXPECT_FLOAT_EQ(score_by_key[key], scores[rank]);
              }
            }
            EXPECT_EQ(-2, ids[kTopk]);
            EXPECT_FLOAT_EQ(-123.0f, scores[kTopk]);
          }
          keys[0] = kCount;
          std::vector<int64_t> ids(kTopk, -2);
          std::vector<float> scores(kTopk, -123.0f);
          EXPECT_EQ(IndexError_NotImplemented,
                    flat->search_by_p_keys_fast(query_code.data(), keys,
                                                ids.data(), scores.data(),
                                                kTopk, qmeta, context));
          EXPECT_EQ(std::vector<int64_t>(kTopk, -2), ids);
          EXPECT_EQ(std::vector<float>(kTopk, -123.0f), scores);
        }
        ASSERT_EQ(0, streamer->close());
        ASSERT_EQ(0, storage->close());
      }
    }
  }
}

// The streamer computes distances with the turbo quantizer.
TEST_F(FlatStreamerTest, TestTurboQuantizerAddAndSearch) {
  const size_t raw_dim = 24;
  const size_t doc_count = 500;
  const uint32_t topk = 10;

  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::vector<float>> data(doc_count);
  for (auto &vec : data) {
    vec.resize(raw_dim);
    for (auto &v : vec) {
      v = dist(gen);
    }
  }

  IndexMeta raw_meta;
  raw_meta.set_meta(IndexMeta::DataType::DT_FP32, raw_dim);
  raw_meta.set_metric("Cosine", 0, Params());

  auto quantizer = IndexFactory::CreateQuantizer("Fp32Quantizer");
  ASSERT_NE(nullptr, quantizer);
  ASSERT_EQ(0, quantizer->init(raw_meta, Params()));

  IndexMeta meta = quantizer->meta();
  meta.set_quantizer("Fp32Quantizer", 0, Params());

  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  Params params;
  ASSERT_EQ(0, streamer->init(meta, params, quantizer));

  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(dir_ + "Test/TurboQuantizer", true));
  ASSERT_EQ(0, streamer->open(storage));

  auto context = streamer->create_context();
  ASSERT_TRUE(!!context);
  context->set_topk(topk);

  // Quantized record layout meta (identical to the query layout for FP32)
  IndexQueryMeta record_qmeta;
  {
    std::string tmp;
    IndexQueryMeta raw_qmeta(IndexMeta::DT_FP32, raw_dim);
    ASSERT_EQ(
        0, quantizer->quantize(data[0].data(), raw_qmeta, &tmp, &record_qmeta));
  }

  // Add quantized datapoints, keep the codes for the reference distances
  size_t code_bytes = quantizer->quantized_datapoint_vector_length();
  ASSERT_EQ(code_bytes, meta.element_size());
  std::vector<std::string> codes(doc_count);
  for (size_t i = 0; i < doc_count; ++i) {
    codes[i].resize(code_bytes);
    quantizer->quantize_data(data[i].data(), &codes[i][0]);
    ASSERT_EQ(0, streamer->add_impl(i, codes[i].data(), record_qmeta, context));
  }

  std::vector<std::vector<float>> queries(5);
  for (auto &query : queries) {
    query.resize(raw_dim);
    for (auto &v : query) {
      v = dist(gen);
    }
  }
  for (const auto &query : queries) {
    IndexQueryMeta raw_qmeta(IndexMeta::DT_FP32, raw_dim);
    std::string quantized;
    IndexQueryMeta turbo_qmeta;
    ASSERT_EQ(0, quantizer->quantize(query.data(), raw_qmeta, &quantized,
                                     &turbo_qmeta));
    ASSERT_EQ(0, streamer->search_impl(quantized.data(), turbo_qmeta, context));

    // Reference topk with the quantizer scalar distance
    std::vector<std::pair<float, uint64_t>> ref(doc_count);
    for (size_t i = 0; i < doc_count; ++i) {
      ref[i] = {
          quantizer->calc_distance_dp_query(codes[i].data(), quantized.data()),
          i};
    }
    std::partial_sort(ref.begin(), ref.begin() + topk, ref.end());

    auto &actual = context->result();
    ASSERT_EQ(topk, actual.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ(ref[i].second, actual[i].key());
      EXPECT_NEAR(ref[i].first, actual[i].score(),
                  1e-4f * std::fabs(ref[i].first) + 1e-5f);
    }
  }

  // Filtered search goes through the scalar quantizer path
  {
    context->set_filter([](uint64_t key) { return (key % 2 == 0); });
    const auto &query = queries[0];
    IndexQueryMeta raw_qmeta(IndexMeta::DT_FP32, raw_dim);
    std::string quantized;
    IndexQueryMeta turbo_qmeta;
    ASSERT_EQ(0, quantizer->quantize(query.data(), raw_qmeta, &quantized,
                                     &turbo_qmeta));
    ASSERT_EQ(0, streamer->search_impl(quantized.data(), turbo_qmeta, context));

    std::vector<std::pair<float, uint64_t>> ref;
    for (size_t i = 1; i < doc_count; i += 2) {
      ref.emplace_back(
          quantizer->calc_distance_dp_query(codes[i].data(), quantized.data()),
          i);
    }
    std::partial_sort(ref.begin(), ref.begin() + topk, ref.end());

    auto &actual = context->result();
    ASSERT_EQ(topk, actual.size());
    for (size_t i = 0; i < topk; ++i) {
      EXPECT_EQ(1UL, actual[i].key() % 2);
      EXPECT_EQ(ref[i].second, actual[i].key());
      EXPECT_NEAR(ref[i].first, actual[i].score(),
                  1e-4f * std::fabs(ref[i].first) + 1e-5f);
    }
  }

  streamer->flush(0UL);
  streamer.reset();
}

// A streamer without the quantizer must refuse to open storage written by a
// quantizer-backed streamer when the stored meta and the opening meta differ
// only in quantizer_name (all other compared fields identical). Without the
// quantizer_name check in load_linear_meta this open would succeed and
// silently compute wrong distances over the affine-encoded records.
TEST_F(FlatStreamerTest, TestQuantizerNameGuardOnOpen) {
  const size_t raw_dim = 24;
  const size_t doc_count = 32;
  const std::string path = dir_ + "Test/QuantizerNameGuard";

  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::vector<float>> data(doc_count);
  for (auto &vec : data) {
    vec.resize(raw_dim);
    for (auto &v : vec) {
      v = dist(gen);
    }
  }

  IndexMeta raw_meta;
  raw_meta.set_meta(IndexMeta::DataType::DT_FP32, raw_dim);
  raw_meta.set_metric("SquaredEuclidean", 0, Params());

  auto quantizer = IndexFactory::CreateQuantizer("Int8Quantizer");
  ASSERT_NE(nullptr, quantizer);
  ASSERT_EQ(0, quantizer->init(raw_meta, Params()));
  const size_t extra_meta_size = quantizer->meta().extra_meta_size();
  ASSERT_LT(0U, extra_meta_size);

  // quantizer-backed streamer writes the storage
  IndexMeta quant_meta = quantizer->meta();
  quant_meta.set_quantizer("Int8Quantizer", 0, Params());
  auto streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, streamer);
  ASSERT_EQ(0, streamer->init(quant_meta, Params(), quantizer));
  auto storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init(Params()));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  {
    auto context = streamer->create_context();
    ASSERT_TRUE(!!context);
    context->set_topk(1);
    std::string code;
    IndexQueryMeta qmeta;
    IndexQueryMeta raw_qmeta(IndexMeta::DT_FP32, raw_dim);
    ASSERT_EQ(0, quantizer->quantize(data[0].data(), raw_qmeta, &code, &qmeta));
    for (size_t i = 0; i < doc_count; ++i) {
      code.resize(quantizer->quantized_datapoint_vector_length());
      quantizer->quantize_data(data[i].data(), &code[0]);
      ASSERT_EQ(0, streamer->add_impl(i, code.data(), qmeta, context));
    }
    streamer->flush(0UL);
  }
  streamer.reset();

  // plain meta matching every previously compared field: same data type,
  // dimension, element size and metric name - only the quantizer name
  // differs. The open must be rejected.
  IndexMeta plain_meta;
  plain_meta.set_meta(IndexMeta::DataType::DT_INT8, raw_dim);
  plain_meta.set_extra_meta_size(extra_meta_size);
  plain_meta.set_metric("SquaredEuclidean", 0, Params());
  ASSERT_EQ(quant_meta.data_type(), plain_meta.data_type());
  ASSERT_EQ(quant_meta.dimension(), plain_meta.dimension());
  ASSERT_EQ(quant_meta.element_size(), plain_meta.element_size());
  ASSERT_EQ(quant_meta.metric_name(), plain_meta.metric_name());
  ASSERT_STRNE(quant_meta.quantizer_name().c_str(),
               plain_meta.quantizer_name().c_str());

  auto plain_streamer = IndexFactory::CreateStreamer("FlatStreamer");
  ASSERT_NE(nullptr, plain_streamer);
  ASSERT_EQ(0, plain_streamer->init(plain_meta, Params()));
  auto plain_storage = IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, plain_storage);
  ASSERT_EQ(0, plain_storage->init(Params()));
  ASSERT_EQ(0, plain_storage->open(path, false));
  EXPECT_NE(0, plain_streamer->open(plain_storage));
  plain_streamer.reset();
}

#if defined(__GNUC__) || defined(__GNUG__)
#pragma GCC diagnostic pop
#endif
