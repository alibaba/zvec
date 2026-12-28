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

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <set>
#include <tuple>
#include <gtest/gtest.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/interface/index_factory.h>
#include <zvec/core/interface/index_param_builders.h>
#include "algorithm/hnsw/hnsw_params.h"
#include "mixed_reducer/mixed_reducer_params.h"
#include "mixed_reducer/mixed_streamer_reducer.h"
#include "../../ailego/buffer/pool_payload_budget.h"

namespace zvec::core_interface {
namespace {
constexpr uint32_t kDimension = 16;
using StorageType = StorageOptions::StorageType;
using Mode = std::tuple<IndexType, bool, bool, bool>;

void InitPoolBudget() {
  ailego::PoolPayloadBudget::get_instance().init(2LL * 1024 * 1024 * 1024);
}

testing::AssertionResult CountsAre(const Index::Pointer &index, uint32_t slots,
                                   uint32_t vectors) {
  const auto docs = index->get_doc_count();
  const auto span = index->get_slot_count();
  const auto values = index->get_vector_count();
  if (docs == slots && span == slots && values == vectors)
    return testing::AssertionSuccess();
  return testing::AssertionFailure()
         << "Expected " << slots << " documents/slots and " << vectors
         << " vectors, got " << docs << " documents, " << span << " slots and "
         << values << " vectors";
}

template <typename Provider>
void ExpectKeys(const Provider &provider, const std::set<uint64_t> &expected) {
  ASSERT_NE(nullptr, provider);
  auto iter = provider->create_iterator();
  std::set<uint64_t> keys;
  for (; iter->is_valid(); iter->next()) keys.insert(iter->key());
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(expected, keys);
}

template <typename Provider>
void ExpectStableCount(const Provider &provider) {
  auto iter = provider->create_iterator();
  size_t count = 0;
  for (; iter->is_valid(); iter->next()) ++count;
  EXPECT_EQ(0, iter->status());
  // Repeated reads must agree with iteration.
  EXPECT_EQ(count, provider->count());
  EXPECT_EQ(count, provider->count());
}

template <typename Provider>
void ExpectSlots(const Provider &provider, uint32_t count,
                 const std::set<uint64_t> &filled = {}) {
  ASSERT_NE(nullptr, provider);
  auto slots = provider->create_slot_iterator();
  for (uint32_t row = 0; row < count; ++row) {
    ASSERT_TRUE(slots->is_valid()) << row;
    EXPECT_EQ(filled.count(row) ? uint64_t(row) : UINT64_MAX, slots->key())
        << row;
    slots->next();
  }
  EXPECT_FALSE(slots->is_valid());
  EXPECT_EQ(0, slots->status());
}

void ExpectDenseValue(const Index::Pointer &index, uint32_t row,
                      float expected) {
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index->fetch(row, &fetched)) << row;
  const auto &data = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  ASSERT_EQ(kDimension * sizeof(float), data.size());
  float value;
  std::memcpy(&value, data.data(), sizeof(value));
  EXPECT_FLOAT_EQ(expected, value) << row;
}

TEST(NativeInsertionModeTest, ReinitRestoresDefaultKeyMode) {
  auto streamer = core::IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_NE(nullptr, streamer);
  core::IndexMeta meta(core::IndexMeta::DT_FP32, kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params());
  ailego::Params positional;
  positional.set(core::PARAM_HNSW_STREAMER_USE_ID_MAP, false);
  ASSERT_EQ(0, streamer->init(meta, positional));
  ASSERT_EQ(0, streamer->cleanup());
  ASSERT_EQ(0, streamer->init(meta, {}));

  const std::string path = "test_native_insertion_reinit.index";
  std::filesystem::remove_all(path);
  auto storage = core::IndexFactory::CreateStorage("MMapFileStorage");
  ASSERT_NE(nullptr, storage);
  ASSERT_EQ(0, storage->init({}));
  ASSERT_EQ(0, storage->open(path, true));
  ASSERT_EQ(0, streamer->open(storage));
  auto context = streamer->create_context();
  ASSERT_NE(nullptr, context);
  float vector[kDimension]{};
  core::IndexQueryMeta query_meta(core::IndexMeta::DT_FP32, kDimension);
  ASSERT_EQ(0,
            streamer->add_impl(uint64_t{1} << 40, vector, query_meta, context));
  EXPECT_EQ(core::IndexError_Unsupported,
            streamer->add_with_id_impl(0, vector, query_meta, context));
  ASSERT_EQ(0, streamer->close());
  ASSERT_EQ(0, storage->close());

  auto reopened = core::IndexFactory::CreateStreamer("HnswStreamer");
  ASSERT_EQ(0, reopened->init(meta, positional));
  ASSERT_EQ(0, storage->open(path, false));
  EXPECT_EQ(core::IndexError_Mismatch, reopened->open(storage));
  ASSERT_EQ(0, storage->close());
  std::filesystem::remove_all(path);
}

class NodePresenceFixture : public testing::TestWithParam<Mode> {
 protected:
  explicit NodePresenceFixture(bool sparse)
      : sparse_(sparse),
        path_(sparse ? "test_sparse_node_presence" : "test_node_presence") {}

  void SetUp() override {
    InitPoolBudget();
    std::filesystem::remove_all(path_);
    std::filesystem::create_directory(path_);
    open(true);
  }

  void TearDown() override {
    index_.reset();
    std::filesystem::remove_all(path_);
  }

  BaseIndexParam::Pointer param() const {
    auto build = [&](auto builder) {
      return builder.with_is_sparse(sparse_)
          .with_dimension(sparse_ ? 0 : kDimension)
          .with_metric_type(sparse_ ? MetricType::kInnerProduct
                                    : MetricType::kL2sq)
          .with_data_type(DataType::DT_FP32)
          .with_use_id_map(mapped_)
          .with_use_contiguous_memory(std::get<3>(GetParam()))
          .build();
    };
    if (kind_ == IndexType::kFlat) return build(FlatIndexParamBuilder());
    if (kind_ == IndexType::kHNSW) return build(HNSWIndexParamBuilder());
    return build(VamanaIndexParamBuilder());
  }

  void open(bool create, bool read_only = false) {
    index_ = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(index_, nullptr);
    EXPECT_EQ(0U, index_->get_slot_count());
    EXPECT_EQ(nullptr, index_->create_index_provider());
    ASSERT_EQ(0, index_->open(path_ + "/index", {storage_, create, read_only}));
  }

  void reopen(bool create = false, bool read_only = false) {
    ASSERT_EQ(0, index_->close());
    open(create, read_only);
  }

  void expect_opposite_mode_rejected() {
    auto opposite = param();
    opposite->use_id_map = !mapped_;
    auto index = IndexFactory::CreateAndInitIndex(*opposite);
    ASSERT_NE(nullptr, index);
    EXPECT_EQ(core::IndexError_Mismatch,
              index->open(path_ + "/index", {storage_, false}));
  }

  void open_source(Index::Pointer &source, int id, bool create = true) {
    source = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(0, source->open(path_ + "/source" + std::to_string(id),
                              {storage_, create}));
  }

  void open_all_null_source(Index::Pointer &source) {
    ASSERT_NO_FATAL_FAILURE(open_source(source, 0));
    ASSERT_EQ(0, source->add({NullVector{}}, 5));
    ASSERT_EQ(0, source->close());
    open_source(source, 0, false);
  }

  BaseIndexQueryParam::Pointer query_param() const {
    BaseIndexQueryParam::Pointer params;
    if (kind_ == IndexType::kFlat)
      params = std::make_shared<FlatQueryParam>();
    else if (kind_ == IndexType::kHNSW)
      params = std::make_shared<HNSWQueryParam>();
    else
      params = std::make_shared<VamanaQueryParam>();
    params->topk = 10;
    return params;
  }

  BaseIndexQueryParam::Pointer filtered_query(
      const std::set<uint64_t> &expected) const {
    auto params = query_param();
    params->filter = std::make_shared<IndexFilter>();
    params->filter->set([expected](uint64_t key) {
      EXPECT_EQ(1U, expected.count(key)) << key;
      return false;
    });
    return params;
  }

  const IndexType kind_ = std::get<0>(GetParam());
  const bool mapped_ = std::get<1>(GetParam());
  const StorageType storage_ =
      std::get<2>(GetParam()) ? StorageType::kMMAP : StorageType::kBufferPool;
  const bool sparse_;
  const std::string path_;
  Index::Pointer index_;
};

class NodePresenceTest : public NodePresenceFixture {
 protected:
  NodePresenceTest() : NodePresenceFixture(false) {}

  void insert(uint32_t id) {
    std::vector<float> vector(kDimension, float(id));
    ASSERT_EQ(0, index_->add({DenseVector{vector.data()}}, id));
  }

  void check(const std::set<uint64_t> &expected) {
    ASSERT_NE(index_, nullptr);
    EXPECT_TRUE(CountsAre(index_, 6, expected.size()));
    auto provider = index_->create_index_provider();
    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(expected.size(), provider->count());
    EXPECT_EQ(6U, provider->slot_count());
    auto iter = provider->create_iterator();
    std::set<uint64_t> seen;
    for (; iter->is_valid(); iter->next()) {
      EXPECT_NE(iter->data(), nullptr);
      seen.insert(iter->key());
    }
    EXPECT_EQ(0, iter->status());
    EXPECT_EQ(expected, seen);
    for (uint32_t id = 0; id < 8; ++id) {
      VectorDataBuffer buffer;
      auto ret = index_->fetch(id, &buffer);
      EXPECT_EQ(ret == 0, expected.count(id) != 0) << id;
      core::IndexStorage::MemoryBlock block;
      ret = provider->get_vector(id, block);
      EXPECT_EQ(ret == 0, expected.count(id) != 0) << id;
      if (ret == 0) {
        EXPECT_FLOAT_EQ(*static_cast<const float *>(block.data()), id);
      }
      block.reset(nullptr);
      ret = index_->index_searcher()->get_vector_by_id(id, block);
      EXPECT_EQ(ret == 0, expected.count(id) != 0) << id;
    }
    for (const auto key :
         {UINT64_MAX, uint64_t{1} << 32, (uint64_t{1} << 32) + 2}) {
      core::IndexStorage::MemoryBlock block;
      EXPECT_NE(0, provider->get_vector(key, block)) << key;
    }
    std::vector<float> query(kDimension, 0);
    auto params = filtered_query(expected);
    params->bf_pks =
        std::make_shared<std::vector<uint64_t>>(std::initializer_list<uint64_t>{
            0, 1, 2, 3, 4, 5, 6, 7, UINT64_MAX, (uint64_t{1} << 32) + 2});
    SearchResult result;
    ASSERT_EQ(0, index_->search({DenseVector{query.data()}}, params, &result));
    seen.clear();
    for (const auto &doc : result.doc_list_) {
      seen.insert(doc.key());
      if (expected.count(doc.key())) {
        EXPECT_FLOAT_EQ(doc.score(), kDimension * doc.key() * doc.key());
      }
    }
    EXPECT_EQ(expected, seen);
    params->bf_pks = std::make_shared<std::vector<uint64_t>>(
        std::initializer_list<uint64_t>{0, 3, 4, 7, UINT64_MAX});
    ASSERT_EQ(0, index_->search({DenseVector{query.data()}}, params, &result));
    EXPECT_TRUE(result.doc_list_.empty());
  }
};

TEST_P(NodePresenceTest, ProviderCountTracksFilledGaps) {
  insert(2);
  ASSERT_EQ(0, index_->flush());
  ASSERT_NO_FATAL_FAILURE(reopen());
  auto provider = index_->create_index_provider();
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(1U, provider->count());
  for (uint32_t id : {1U, 0U}) {
    insert(id);
    EXPECT_EQ(3U - id, provider->count());
    EXPECT_EQ(3U, provider->slot_count());
    EXPECT_EQ(3U - id, provider->count());
  }
  std::set<uint64_t> filled;
  auto iter = provider->create_iterator();
  for (; iter->is_valid(); iter->next()) {
    const auto *value = static_cast<const float *>(iter->data());
    ASSERT_NE(nullptr, value);
    EXPECT_FLOAT_EQ(static_cast<float>(iter->key()), *value);
    filled.insert(iter->key());
  }
  EXPECT_EQ((std::set<uint64_t>{0, 1, 2}), filled);
  EXPECT_EQ(0, iter->status());
  iter.reset();

  insert(5);
  ExpectStableCount(provider);
  provider.reset();
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, GapsAreAbsent) {
  insert(2);
  insert(5);
  std::vector<float> invalid(kDimension, 1);
  EXPECT_NE(0, index_->add({DenseVector{invalid.data()}}, UINT32_MAX));
  check({2, 5});
  ASSERT_EQ(0, index_->flush());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check({2, 5});
  // BufferStorage uses create-if-missing as write intent, preserving an
  // existing file. Reopen writable before filling a previously empty slot.
  ASSERT_NO_FATAL_FAILURE(reopen(true));
  // Filling a previous gap changes vector count, not the addressable span.
  insert(1);
  check({1, 2, 5});
  ASSERT_EQ(0, index_->flush());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check({1, 2, 5});
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, VectorCountTracksConcurrentWritesAndReopen) {
  constexpr uint32_t slots = 32;
  ASSERT_EQ(0, index_->add({NullVector{}}, slots - 1));
  ASSERT_NO_FATAL_FAILURE(reopen(true));
  EXPECT_EQ(0U, index_->get_vector_count());
  auto writer = std::async(std::launch::async, [&] {
    std::vector<float> vector(kDimension, 1.0f);
    for (uint32_t id = 0; id < slots; ++id) {
      if (int ret = index_->add({DenseVector{vector.data()}}, id); ret != 0)
        return ret;
    }
    return 0;
  });
  uint32_t last_count = 0;
  do {
    const auto count = index_->get_vector_count();
    EXPECT_GE(count, last_count);
    EXPECT_LE(count, slots);
    last_count = count;
  } while (writer.wait_for(std::chrono::milliseconds(0)) ==
           std::future_status::timeout);
  ASSERT_EQ(0, writer.get());
  // The first read after writes and a repeat read must agree.
  EXPECT_EQ(slots, index_->get_vector_count());
  EXPECT_EQ(slots, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
  EXPECT_EQ(0U, index_->get_vector_count());
  EXPECT_EQ(0U, index_->get_slot_count());
  EXPECT_EQ(nullptr, index_->create_index_provider());

  ASSERT_EQ(0, index_->open(path_ + "/index", {storage_, false, true}));
  EXPECT_EQ(slots, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
}

INSTANTIATE_TEST_SUITE_P(Storage, NodePresenceTest,
                         testing::Combine(testing::Values(IndexType::kFlat,
                                                          IndexType::kHNSW,
                                                          IndexType::kVamana),
                                          testing::Values(false),
                                          testing::Bool(), testing::Bool()));

class NativeNodePresenceTest : public NodePresenceTest {};

INSTANTIATE_TEST_SUITE_P(StorageAndMapping, NativeNodePresenceTest,
                         testing::Combine(testing::Values(IndexType::kFlat,
                                                          IndexType::kHNSW,
                                                          IndexType::kVamana),
                                          testing::Bool(), testing::Bool(),
                                          testing::Bool()));

TEST_P(NativeNodePresenceTest, KeyInsertionHonorsTheSelectedMapping) {
  auto streamer = index_->index_searcher();
  auto context = streamer->create_context();
  core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, kDimension);
  const std::vector<uint64_t> keys =
      mapped_ ? std::vector<uint64_t>{(uint64_t{1} << 48) + 17, UINT32_MAX, 5}
              : std::vector<uint64_t>{2, 5};
  std::vector<float> vector(kDimension, 7);
  for (const auto key : keys) {
    if (mapped_) {
      ASSERT_EQ(0, streamer->add_impl(key, vector.data(), meta, context));
    } else {
      ASSERT_EQ(0, streamer->add_with_id_impl(static_cast<uint32_t>(key),
                                              vector.data(), meta, context));
    }
  }
  std::vector<float> replacement(kDimension, 9);
  if (mapped_) {
    EXPECT_EQ(core::IndexError_Unsupported,
              index_->add({DenseVector{replacement.data()}}, 0));
    EXPECT_EQ(core::IndexError_Unsupported, index_->add({NullVector{}}, 9));
    for (uint32_t id : {0U, 9U})
      EXPECT_NE(
          0, streamer->add_with_id_impl(id, replacement.data(), meta, context))
          << id;
  } else {
    for (uint64_t key : {2U, 9U})
      EXPECT_NE(0, streamer->add_impl(key, replacement.data(), meta, context))
          << key;
  }
  auto check = [&] {
    auto provider = index_->create_index_provider();
    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(keys.size(), provider->count());
    EXPECT_EQ(mapped_ ? keys.size() : 6U, provider->slot_count());
    ExpectKeys(provider, std::set<uint64_t>(keys.begin(), keys.end()));
    for (const auto key : keys) {
      SCOPED_TRACE(key);
      core::IndexStorage::MemoryBlock block;
      ASSERT_EQ(0, provider->get_vector(key, block));
      EXPECT_FLOAT_EQ(7, *static_cast<const float *>(block.data()));
    }
    core::IndexStorage::MemoryBlock block;
    EXPECT_NE(0, provider->get_vector(UINT64_MAX, block));
    EXPECT_NE(
        0, provider->get_vector(mapped_ ? 0 : (uint64_t{1} << 32) + 2, block));
    EXPECT_EQ(
        0, index_->index_searcher()->get_vector_by_id(mapped_ ? 0 : 2, block));
  };
  check();
  if (!mapped_) {
    EXPECT_NE(0, streamer->add_impl((uint64_t{1} << 32) + 2, vector.data(),
                                    meta, context));
  }
  EXPECT_NE(0, streamer->add_impl(UINT64_MAX, vector.data(), meta, context));
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  expect_opposite_mode_rejected();
  ASSERT_NO_FATAL_FAILURE(open(false));
  check();
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, MergeRejectsExternalKeysBeforeFilteringOrWriting) {
  auto rows = IndexFactory::CreateAndInitIndex(*param());
  auto keyed_param = param();
  keyed_param->use_id_map = true;
  auto keyed = IndexFactory::CreateAndInitIndex(*keyed_param);
  ASSERT_NE(nullptr, rows);
  ASSERT_NE(nullptr, keyed);
  const StorageOptions create{StorageType::kMMAP, true};
  ASSERT_EQ(0, rows->open(path_ + "/rows", create));
  ASSERT_EQ(0, keyed->open(path_ + "/keys", create));
  auto streamer = keyed->index_searcher();
  auto context = streamer->create_context();
  const core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, kDimension);
  float vector[kDimension]{};
  for (uint32_t row = 0; row < 2; ++row) {
    vector[0] = static_cast<float>(row + 1);
    ASSERT_EQ(0, rows->add({DenseVector{vector}}, row));
    ASSERT_EQ(0, streamer->add_impl(100 + row, vector, meta, context));
  }

  uint32_t calls = 0;
  IndexFilter deleted;
  deleted.set([&](uint64_t row) {
    ++calls;
    return row == 1;
  });
  EXPECT_EQ(core::IndexError_Unsupported,
            index_->merge({rows, keyed}, deleted));
  EXPECT_EQ(0U, calls);
  EXPECT_EQ(0U, index_->get_slot_count());
  ASSERT_EQ(0, index_->merge({rows}, deleted));
  EXPECT_EQ(2U, calls);
  EXPECT_EQ(1U, index_->get_slot_count());
  ExpectDenseValue(index_, 0, 1.f);
  EXPECT_EQ(0, index_->close());
  EXPECT_EQ(0, keyed->close());
  EXPECT_EQ(0, rows->close());
}

TEST_P(NodePresenceTest, MergeOffsetsAndAppendUseSlotSpans) {
  insert(4);
  std::vector<Index::Pointer> sources;
  for (int source_id = 0; source_id < 2; ++source_id) {
    Index::Pointer source;
    ASSERT_NO_FATAL_FAILURE(open_source(source, source_id));
    const std::vector<uint32_t> ids = source_id == 0
                                          ? std::vector<uint32_t>{2, 5}
                                          : std::vector<uint32_t>{1, 3};
    for (const auto id : ids) {
      std::vector<float> vector(kDimension, float(source_id * 10 + id));
      ASSERT_EQ(0, source->add({DenseVector{vector.data()}}, id));
    }
    sources.push_back(std::move(source));
  }
  // Source 0 spans six slots, so source 1's local key 1 is global row 7.
  // Appending to the target must start after its existing slot 4.
  IndexFilter filter;
  filter.set([](uint64_t id) { return id == 7; });
  ASSERT_EQ(0, index_->merge(sources, filter));
  EXPECT_TRUE(CountsAre(index_, 14, 4));
  for (const auto &[id, value] : std::vector<std::pair<uint32_t, float>>{
           {4, 4}, {7, 2}, {10, 5}, {13, 13}}) {
    ExpectDenseValue(index_, id, value);
  }
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  for (auto &source : sources) ASSERT_EQ(0, source->close());
  ASSERT_NO_FATAL_FAILURE(open(false));
  EXPECT_TRUE(CountsAre(index_, 14, 4));
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, NullInsertionPersistsTrailingDocumentIds) {
  insert(0);  // A genuine all-zero vector is still a vector.
  ASSERT_EQ(0, index_->add({NullVector{}}, 1));
  ASSERT_EQ(0, index_->add({NullVector{}}, 3));
  EXPECT_TRUE(CountsAre(index_, 4, 1));
  EXPECT_NE(0, index_->add({NullVector{}}, 0));
  EXPECT_NE(0, index_->add({NullVector{}}, UINT32_MAX));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 4, 1));
  for (uint32_t row : {1U, 2U, 3U}) {
    VectorDataBuffer value;
    EXPECT_EQ(core::IndexError_NoExist, index_->fetch(row, &value));
  }
  std::vector<float> query(kDimension, 0);
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({DenseVector{query.data()}}, query_param(), &result));
  ASSERT_EQ(1U, result.doc_list_.size());
  EXPECT_EQ(0U, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0, result.doc_list_[0].score());
  ASSERT_NO_FATAL_FAILURE(reopen(true));
  insert(2);  // Fill an absent vector without changing the document range.
  EXPECT_TRUE(CountsAre(index_, 4, 2));
  ASSERT_EQ(0, index_->add({NullVector{}}, 4));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 5, 2));
  ASSERT_NO_FATAL_FAILURE(reopen(false, true));
  EXPECT_NE(0, index_->add({NullVector{}}, 5));
  EXPECT_EQ(5U, index_->get_doc_count());
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, AllNullCoreIndexCanReopenAndAcceptAValue) {
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  ASSERT_EQ(0, index_->add({NullVector{}}, 8193));
  EXPECT_TRUE(CountsAre(index_, 8194, 0));
  EXPECT_FALSE(index_->create_index_provider()->create_iterator()->is_valid());
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 8194, 0));
  std::vector<float> query(kDimension, 0);
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({DenseVector{query.data()}}, query_param(), &result));
  EXPECT_TRUE(result.doc_list_.empty());
  ASSERT_NO_FATAL_FAILURE(reopen(true));
  insert(2);
  EXPECT_TRUE(CountsAre(index_, 8194, 1));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 8194, 1));
  VectorDataBuffer value;
  EXPECT_EQ(0, index_->fetch(2, &value));
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, MergeFiltersEveryDocumentIncludingNullTails) {
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  insert(1);
  std::vector<Index::Pointer> sources;
  for (int source_id = 0; source_id < 3; ++source_id) {
    Index::Pointer source;
    ASSERT_NO_FATAL_FAILURE(open_source(source, source_id));
    if (source_id != 1) {
      std::vector<float> value(kDimension, source_id + 10);
      ASSERT_EQ(0, source->add({DenseVector{value.data()}}, 0));
    }
    ASSERT_EQ(0, source->add({NullVector{}}, source_id == 0 ? 3 : 1));
    sources.push_back(std::move(source));
  }
  std::vector<uint64_t> visited;
  IndexFilter filter;
  filter.set([&](uint64_t row) {
    visited.push_back(row);
    return row == 1 || row == 4 || row == 6;
  });
  ASSERT_EQ(0, index_->merge(sources, filter));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2, 3, 4, 5, 6, 7}), visited);
  EXPECT_TRUE(CountsAre(index_, 7, 2));
  ExpectKeys(index_->create_index_provider(), {1, 2});
  for (auto &source : sources) ASSERT_EQ(0, source->close());
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 7, 2));
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, AllNullMergeKeepsOnlyRetainedDocumentRows) {
  ASSERT_EQ(0, index_->add({NullVector{}}, 2));
  Index::Pointer source;
  ASSERT_NO_FATAL_FAILURE(open_all_null_source(source));
  std::vector<uint64_t> visited;
  IndexFilter filter;
  filter.set([&](uint64_t row) {
    visited.push_back(row);
    return row == 1 || row == 5;
  });
  ASSERT_EQ(0, index_->merge({source}, filter));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2, 3, 4, 5}), visited);
  EXPECT_TRUE(CountsAre(index_, 7, 0));
  ASSERT_EQ(0, source->close());
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 7, 0));
  ASSERT_EQ(0, index_->close());
}

// Sparse indexes use the same independent presence and key-mapping contract.
class SparseNodePresenceTest : public NodePresenceFixture {
 protected:
  SparseNodePresenceTest() : NodePresenceFixture(true) {}

  void check(const std::set<uint64_t> &expected, size_t slots) {
    EXPECT_TRUE(CountsAre(index_, slots, expected.size()));
    auto provider = index_->index_searcher()->create_sparse_provider();
    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(slots, provider->slot_count());
    EXPECT_EQ(expected.size(), provider->count());
    ExpectKeys(provider, expected);
    for (uint64_t key : expected) {
      SCOPED_TRACE(key);
      uint32_t count = 0;
      std::string indices, values;
      ASSERT_EQ(0, provider->get_sparse_vector(key, &count, &indices, &values));
      EXPECT_EQ(1U, count);
      ASSERT_EQ(sizeof(float), values.size());
      float value;
      std::memcpy(&value, values.data(), sizeof(value));
      EXPECT_FLOAT_EQ(7, value);
    }
    const std::vector<uint64_t> missing{
        0, 1, 3, 4, 6, UINT64_MAX, (uint64_t{1} << 32) + 2};
    for (uint64_t key : missing) {
      uint32_t count;
      std::string indices, values;
      EXPECT_NE(0, provider->get_sparse_vector(key, &count, &indices, &values))
          << key;
      // Index::fetch accepts a physical document ID, unlike provider key
      // lookup.
      if (key <= UINT32_MAX) {
        VectorDataBuffer buffer;
        bool present =
            mapped_ ? key < expected.size() : expected.count(key) != 0;
        EXPECT_EQ(present,
                  index_->fetch(static_cast<uint32_t>(key), &buffer) == 0)
            << key;
      }
    }
    auto params = filtered_query(expected);
    uint32_t dimension = 17;
    float value = 1;
    auto candidates = std::make_shared<std::vector<uint64_t>>(missing);
    candidates->insert(candidates->end(), expected.begin(), expected.end());
    for (bool candidate_search : {false, true}) {
      params->bf_pks = candidate_search ? candidates : nullptr;
      SCOPED_TRACE(candidate_search);
      SearchResult result;
      ASSERT_EQ(0, index_->search({SparseVector{1, &dimension, &value}}, params,
                                  &result));
      std::set<uint64_t> actual;
      for (const auto &doc : result.doc_list_) actual.insert(doc.key());
      EXPECT_EQ(expected, actual);
      params->group_by_param = std::make_shared<GroupByParam>();
      params->group_by_param->group_topk = 1;
      params->group_by_param->group_count = 10;
      params->group_by_param->group_by = [](uint64_t key) {
        return std::to_string(key);
      };
      ASSERT_EQ(0, index_->search({SparseVector{1, &dimension, &value}}, params,
                                  &result));
      actual.clear();
      for (const auto &group : result.group_doc_list_)
        for (const auto &doc : group.docs()) actual.insert(doc.key());
      EXPECT_EQ(expected, actual);
      params->group_by_param.reset();
    }
  }
};

TEST_P(SparseNodePresenceTest, ProviderCountTracksFilledGaps) {
  uint32_t dimension = 17;
  float value = 1;
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 2));
  auto provider = index_->index_searcher()->create_sparse_provider();
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(1U, provider->count());
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 1));
  EXPECT_EQ(2U, provider->count());
  // A zero-length sparse value still fills a slot.
  ASSERT_EQ(0, index_->add({SparseVector{0, nullptr, nullptr}}, 0));
  EXPECT_EQ(3U, provider->count());
  EXPECT_EQ(3U, provider->count()) << "repeated count after filling the gap";
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 5));
  ExpectStableCount(provider);
  provider.reset();
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, GapsAreAbsent) {
  uint32_t dimension = 17;
  float value = 7;
  for (uint32_t id : {2U, 5U})
    ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, id));
  EXPECT_NE(0, index_->add({SparseVector{1, &dimension, &value}}, UINT32_MAX));
  check({2, 5}, 6);
  ASSERT_EQ(0, index_->flush());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check({2, 5}, 6);
  ASSERT_EQ(0, index_->close());
}

class NativeSparseNodePresenceTest : public SparseNodePresenceTest {};

INSTANTIATE_TEST_SUITE_P(
    StorageAndMapping, NativeSparseNodePresenceTest,
    testing::Combine(testing::Values(IndexType::kFlat, IndexType::kHNSW),
                     testing::Bool(), testing::Bool(), testing::Values(false)));

TEST_P(NativeSparseNodePresenceTest, NativeKeyInsertionHonorsMapping) {
  auto streamer = index_->index_searcher();
  auto context = streamer->create_context();
  core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, 0);
  uint32_t dimension = 17;
  float value = 7;
  std::set<uint64_t> keys =
      mapped_ ? std::set<uint64_t>{(uint64_t{1} << 48) + 17, UINT32_MAX, 5}
              : std::set<uint64_t>{2, 5};
  for (auto key : keys) {
    if (mapped_) {
      ASSERT_EQ(0,
                streamer->add_impl(key, 1, &dimension, &value, meta, context));
    } else {
      ASSERT_EQ(0,
                streamer->add_with_id_impl(static_cast<uint32_t>(key), 1,
                                           &dimension, &value, meta, context));
    }
  }
  float replacement = 9;
  if (mapped_) {
    EXPECT_EQ(core::IndexError_Unsupported,
              index_->add({SparseVector{1, &dimension, &replacement}}, 0));
    EXPECT_EQ(core::IndexError_Unsupported, index_->add({NullVector{}}, 9));
    for (uint32_t id : {0U, 9U})
      EXPECT_NE(0, streamer->add_with_id_impl(id, 1, &dimension, &replacement,
                                              meta, context))
          << id;
  } else {
    for (uint64_t key : {2U, 9U})
      EXPECT_NE(0, streamer->add_impl(key, 1, &dimension, &replacement, meta,
                                      context))
          << key;
  }
  EXPECT_NE(
      0, streamer->add_impl(UINT64_MAX, 1, &dimension, &value, meta, context));
  if (!mapped_) {
    EXPECT_NE(0, streamer->add_impl((uint64_t{1} << 32) + 2, 1, &dimension,
                                    &value, meta, context));
  }
  check(keys, mapped_ ? keys.size() : 6U);
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  expect_opposite_mode_rejected();
  ASSERT_NO_FATAL_FAILURE(open(false));
  check(keys, mapped_ ? keys.size() : 6U);
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, NullInsertionPersistsTrailingSparseDocumentIds) {
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  uint32_t dimension = 17;
  float value = 7;
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 1));
  ASSERT_EQ(0, index_->add({SparseVector{0, nullptr, nullptr}}, 2));
  ASSERT_EQ(0, index_->add({NullVector{}}, 4));
  EXPECT_TRUE(CountsAre(index_, 5, 2));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 5, 2));
  VectorDataBuffer fetched;
  EXPECT_EQ(0, index_->fetch(1, &fetched));
  ASSERT_EQ(0, index_->fetch(2, &fetched));
  EXPECT_EQ(0U, std::get<SparseVectorBuffer>(fetched.vector_buffer).count);
  for (uint32_t row : {0U, 3U, 4U})
    EXPECT_EQ(core::IndexError_NoExist, index_->fetch(row, &fetched)) << row;
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, ConcurrentNullAndVectorAddsPreserveSlots) {
  constexpr uint32_t id = 16385;
  uint32_t dimension = 17;
  float value = 7;
  std::promise<void> start;
  const auto ready = start.get_future().share();
  const auto reserve = [&] {
    ready.wait();
    return index_->add({NullVector{}}, id);
  };
  auto first = std::async(std::launch::async, reserve);
  auto second = std::async(std::launch::async, reserve);
  auto writer = std::async(std::launch::async, [&] {
    ready.wait();
    return index_->add({SparseVector{1, &dimension, &value}}, id);
  });
  start.set_value();
  const auto slots = index_->get_slot_count();
  const auto first_result = first.get();
  const auto second_result = second.get();
  ASSERT_EQ(0, writer.get());
  EXPECT_TRUE(slots == 0 || slots == id + 1);
  EXPECT_TRUE(first_result == 0 ||
              first_result == core::IndexError_InvalidArgument);
  EXPECT_TRUE(second_result == 0 ||
              second_result == core::IndexError_InvalidArgument);
  EXPECT_TRUE(first_result != 0 || second_result != 0);
  EXPECT_TRUE(CountsAre(index_, id + 1, 1));
  VectorDataBuffer fetched;
  EXPECT_EQ(0, index_->fetch(id, &fetched));
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, MergeAllNullFlatWithQuantizedValues) {
  auto flat = FlatIndexParamBuilder()
                  .with_is_sparse(true)
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kInnerProduct)
                  .build();
  auto empty = IndexFactory::CreateAndInitIndex(*flat);
  ASSERT_NE(nullptr, empty);
  ASSERT_EQ(0, empty->open(path_ + "/empty", {storage_, true}));
  ASSERT_EQ(0, empty->add({NullVector{}}, 1));

  auto encoded = param();
  encoded->quantizer_param = QuantizerParam::Create(QuantizerType::kFP16);
  auto values = IndexFactory::CreateAndInitIndex(*encoded);
  ASSERT_NE(nullptr, values);
  ASSERT_EQ(0, values->open(path_ + "/values", {storage_, true}));
  uint32_t dimension = 17;
  float value = 7;
  ASSERT_EQ(0, values->add({SparseVector{1, &dimension, &value}}, 0));

  ASSERT_EQ(0, index_->merge({empty, values}, {}));
  ASSERT_EQ(0, empty->close());
  ASSERT_EQ(0, values->close());
  ASSERT_NO_FATAL_FAILURE(reopen());
  check({2}, 3);
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, AllNullMergeSurvivesReopenAndFill) {
  ASSERT_EQ(0, index_->add({NullVector{}}, 1));
  Index::Pointer source;
  ASSERT_NO_FATAL_FAILURE(open_all_null_source(source));
  IndexFilter filter;
  filter.set([](uint64_t row) { return row == 1 || row == 4; });
  ASSERT_EQ(0, index_->merge({source}, filter));
  EXPECT_TRUE(CountsAre(index_, 6, 0));
  ASSERT_EQ(0, source->close());
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 6, 0));
  ExpectSlots(index_->index_searcher()->create_sparse_provider(), 6);
  uint32_t dimension = 17;
  float value = 7;
  auto query = query_param();
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({SparseVector{1, &dimension, &value}}, query, &result));
  EXPECT_TRUE(result.doc_list_.empty());
  ASSERT_NO_FATAL_FAILURE(reopen(true));
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 2));
  ASSERT_EQ(0, index_->add({SparseVector{0, nullptr, nullptr}}, 4));
  ASSERT_NO_FATAL_FAILURE(reopen());
  EXPECT_TRUE(CountsAre(index_, 6, 2));
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index_->fetch(4, &fetched));
  EXPECT_EQ(0U, std::get<SparseVectorBuffer>(fetched.vector_buffer).count);
  EXPECT_EQ(core::IndexError_NoExist, index_->fetch(5, &fetched));
  ASSERT_EQ(0, index_->close());
}

INSTANTIATE_TEST_SUITE_P(
    Storage, SparseNodePresenceTest,
    testing::Combine(testing::Values(IndexType::kFlat, IndexType::kHNSW),
                     testing::Values(false), testing::Bool(),
                     testing::Values(false)));

TEST(PhysicalSlotsTest, StreamerMergePreservesNullTailsWithDefaultOptions) {
  const std::string path = "test_default_streamer_merge_slots";
  for (bool sparse : {false, true}) {
    for (bool all_null : {false, true}) {
      for (bool append : {false, true}) {
        SCOPED_TRACE(sparse);
        SCOPED_TRACE(all_null);
        SCOPED_TRACE(append);
        std::filesystem::remove_all(path);
        std::filesystem::create_directory(path);
        auto param = FlatIndexParamBuilder()
                         .with_dimension(sparse ? 0 : kDimension)
                         .with_is_sparse(sparse)
                         .with_data_type(DataType::DT_FP32)
                         .with_metric_type(sparse ? MetricType::kInnerProduct
                                                  : MetricType::kL2sq)
                         .build();
        auto source = IndexFactory::CreateAndInitIndex(*param);
        auto target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(nullptr, source);
        ASSERT_NE(nullptr, target);
        ASSERT_EQ(0,
                  source->open(path + "/source", {StorageType::kMMAP, true}));
        ASSERT_EQ(0,
                  target->open(path + "/target", {StorageType::kMMAP, true}));
        std::vector<float> dense(kDimension, 2.0f);
        uint32_t sparse_index = 3;
        float sparse_value = 2.0f;
        VectorData value =
            sparse ? VectorData{SparseVector{1, &sparse_index, &sparse_value}}
                   : VectorData{DenseVector{dense.data()}};
        if (append) {
          ASSERT_EQ(0, target->add(value, 0));
        }
        if (!all_null) {
          ASSERT_EQ(0, source->add(value, 0));
        }
        ASSERT_EQ(0, source->add({NullVector{}}, 4));
        ailego::ThreadPool pool(1, false);
        core::MixedStreamerReducer reducer;
        ailego::Params options;
        options.set(core::PARAM_MIXED_STREAMER_REDUCER_NUM_OF_ADD_THREADS, 1);
        ASSERT_EQ(0, reducer.init(options));
        reducer.set_thread_pool(&pool);
        auto meta =
            sparse ? core::IndexQueryMeta(core::IndexMeta::MT_SPARSE,
                                          core::IndexMeta::DT_FP32)
                   : core::IndexQueryMeta(core::IndexMeta::DT_FP32, kDimension);
        ASSERT_EQ(
            0, reducer.set_target_streamer_wiht_info(
                   nullptr, target->index_searcher(), nullptr, nullptr, meta));
        ASSERT_EQ(0, reducer.feed_streamer_with_reformer(
                         source->index_searcher(), nullptr));
        ASSERT_EQ(0, reducer.reduce({}));
        const uint32_t slots = (append ? 1 : 0) + 5;
        const uint32_t vectors = (append ? 1 : 0) + (all_null ? 0 : 1);
        EXPECT_TRUE(CountsAre(target, slots, vectors));
        ASSERT_EQ(0, source->close());
        ASSERT_EQ(0, target->close());
        target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(0,
                  target->open(path + "/target", {StorageType::kMMAP, false}));
        EXPECT_TRUE(CountsAre(target, slots, vectors));
        VectorDataBuffer fetched;
        for (uint32_t id = 0; id < slots; ++id) {
          if (id < vectors) {
            EXPECT_EQ(0, target->fetch(id, &fetched));
          } else {
            EXPECT_EQ(core::IndexError_NoExist, target->fetch(id, &fetched));
          }
        }
        ASSERT_EQ(0, target->close());
        std::filesystem::remove_all(path);
      }
    }
  }
}

BaseIndexParam::Pointer FlatParam(uint32_t dimension) {
  return FlatIndexParamBuilder()
      .with_dimension(dimension)
      .with_data_type(DataType::DT_FP32)
      .build();
}

std::vector<BaseIndexParam::Pointer> IvfParams(int nlist) {
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_dimension(64)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(nlist)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_dimension(64)
                       .with_data_type(DataType::DT_FP32)
                       .with_n_list(nlist)
                       .with_total_bits(4)
                       .build());
#endif
  return params;
}

std::vector<BaseIndexParam::Pointer> BuilderParams() {
  auto params = IvfParams(2);
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_dimension(64)
                       .with_data_type(DataType::DT_FP32)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
  return params;
}

BaseIndexQueryParam::Pointer BuilderQuery(IndexType type, uint32_t topk) {
  BaseIndexQueryParam::Pointer query;
  if (type == IndexType::kIVF)
    query = std::make_shared<IVFQueryParam>();
  else if (type == IndexType::kIVFRabitq)
    query = std::make_shared<IVFRabitqQueryParam>();
  else
    query = std::make_shared<DiskAnnQueryParam>();
  query->topk = topk;
  return query;
}

TEST(PhysicalSlotsTest, BuilderTrainingPersistsEmptySlots) {
  InitPoolBudget();
  auto flat = FlatParam(64);
  std::set<uint64_t> expected;
  for (uint32_t id = 1; id <= 16; ++id) expected.insert(2 * id);
  const std::string path = "test_builder_document_range";
  for (const auto &param : BuilderParams()) {
    for (auto storage : {StorageType::kMMAP, StorageType::kBufferPool}) {
      for (bool null_tail : {false, true}) {
        SCOPED_TRACE(int(param->index_type));
        SCOPED_TRACE(int(storage));
        SCOPED_TRACE(null_tail);
        std::filesystem::remove_all(path);
        auto index = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_NE(index, nullptr);
        ASSERT_EQ(0, index->open(path, {storage, true}));
        for (uint32_t id = 16; id > 1; --id) {
          std::vector<float> vector(64, float(id));
          ASSERT_EQ(0, index->add({DenseVector{vector.data()}}, id * 2));
        }
        if (null_tail) {
          ASSERT_EQ(0, index->add({NullVector{}}, 39));
        }
        const uint32_t rows = null_tail ? 40 : 33;
        EXPECT_TRUE(CountsAre(index, rows, 15));
        const std::vector<float> vector(64, 1.0f);
        // Filling a gap adds a vector. Replacing it preserves the count.
        for (int attempt = 0; attempt < 2; ++attempt) {
          ASSERT_EQ(0, index->add({DenseVector{vector.data()}}, 2));
          EXPECT_EQ(16U, index->get_vector_count()) << attempt;
        }
        const auto empty_path = path + "_empty";
        std::filesystem::remove_all(empty_path);
        auto empty = IndexFactory::CreateAndInitIndex(*flat);
        ASSERT_EQ(0, empty->open(empty_path, {storage, true}));
        EXPECT_EQ(core::IndexError_Unsupported, index->merge({empty}, {}));
        ASSERT_EQ(0, empty->close());
        std::filesystem::remove_all(empty_path);
        ASSERT_EQ(0, index->train());
        EXPECT_TRUE(CountsAre(index, rows, 16));
        EXPECT_NE(0, index->add({NullVector{}}, rows));
        ASSERT_EQ(0, index->close());
        index = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(0, index->open(path, {storage, false}));
        EXPECT_TRUE(CountsAre(index, rows, 16));
        ExpectKeys(index->create_index_provider(), expected);
        ExpectSlots(index->create_index_provider(), rows, expected);
        VectorDataBuffer value;
        if (param->index_type != IndexType::kIVFRabitq) {
          EXPECT_EQ(0, index->fetch(2, &value));
        }
        EXPECT_NE(0, index->fetch(0, &value));
        EXPECT_NE(0, index->fetch(39, &value));

        auto query = BuilderQuery(param->index_type, 10);
        query->bf_pks = std::make_shared<std::vector<uint64_t>>(
            std::initializer_list<uint64_t>{1, 2, 33, UINT64_MAX, 32});
        query->filter = std::make_shared<IndexFilter>();
        query->filter->set([](uint64_t key) {
          EXPECT_TRUE(key == 2 || key == 32) << key;
          return false;
        });
        std::vector<float> query_vector(64, 1);
        SearchResult result;
        ASSERT_EQ(0, index->search({DenseVector{query_vector.data()}}, query,
                                   &result));
        std::set<uint64_t> found;
        for (const auto &doc : result.doc_list_) found.insert(doc.key());
        EXPECT_EQ((std::set<uint64_t>{2, 32}), found);

        if (param->index_type != IndexType::kIVFRabitq) {
          const auto extra_path = path + "_extra";
          std::filesystem::remove_all(extra_path);
          auto extra = IndexFactory::CreateAndInitIndex(*flat);
          ASSERT_EQ(0, extra->open(extra_path, {storage, true}));
          std::vector<float> vector(64, 99);
          ASSERT_EQ(0, extra->add({DenseVector{vector.data()}}, 0));
          for (bool builder_target : {false, true}) {
            SCOPED_TRACE(builder_target);
            const auto target_param = builder_target ? param : flat;
            const auto merged_path = path + "_merged";
            std::filesystem::remove_all(merged_path);
            auto merged = IndexFactory::CreateAndInitIndex(*target_param);
            ASSERT_EQ(0, merged->open(merged_path, {storage, true}));
            size_t calls = 0;
            IndexFilter filter;
            filter.set([&](uint64_t row) {
              ++calls;
              return row == rows;
            });
            ASSERT_EQ(0, merged->merge({index, extra}, filter));
            EXPECT_EQ(rows + 1, calls);
            EXPECT_TRUE(CountsAre(merged, rows, 16));
            ASSERT_EQ(0, merged->close());
            merged = IndexFactory::CreateAndInitIndex(*target_param);
            ASSERT_EQ(0, merged->open(merged_path, {storage, false}));
            EXPECT_TRUE(CountsAre(merged, rows, 16));
            ExpectKeys(merged->create_index_provider(), expected);
            ASSERT_EQ(0, merged->close());
            std::filesystem::remove_all(merged_path);
          }
          ASSERT_EQ(0, extra->close());
          std::filesystem::remove_all(extra_path);
        }
        ASSERT_EQ(0, index->close());
        index.reset();
        auto storage_reader =
            core::IndexFactory::CreateStorage("FileReadStorage");
        ASSERT_EQ(0, storage_reader->init({}));
        ASSERT_EQ(0, storage_reader->open(path, false));
        EXPECT_FALSE(storage_reader->has("IndexDocumentRange"));
        const char *mapping_name = param->index_type == IndexType::kIVF
                                       ? "ivf.mapping"
                                   : param->index_type == IndexType::kIVFRabitq
                                       ? "ivf_rabitq.mapping"
                                       : "diskann.key_mapping";
        auto mapping = storage_reader->get(mapping_name);
        ASSERT_NE(mapping, nullptr);
        ASSERT_EQ(rows * sizeof(uint32_t), mapping->data_size());
        const size_t offset = mapping->data_offset();
        std::string original(mapping->data_size(), '\0');
        ASSERT_EQ(original.size(),
                  mapping->fetch(0, original.data(), original.size()));
        mapping.reset();
        ASSERT_EQ(0, storage_reader->close());
        // Missing value, value in a NULL slot, and out-of-range local ID.
        for (const auto &[slot, id] :
             std::vector<std::pair<uint32_t, uint32_t>>{
                 {2, UINT32_MAX}, {0, 0}, {2, 16}}) {
          SCOPED_TRACE(slot);
          SCOPED_TRACE(id);
          auto corrupt = original;
          std::memcpy(corrupt.data() + slot * sizeof(id), &id, sizeof(id));
          std::fstream file(path,
                            std::ios::in | std::ios::out | std::ios::binary);
          ASSERT_TRUE(file);
          file.seekp(offset);
          file.write(corrupt.data(), corrupt.size());
          file.close();
          auto rejected = IndexFactory::CreateAndInitIndex(*param);
          EXPECT_NE(0, rejected->open(path, {storage, false}));
        }
        std::filesystem::remove_all(path);
      }
    }
  }
}

TEST(PhysicalSlotsTest, ReusingIvfStartsWithFreshRowsAndBuilder) {
  const auto mode = StorageType::kMMAP;
  const std::string path = "test_ivf_reuse";
  for (const auto &param : IvfParams(1)) {
    SCOPED_TRACE(static_cast<int>(param->index_type));
    std::filesystem::remove_all(path);
    std::filesystem::create_directory(path);
    auto idx = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_NE(nullptr, idx);
    ASSERT_EQ(0, idx->open(path + "/abandoned", {mode, true}));
    ASSERT_EQ(0, idx->add({NullVector{}}, 7));
    ASSERT_EQ(0, idx->close());

    ASSERT_EQ(0, idx->open(path + "/full", {mode, true}));
    EXPECT_EQ(0U, idx->get_slot_count());
    ASSERT_EQ(0, idx->add({NullVector{}}, 0));
    std::vector<float> value(64);
    for (uint32_t id = 1; id <= 3; ++id) {
      value[id] = id;
      ASSERT_EQ(0, idx->add({DenseVector{value.data()}}, id));
    }
    ASSERT_EQ(0, idx->train());
    ASSERT_EQ(0, idx->close());

    ASSERT_EQ(0, idx->open(path + "/empty", {mode, true}));
    ASSERT_EQ(0, idx->add({NullVector{}}, 1));
    ASSERT_EQ(0, idx->train());
    EXPECT_NE(0, idx->open(path + "/missing", {mode, false, true}));
    EXPECT_EQ(2U, idx->get_slot_count());

    ASSERT_EQ(0, idx->open(path + "/full", {mode, false, true}));
    EXPECT_TRUE(CountsAre(idx, 4, 3));
    VectorDataBuffer fetched;
    if (param->index_type == IndexType::kIVF) {
      EXPECT_EQ(0, idx->fetch(1, &fetched));
      EXPECT_NE(0, idx->fetch(0, &fetched));
    }
    ASSERT_EQ(0, idx->close());
    std::filesystem::remove_all(path);
  }
}

TEST(PhysicalSlotsTest, MergeRotatedIvfWithAllNullIvfOfSameSchema) {
  const std::string path = "test_merge_empty_rotated_ivf";
  std::filesystem::remove_all(path);
  std::filesystem::create_directory(path);
  const auto mode = StorageType::kMMAP;
  auto param =
      IVFIndexParamBuilder()
          .with_dimension(64)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(1)
          .with_quantizer_param(QuantizerParam(QuantizerType::kInt8, true))
          .build();
  auto empty = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, empty->open(path + "/empty", {mode, true}));
  ASSERT_EQ(0, empty->add({NullVector{}}, 7));
  ASSERT_EQ(0, empty->train());
  auto live = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_EQ(0, live->open(path + "/live", {mode, true}));
  // Repeated values keep the legacy centroid's quantization metadata intact.
  std::vector<float> value(64, 0.0f);
  value[0] = 1.0f;
  value[1] = -0.5f;
  for (uint32_t id = 0; id < 32; ++id) {
    ASSERT_EQ(0, live->add({DenseVector{value.data()}}, id));
  }
  ASSERT_EQ(0, live->train());
  auto flat = FlatParam(64);
  for (bool prefix : {false, true}) {
    SCOPED_TRACE(prefix);
    auto target = IndexFactory::CreateAndInitIndex(*flat);
    ASSERT_EQ(
        0, target->open(path + (prefix ? "/prefix" : "/suffix"), {mode, true}));
    ASSERT_EQ(0,
              target->merge(prefix ? std::vector<Index::Pointer>{empty, live}
                                   : std::vector<Index::Pointer>{live, empty},
                            {}));
    EXPECT_TRUE(CountsAre(target, 40, 32));
    VectorDataBuffer expected, actual;
    ASSERT_EQ(0, live->fetch(3, &expected));
    ASSERT_EQ(0, target->fetch(prefix ? 11 : 3, &actual));
    EXPECT_EQ(std::get<DenseVectorBuffer>(expected.vector_buffer).data,
              std::get<DenseVectorBuffer>(actual.vector_buffer).data);
    EXPECT_EQ(core::IndexError_NoExist,
              target->fetch(prefix ? 0 : 39, &actual));
    ASSERT_EQ(0, target->close());
  }
  auto wrong = IndexFactory::CreateAndInitIndex(*FlatParam(32));
  ASSERT_EQ(0, wrong->open(path + "/wrong", {mode, true}));
  EXPECT_EQ(core::IndexError_Mismatch, wrong->merge({empty}, {}));
  ASSERT_EQ(0, wrong->close());
  ASSERT_EQ(0, live->close());
  ASSERT_EQ(0, empty->close());
  std::filesystem::remove_all(path);
}

TEST(PhysicalSlotsTest, AllNullBuildersPersistAndMergeWithoutTrainingData) {
  InitPoolBudget();
  auto flat = FlatParam(64);
  auto builders = BuilderParams();
  const std::string path = "test_all_null_builders";
  std::vector<float> value(64, 1.0f);
  VectorData vector{DenseVector{value.data()}};
  for (const auto &param : builders) {
    for (auto mode : {StorageType::kMMAP, StorageType::kBufferPool}) {
      SCOPED_TRACE(static_cast<int>(param->index_type));
      SCOPED_TRACE(static_cast<int>(mode));
      std::filesystem::remove_all(path);
      std::filesystem::create_directory(path);
      auto source = IndexFactory::CreateAndInitIndex(*flat);
      ASSERT_EQ(0, source->open(path + "/source", {mode, true}));
      ASSERT_EQ(0, source->add(vector, 1));
      ASSERT_EQ(0, source->add({NullVector{}}, 2));
      auto query = BuilderQuery(param->index_type, 1);
      for (bool merge : {false, true}) {
        SCOPED_TRACE(merge);
        const auto file = path + (merge ? "/merged" : "/trained");
        auto idx = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(0, idx->open(file, {mode, true}));
        ASSERT_EQ(0, idx->add({NullVector{}}, 1));
        if (merge) {
          IndexFilter filter;
          std::vector<uint64_t> visited;
          filter.set([&](uint64_t id) {
            visited.push_back(id);
            return id == 1;
          });
          ASSERT_EQ(0, idx->merge({source}, filter));
          EXPECT_EQ((std::vector<uint64_t>{0, 1, 2}), visited);
        } else {
          ASSERT_EQ(0, idx->train());
        }
        const uint32_t slots = merge ? 4 : 2;
        for (bool reopen : {false, true}) {
          SCOPED_TRACE(reopen);
          if (reopen) {
            ASSERT_EQ(0, idx->close());
            idx = IndexFactory::CreateAndInitIndex(*param);
            ASSERT_EQ(0, idx->open(file, {mode, false, true}));
          }
          EXPECT_TRUE(CountsAre(idx, slots, 0));
          EXPECT_FALSE(idx->index_searcher()->meta().builder_name().empty());
          auto provider = idx->create_index_provider();
          ASSERT_NE(nullptr, provider);
          EXPECT_FALSE(provider->create_iterator()->is_valid());
          ExpectSlots(provider, slots);
          VectorDataBuffer fetched;
          EXPECT_EQ(core::IndexError_NoExist, idx->fetch(0, &fetched));
          SearchResult result;
          result.doc_list_.emplace_back(1, 0);
          ASSERT_EQ(0, idx->search(vector, query, &result));
          EXPECT_TRUE(result.doc_list_.empty());
          int64_t id = 1;
          float score = 0;
          ASSERT_EQ(0, idx->search_internal_ids(vector, query, &id, &score));
          EXPECT_EQ(-1, id);
          EXPECT_TRUE(std::isnan(score));
          EXPECT_EQ(
              core::IndexError_InvalidArgument,
              idx->search(vector, std::make_shared<FlatQueryParam>(), &result));
          query->refiner_param = std::make_shared<RefinerParam>();
          EXPECT_NE(0, idx->search(vector, query, &result));
          query->refiner_param->reference_index = source;
          ASSERT_EQ(0, idx->search(vector, query, &result));
          EXPECT_TRUE(result.doc_list_.empty());
          query->refiner_param.reset();
          query->group_by_param = std::make_shared<GroupByParam>();
          query->group_by_param->group_topk = 1;
          query->group_by_param->group_count = 1;
          query->group_by_param->group_by = [](uint64_t) { return "g"; };
          EXPECT_EQ(param->index_type == IndexType::kIVFRabitq
                        ? 0
                        : core::IndexError_Unsupported,
                    idx->search(vector, query, &result));
          EXPECT_TRUE(result.group_doc_list_.empty());
          query->group_by_param.reset();
          EXPECT_NE(0, idx->add(vector, slots));
        }
        if (param->index_type == IndexType::kIVFRabitq) {
          auto reader = IndexFactory::CreateAndInitIndex(*builders.front());
          EXPECT_EQ(core::IndexError_Mismatch,
                    reader->open(file, {mode, false, true}));
        }
        const auto copy_path = file + "_copy";
        auto copy = IndexFactory::CreateAndInitIndex(*flat);
        ASSERT_EQ(0, copy->open(copy_path, {mode, true}));
        ASSERT_EQ(0, copy->merge({idx, source}, {}));
        EXPECT_TRUE(CountsAre(copy, slots + 3, 1));
        VectorDataBuffer fetched;
        EXPECT_EQ(0, copy->fetch(slots + 1, &fetched));
        ASSERT_EQ(0, copy->close());
        ASSERT_EQ(0, idx->close());
      }
      ASSERT_EQ(0, source->close());
      std::filesystem::remove_all(path);
    }
  }
}

TEST(PhysicalSlotsTest, NullTailPersistsWithoutWrapperMetadata) {
  InitPoolBudget();
  const std::string path = "test_physical_null_tail";
  auto param = FlatParam(kDimension);
  for (auto mode : {StorageType::kMMAP, StorageType::kBufferPool}) {
    std::filesystem::remove_all(path);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, index->open(path, {mode, true}));
    ASSERT_EQ(0, index->add({NullVector{}}, 8193));
    EXPECT_TRUE(CountsAre(index, 8194, 0));
    ASSERT_EQ(0, index->close());
    auto storage = core::IndexFactory::CreateStorage("FileReadStorage");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));
    EXPECT_FALSE(storage->has("IndexDocumentRange"));
    ASSERT_EQ(0, storage->close());
    index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, index->open(path, {mode, false}));
    EXPECT_TRUE(CountsAre(index, 8194, 0));
    ExpectSlots(index->create_index_provider(), 8194);
    ASSERT_EQ(0, index->close());
    std::filesystem::remove_all(path);
  }
}
}  // namespace
}  // namespace zvec::core_interface
