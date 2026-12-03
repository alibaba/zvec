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
using Mode = std::tuple<int, bool, bool, bool>;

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

void ExpectOppositeModeRejected(BaseIndexParam::Pointer param,
                                const std::string &path, bool mmap) {
  param->use_id_map = !param->use_id_map;
  auto index = IndexFactory::CreateAndInitIndex(*param);
  ASSERT_NE(nullptr, index);
  const auto storage = mmap ? StorageOptions::StorageType::kMMAP
                            : StorageOptions::StorageType::kBufferPool;
  EXPECT_EQ(core::IndexError_Mismatch, index->open(path, {storage, false}));
}

class NodePresenceTest : public testing::TestWithParam<Mode> {
 protected:
  void SetUp() override {
    ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                           1024ll);
    std::filesystem::remove_all(path_);
    std::filesystem::create_directory(path_);
  }
  void TearDown() override {
    index_.reset();
    std::filesystem::remove_all(path_);
  }
  BaseIndexParam::Pointer param() {
    const auto [kind, mapped, mmap, contiguous] = GetParam();
    if (kind == 0)
      return FlatIndexParamBuilder()
          .with_dimension(kDimension)
          .with_data_type(DataType::DT_FP32)
          .with_use_id_map(mapped)
          .with_use_contiguous_memory(contiguous)
          .build();
    if (kind == 1)
      return HNSWIndexParamBuilder()
          .with_dimension(kDimension)
          .with_data_type(DataType::DT_FP32)
          .with_use_id_map(mapped)
          .with_use_contiguous_memory(contiguous)
          .build();
    return VamanaIndexParamBuilder()
        .with_dimension(kDimension)
        .with_data_type(DataType::DT_FP32)
        .with_use_id_map(mapped)
        .with_use_contiguous_memory(contiguous)
        .build();
  }
  void open(bool create, bool read_only = false) {
    index_ = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(index_, nullptr);
    EXPECT_EQ(0U, index_->get_slot_count());
    EXPECT_EQ(nullptr, index_->create_index_provider());
    const auto storage = std::get<2>(GetParam())
                             ? StorageOptions::StorageType::kMMAP
                             : StorageOptions::StorageType::kBufferPool;
    ASSERT_EQ(0, index_->open(path_ + "/index", {storage, create, read_only}));
  }
  void insert(uint32_t id) {
    std::vector<float> vector(kDimension, float(id));
    ASSERT_EQ(0, index_->add({DenseVector{vector.data()}}, id));
  }
  BaseIndexQueryParam::Pointer query_param() {
    BaseIndexQueryParam::Pointer params;
    switch (std::get<0>(GetParam())) {
      case 0:
        params = std::make_shared<FlatQueryParam>();
        break;
      case 1:
        params = std::make_shared<HNSWQueryParam>();
        break;
      default:
        params = std::make_shared<VamanaQueryParam>();
        break;
    }
    params->topk = 10;
    return params;
  }
  void check(const std::set<uint64_t> &expected) {
    ASSERT_NE(index_, nullptr);
    EXPECT_EQ(6U, index_->get_doc_count());
    EXPECT_EQ(6U, index_->get_slot_count());
    EXPECT_EQ(expected.size(), index_->get_vector_count());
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
    auto params = query_param();
    params->filter = std::make_shared<IndexFilter>();
    params->filter->set([&](uint64_t key) {
      EXPECT_EQ(1U, expected.count(key)) << key;
      return false;
    });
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
  std::string path_ = "test_node_presence";
  Index::Pointer index_;
};

TEST_P(NodePresenceTest, ProviderCountTracksFilledGaps) {
  open(true);
  insert(2);
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  open(false);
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

  insert(5);
  size_t iterated = 0;
  iter = provider->create_iterator();
  for (; iter->is_valid(); iter->next()) ++iterated;
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(iterated, provider->count());
  EXPECT_EQ(iterated, provider->count());
  iter.reset();
  provider.reset();
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, GapsAreAbsent) {
  open(true);
  insert(2);
  insert(5);
  std::vector<float> invalid(kDimension, 1);
  EXPECT_NE(0, index_->add({DenseVector{invalid.data()}}, UINT32_MAX));
  check({2, 5});
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  open(false);
  check({2, 5});
  ASSERT_EQ(0, index_->close());
  // BufferStorage uses create-if-missing as write intent, preserving an
  // existing file. Reopen writable before filling a previously empty slot.
  open(true);
  // Filling a previous gap changes vector count, not the addressable span.
  insert(1);
  check({1, 2, 5});
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  open(false);
  check({1, 2, 5});
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, VectorCountTracksConcurrentWritesAndReopen) {
  open(true);
  constexpr uint32_t slots = 32;
  ASSERT_EQ(0, index_->add({NullVector{}}, slots - 1));
  ASSERT_EQ(0, index_->close());
  open(true);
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
  EXPECT_EQ(slots, index_->get_vector_count());
  EXPECT_EQ(slots, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
  EXPECT_EQ(0U, index_->get_vector_count());
  EXPECT_EQ(0U, index_->get_slot_count());
  EXPECT_EQ(nullptr, index_->create_index_provider());

  const auto storage = std::get<2>(GetParam())
                           ? StorageOptions::StorageType::kMMAP
                           : StorageOptions::StorageType::kBufferPool;
  ASSERT_EQ(0, index_->open(path_ + "/index", {storage, false, true}));
  EXPECT_EQ(slots, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
}

INSTANTIATE_TEST_SUITE_P(Storage, NodePresenceTest,
                         testing::Combine(testing::Values(0, 1, 2),
                                          testing::Values(false),
                                          testing::Bool(), testing::Bool()));

class NativeNodePresenceTest : public NodePresenceTest {};

INSTANTIATE_TEST_SUITE_P(StorageAndMapping, NativeNodePresenceTest,
                         testing::Combine(testing::Values(0, 1, 2),
                                          testing::Bool(), testing::Bool(),
                                          testing::Bool()));

TEST_P(NativeNodePresenceTest, KeyInsertionHonorsTheSelectedMapping) {
  open(true);
  ASSERT_NE(index_, nullptr);
  auto streamer = index_->index_searcher();
  auto context = streamer->create_context();
  core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, kDimension);
  const bool mapped = std::get<1>(GetParam());
  const std::vector<uint64_t> keys =
      mapped ? std::vector<uint64_t>{(uint64_t{1} << 48) + 17, UINT32_MAX, 5}
             : std::vector<uint64_t>{2, 5};
  std::vector<float> vector(kDimension, 7);
  for (const auto key : keys) {
    if (mapped) {
      ASSERT_EQ(0, streamer->add_impl(key, vector.data(), meta, context));
    } else {
      ASSERT_EQ(0, streamer->add_with_id_impl(static_cast<uint32_t>(key),
                                              vector.data(), meta, context));
    }
  }
  std::vector<float> replacement(kDimension, 9);
  if (mapped) {
    EXPECT_EQ(core::IndexError_Unsupported,
              index_->add({DenseVector{replacement.data()}}, 0));
    EXPECT_EQ(core::IndexError_Unsupported, index_->add({NullVector{}}, 9));
    EXPECT_NE(0,
              streamer->add_with_id_impl(0, replacement.data(), meta, context));
    EXPECT_NE(0,
              streamer->add_with_id_impl(9, replacement.data(), meta, context));
  } else {
    EXPECT_NE(0, streamer->add_impl(2, replacement.data(), meta, context));
    EXPECT_NE(0, streamer->add_impl(9, replacement.data(), meta, context));
  }
  auto check = [&] {
    auto provider = index_->create_index_provider();
    EXPECT_EQ(keys.size(), provider->count());
    EXPECT_EQ(mapped ? keys.size() : 6U, provider->slot_count());
    std::set<uint64_t> actual;
    auto iter = provider->create_iterator();
    for (; iter->is_valid(); iter->next()) actual.insert(iter->key());
    EXPECT_EQ(actual, (std::set<uint64_t>(keys.begin(), keys.end())));
    for (const auto key : keys) {
      core::IndexStorage::MemoryBlock block;
      ASSERT_EQ(0, provider->get_vector(key, block));
      EXPECT_FLOAT_EQ(7, *static_cast<const float *>(block.data()));
    }
    core::IndexStorage::MemoryBlock block;
    EXPECT_NE(0, provider->get_vector(UINT64_MAX, block));
    EXPECT_NE(
        0, provider->get_vector(mapped ? 0 : (uint64_t{1} << 32) + 2, block));
    EXPECT_EQ(
        0, index_->index_searcher()->get_vector_by_id(mapped ? 0 : 2, block));
  };
  check();
  if (!mapped) {
    EXPECT_NE(0, streamer->add_impl((uint64_t{1} << 32) + 2, vector.data(),
                                    meta, context));
  }
  EXPECT_NE(0, streamer->add_impl(UINT64_MAX, vector.data(), meta, context));
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  ExpectOppositeModeRejected(param(), path_ + "/index",
                             std::get<2>(GetParam()));
  open(false);
  check();
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, MergeRejectsExternalKeysBeforeFilteringOrWriting) {
  open(true);
  auto rows = IndexFactory::CreateAndInitIndex(*param());
  auto keyed_param = param();
  keyed_param->use_id_map = true;
  auto keyed = IndexFactory::CreateAndInitIndex(*keyed_param);
  ASSERT_NE(nullptr, rows);
  ASSERT_NE(nullptr, keyed);
  const StorageOptions create{StorageOptions::StorageType::kMMAP, true};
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
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index_->fetch(0, &fetched));
  const auto &data = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
  ASSERT_EQ(sizeof(vector), data.size());
  float value;
  std::memcpy(&value, data.data(), sizeof(value));
  EXPECT_FLOAT_EQ(1.f, value);
  EXPECT_EQ(0, index_->close());
  EXPECT_EQ(0, keyed->close());
  EXPECT_EQ(0, rows->close());
}

TEST_P(NodePresenceTest, MergeOffsetsAndAppendUseSlotSpans) {
  open(true);
  ASSERT_NE(index_, nullptr);
  insert(4);
  const auto storage = std::get<2>(GetParam())
                           ? StorageOptions::StorageType::kMMAP
                           : StorageOptions::StorageType::kBufferPool;
  std::vector<Index::Pointer> sources;
  for (int source_id = 0; source_id < 2; ++source_id) {
    auto source = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(0, source->open(path_ + "/source" + std::to_string(source_id),
                              {storage, true}));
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
  EXPECT_EQ(14U, index_->get_slot_count());
  EXPECT_EQ(4U, index_->get_vector_count());
  for (const auto &[id, value] : std::vector<std::pair<uint32_t, float>>{
           {4, 4}, {7, 2}, {10, 5}, {13, 13}}) {
    VectorDataBuffer fetched;
    ASSERT_EQ(0, index_->fetch(id, &fetched));
    const auto &data = std::get<DenseVectorBuffer>(fetched.vector_buffer).data;
    float actual;
    std::memcpy(&actual, data.data(), sizeof(actual));
    EXPECT_FLOAT_EQ(value, actual);
  }
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  for (auto &source : sources) ASSERT_EQ(0, source->close());
  open(false);
  EXPECT_EQ(14U, index_->get_slot_count());
  EXPECT_EQ(4U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
}
TEST_P(NodePresenceTest, NullInsertionPersistsTrailingDocumentIds) {
  open(true);
  insert(0);  // A genuine all-zero vector is still a vector.
  ASSERT_EQ(0, index_->add({NullVector{}}, 1));
  ASSERT_EQ(0, index_->add({NullVector{}}, 3));
  EXPECT_EQ(4U, index_->get_doc_count());
  EXPECT_EQ(4U, index_->get_slot_count());
  EXPECT_EQ(1U, index_->get_vector_count());
  EXPECT_NE(0, index_->add({NullVector{}}, 0));
  EXPECT_NE(0, index_->add({NullVector{}}, UINT32_MAX));
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(4U, index_->get_doc_count());
  EXPECT_EQ(1U, index_->get_vector_count());
  for (uint32_t row : {1U, 2U, 3U}) {
    VectorDataBuffer value;
    EXPECT_NE(0, index_->fetch(row, &value));
  }
  std::vector<float> query(kDimension, 0);
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({DenseVector{query.data()}}, query_param(), &result));
  ASSERT_EQ(1U, result.doc_list_.size());
  EXPECT_EQ(0U, result.doc_list_[0].key());
  EXPECT_FLOAT_EQ(0, result.doc_list_[0].score());
  ASSERT_EQ(0, index_->close());
  open(true);
  insert(2);  // Fill an absent vector without changing the document range.
  EXPECT_EQ(4U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  ASSERT_EQ(0, index_->add({NullVector{}}, 4));
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(5U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
  open(false, true);
  EXPECT_NE(0, index_->add({NullVector{}}, 5));
  EXPECT_EQ(5U, index_->get_doc_count());
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, AllNullCoreIndexCanReopenAndAcceptAValue) {
  open(true);
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  ASSERT_EQ(0, index_->add({NullVector{}}, 8193));
  EXPECT_EQ(8194U, index_->get_doc_count());
  EXPECT_EQ(8194U, index_->get_slot_count());
  EXPECT_EQ(0U, index_->get_vector_count());
  auto iter = index_->create_index_provider()->create_iterator();
  EXPECT_FALSE(iter->is_valid());
  iter.reset();
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(8194U, index_->get_doc_count());
  EXPECT_EQ(0U, index_->get_vector_count());
  std::vector<float> query(kDimension, 0);
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({DenseVector{query.data()}}, query_param(), &result));
  EXPECT_TRUE(result.doc_list_.empty());
  ASSERT_EQ(0, index_->close());
  open(true);
  insert(2);
  EXPECT_EQ(8194U, index_->get_doc_count());
  EXPECT_EQ(1U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(8194U, index_->get_doc_count());
  VectorDataBuffer value;
  EXPECT_EQ(0, index_->fetch(2, &value));
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, MergeFiltersEveryDocumentIncludingNullTails) {
  open(true);
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  insert(1);
  const auto storage = std::get<2>(GetParam())
                           ? StorageOptions::StorageType::kMMAP
                           : StorageOptions::StorageType::kBufferPool;
  std::vector<Index::Pointer> sources;
  for (int source_id = 0; source_id < 3; ++source_id) {
    auto source = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(source, nullptr);
    ASSERT_EQ(0, source->open(path_ + "/source" + std::to_string(source_id),
                              {storage, true}));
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
  EXPECT_EQ(7U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  auto provider = index_->create_index_provider();
  std::set<uint64_t> keys;
  auto iter = provider->create_iterator();
  for (; iter->is_valid(); iter->next()) keys.insert(iter->key());
  EXPECT_EQ((std::set<uint64_t>{1, 2}), keys);
  iter.reset();
  provider.reset();
  for (auto &source : sources) ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(7U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
}

TEST_P(NodePresenceTest, AllNullMergeKeepsOnlyRetainedDocumentRows) {
  open(true);
  ASSERT_EQ(0, index_->add({NullVector{}}, 2));
  auto source = IndexFactory::CreateAndInitIndex(*param());
  ASSERT_NE(source, nullptr);
  const auto storage = std::get<2>(GetParam())
                           ? StorageOptions::StorageType::kMMAP
                           : StorageOptions::StorageType::kBufferPool;
  ASSERT_EQ(0, source->open(path_ + "/source", {storage, true}));
  ASSERT_EQ(0, source->add({NullVector{}}, 5));
  ASSERT_EQ(0, source->close());
  source = IndexFactory::CreateAndInitIndex(*param());
  ASSERT_EQ(0, source->open(path_ + "/source", {storage, false}));
  std::vector<uint64_t> visited;
  IndexFilter filter;
  filter.set([&](uint64_t row) {
    visited.push_back(row);
    return row == 1 || row == 5;
  });
  ASSERT_EQ(0, index_->merge({source}, filter));
  EXPECT_EQ((std::vector<uint64_t>{0, 1, 2, 3, 4, 5}), visited);
  EXPECT_EQ(7U, index_->get_doc_count());
  EXPECT_EQ(7U, index_->get_slot_count());
  EXPECT_EQ(0U, index_->get_vector_count());
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(7U, index_->get_doc_count());
  EXPECT_EQ(0U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
}

// Sparse indexes use the same independent presence and key-mapping contract.
class SparseNodePresenceTest
    : public testing::TestWithParam<std::tuple<bool, bool, bool>> {
 protected:
  void SetUp() override {
    ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                           1024ll);
    std::filesystem::remove_all(path_);
    std::filesystem::create_directory(path_);
  }
  void TearDown() override {
    index_.reset();
    std::filesystem::remove_all(path_);
  }
  BaseIndexParam::Pointer param() {
    const auto [graph, mapped, mmap] = GetParam();
    BaseIndexParam::Pointer param;
    if (graph)
      param = HNSWIndexParamBuilder()
                  .with_is_sparse(true)
                  .with_dimension(0)
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kInnerProduct)
                  .with_use_id_map(mapped)
                  .build();
    else
      param = FlatIndexParamBuilder()
                  .with_is_sparse(true)
                  .with_dimension(0)
                  .with_data_type(DataType::DT_FP32)
                  .with_metric_type(MetricType::kInnerProduct)
                  .with_use_id_map(mapped)
                  .build();
    return param;
  }
  void open(bool create) {
    index_ = IndexFactory::CreateAndInitIndex(*param());
    ASSERT_NE(index_, nullptr);
    const bool mmap = std::get<2>(GetParam());
    auto storage = mmap ? StorageOptions::StorageType::kMMAP
                        : StorageOptions::StorageType::kBufferPool;
    ASSERT_EQ(0, index_->open(path_ + "/index", {storage, create}));
  }
  void check(const std::set<uint64_t> &expected, size_t slots,
             bool native_mapped = false) {
    EXPECT_EQ(slots, index_->get_slot_count());
    EXPECT_EQ(expected.size(), index_->get_vector_count());
    auto provider = index_->index_searcher()->create_sparse_provider();
    ASSERT_NE(provider, nullptr);
    EXPECT_EQ(slots, provider->slot_count());
    EXPECT_EQ(expected.size(), provider->count());
    std::set<uint64_t> actual;
    auto iter = provider->create_iterator();
    for (; iter->is_valid(); iter->next()) actual.insert(iter->key());
    EXPECT_EQ(expected, actual);
    for (uint64_t key : expected) {
      uint32_t count = 0;
      std::string indices, values;
      ASSERT_EQ(0, provider->get_sparse_vector(key, &count, &indices, &values));
      EXPECT_EQ(1U, count);
      ASSERT_EQ(sizeof(float), values.size());
      float value;
      std::memcpy(&value, values.data(), sizeof(value));
      EXPECT_FLOAT_EQ(7, value);
    }
    for (uint64_t key : std::vector<uint64_t>{0, 1, 3, 4, 6, UINT64_MAX,
                                              (uint64_t{1} << 32) + 2}) {
      uint32_t count;
      std::string indices, values;
      EXPECT_NE(0, provider->get_sparse_vector(key, &count, &indices, &values))
          << key;
      // Index::fetch accepts a physical document ID, unlike provider key
      // lookup.
      if (key <= UINT32_MAX) {
        VectorDataBuffer buffer;
        bool present =
            native_mapped ? key < expected.size() : expected.count(key) != 0;
        EXPECT_EQ(present,
                  index_->fetch(static_cast<uint32_t>(key), &buffer) == 0)
            << key;
      }
    }
    BaseIndexQueryParam::Pointer params;
    if (std::get<0>(GetParam()))
      params = std::make_shared<HNSWQueryParam>();
    else
      params = std::make_shared<FlatQueryParam>();
    params->topk = 10;
    uint32_t dimension = 17;
    float value = 1;
    params->filter = std::make_shared<IndexFilter>();
    params->filter->set([&](uint64_t key) {
      EXPECT_EQ(1U, expected.count(key)) << key;
      return false;
    });
    auto candidates =
        std::make_shared<std::vector<uint64_t>>(std::initializer_list<uint64_t>{
            0, 1, 3, 4, 6, UINT64_MAX, (uint64_t{1} << 32) + 2});
    candidates->insert(candidates->end(), expected.begin(), expected.end());
    for (bool candidate_search : {false, true}) {
      params->bf_pks = candidate_search ? candidates : nullptr;
      SearchResult result;
      ASSERT_EQ(0, index_->search({SparseVector{1, &dimension, &value}}, params,
                                  &result));
      actual.clear();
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
  std::string path_ = "test_sparse_node_presence";
  Index::Pointer index_;
};

TEST_P(SparseNodePresenceTest, ProviderCountTracksFilledGaps) {
  open(true);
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
  EXPECT_EQ(3U, provider->count());
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 5));
  size_t iterated = 0;
  auto iter = provider->create_iterator();
  for (; iter->is_valid(); iter->next()) ++iterated;
  EXPECT_EQ(0, iter->status());
  EXPECT_EQ(iterated, provider->count());
  EXPECT_EQ(iterated, provider->count());
  iter.reset();
  provider.reset();
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, GapsAreAbsent) {
  open(true);
  uint32_t dimension = 17;
  float value = 7;
  for (uint32_t id : {2U, 5U})
    ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, id));
  EXPECT_NE(0, index_->add({SparseVector{1, &dimension, &value}}, UINT32_MAX));
  check({2, 5}, 6);
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  open(false);
  check({2, 5}, 6);
  ASSERT_EQ(0, index_->close());
}

class NativeSparseNodePresenceTest : public SparseNodePresenceTest {};

INSTANTIATE_TEST_SUITE_P(StorageAndMapping, NativeSparseNodePresenceTest,
                         testing::Combine(testing::Bool(), testing::Bool(),
                                          testing::Bool()));

TEST_P(NativeSparseNodePresenceTest, NativeKeyInsertionHonorsMapping) {
  open(true);
  auto streamer = index_->index_searcher();
  auto context = streamer->create_context();
  core::IndexQueryMeta meta(core::IndexMeta::DT_FP32, 0);
  uint32_t dimension = 17;
  float value = 7;
  bool mapped = std::get<1>(GetParam());
  std::set<uint64_t> keys =
      mapped ? std::set<uint64_t>{(uint64_t{1} << 48) + 17, UINT32_MAX, 5}
             : std::set<uint64_t>{2, 5};
  for (auto key : keys) {
    if (mapped) {
      ASSERT_EQ(0,
                streamer->add_impl(key, 1, &dimension, &value, meta, context));
    } else {
      ASSERT_EQ(0,
                streamer->add_with_id_impl(static_cast<uint32_t>(key), 1,
                                           &dimension, &value, meta, context));
    }
  }
  float replacement = 9;
  if (mapped) {
    EXPECT_EQ(core::IndexError_Unsupported,
              index_->add({SparseVector{1, &dimension, &replacement}}, 0));
    EXPECT_EQ(core::IndexError_Unsupported, index_->add({NullVector{}}, 9));
    EXPECT_NE(0, streamer->add_with_id_impl(0, 1, &dimension, &replacement,
                                            meta, context));
    EXPECT_NE(0, streamer->add_with_id_impl(9, 1, &dimension, &replacement,
                                            meta, context));
  } else {
    EXPECT_NE(
        0, streamer->add_impl(2, 1, &dimension, &replacement, meta, context));
    EXPECT_NE(
        0, streamer->add_impl(9, 1, &dimension, &replacement, meta, context));
  }
  EXPECT_NE(
      0, streamer->add_impl(UINT64_MAX, 1, &dimension, &value, meta, context));
  if (!mapped) {
    EXPECT_NE(0, streamer->add_impl((uint64_t{1} << 32) + 2, 1, &dimension,
                                    &value, meta, context));
  }
  check(keys, mapped ? keys.size() : 6U, mapped);
  ASSERT_EQ(0, index_->flush());
  ASSERT_EQ(0, index_->close());
  ExpectOppositeModeRejected(param(), path_ + "/index",
                             std::get<2>(GetParam()));
  open(false);
  check(keys, mapped ? keys.size() : 6U, mapped);
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, NullInsertionPersistsTrailingSparseDocumentIds) {
  open(true);
  ASSERT_EQ(0, index_->add({NullVector{}}, 0));
  uint32_t dimension = 17;
  float value = 7;
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 1));
  ASSERT_EQ(0, index_->add({SparseVector{0, nullptr, nullptr}}, 2));
  ASSERT_EQ(0, index_->add({NullVector{}}, 4));
  EXPECT_EQ(5U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(5U, index_->get_doc_count());
  VectorDataBuffer fetched;
  EXPECT_EQ(0, index_->fetch(1, &fetched));
  ASSERT_EQ(0, index_->fetch(2, &fetched));
  EXPECT_EQ(0U, std::get<SparseVectorBuffer>(fetched.vector_buffer).count);
  EXPECT_NE(0, index_->fetch(4, &fetched));
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, ConcurrentNullAndVectorAddsPreserveSlots) {
  open(true);
  ASSERT_NE(nullptr, index_);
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
  EXPECT_EQ(id + 1, index_->get_slot_count());
  EXPECT_EQ(1U, index_->get_vector_count());
  VectorDataBuffer fetched;
  EXPECT_EQ(0, index_->fetch(id, &fetched));
  ASSERT_EQ(0, index_->close());
}

TEST_P(SparseNodePresenceTest, AllNullMergeSurvivesReopenAndFill) {
  open(true);
  ASSERT_EQ(0, index_->add({NullVector{}}, 1));
  const auto [graph, mapped, mmap] = GetParam();
  BaseIndexParam::Pointer p =
      graph ? std::static_pointer_cast<BaseIndexParam>(
                  HNSWIndexParamBuilder()
                      .with_is_sparse(true)
                      .with_dimension(0)
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kInnerProduct)
                      .with_use_id_map(mapped)
                      .build())
            : std::static_pointer_cast<BaseIndexParam>(
                  FlatIndexParamBuilder()
                      .with_is_sparse(true)
                      .with_dimension(0)
                      .with_data_type(DataType::DT_FP32)
                      .with_metric_type(MetricType::kInnerProduct)
                      .with_use_id_map(mapped)
                      .build());
  const auto storage = mmap ? StorageOptions::StorageType::kMMAP
                            : StorageOptions::StorageType::kBufferPool;
  auto source = IndexFactory::CreateAndInitIndex(*p);
  ASSERT_EQ(0, source->open(path_ + "/source", {storage, true}));
  ASSERT_EQ(0, source->add({NullVector{}}, 5));
  ASSERT_EQ(0, source->close());
  source = IndexFactory::CreateAndInitIndex(*p);
  ASSERT_EQ(0, source->open(path_ + "/source", {storage, false}));
  IndexFilter filter;
  filter.set([](uint64_t row) { return row == 1 || row == 4; });
  ASSERT_EQ(0, index_->merge({source}, filter));
  EXPECT_EQ(6U, index_->get_slot_count());
  EXPECT_EQ(0U, index_->get_vector_count());
  ASSERT_EQ(0, source->close());
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(6U, index_->get_doc_count());
  auto provider = index_->index_searcher()->create_sparse_provider();
  auto slots = provider->create_slot_iterator();
  uint32_t rows = 0;
  for (; slots->is_valid(); slots->next(), ++rows)
    EXPECT_EQ(UINT64_MAX, slots->key());
  EXPECT_EQ(6U, rows);
  slots.reset();
  provider.reset();
  uint32_t dimension = 17;
  float value = 7;
  auto query = graph ? std::static_pointer_cast<BaseIndexQueryParam>(
                           std::make_shared<HNSWQueryParam>())
                     : std::static_pointer_cast<BaseIndexQueryParam>(
                           std::make_shared<FlatQueryParam>());
  query->topk = 10;
  SearchResult result;
  ASSERT_EQ(
      0, index_->search({SparseVector{1, &dimension, &value}}, query, &result));
  EXPECT_TRUE(result.doc_list_.empty());
  ASSERT_EQ(0, index_->close());
  open(true);
  ASSERT_EQ(0, index_->add({SparseVector{1, &dimension, &value}}, 2));
  ASSERT_EQ(0, index_->add({SparseVector{0, nullptr, nullptr}}, 4));
  ASSERT_EQ(0, index_->close());
  open(false);
  EXPECT_EQ(6U, index_->get_doc_count());
  EXPECT_EQ(2U, index_->get_vector_count());
  VectorDataBuffer fetched;
  ASSERT_EQ(0, index_->fetch(4, &fetched));
  EXPECT_EQ(0U, std::get<SparseVectorBuffer>(fetched.vector_buffer).count);
  EXPECT_NE(0, index_->fetch(5, &fetched));
  ASSERT_EQ(0, index_->close());
}

INSTANTIATE_TEST_SUITE_P(Storage, SparseNodePresenceTest,
                         testing::Combine(testing::Bool(),
                                          testing::Values(false),
                                          testing::Bool()));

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
        ASSERT_EQ(0, source->open(path + "/source",
                                  {StorageOptions::StorageType::kMMAP, true}));
        ASSERT_EQ(0, target->open(path + "/target",
                                  {StorageOptions::StorageType::kMMAP, true}));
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
        EXPECT_EQ(slots, target->get_slot_count());
        EXPECT_EQ(vectors, target->get_vector_count());
        ASSERT_EQ(0, source->close());
        ASSERT_EQ(0, target->close());
        target = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(0, target->open(path + "/target",
                                  {StorageOptions::StorageType::kMMAP, false}));
        EXPECT_EQ(slots, target->get_slot_count());
        EXPECT_EQ(vectors, target->get_vector_count());
        VectorDataBuffer fetched;
        for (uint32_t id = 0; id < slots; ++id) {
          if (id < vectors) {
            EXPECT_EQ(0, target->fetch(id, &fetched));
          } else {
            EXPECT_NE(0, target->fetch(id, &fetched));
          }
        }
        ASSERT_EQ(0, target->close());
        std::filesystem::remove_all(path);
      }
    }
  }
}

TEST(PhysicalSlotsTest, BuilderTrainingPersistsEmptySlots) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_dimension(64)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_dimension(64)
                       .with_data_type(DataType::DT_FP32)
                       .with_n_list(2)
                       .with_total_bits(4)
                       .build());
#endif
#if DISKANN_SUPPORTED
  params.push_back(DiskAnnIndexParamBuilder()
                       .with_dimension(64)
                       .with_data_type(DataType::DT_FP32)
                       .with_max_degree(8)
                       .with_list_size(16)
                       .with_pq_chunk_num(4)
                       .build());
#endif
  auto flat = FlatIndexParamBuilder()
                  .with_dimension(64)
                  .with_data_type(DataType::DT_FP32)
                  .build();
  const std::string path = "test_builder_document_range";
  for (const auto &param : params) {
    for (auto storage : {StorageOptions::StorageType::kMMAP,
                         StorageOptions::StorageType::kBufferPool}) {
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
        EXPECT_EQ(rows, index->get_doc_count());
        EXPECT_EQ(rows, index->get_slot_count());
        EXPECT_EQ(15U, index->get_vector_count());
        const std::vector<float> vector(64, 1.0f);
        ASSERT_EQ(0, index->add({DenseVector{vector.data()}}, 2));
        EXPECT_EQ(16U, index->get_vector_count());
        ASSERT_EQ(0, index->add({DenseVector{vector.data()}}, 2));
        EXPECT_EQ(16U, index->get_vector_count());
        const auto empty_path = path + "_empty";
        std::filesystem::remove_all(empty_path);
        auto empty = IndexFactory::CreateAndInitIndex(*flat);
        ASSERT_EQ(0, empty->open(empty_path, {storage, true}));
        EXPECT_EQ(core::IndexError_Unsupported, index->merge({empty}, {}));
        ASSERT_EQ(0, empty->close());
        std::filesystem::remove_all(empty_path);
        ASSERT_EQ(0, index->train());
        EXPECT_EQ(rows, index->get_doc_count());
        EXPECT_EQ(rows, index->get_slot_count());
        EXPECT_EQ(16U, index->get_vector_count());
        EXPECT_NE(0, index->add({NullVector{}}, rows));
        ASSERT_EQ(0, index->close());
        index = IndexFactory::CreateAndInitIndex(*param);
        ASSERT_EQ(0, index->open(path, {storage, false}));
        EXPECT_EQ(rows, index->get_doc_count());
        EXPECT_EQ(16U, index->get_vector_count());
        auto iter = index->create_index_provider()->create_iterator();
        std::set<uint64_t> keys;
        for (; iter->is_valid(); iter->next()) keys.insert(iter->key());
        EXPECT_EQ(0, iter->status());
        EXPECT_EQ(16U, keys.size());
        for (uint32_t id = 1; id <= 16; ++id) EXPECT_EQ(1U, keys.count(id * 2));
        iter.reset();
        auto provider = index->create_index_provider();
        auto slots = provider->create_slot_iterator();
        uint32_t row = 0;
        for (; slots->is_valid(); slots->next(), ++row) {
          EXPECT_EQ(row != 0 && row <= 32 && row % 2 == 0 ? uint64_t(row)
                                                          : UINT64_MAX,
                    slots->key());
        }
        EXPECT_EQ(rows, row);
        EXPECT_EQ(0, slots->status());
        slots.reset();
        provider.reset();
        VectorDataBuffer value;
        if (param->index_type != IndexType::kIVFRabitq) {
          EXPECT_EQ(0, index->fetch(2, &value));
        }
        EXPECT_NE(0, index->fetch(0, &value));
        EXPECT_NE(0, index->fetch(39, &value));

        BaseIndexQueryParam::Pointer query;
        if (param->index_type == IndexType::kIVF)
          query = std::make_shared<IVFQueryParam>();
        else if (param->index_type == IndexType::kIVFRabitq)
          query = std::make_shared<IVFRabitqQueryParam>();
        else
          query = std::make_shared<DiskAnnQueryParam>();
        query->topk = 10;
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
          {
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
              EXPECT_EQ(rows, merged->get_doc_count());
              EXPECT_EQ(16U, merged->get_vector_count());
              ASSERT_EQ(0, merged->close());
              merged = IndexFactory::CreateAndInitIndex(*target_param);
              ASSERT_EQ(0, merged->open(merged_path, {storage, false}));
              EXPECT_EQ(rows, merged->get_doc_count());
              auto values = merged->create_index_provider()->create_iterator();
              std::set<uint64_t> actual;
              for (; values->is_valid(); values->next())
                actual.insert(values->key());
              EXPECT_EQ(0, values->status());
              EXPECT_EQ(16U, actual.size());
              for (uint32_t ordinal = 0; ordinal < 16; ++ordinal)
                EXPECT_EQ(1U, actual.count((ordinal + 1) * 2));
              values.reset();
              ASSERT_EQ(0, merged->close());
              std::filesystem::remove_all(merged_path);
            }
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
  const auto mode = StorageOptions::StorageType::kMMAP;
  const std::string path = "test_ivf_reuse";
  std::vector<BaseIndexParam::Pointer> params{
      IVFIndexParamBuilder()
          .with_dimension(64)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(1)
          .build()};
#if RABITQ_SUPPORTED
  params.push_back(IVFRabitqIndexParamBuilder()
                       .with_dimension(64)
                       .with_data_type(DataType::DT_FP32)
                       .with_n_list(1)
                       .with_total_bits(4)
                       .build());
#endif
  for (const auto &param : params) {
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
    EXPECT_NE(0, idx->open(path + "/full", {mode, false, true}));
    EXPECT_EQ(2U, idx->get_slot_count());
    ASSERT_EQ(0, idx->close());

    ASSERT_EQ(0, idx->open(path + "/full", {mode, false, true}));
    EXPECT_EQ(4U, idx->get_slot_count());
    EXPECT_EQ(3U, idx->get_vector_count());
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
  const auto mode = StorageOptions::StorageType::kMMAP;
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
  auto flat = FlatIndexParamBuilder()
                  .with_dimension(64)
                  .with_data_type(DataType::DT_FP32)
                  .build();
  for (bool prefix : {false, true}) {
    auto target = IndexFactory::CreateAndInitIndex(*flat);
    ASSERT_EQ(
        0, target->open(path + (prefix ? "/prefix" : "/suffix"), {mode, true}));
    ASSERT_EQ(0,
              target->merge(prefix ? std::vector<Index::Pointer>{empty, live}
                                   : std::vector<Index::Pointer>{live, empty},
                            {}));
    EXPECT_EQ(40U, target->get_slot_count());
    EXPECT_EQ(32U, target->get_vector_count());
    VectorDataBuffer expected, actual;
    ASSERT_EQ(0, live->fetch(3, &expected));
    ASSERT_EQ(0, target->fetch(prefix ? 11 : 3, &actual));
    EXPECT_EQ(std::get<DenseVectorBuffer>(expected.vector_buffer).data,
              std::get<DenseVectorBuffer>(actual.vector_buffer).data);
    EXPECT_NE(0, target->fetch(prefix ? 0 : 39, &actual));
    ASSERT_EQ(0, target->close());
  }
  auto wrong =
      IndexFactory::CreateAndInitIndex(*FlatIndexParamBuilder()
                                            .with_dimension(32)
                                            .with_data_type(DataType::DT_FP32)
                                            .build());
  ASSERT_EQ(0, wrong->open(path + "/wrong", {mode, true}));
  EXPECT_EQ(core::IndexError_Mismatch, wrong->merge({empty}, {}));
  ASSERT_EQ(0, wrong->close());
  ASSERT_EQ(0, live->close());
  ASSERT_EQ(0, empty->close());
  std::filesystem::remove_all(path);
}

TEST(PhysicalSlotsTest, AllNullBuildersPersistAndMergeWithoutTrainingData) {
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  auto flat = FlatIndexParamBuilder()
                  .with_dimension(64)
                  .with_data_type(DataType::DT_FP32)
                  .build();
  std::vector<BaseIndexParam::Pointer> builders{
      IVFIndexParamBuilder()
          .with_dimension(64)
          .with_data_type(DataType::DT_FP32)
          .with_n_list(2)
          .build()};
#if RABITQ_SUPPORTED
  builders.push_back(IVFRabitqIndexParamBuilder()
                         .with_dimension(64)
                         .with_data_type(DataType::DT_FP32)
                         .with_n_list(2)
                         .with_total_bits(4)
                         .build());
#endif
#if DISKANN_SUPPORTED
  builders.push_back(DiskAnnIndexParamBuilder()
                         .with_dimension(64)
                         .with_data_type(DataType::DT_FP32)
                         .with_max_degree(8)
                         .with_list_size(16)
                         .with_pq_chunk_num(4)
                         .build());
#endif
  const std::string path = "test_all_null_builders";
  std::vector<float> value(64, 1.0f);
  VectorData vector{DenseVector{value.data()}};
  for (const auto &param : builders) {
    for (auto mode : {StorageOptions::StorageType::kMMAP,
                      StorageOptions::StorageType::kBufferPool}) {
      SCOPED_TRACE(static_cast<int>(param->index_type));
      SCOPED_TRACE(static_cast<int>(mode));
      std::filesystem::remove_all(path);
      std::filesystem::create_directory(path);
      auto source = IndexFactory::CreateAndInitIndex(*flat);
      ASSERT_EQ(0, source->open(path + "/source", {mode, true}));
      ASSERT_EQ(0, source->add(vector, 1));
      ASSERT_EQ(0, source->add({NullVector{}}, 2));
      BaseIndexQueryParam::Pointer query;
      if (param->index_type == IndexType::kIVF)
        query = std::make_shared<IVFQueryParam>();
      else if (param->index_type == IndexType::kIVFRabitq)
        query = std::make_shared<IVFRabitqQueryParam>();
      else
        query = std::make_shared<DiskAnnQueryParam>();
      query->topk = 1;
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
          if (reopen) {
            ASSERT_EQ(0, idx->close());
            idx = IndexFactory::CreateAndInitIndex(*param);
            ASSERT_EQ(0, idx->open(file, {mode, false, true}));
          }
          EXPECT_EQ(slots, idx->get_slot_count());
          EXPECT_EQ(0U, idx->get_vector_count());
          auto provider = idx->create_index_provider();
          ASSERT_NE(nullptr, provider);
          EXPECT_FALSE(provider->create_iterator()->is_valid());
          auto rows = provider->create_slot_iterator();
          for (uint32_t id = 0; id < slots; ++id) {
            ASSERT_TRUE(rows->is_valid());
            EXPECT_EQ(UINT64_MAX, rows->key());
            rows->next();
          }
          EXPECT_FALSE(rows->is_valid());
          EXPECT_EQ(0, rows->status());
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
          ASSERT_EQ(0, reader->open(file, {mode, false, true}));
          auto standard_query = std::make_shared<IVFQueryParam>();
          standard_query->nprobe = 1;
          standard_query->group_by_param = std::make_shared<GroupByParam>();
          standard_query->group_by_param->group_by = [](uint64_t) {
            return "g";
          };
          SearchResult empty;
          EXPECT_EQ(slots, reader->get_slot_count());
          EXPECT_EQ(0, reader->search(vector, standard_query, &empty));
          EXPECT_TRUE(empty.group_doc_list_.empty());
          ASSERT_EQ(0, reader->close());
        }
        const auto copy_path = file + "_copy";
        auto copy = IndexFactory::CreateAndInitIndex(*flat);
        ASSERT_EQ(0, copy->open(copy_path, {mode, true}));
        ASSERT_EQ(0, copy->merge({idx, source}, {}));
        EXPECT_EQ(slots + 3, copy->get_slot_count());
        EXPECT_EQ(1U, copy->get_vector_count());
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
  ::zvec::ailego::PoolPayloadBudget::get_instance().init(2 * 1024ll * 1024ll *
                                                         1024ll);
  const std::string path = "test_physical_null_tail";
  auto param = FlatIndexParamBuilder()
                   .with_dimension(kDimension)
                   .with_data_type(DataType::DT_FP32)
                   .build();
  for (auto mode : {StorageOptions::StorageType::kMMAP,
                    StorageOptions::StorageType::kBufferPool}) {
    std::filesystem::remove_all(path);
    auto index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, index->open(path, {mode, true}));
    ASSERT_EQ(0, index->add({NullVector{}}, 8193));
    EXPECT_EQ(8194U, index->get_slot_count());
    EXPECT_EQ(0U, index->get_vector_count());
    ASSERT_EQ(0, index->close());
    auto storage = core::IndexFactory::CreateStorage("FileReadStorage");
    ASSERT_EQ(0, storage->init({}));
    ASSERT_EQ(0, storage->open(path, false));
    EXPECT_FALSE(storage->has("IndexDocumentRange"));
    ASSERT_EQ(0, storage->close());
    index = IndexFactory::CreateAndInitIndex(*param);
    ASSERT_EQ(0, index->open(path, {mode, false}));
    EXPECT_EQ(8194U, index->get_doc_count());
    auto provider = index->create_index_provider();
    auto iter = provider->create_slot_iterator();
    size_t slots = 0;
    for (; iter->is_valid(); iter->next(), ++slots)
      EXPECT_EQ(UINT64_MAX, iter->key());
    EXPECT_EQ(8194U, slots);
    EXPECT_EQ(0, iter->status());
    iter.reset();
    provider.reset();
    ASSERT_EQ(0, index->close());
    std::filesystem::remove_all(path);
  }
}
}  // namespace
}  // namespace zvec::core_interface
