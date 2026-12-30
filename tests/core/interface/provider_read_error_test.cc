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
#include <cstddef>
#include <cstring>
#include <tuple>
#include <gtest/gtest.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/interface/index.h>
#include "algorithm/diskann/diskann_params.h"
#include "algorithm/hnsw/hnsw_index_provider.h"
#include "algorithm/hnsw/hnsw_streamer.h"
#include "algorithm/hnsw/hnsw_streamer_entity.h"
#include "algorithm/ivf/ivf_params.h"
#include "algorithm/vamana/vamana_index_provider.h"
#include "algorithm/vamana/vamana_streamer_entity.h"

namespace zvec::core {
namespace {

TEST(IndexFetchTest, PropagatesVectorReadErrors) {
  struct FailingStreamer : HnswStreamer {
    int get_vector_by_id(uint32_t, IndexStorage::MemoryBlock &) const override {
      return IndexError_ReadData;
    }
    int get_sparse_vector_by_id(uint32_t, uint32_t *, std::string *,
                                std::string *) const override {
      return IndexError_ReadData;
    }
  };
  struct FailingIndex : core_interface::HNSWIndex {
    explicit FailingIndex(bool sparse) {
      is_open_ = true;
      is_sparse_ = sparse;
      streamer_ = std::make_shared<FailingStreamer>();
    }
  };
  for (bool sparse : {false, true}) {
    core_interface::VectorDataBuffer result;
    EXPECT_EQ(IndexError_ReadData, FailingIndex(sparse).fetch(0, &result));
  }
}

class FailingSegment : public IndexStorage::Segment {
 public:
  static constexpr size_t kDimension = 64;
  struct Record {
    std::array<float, kDimension> vector{1, 2};
    uint64_t key{kInvalidKey};
  };
  static constexpr size_t kSecondKey = sizeof(Record) + offsetof(Record, key);
  std::array<Record, 2> records{};
  size_t failed_offset{SIZE_MAX};

  size_t data_size() const override {
    return sizeof(records);
  }
  uint32_t data_crc() const override {
    return 0;
  }
  size_t padding_size() const override {
    return 0;
  }
  size_t capacity() const override {
    return data_size();
  }
  size_t fetch(size_t offset, void *out, size_t length) const override {
    if (offset > data_size() || length > data_size() - offset) return 0;
    if (offset == failed_offset && length) --length;
    std::memcpy(out, reinterpret_cast<const char *>(records.data()) + offset,
                length);
    return length;
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t length) override {
    block.reset();
    if (offset > data_size() || length > data_size() - offset) return 0;
    if (offset == failed_offset) return length ? length - 1 : 0;
    block.reset(reinterpret_cast<char *>(records.data()) + offset);
    return length;
  }
  size_t write(size_t, const void *, size_t) override {
    return 0;
  }
  size_t resize(size_t) override {
    return 0;
  }
  void update_data_crc(uint32_t) override {}
  Pointer clone() override {
    return std::make_shared<FailingSegment>(*this);
  }
};

template <typename Entity>
class EntityWithFailingSegment : public Entity {
 public:
  EntityWithFailingSegment(IndexStreamer::Stats &stats,
                           const std::shared_ptr<FailingSegment> &segment)
      : Entity(stats) {
    this->set_vector_size(sizeof(FailingSegment::Record::vector));
    this->set_node_size(sizeof(FailingSegment::Record));
    *this->mutable_doc_cnt() = 2;
    this->node_index_mask_bits_ = 1;
    this->node_index_mask_ = 1;
    this->node_chunks_.push_back(segment);
  }
};

TEST(DocumentBuilderTest, ShortKeyReadCannotProduceNullDocumentRange) {
  using Entity = EntityWithFailingSegment<HnswStreamerEntity>;
  IndexStreamer::Stats stats;
  IndexMeta meta(IndexMeta::DataType::DT_FP32, FailingSegment::kDimension);
  meta.set_metric("SquaredEuclidean", 0, ailego::Params{});
  auto provider = [&](const std::shared_ptr<FailingSegment> &segment) {
    return std::make_shared<HnswIndexProvider>(
        meta, std::make_shared<Entity>(stats, segment), "test", false);
  };
  auto segment = std::make_shared<FailingSegment>();
  segment->records[1].key = 1;
  segment->failed_offset = FailingSegment::kSecondKey;
  auto unreadable = provider(segment);
  // A short read after a live key also makes count() return zero, but the
  // iterator starts on a valid value with no error yet.
  auto partial = std::make_shared<FailingSegment>(*segment);
  partial->records[0].key = 0;
  auto nonempty = provider(partial);
  auto empty = provider(std::make_shared<FailingSegment>());

  ailego::Params params;
  params.set(PARAM_IVF_BUILDER_CENTROID_COUNT, "1");
  params.set(PARAM_IVF_SEARCHER_DOCUMENT_IDS, true);
  params.set(PARAM_DISKANN_SEARCHER_DOCUMENT_IDS, true);
  const char *builders[] = {
      "IVFBuilder",
#if RABITQ_SUPPORTED
      "IvfRabitqBuilder",
#endif
#if DISKANN_SUPPORTED
      "DiskAnnBuilder",
#endif
  };
  for (auto name : builders) {
    SCOPED_TRACE(name);
    auto builder = IndexFactory::CreateBuilder(name);
    ASSERT_NE(nullptr, builder);
    ASSERT_EQ(0, builder->init(meta, params));
    EXPECT_EQ(IndexError_ReadData, builder->train(unreadable));
    EXPECT_EQ(IndexError_ReadData, builder->train(nonempty));
    ASSERT_EQ(0, builder->train(empty));
    EXPECT_EQ(IndexError_ReadData, builder->build(unreadable));
    EXPECT_EQ(IndexError_ReadData, builder->build(nonempty));
    ASSERT_EQ(0, builder->build(empty));
    EXPECT_EQ(2U, builder->slot_count());
  }
}

template <typename Pair>
class ProviderReadErrorTest : public testing::Test {};
using DenseProviders =
    testing::Types<std::pair<HnswStreamerEntity, HnswIndexProvider>,
                   std::pair<VamanaStreamerEntity, VamanaIndexProvider>>;
TYPED_TEST_SUITE(ProviderReadErrorTest, DenseProviders);

TYPED_TEST(ProviderReadErrorTest, ShortKeyReadIsNotAnEmptySlot) {
  using Entity = EntityWithFailingSegment<typename TypeParam::first_type>;
  using Provider = typename TypeParam::second_type;
  IndexStreamer::Stats stats;
  auto segment = std::make_shared<FailingSegment>();
  segment->records[1].key = 1;
  auto entity = std::make_shared<Entity>(stats, segment);
  IndexMeta meta(IndexMeta::DataType::DT_FP32, FailingSegment::kDimension);
  Provider provider(meta, entity, "test", /*budget_workspace=*/false);
  for (bool include_empty : {false, true}) {
    segment->failed_offset = FailingSegment::kSecondKey;
    auto iter = include_empty ? provider.create_slot_iterator()
                              : provider.create_iterator();
    ASSERT_NE(iter, nullptr);
    if (include_empty) {
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(UINT64_MAX, iter->key());
      EXPECT_EQ(0, iter->status());
      iter->next();
    }
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(IndexError_ReadData, iter->status());
    segment->failed_offset = SIZE_MAX;
    iter->next();
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(IndexError_ReadData, iter->status());
    auto recovered = provider.create_iterator();
    ASSERT_TRUE(recovered->is_valid());
    EXPECT_EQ(1U, recovered->key());
    ASSERT_NE(nullptr, recovered->data());
    recovered->next();
    EXPECT_FALSE(recovered->is_valid());
    EXPECT_EQ(0, recovered->status());
  }
}

TYPED_TEST(ProviderReadErrorTest, FetchAndCandidateLookupPropagateKeyErrors) {
  using Entity = EntityWithFailingSegment<typename TypeParam::first_type>;
  IndexStreamer::Stats stats;
  auto segment = std::make_shared<FailingSegment>();
  segment->records[1].key = 1;
  auto entity = std::make_shared<Entity>(stats, segment);
  entity->set_use_key_info_map(false);
  IndexStorage::MemoryBlock block;
  node_id_t id;
  EXPECT_EQ(0, entity->get_id(0, &id));
  EXPECT_EQ(kInvalidNodeId, id);
  EXPECT_EQ(IndexError_NoExist, entity->get_vector_by_id(0, block));
  ASSERT_EQ(0, entity->get_id(1, &id));
  ASSERT_EQ(1U, id);
  segment->failed_offset = FailingSegment::kSecondKey;
  EXPECT_EQ(IndexError_ReadData, entity->get_id(1, &id));
  EXPECT_EQ(IndexError_ReadData, entity->get_vector_by_id(1, block));
  EXPECT_EQ(IndexError_ReadData, entity->get_vector_by_key(1, block));
}

TYPED_TEST(ProviderReadErrorTest, RestoringGraphKeysPropagatesReadErrors) {
  using Entity = EntityWithFailingSegment<typename TypeParam::first_type>;
  IndexStreamer::Stats stats;
  auto segment = std::make_shared<FailingSegment>();
  Entity entity(stats, segment);
  NodeKeyMap keys;
  segment->failed_offset = FailingSegment::kSecondKey;
  keys.set_enabled(false);
  EXPECT_EQ(IndexError_ReadData, keys.restore(entity, true));
  keys.set_enabled(true);
  EXPECT_EQ(IndexError_ReadData, keys.restore(entity, false));
  segment->failed_offset = SIZE_MAX;
  ASSERT_EQ(0, keys.restore(entity, true));
  segment->records[1].key = 17;
  EXPECT_EQ(IndexError_InvalidFormat, keys.restore(entity, true));
  ASSERT_EQ(0, keys.restore(entity, false));
  EXPECT_EQ(1U, keys.find(17));
}

TYPED_TEST(ProviderReadErrorTest, ShortVectorReadIsSticky) {
  using Entity = EntityWithFailingSegment<typename TypeParam::first_type>;
  using Provider = typename TypeParam::second_type;
  IndexStreamer::Stats stats;
  auto segment = std::make_shared<FailingSegment>();
  segment->records[1].key = 1;
  segment->failed_offset = sizeof(FailingSegment::Record);
  auto entity = std::make_shared<Entity>(stats, segment);
  IndexMeta meta(IndexMeta::DataType::DT_FP32, FailingSegment::kDimension);
  Provider provider(meta, entity, "test", /*budget_workspace=*/false);
  auto iter = provider.create_iterator();
  ASSERT_TRUE(iter->is_valid());
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(IndexError_ReadData, iter->status());
  segment->failed_offset = SIZE_MAX;
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_EQ(IndexError_ReadData, iter->status());
}

}  // namespace
}  // namespace zvec::core
