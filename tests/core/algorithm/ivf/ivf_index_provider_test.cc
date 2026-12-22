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

#include "ivf_index_provider.h"
#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "utility/document_slot_mapping.h"
#include "ivf_searcher_context.h"
#include "ivf_test_segment_storage.h"

using namespace zvec::core;

namespace {

constexpr size_t kMappingChunkEntries = 4096;
constexpr size_t kVectorCount = kMappingChunkEntries + 17;
constexpr size_t kDimension = 2;

template <typename Value>
class TestSegment : public IndexStorage::Segment {
 public:
  explicit TestSegment(size_t count) : values_(count) {}

  size_t data_size() const override {
    return values_.size() * sizeof(Value);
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
  size_t fetch(size_t offset, void *buffer, size_t length) const override {
    ++fetch_calls_;
    if (read_failure || offset > data_size() || length > data_size() - offset) {
      return 0;
    }
    if (offset == failed_offset_) {
      length = short_read_ && length != 0 ? length - 1 : 0;
    }
    if (length != 0) {
      std::memcpy(buffer,
                  reinterpret_cast<const uint8_t *>(values_.data()) + offset,
                  length);
    }
    return length;
  }
  size_t read(size_t offset, IndexStorage::MemoryBlock &block,
              size_t length) override {
    ++read_calls_;
    if (read_failure || offset > data_size() || length > data_size() - offset) {
      block.reset();
      return 0;
    }
    block.reset(reinterpret_cast<uint8_t *>(values_.data()) + offset);
    return length;
  }
  int read_error() const override {
    return read_failure ? read_failure : IndexError_ReadData;
  }
  int read_failure{0};
  size_t write(size_t, const void *, size_t) override {
    return 0;
  }
  size_t resize(size_t) override {
    return 0;
  }
  void update_data_crc(uint32_t) override {}
  Pointer clone() override {
    return std::make_shared<TestSegment<Value>>(*this);
  }

  void fail_at(size_t offset, bool short_read) {
    failed_offset_ = offset;
    short_read_ = short_read;
  }
  void clear_failure() {
    failed_offset_ = std::numeric_limits<size_t>::max();
  }
  size_t fetch_calls() const {
    return fetch_calls_;
  }
  size_t read_calls() const {
    return read_calls_;
  }
  std::vector<Value> &values() {
    return values_;
  }

 private:
  std::vector<Value> values_;
  size_t failed_offset_{std::numeric_limits<size_t>::max()};
  bool short_read_{false};
  mutable size_t fetch_calls_{0};
  size_t read_calls_{0};
};

struct MappingProvider {
  explicit MappingProvider(bool column_major = false, bool document_ids = false,
                           uint64_t key_scale = 1)
      : mapping(std::make_shared<TestSegment<uint32_t>>(kVectorCount)),
        entity(std::make_shared<IVFEntity>()) {
    // IVFEntity contains a header with a flexible array member, so MSVC
    // cannot use it as a base class. Load a real entity through its public
    // storage interface instead of subclassing it to populate its fields.
    storage = std::make_shared<test::TestSegmentStorage>();
    IndexMeta meta(IndexMeta::DataType::DT_FP32, kDimension);
    if (!column_major) meta.set_major_order(IndexMeta::MO_ROW);
    std::string serialized_meta;
    meta.serialize(&serialized_meta);

    InvertedIndexHeader header{};
    header.index_meta_size = static_cast<uint32_t>(serialized_meta.size());
    header.header_size = sizeof(header) + header.index_meta_size;
    header.total_vector_count = kVectorCount;
    header.inverted_list_count = 1;
    // Filtered scans use one bit per row in a block.
    header.block_vector_count = column_major ? kVectorCount : 32;
    header.block_size = header.block_vector_count * meta.element_size();
    header.block_count = (kVectorCount + header.block_vector_count - 1) /
                         header.block_vector_count;
    header.inverted_body_size = kVectorCount * meta.element_size();
    auto header_segment =
        std::make_shared<TestSegment<uint8_t>>(header.header_size);
    std::memcpy(header_segment->values().data(), &header, sizeof(header));
    std::memcpy(header_segment->values().data() + sizeof(header),
                serialized_meta.data(), serialized_meta.size());

    keys = std::make_shared<TestSegment<uint64_t>>(kVectorCount);
    features = std::make_shared<TestSegment<float>>(kVectorCount * kDimension);
    auto offsets = std::make_shared<TestSegment<uint8_t>>(
        kVectorCount * sizeof(InvertedVecLocation));
    for (size_t id = 0; id < kVectorCount; ++id) {
      keys->values()[id] = key_scale * (kVectorCount - id);
      for (size_t column = 0; column < kDimension; ++column) {
        features->values()[column_major ? column * kVectorCount + id
                                        : id * kDimension + column] =
            static_cast<float>(kVectorCount - id);
      }
      mapping->values()[id] = static_cast<uint32_t>(kVectorCount - id - 1);
      const InvertedVecLocation location(
          id * (column_major ? sizeof(float) : meta.element_size()),
          column_major);
      std::memcpy(offsets->values().data() + id * sizeof(location), &location,
                  sizeof(location));
    }
    inverted_meta = std::make_shared<TestSegment<InvertedListMeta>>(1);
    inverted_meta->values()[0].block_count = header.block_count;
    inverted_meta->values()[0].vector_count = kVectorCount;
    storage->segments = {{IVF_INVERTED_HEADER_SEG_ID, header_segment},
                         {IVF_INVERTED_BODY_SEG_ID, features},
                         {IVF_INVERTED_META_SEG_ID, inverted_meta},
                         {IVF_KEYS_SEG_ID, keys},
                         {IVF_OFFSETS_SEG_ID, offsets},
                         {IVF_MAPPING_SEG_ID, mapping},
                         {IVF_FEATURES_SEG_ID, features}};

    if (column_major) {
      storage->segments.erase(IVF_FEATURES_SEG_ID);
    }
    load_status = entity->load(storage, document_ids);
    if (load_status == 0) {
      provider = std::make_shared<IVFIndexProvider>(entity->meta(), entity,
                                                    "MappingProviderTest",
                                                    entity->uses_buffer_pool());
    }
  }

  std::shared_ptr<test::TestSegmentStorage> storage;
  int load_status{IndexError_Runtime};
  std::shared_ptr<TestSegment<uint32_t>> mapping;
  std::shared_ptr<TestSegment<uint64_t>> keys;
  std::shared_ptr<TestSegment<float>> features;
  std::shared_ptr<TestSegment<InvertedListMeta>> inverted_meta;
  IVFEntity::Pointer entity;
  IndexProvider::Pointer provider;
};

}  // namespace

TEST(IVFIndexProviderTest, LegacyDocumentIdsRestoreOnlyInferableSlots) {
  MappingProvider docs(/*column_major=*/false, /*document_ids=*/true,
                       /*key_scale=*/2);
  ASSERT_EQ(0, docs.load_status);
  auto provider = docs.provider;
  ASSERT_NE(nullptr, provider);
  EXPECT_EQ(kVectorCount, provider->count());
  EXPECT_EQ(2 * kVectorCount + 1, provider->slot_count());
  auto slots = provider->create_slot_iterator();
  for (size_t slot = 0; slot < provider->slot_count(); ++slot) {
    ASSERT_TRUE(slots->is_valid()) << slot;
    const bool live = slot != 0 && slot % 2 == 0;
    EXPECT_EQ(live ? slot : UINT64_MAX, slots->key()) << slot;
    EXPECT_EQ(live, slots->data() != nullptr) << slot;
    slots->next();
  }
  EXPECT_FALSE(slots->is_valid());
  EXPECT_EQ(0, slots->status());

  constexpr uint64_t kLargeKeyScale = uint64_t{1} << 40;
  MappingProvider native(/*column_major=*/false, /*document_ids=*/false,
                         kLargeKeyScale);
  ASSERT_EQ(0, native.load_status);
  ASSERT_NE(nullptr, native.provider);
  EXPECT_EQ(kVectorCount, native.provider->slot_count());
  auto keys = native.provider->create_slot_iterator();
  ASSERT_TRUE(keys->is_valid());
  EXPECT_EQ(kLargeKeyScale, keys->key());
  EXPECT_NE(nullptr, keys->data());
  EXPECT_NE(nullptr, native.provider->get_vector(kLargeKeyScale));
}

TEST(IVFIndexProviderTest, DeletedPostingsDoNotHideLegacyKeys) {
  MappingProvider fixture(false, false, 4);
  // The largest live key lies beyond the posting count. Deleted keys still
  // sort last because the posting IDs in this fixture are in reverse order.
  const size_t deleted = kVectorCount * 2 / 3;
  std::fill_n(fixture.keys->values().begin(), deleted, kInvalidKey);
  const size_t live = kVectorCount - deleted;
  for (bool document_ids : {false, true}) {
    ASSERT_EQ(0, fixture.entity->load(fixture.storage, document_ids));
    EXPECT_EQ(kVectorCount - 1, fixture.entity->key_to_id(4));
    EXPECT_EQ(deleted, fixture.entity->key_to_id(4 * live));
    EXPECT_EQ(UINT32_MAX, fixture.entity->key_to_id(kInvalidKey));
    EXPECT_EQ(live, fixture.provider->count());
    EXPECT_EQ(document_ids ? live * 4 + 1 : kVectorCount,
              fixture.provider->slot_count());
    auto values = fixture.provider->create_iterator();
    size_t rank = 0;
    for (; values->is_valid(); values->next(), ++rank)
      EXPECT_EQ(4 * (rank + 1), values->key());
    EXPECT_EQ(live, rank);
    EXPECT_EQ(0, values->status());

    auto slots = fixture.provider->create_slot_iterator();
    size_t slot = 0;
    for (; slots->is_valid(); slots->next(), ++slot) {
      const uint64_t expected =
          document_ids ? (slot != 0 && slot % 4 == 0 ? slot : kInvalidKey)
                       : (slot < live ? 4 * (slot + 1) : kInvalidKey);
      EXPECT_EQ(expected, slots->key()) << slot;
      if (expected == kInvalidKey) {
        EXPECT_EQ(nullptr, slots->data());
      }
    }
    EXPECT_EQ(fixture.provider->slot_count(), slot);
    EXPECT_EQ(0, slots->status());
  }

  std::fill(fixture.keys->values().begin(), fixture.keys->values().end(),
            kInvalidKey);
  ASSERT_EQ(0, fixture.entity->load(fixture.storage, true));
  EXPECT_EQ(kVectorCount, fixture.provider->slot_count());
  EXPECT_EQ(0U, fixture.provider->count());
  EXPECT_FALSE(fixture.provider->create_iterator()->is_valid());
}

TEST(IVFIndexProviderTest, ValidatesSparseSlotMappingInChunks) {
  MappingProvider fixture;
  auto &mapping = fixture.mapping->values();
  mapping.assign(16 * kMappingChunkEntries + 1, UINT32_MAX);
  for (size_t i = 0; i < kVectorCount; ++i)
    mapping[i + 1] = kVectorCount - i - 1;
  const auto calls = fixture.mapping->fetch_calls();
  const auto key_reads =
      fixture.keys->read_calls() + fixture.keys->fetch_calls();
  ASSERT_EQ(0, fixture.entity->load(fixture.storage, true));
  EXPECT_LT(fixture.mapping->fetch_calls() - calls, 32U);
  EXPECT_LT(
      fixture.keys->read_calls() + fixture.keys->fetch_calls() - key_reads, 4U);

  fixture.keys->fail_at(0, true);
  EXPECT_EQ(IndexError_ReadData, fixture.entity->load(fixture.storage, true));
  fixture.keys->clear_failure();

  mapping.back() = 0;
  EXPECT_EQ(IndexError_InvalidFormat,
            fixture.entity->load(fixture.storage, true));
  mapping.back() = UINT32_MAX;
  fixture.mapping->fail_at(kMappingChunkEntries * sizeof(uint32_t), true);
  EXPECT_EQ(IndexError_ReadData, fixture.entity->load(fixture.storage, true));
}

TEST(IVFIndexProviderTest, ShuffledSlotsDoNotRereadEveryKeyWindow) {
  TestSegment<uint32_t> mapping(kVectorCount + 1);
  TestSegment<uint64_t> keys(kVectorCount);
  for (size_t slot = 0; slot < kVectorCount; ++slot) {
    const size_t id = slot / 2 + (slot % 2 ? (kVectorCount + 1) / 2 : 0);
    mapping.values()[slot] = id;
    keys.values()[id] = slot;
  }
  mapping.values().back() = UINT32_MAX;
  EXPECT_EQ(0,
            ValidateDocumentSlotMapping(mapping, kVectorCount, nullptr, &keys));
  EXPECT_LE(keys.fetch_calls(), 3U);
  EXPECT_EQ(keys.read_calls(), 1U);

  class WindowedKeys : public TestSegment<uint64_t> {
   public:
    using TestSegment::TestSegment;
    size_t read(size_t, IndexStorage::MemoryBlock &, size_t) override {
      return 0;
    }
    int read_error() const override {
      return IndexError_NoMemory;
    }
  } windowed(kVectorCount);
  windowed.values() = keys.values();
  EXPECT_EQ(0, ValidateDocumentSlotMapping(mapping, kVectorCount, nullptr,
                                           &windowed));
}

TEST(IVFIndexProviderTest, ScanPreservesSegmentReadErrorsAfterBind) {
  MappingProvider fixture;
  ASSERT_EQ(0, fixture.load_status);
  float query[kDimension]{};
  IndexQueryMeta meta(IndexMeta::DT_FP32, kDimension);
  ASSERT_EQ(0, fixture.entity->bind_query(query, meta));
  IndexFilter filter;
  filter.set([](uint64_t) { return false; });
  ASSERT_EQ(IndexMeta::MO_ROW, fixture.entity->meta().major_order());
  IndexDocumentHeap heap(1);
  IndexContext::Stats stats;
  uint32_t count = 0;
  for (auto *failure :
       {&fixture.inverted_meta->read_failure, &fixture.keys->read_failure,
        &fixture.features->read_failure}) {
    for (int error : {IndexError_NoMemory, IndexError_ReadData}) {
      *failure = error;
      EXPECT_EQ(error, fixture.entity->search(0, query, &count, &heap, &stats));
      EXPECT_EQ(error, fixture.entity->search(0, query, filter, &count, &heap,
                                              &stats));
    }
    *failure = 0;
  }
  ASSERT_EQ(0, fixture.entity->search(0, query, filter, &count, &heap, &stats));
  EXPECT_EQ(kVectorCount, count);
  ASSERT_EQ(1u, heap.size());
  fixture.keys->read_failure = IndexError_NoMemory;
  EXPECT_EQ(IndexError_NoMemory, fixture.entity->retrieve_keys(&heap));
  fixture.keys->read_failure = 0;
  EXPECT_EQ(0, fixture.entity->retrieve_keys(&heap));
}

TEST(IVFIndexProviderTest, ResultFetchDiscardsPartialHitsAndCanRetry) {
  MappingProvider fixture;
  ASSERT_EQ(0, fixture.load_status);
  IndexSearcher::Context::Pointer centroid;
  IVFSearcherContext context(fixture.entity, centroid);
  context.set_topk(2);
  context.set_fetch_vector(true);
  context.reset_results(1);
  auto &heap = context.mutable_result_heap();
  heap.emplace(1, 0.0f);
  heap.emplace(kVectorCount + 1, 1.0f);
  EXPECT_EQ(IndexError_NoExist, context.topk_to_result(0));
  EXPECT_TRUE(context.result().empty());

  heap.clear();
  heap.emplace(1, 0.0f);
  for (int error : {IndexError_NoMemory, IndexError_ReadData}) {
    fixture.features->read_failure = error;
    EXPECT_EQ(error, context.topk_to_result(0));
    EXPECT_TRUE(context.result().empty());
    fixture.features->read_failure = 0;
    ASSERT_EQ(0, context.topk_to_result(0));
    ASSERT_EQ(1u, context.result().size());
    EXPECT_NE(nullptr, context.result()[0].vector());
  }
}

TEST(IVFIndexProviderTest, FetchPreservesSegmentReadErrorsAndRecovers) {
  MappingProvider fixture;
  ASSERT_EQ(0, fixture.load_status);
  IndexStorage::MemoryBlock block;
  for (auto *failure :
       {&fixture.mapping->read_failure, &fixture.keys->read_failure,
        &fixture.features->read_failure}) {
    *failure = IndexError_NoMemory;
    EXPECT_EQ(IndexError_NoMemory, fixture.provider->get_vector(1, block));
    *failure = 0;
    EXPECT_EQ(0, fixture.provider->get_vector(1, block));
  }
  fixture.features->read_failure = IndexError_NoMemory;
  auto iter = fixture.provider->create_iterator();
  ASSERT_NE(nullptr, iter);
  ASSERT_TRUE(iter->is_valid());
  EXPECT_EQ(nullptr, iter->data());
  EXPECT_EQ(IndexError_NoMemory, iter->status());
}

TEST(IVFIndexProviderTest, KeyLookupDistinguishesMissingFromMappingErrors) {
  MappingProvider fixture;
  ASSERT_EQ(0, fixture.load_status);
  IndexStorage::MemoryBlock block;
  ASSERT_EQ(0, fixture.provider->get_vector(1, block));
  EXPECT_EQ(IndexError_NoExist, fixture.provider->get_vector(0, block));

  // The first binary search probe reads the middle mapping entry.
  auto &mapping = fixture.mapping->values();
  mapping[kVectorCount / 2] = kVectorCount;
  EXPECT_EQ(IndexError_InvalidFormat, fixture.provider->get_vector(1, block));
  mapping.resize(kVectorCount / 2);
  EXPECT_EQ(IndexError_ReadData, fixture.provider->get_vector(1, block));
}

TEST(IVFIndexProviderTest, MappingFetchFailuresAreStickyAndNotNormalEof) {
  for (size_t failed_rank : {size_t{0}, kMappingChunkEntries}) {
    for (bool short_read : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "failed_rank=" << failed_rank
                                        << " short_read=" << short_read);
      MappingProvider fixture;
      ASSERT_EQ(fixture.load_status, 0);
      fixture.mapping->fail_at(failed_rank * sizeof(uint32_t), short_read);
      auto iter = fixture.provider->create_iterator();
      ASSERT_NE(iter, nullptr);
      for (size_t rank = 0; rank < failed_rank; ++rank) {
        ASSERT_TRUE(iter->is_valid());
        EXPECT_EQ(iter->key(), rank + 1);
        ASSERT_NE(iter->data(), nullptr);
        iter->next();
      }
      EXPECT_FALSE(iter->is_valid());
      EXPECT_EQ(iter->status(), IndexError_ReadData);
      const size_t failed_fetch_calls = fixture.mapping->fetch_calls();

      // A consumer must reject even a complete first chunk instead of
      // accepting a truncated provider when the next chunk cannot be read.
      EXPECT_EQ(convert_holder_to_provider(fixture.provider), nullptr);
      fixture.mapping->clear_failure();
      const size_t fetch_calls_after_conversion =
          fixture.mapping->fetch_calls();
      EXPECT_GE(fetch_calls_after_conversion, failed_fetch_calls);
      for (size_t retry = 0; retry < 3; ++retry) {
        EXPECT_FALSE(iter->is_valid());
        EXPECT_EQ(iter->status(), IndexError_ReadData);
        EXPECT_EQ(iter->key(), kInvalidKey);
        EXPECT_EQ(iter->data(), nullptr);
        iter->next();
      }
      EXPECT_EQ(fixture.mapping->fetch_calls(), fetch_calls_after_conversion);

      // The error belongs to the failed iterator, not to later traversals.
      auto fresh = fixture.provider->create_iterator();
      ASSERT_NE(fresh, nullptr);
      EXPECT_TRUE(fresh->is_valid());
      EXPECT_EQ(fresh->status(), 0);
    }
  }
}

TEST(IVFIndexProviderTest,
     SortedIterationOwnsMappingChunksAndEndsWithoutError) {
  MappingProvider fixture;
  ASSERT_EQ(fixture.load_status, 0);
  const auto calls = fixture.mapping->fetch_calls();
  auto iter = fixture.provider->create_iterator();
  ASSERT_NE(iter, nullptr);
  ASSERT_TRUE(iter->is_valid());
  ASSERT_EQ(fixture.mapping->fetch_calls() - calls, 1U);

  // Reusing storage-owned memory after fetch must not overwrite the chunk
  // already copied into the iterator. Leave the next chunk valid to exercise
  // the transition across the 4096-entry boundary as well.
  std::fill_n(fixture.mapping->values().begin(), kMappingChunkEntries,
              std::numeric_limits<uint32_t>::max());
  for (size_t rank = 0; rank < kVectorCount; ++rank) {
    ASSERT_TRUE(iter->is_valid()) << rank;
    EXPECT_EQ(iter->status(), 0);
    EXPECT_EQ(iter->key(), rank + 1);
    const auto *data = static_cast<const float *>(iter->data());
    ASSERT_NE(data, nullptr);
    for (size_t column = 0; column < kDimension; ++column) {
      EXPECT_FLOAT_EQ(data[column], static_cast<float>(rank + 1));
    }
    iter->next();
  }
  EXPECT_FALSE(iter->is_valid());
  EXPECT_EQ(iter->status(), 0);
  EXPECT_EQ(fixture.mapping->fetch_calls() - calls, 2U);
}

TEST(IVFIndexProviderTest, InvalidMappingIdsHaveStickyFormatError) {
  for (size_t corrupt_rank : {size_t{0}, kMappingChunkEntries}) {
    SCOPED_TRACE(corrupt_rank);
    MappingProvider fixture;
    ASSERT_EQ(fixture.load_status, 0);
    fixture.mapping->values()[corrupt_rank] = kVectorCount;
    auto iter = fixture.provider->create_iterator();
    ASSERT_NE(iter, nullptr);
    for (size_t rank = 0; rank < corrupt_rank; ++rank) {
      ASSERT_TRUE(iter->is_valid());
      EXPECT_EQ(iter->key(), rank + 1);
      iter->next();
    }
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(iter->status(), IndexError_InvalidFormat);
    EXPECT_EQ(convert_holder_to_provider(fixture.provider), nullptr);

    fixture.mapping->values()[corrupt_rank] =
        static_cast<uint32_t>(kVectorCount - corrupt_rank - 1);
    const size_t fetch_calls = fixture.mapping->fetch_calls();
    iter->next();
    EXPECT_FALSE(iter->is_valid());
    EXPECT_EQ(iter->status(), IndexError_InvalidFormat);
    EXPECT_EQ(iter->key(), kInvalidKey);
    EXPECT_EQ(iter->data(), nullptr);
    EXPECT_EQ(fixture.mapping->fetch_calls(), fetch_calls);

    auto fresh = fixture.provider->create_iterator();
    ASSERT_NE(fresh, nullptr);
    EXPECT_TRUE(fresh->is_valid());
    EXPECT_EQ(fresh->status(), 0);
  }
}

TEST(IVFIndexProviderTest, ColumnMajorReadsDoNotOverwriteIteratorData) {
  MappingProvider fixture(true);
  ASSERT_EQ(0, fixture.load_status);
  auto first = fixture.provider->create_iterator();
  auto second = fixture.provider->create_iterator();
  ASSERT_NE(nullptr, first);
  ASSERT_NE(nullptr, second);
  const auto *data = static_cast<const float *>(first->data());
  ASSERT_NE(nullptr, data);
  second->next();
  ASSERT_NE(nullptr, second->data());
  const auto *random =
      static_cast<const float *>(fixture.provider->get_vector(3));
  ASSERT_NE(nullptr, random);
  EXPECT_FLOAT_EQ(3.0f, random[0]);
  for (size_t column = 0; column < kDimension; ++column) {
    EXPECT_FLOAT_EQ(1.0f, data[column]);
  }
  EXPECT_EQ(data, first->data());
}
