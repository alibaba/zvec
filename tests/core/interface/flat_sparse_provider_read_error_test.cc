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

#include <gtest/gtest.h>
#include "algorithm/flat_sparse/flat_sparse_provider.h"
#include "algorithm/flat_sparse/flat_sparse_searcher_entity.h"

namespace zvec::core {
namespace {

class FailingSparseFlatEntity : public FlatSparseSearcherEntity {
 public:
  uint32_t doc_cnt() const override {
    return 2;
  }
  int read_key(node_id_t id, uint64_t *key) const override {
    *key = kInvalidKey;
    return id == 0 ? 0 : IndexError_ReadData;
  }
};

TEST(FlatSparseProviderReadErrorTest, FullScansReturnKeyReadError) {
  FailingSparseFlatEntity entity;
  IndexDocumentHeap heap;
  std::unordered_map<std::string, IndexDocumentHeap> groups;
  EXPECT_EQ(IndexError_ReadData, entity.search({}, {}, &heap));
  EXPECT_EQ(IndexError_ReadData,
            entity.search_group(
                {}, {}, [](uint64_t key) { return std::to_string(key); }, 1,
                &groups));
}

TEST(FlatSparseProviderReadErrorTest,
     CandidateAndPointLookupsReturnMappingError) {
  FailingSparseFlatEntity entity;
  IndexDocumentHeap heap;
  std::unordered_map<std::string, IndexDocumentHeap> groups;
  auto group_by = [](uint64_t key) { return std::to_string(key); };
  EXPECT_EQ(IndexError_ReadData, entity.search_p_keys({}, {1}, {}, &heap));
  EXPECT_EQ(IndexError_ReadData,
            entity.search_group_p_keys({}, {1}, {}, group_by, 1, &groups));
  std::string vector;
  EXPECT_EQ(IndexError_ReadData, entity.get_sparse_vector_by_key(1, &vector));
  EXPECT_EQ(IndexError_NoExist,
            entity.get_sparse_vector_by_key(UINT64_MAX, &vector));
  IndexStorage::MemoryBlock block;
  EXPECT_EQ(IndexError_ReadData, entity.get_sparse_vector(1, block));
  EXPECT_EQ(kInvalidNodeId, entity.get_id(1));
}

class UnreadableSparseFlatRow : public FlatSparseSearcherEntity {
 public:
  uint32_t doc_cnt() const override {
    return 1;
  }
  int read_id(uint64_t, node_id_t *id) const override {
    *id = 0;
    return 0;
  }
  int read_key(node_id_t, uint64_t *key) const override {
    *key = 0;
    return 0;
  }
  int get_sparse_vector_ptr_by_id(node_id_t, IndexStorage::MemoryBlock &,
                                  uint32_t *) const override {
    return IndexError_ReadData;
  }
};

TEST(FlatSparseProviderReadErrorTest, SearchesReturnPayloadReadError) {
  UnreadableSparseFlatRow entity;
  IndexDocumentHeap heap;
  std::unordered_map<std::string, IndexDocumentHeap> groups;
  auto group_by = [](uint64_t key) { return std::to_string(key); };
  EXPECT_EQ(IndexError_ReadData, entity.search({}, {}, &heap));
  EXPECT_EQ(IndexError_ReadData,
            entity.search_group({}, {}, group_by, 1, &groups));
  EXPECT_EQ(IndexError_ReadData, entity.search_p_keys({}, {0}, {}, &heap));
  EXPECT_EQ(IndexError_ReadData,
            entity.search_group_p_keys({}, {0}, {}, group_by, 1, &groups));
}

TEST(FlatSparseProviderReadErrorTest, KeyErrorsSurviveNullSkipping) {
  IndexMeta meta;
  meta.set_meta_type(IndexMeta::MetaType::MT_SPARSE);
  meta.set_data_type(IndexMeta::DataType::DT_FP32);
  FlatSparseIndexProvider<FailingSparseFlatEntity> provider(
      std::make_shared<FailingSparseFlatEntity>(), meta, "test");
  for (bool include_empty : {false, true}) {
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
  }
}

}  // namespace
}  // namespace zvec::core
