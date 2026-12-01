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
#pragma once

#include <ailego/pattern/scope_guard.h>
#include <zvec/ailego/internal/platform.h>
#include "hnsw_sparse_entity.h"

namespace zvec {
namespace core {

class HnswSparseBuilderEntity : public HnswSparseEntity {
 public:
  //! Add vector and key to hnsw entity, and local id will be saved in id
  int add_vector(level_t level, key_t key, const uint32_t sparse_count,
                 const uint32_t *sparse_indices, const void *sparse_vec,
                 node_id_t *id) override;

  // Input rows are append-only until graph construction begins.
  auto guard_row_import(const bool &complete) {
    return ailego::ScopeGuard::Make(
        [this, &complete, rows = doc_cnt(),
         sparse_bytes = sparse_data_buffer_.size(),
         upper_bytes = upper_neighbors_buffer_.size()] {
          if (complete) return;
          vectors_buffer_.resize(size_t{rows} * node_size());
          keys_buffer_.resize(size_t{rows} * sizeof(key_t));
          neighbors_buffer_.resize(size_t{rows} * neighbors_size_);
          upper_neighbors_buffer_.resize(upper_bytes);
          neighbors_index_.erase(neighbors_index_.begin() + rows,
                                 neighbors_index_.end());
          sparse_data_buffer_.resize(sparse_bytes);
          sparse_data_offset_ = sparse_bytes;
          *mutable_doc_cnt() = rows;
        });
  }

  //! Get primary key of the node id
  key_t get_key(node_id_t id) const override;

  //! Get vector feature data by key
  const void *get_vector_meta(node_id_t id) const override;

  int get_vector_meta(const node_id_t id,
                      IndexStorage::MemoryBlock &block) const override;

  //! Batch get vectors feature data by keys
  int get_vector_metas(const node_id_t *ids, uint32_t count,
                       const void **vecs) const override;
  int get_vector_metas(
      const node_id_t *ids, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &block_vecs) const override;

  //! Get the node id's neighbors on graph level
  const NeighborsHeader *get_neighbor_header(level_t level,
                                             node_id_t id) const {
    if (level == 0) {
      return reinterpret_cast<const NeighborsHeader *>(
          neighbors_buffer_.data() + neighbors_size_ * id);
    } else {
      size_t offset = neighbors_index_[id].offset;
      return reinterpret_cast<const NeighborsHeader *>(
          upper_neighbors_buffer_.data() + offset +
          (level - 1) * upper_neighbors_size_);
    }
  }

  //! Get the node id's neighbors on graph level
  const Neighbors get_neighbors(level_t level, node_id_t id) const override;

  //! Replace node id in level's neighbors
  int update_neighbors(
      level_t level, node_id_t id,
      const std::vector<std::pair<node_id_t, dist_t>> &neighbors) override;

  //! add a neighbor to id in graph level
  void add_neighbor(level_t level, node_id_t id, uint32_t size,
                    node_id_t neighbor_id) override;

  //! Get vector sparse feature data by chunk index and offset
  const void *get_sparse_data(uint64_t offset, uint32_t len) const override;
  //! Get sparse data from id
  const void *get_sparse_data(node_id_t id) const override;

  int get_sparse_data(uint64_t offset, uint32_t len,
                      IndexStorage::MemoryBlock &block) const override;

  int get_sparse_data(const node_id_t id,
                      IndexStorage::MemoryBlock &block) const override;

  //! Get sparse data from vector
  std::pair<const void *, uint32_t> get_sparse_data_from_vector(
      const void *vec) const override;

  int get_sparse_data_from_vector(const void *vec,
                                  IndexStorage::MemoryBlock &block,
                                  int &sparse_length) const override;

  //! Dump the hnsw graph to dumper
  int dump(const IndexDumper::Pointer &dumper) override;

  //! Cleanup the entity
  int cleanup() override;

 public:
  //! Constructor
  HnswSparseBuilderEntity();

  //! Get the node graph level by id
  level_t get_level(node_id_t id) const {
    return neighbors_index_[id].level;
  }

  //! Init builerEntity
  int init();

  //! reserve buffer space for documents
  //! @param  docs    number of documents
  //! @param  total_sparse_count    total dim of sparse count
  int reserve_space(size_t docs, size_t total_sparse_count);

  //! Set memory quota params
  inline void set_memory_quota(size_t memory_quota) {
    memory_quota_ = memory_quota;
  }

  //! Get neighbors size
  inline size_t neighbors_size() const {
    return sizeof(NeighborsHeader) + l0_neighbor_cnt() * sizeof(node_id_t);
  }

  //! Get upper neighbors size
  inline size_t upper_neighbors_size() const {
    return sizeof(NeighborsHeader) + upper_neighbor_cnt() * sizeof(node_id_t);
  }

 public:
  HnswSparseBuilderEntity(const HnswSparseBuilderEntity &) = delete;
  HnswSparseBuilderEntity &operator=(const HnswSparseBuilderEntity &) = delete;

 private:
  friend class HnswSparseSearcherEntity;

  //! class internal used only
  struct SparseNeighborIndex {
    SparseNeighborIndex(size_t off, level_t l) : offset(off), level(l) {}
    uint64_t offset : 48;
    uint64_t level : 16;
  };

  std::string vectors_buffer_{};          // aligned vectors
  std::string keys_buffer_{};             // aligned vectors
  std::string neighbors_buffer_{};        // level 0 neighbors buffer
  std::string upper_neighbors_buffer_{};  // upper layer neighbors buffer

  std::string sparse_data_buffer_{};  // aligned spase data buffer
  size_t sparse_data_offset_{0};      //

  // upper layer offset + level in upper_neighbors_buffer_
  std::vector<SparseNeighborIndex> neighbors_index_{};
  size_t memory_quota_{0UL};
  size_t neighbors_size_{0U};        // level 0 neighbors size
  size_t upper_neighbors_size_{0U};  // level 0 neighbors size
  size_t padding_size_{};            // padding size for each vector element
};

}  // namespace core
}  // namespace zvec
