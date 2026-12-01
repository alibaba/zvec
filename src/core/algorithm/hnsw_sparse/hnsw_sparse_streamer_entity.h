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

#include <iostream>
#include <ailego/parallel/lock.h>
#include <sparsehash/dense_hash_map>
#include <sparsehash/dense_hash_set>
#include <zvec/ailego/container/heap.h>
#include <zvec/core/framework/index_framework.h>
#include "utility/live_vector_count.h"
#include "utility/node_key_map.h"
#include "hnsw_sparse_chunk.h"
#include "hnsw_sparse_entity.h"
#include "hnsw_sparse_index_hash.h"
#include "hnsw_sparse_params.h"

namespace zvec {
namespace core {

//! HnswSparseStreamerEntity manage vector data, pkey, and node's neighbors
class HnswSparseStreamerEntity : public HnswSparseEntity {
 public:
  //! Cleanup
  //! return 0 on success, or errCode in failure
  int cleanup() override;

  //! Make a copy of streamer entity, to support thread-safe operation.
  //! The segment in container cannot be read concurrenly
  const HnswSparseEntity::Pointer clone() const override;

  //! Get primary key of the node id
  key_t get_key(node_id_t id) const override;
  int read_key(node_id_t id, key_t *key) const override;

  size_t vector_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return vector_count_.get(static_cast<const HnswSparseEntity &>(*this));
  }

  key_t read_node_key(node_id_t id) const;
  key_t key_of_existing_node(node_id_t id) const override {
    return key_map_.enabled() ? read_node_key(id) : id;
  }


  //! Get vector feature data by key
  const void *get_vector_meta(node_id_t id) const override;

  int get_vector_meta(const node_id_t id,
                      IndexStorage::MemoryBlock &block) const override;

  //! Get vectors feature data by local ids
  int get_vector_metas(const node_id_t *ids, uint32_t count,
                       const void **vecs) const override;
  int get_vector_metas(
      const node_id_t *ids, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &block_vecs) const override;

  //! Get vector sparse feature data by chunk index and offset
  const void *get_sparse_data(uint64_t offset, uint32_t len) const override;

  //! Get sparse data from id
  const void *get_sparse_data(node_id_t id) const override;

  int get_sparse_data(uint64_t offset, uint32_t len,
                      IndexStorage::MemoryBlock &block) const override;
  int get_sparse_data(node_id_t id,
                      IndexStorage::MemoryBlock &block) const override;

  //! Get sparse data from vector
  std::pair<const void *, uint32_t> get_sparse_data_from_vector(
      const void *vec) const override;
  int get_sparse_data_from_vector(const void *vec,
                                  IndexStorage::MemoryBlock &block,
                                  int &sparse_length) const override;

  //! Get sparse vector feature data by key
  int get_sparse_vector_by_key(
      key_t key, uint32_t *sparse_count, std::string *sparse_indices_buffer,
      std::string *sparse_values_buffer) const override;

  //! Get sparse vector feature data by id
  int get_sparse_vector_by_id(node_id_t id, uint32_t *sparse_count,
                              std::string *sparse_indices_buffer,
                              std::string *sparse_values_buffer) const override;

  //! Get the node id's neighbors on graph level
  //! Note: the neighbors cannot be modified, using the following
  //! method to get WritableNeighbors if want to
  const Neighbors get_neighbors(level_t level, node_id_t id) const override;


  //! Add vector and key to hnsw entity, and local id will be saved in id
  int add_vector(level_t level, key_t key, const std::string &sparse_vec_buffer,
                 uint32_t sparse_count, node_id_t *id) override;

  //! Add vector and id to hnsw entity
  int add_vector_with_id(level_t level, node_id_t id,
                         const std::string &sparse_vec, uint32_t sparse_count,
                         bool is_null = false,
                         bool require_growth = false) override;

  int update_neighbors(
      level_t level, node_id_t id,
      const std::vector<std::pair<node_id_t, dist_t>> &neighbors) override;

  //! Replace node id in level's neighbors
  int update_neighbors_dense(
      level_t level, node_id_t id,
      const std::vector<std::pair<node_id_t, dist_t>> &neighbors);

  //! Replace node id in level's neighbors
  int update_neighbors_sparse(
      level_t level, node_id_t id,
      const std::vector<std::pair<node_id_t, dist_t>> &neighbors);

  //! Append neighbor_id to node id neighbors on level
  //! Notice: the caller must be ensure the neighbors not full
  void add_neighbor(level_t level, node_id_t id, uint32_t size,
                    node_id_t neighbor_id) override;

  //! Dump index by dumper
  int dump(const IndexDumper::Pointer &dumper) override;

  void update_ep_and_level(node_id_t ep, level_t level) override;

 public:
  //! Constructor
  HnswSparseStreamerEntity(IndexStreamer::Stats &stats);

  //! Destructor
  ~HnswSparseStreamerEntity() override;

  //! Init entity
  int init(uint64_t max_index_size, size_t max_doc_cnt);

  void set_docs_hard_limit(size_t limit) {
    docs_hard_limit_ = limit;
  }

  size_t slot_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return HnswSparseEntity::slot_count();
  }

  //! Flush graph entity to disk
  //! return 0 on success, or errCode in failure
  int flush(uint64_t checkpoint);

  //! Open entity from storage
  //! return 0 on success, or errCode in failure
  int open(IndexStorage::Pointer stg, bool check_crc);

  //! Close entity
  //! return 0 on success, or errCode in failure
  int close();

  //! Whether vectors have been modified since opening the entity.
  bool dirty() const {
    return broker_->dirty();
  }

  //! Set meta information from entity
  int set_index_meta(const IndexMeta &meta) const {
    return IndexHelper::SerializeToStorage(meta, broker_->storage().get());
  }

  //! Get meta information from entity
  int get_index_meta(IndexMeta *meta) const {
    return IndexHelper::DeserializeFromStorage(broker_->storage().get(), meta);
  }

  //! Set params: chunk size
  inline void set_chunk_size(size_t val) {
    chunk_size_ = val;
  }

  //! Set params
  inline void set_filter_same_key(bool val) {
    filter_same_key_ = val;
  }

  //! Set params
  inline void set_get_vector(bool val) {
    get_vector_enabled_ = val;
  }

  void set_use_id_map(bool enabled) {
    key_map_.set_enabled(enabled);
  }

  node_id_t find_node(uint64_t key) const {
    if (key == kInvalidKey) return kInvalidNodeId;
    if (key_map_.enabled()) {
      node_id_t id = key_map_.find(key);
      return contains_node(id) && get_key(id) == key ? id : kInvalidNodeId;
    }
    if (key >= doc_cnt()) return kInvalidNodeId;
    node_id_t id = static_cast<node_id_t>(key);
    return contains_node(id) && get_key(id) == key ? id : kInvalidNodeId;
  }
  inline node_id_t get_id(key_t key) const {
    return find_node(key);
  }

  //! Get neighbors size
  inline size_t neighbors_size() const {
    return sizeof(NeighborsHeader) + l0_neighbor_cnt() * sizeof(node_id_t);
  }

  //! Get upper neighbors size
  inline size_t upper_neighbors_size() const {
    return sizeof(NeighborsHeader) + upper_neighbor_cnt() * sizeof(node_id_t);
  }

 private:
  union UpperNeighborIndexMeta {
    struct {
      uint32_t level : 4;
      uint32_t index : 28;  // index is composite type: chunk idx, and the
                            // N th neighbors in chunk, they two composite
                            // the 28 bits location
    } bits;
    uint32_t data;
  };

  template <class Key, class T>
  using HashMap = google::dense_hash_map<Key, T, std::hash<Key>>;
  template <class Key, class T>
  using HashMapPointer = std::shared_ptr<HashMap<Key, T>>;

  template <class Key>
  using HashSet = google::dense_hash_set<Key, std::hash<Key>>;
  template <class Key>
  using HashSetPointer = std::shared_ptr<HashSet<Key>>;

  //! upper neighbor index hashmap
  using NIHashMap = HnswSparseIndexHashMap<node_id_t, uint32_t>;
  using NIHashMapPointer = std::shared_ptr<NIHashMap>;

  //! Private construct, only be called by clone method
  HnswSparseStreamerEntity(
      IndexStreamer::Stats &stats, const HNSWSparseHeader &hd,
      size_t chunk_size, uint32_t node_index_mask_bits,
      uint32_t upper_neighbor_mask_bits, bool filter_same_key,
      bool get_vector_enabled, uint32_t sparse_chunk_size,
      const NIHashMapPointer &upper_neighbor_index, const NodeKeyMap &key_map,
      std::vector<SparseChunk::Pointer> &&node_chunks,
      std::vector<SparseChunk::Pointer> &&upper_neighbor_chunks,
      std::vector<SparseChunk::Pointer> &&sparse_node_chunks,
      const SparseChunkBroker::Pointer &broker)
      : stats_(stats),
        chunk_size_(chunk_size),
        node_index_mask_bits_(node_index_mask_bits),
        node_cnt_per_chunk_(1UL << node_index_mask_bits_),
        node_index_mask_(node_cnt_per_chunk_ - 1),
        upper_neighbor_mask_bits_(upper_neighbor_mask_bits),
        upper_neighbor_mask_((1U << upper_neighbor_mask_bits_) - 1),
        filter_same_key_(filter_same_key),
        get_vector_enabled_(get_vector_enabled),
        sparse_chunk_size_(sparse_chunk_size),
        upper_neighbor_index_(upper_neighbor_index),
        key_map_(key_map),
        node_chunks_(std::move(node_chunks)),
        upper_neighbor_chunks_(std::move(upper_neighbor_chunks)),
        sparse_node_chunks_(std::move(sparse_node_chunks)),
        broker_(broker) {
    *mutable_header() = hd;

    neighbor_size_ = neighbors_size();
    upper_neighbor_size_ = upper_neighbors_size();
  }

  //! Called only in searching procedure per context, so no need to lock
  void sync_chunks(SparseChunkBroker::ChunkType type, size_t idx,
                   std::vector<SparseChunk::Pointer> *chunks) const {
    if (ailego_likely(idx < chunks->size())) {
      return;
    }
    for (size_t i = chunks->size(); i <= idx; ++i) {
      auto chunk = broker_->get_chunk(type, i);
      // the storage can ensure get chunk will success after the first get
      ailego_assert_with(!!chunk, "get chunk failed");
      chunks->emplace_back(std::move(chunk));
    }
  }

  //! return pair: chunk index + chunk offset
  inline std::pair<uint32_t, uint32_t> get_vector_chunk_loc(
      node_id_t id) const {
    uint32_t chunk_idx = id >> node_index_mask_bits_;
    uint32_t offset = (id & node_index_mask_) * node_size();

    sync_chunks(SparseChunkBroker::CHUNK_TYPE_NODE, chunk_idx, &node_chunks_);
    return std::make_pair(chunk_idx, offset);
  }

  //! return pair: chunk index + chunk offset
  inline std::pair<uint32_t, uint32_t> get_key_chunk_loc(node_id_t id) const {
    uint32_t chunk_idx = id >> node_index_mask_bits_;
    uint32_t offset = (id & node_index_mask_) * node_size() + vector_size();

    offset += sparse_meta_size();

    sync_chunks(SparseChunkBroker::CHUNK_TYPE_NODE, chunk_idx, &node_chunks_);
    return std::make_pair(chunk_idx, offset);
  }

  //! return pair: chunk index + chunk offset
  inline std::pair<uint32_t, uint32_t> get_sparse_chunk_loc(
      uint32_t chunk_index, uint32_t chunk_offset) const {
    sync_chunks(SparseChunkBroker::CHUNK_TYPE_SPARSE_NODE, chunk_index,
                &sparse_node_chunks_);

    return std::make_pair(chunk_index, chunk_offset);
  }

  inline std::pair<uint32_t, uint32_t> get_upper_neighbor_chunk_loc(
      level_t level, node_id_t id) const {
    auto it = upper_neighbor_index_->find(id);
    ailego_assert_abort(it != upper_neighbor_index_->end(),
                        "Get upper neighbor header failed");
    auto meta = reinterpret_cast<const UpperNeighborIndexMeta *>(&it->second);
    uint32_t chunk_idx = (meta->bits.index) >> upper_neighbor_mask_bits_;
    uint32_t offset =
        (((meta->bits.index) & upper_neighbor_mask_) + level - 1) *
        upper_neighbor_size_;
    sync_chunks(SparseChunkBroker::CHUNK_TYPE_UPPER_NEIGHBOR, chunk_idx,
                &upper_neighbor_chunks_);
    ailego_assert_abort(chunk_idx < upper_neighbor_chunks_.size(),
                        "invalid chunk idx");
    ailego_assert_abort(offset < upper_neighbor_chunks_[chunk_idx]->data_size(),
                        "invalid chunk offset");
    return std::make_pair(chunk_idx, offset);
  }

  //! return pair: chunk + chunk offset
  inline std::pair<SparseChunk *, size_t> get_neighbor_chunk_loc(
      level_t level, node_id_t id) const {
    if (level == 0UL) {
      uint32_t chunk_idx = id >> node_index_mask_bits_;
      uint32_t offset =
          (id & node_index_mask_) * node_size() + vector_size() + sizeof(key_t);

      offset += sparse_meta_size();

      sync_chunks(SparseChunkBroker::CHUNK_TYPE_NODE, chunk_idx, &node_chunks_);
      ailego_assert_abort(chunk_idx < node_chunks_.size(), "invalid chunk idx");
      ailego_assert_abort(offset < node_chunks_[chunk_idx]->data_size(),
                          "invalid chunk offset");
      return std::make_pair(node_chunks_[chunk_idx].get(), offset);
    } else {
      auto p = get_upper_neighbor_chunk_loc(level, id);
      return std::make_pair(upper_neighbor_chunks_[p.first].get(), p.second);
    }
  }

  //! Chunk hnsw index valid
  int check_hnsw_index(const HNSWSparseHeader *hd) const;

  size_t get_total_upper_neighbors_size(level_t level) const {
    return level * upper_neighbor_size_;
  }

  //! Add upper neighbor header and reserve space for upper neighbor
  int add_upper_neighbor(level_t level, node_id_t id) {
    if (level == 0) {
      return 0;
    }
    SparseChunk::Pointer chunk;
    uint64_t chunk_offset = UINT64_MAX;
    size_t neighbors_size = get_total_upper_neighbors_size(level);
    uint64_t chunk_index = upper_neighbor_chunks_.size() - 1ULL;
    if (chunk_index == UINT64_MAX ||
        (upper_neighbor_chunks_[chunk_index]->padding_size() <
         neighbors_size)) {  // no space left and need to alloc
      chunk_index++;
      if (ailego_unlikely(upper_neighbor_chunks_.capacity() ==
                          upper_neighbor_chunks_.size())) {
        LOG_ERROR("add upper neighbor failed for no memory quota");
        return IndexError_IndexFull;
      }
      auto p =
          broker_->alloc_chunk(SparseChunkBroker::CHUNK_TYPE_UPPER_NEIGHBOR,
                               chunk_index, upper_neighbor_chunk_size_);
      if (ailego_unlikely(p.first != 0)) {
        LOG_ERROR("Alloc data chunk failed");
        return p.first;
      }
      chunk = p.second;
      chunk_offset = 0UL;
      upper_neighbor_chunks_.emplace_back(chunk);
    } else {
      chunk = upper_neighbor_chunks_[chunk_index];
      chunk_offset = chunk->data_size();
    }
    ailego_assert_with((size_t)level < kMaxGraphLayers, "invalid level");
    ailego_assert_with(chunk_offset % upper_neighbor_size_ == 0,
                       "invalid offset");
    ailego_assert_with((chunk_offset / upper_neighbor_size_) <
                           (1U << upper_neighbor_mask_bits_),
                       "invalid offset");
    ailego_assert_with(chunk_index < (1U << (28 - upper_neighbor_mask_bits_)),
                       "invalid chunk index");
    UpperNeighborIndexMeta meta;
    meta.bits.level = level;
    meta.bits.index = (chunk_index << upper_neighbor_mask_bits_) |
                      (chunk_offset / upper_neighbor_size_);
    chunk_offset += upper_neighbor_size_ * level;
    if (ailego_unlikely(!upper_neighbor_index_->insert(id, meta.data))) {
      LOG_ERROR("HashMap insert value failed");
      return IndexError_Runtime;
    }

    if (ailego_unlikely(chunk->resize(chunk_offset) != chunk_offset)) {
      LOG_ERROR("SparseChunk resize to %zu failed", (size_t)chunk_offset);
      return IndexError_Runtime;
    }

    return 0;
  }

  size_t estimate_doc_capacity() const {
    return node_chunks_.capacity() * node_cnt_per_chunk_;
  }

  int init_chunk_params(size_t max_index_size) {
    sparse_chunk_size_ = AlignPageSize(chunk_size_);

    node_cnt_per_chunk_ = std::max<uint32_t>(1, chunk_size_ / node_size());
    //! align node cnt per chunk to pow of 2
    node_index_mask_bits_ = std::ceil(std::log2(node_cnt_per_chunk_));
    node_cnt_per_chunk_ = 1UL << node_index_mask_bits_;
    chunk_size_ = AlignPageSize(node_cnt_per_chunk_ * node_size());
    node_index_mask_ = node_cnt_per_chunk_ - 1;

    if (max_index_size == 0UL) {
      max_index_size_ = chunk_size_ * kDefaultMaxChunkCnt;
    } else {
      max_index_size_ = max_index_size;
    }

    //! To get a balanced upper neighbor chunk size.
    //! If the upper chunk size is equal to node chunk size, it may waste
    //! upper neighbor chunk space; if the upper neighbor chunk size is too
    //! small, the will need large upper neighbor chunks index space. So to
    //! get a balanced ratio be sqrt of the node/neighbor size ratio
    float ratio =
        std::sqrt(node_size() * scaling_factor() * 1.0f / upper_neighbor_size_);
    upper_neighbor_chunk_size_ =
        AlignPageSize(std::max(get_total_upper_neighbors_size(kMaxGraphLayers),
                               static_cast<size_t>(chunk_size_ / ratio)));
    upper_neighbor_mask_bits_ =
        std::ceil(std::log2(upper_neighbor_chunk_size_ / upper_neighbor_size_));
    upper_neighbor_mask_ = (1 << upper_neighbor_mask_bits_) - 1;

    size_t max_node_chunk_cnt = std::ceil(max_index_size_ / chunk_size_);
    size_t max_upper_chunk_cnt = std::ceil(
        (max_node_chunk_cnt * node_cnt_per_chunk_ * 1.0f / scaling_factor()) /
        (upper_neighbor_chunk_size_ / upper_neighbor_size_));
    max_upper_chunk_cnt =
        max_upper_chunk_cnt + std::ceil(max_upper_chunk_cnt / scaling_factor());

    //! reserve space to avoid memmove in chunks vector emplace chunk, so
    //! as to lock-free in reading chunk
    node_chunks_.reserve(max_node_chunk_cnt);
    sparse_node_chunks_.reserve(max_node_chunk_cnt);
    upper_neighbor_chunks_.reserve(max_upper_chunk_cnt);

    LOG_DEBUG(
        "Settings: nodeSize=%zu chunkSize=%u upperNeighborSize=%u "
        "upperNeighborChunkSize=%u "
        "nodeCntPerChunk=%u maxChunkCnt=%zu maxNeighborChunkCnt=%zu "
        "maxIndexSize=%zu ratio=%.3f",
        node_size(), chunk_size_, upper_neighbor_size_,
        upper_neighbor_chunk_size_, node_cnt_per_chunk_, max_node_chunk_cnt,
        max_upper_chunk_cnt, max_index_size_, ratio);

    return 0;
  }

  //! Init node chunk and neighbor chunks
  int init_chunks(const SparseChunk::Pointer &header_chunk);

  int flush_header() {
    if (!broker_->dirty()) {
      // do not need to flush
      return 0;
    }
    auto header_chunk =
        broker_->get_chunk(SparseChunkBroker::CHUNK_TYPE_HEADER,
                           SparseChunkBroker::kDefaultChunkSeqId);
    if (ailego_unlikely(!header_chunk)) {
      LOG_ERROR("get header chunk failed");
      return IndexError_Runtime;
    }
    size_t size = header_chunk->write(0UL, &header(), header_size());
    if (ailego_unlikely(size != header_size())) {
      LOG_ERROR("Write header chunk failed");
      return IndexError_WriteData;
    }

    return 0;
  }

 public:
  HnswSparseStreamerEntity(const HnswSparseStreamerEntity &) = delete;
  HnswSparseStreamerEntity &operator=(const HnswSparseStreamerEntity &) =
      delete;

 private:
  static constexpr uint64_t kUpperHashMemoryInflateRatio = 2.0f;

 private:
  IndexStreamer::Stats &stats_;
  HNSWSparseHeader header_{};
  mutable std::mutex mutex_{};
  LiveVectorCount vector_count_;
  size_t docs_hard_limit_{UINT32_MAX};
  size_t max_index_size_{0UL};
  uint32_t chunk_size_{kDefaultChunkSize};
  uint32_t upper_neighbor_chunk_size_{kDefaultChunkSize};
  uint32_t node_index_mask_bits_{0U};
  uint32_t node_cnt_per_chunk_{0U};
  uint32_t node_index_mask_{0U};
  uint32_t neighbor_size_{0U};
  uint32_t upper_neighbor_size_{0U};
  //! UpperNeighborIndex.index composite chunkIdx and offset in chunk by the
  //! following mask
  uint32_t upper_neighbor_mask_bits_{0U};
  uint32_t upper_neighbor_mask_{0U};
  bool filter_same_key_{false};
  bool get_vector_enabled_{false};

  uint32_t sparse_chunk_size_{kDefaultChunkSize};

  NIHashMapPointer upper_neighbor_index_{};

  NodeKeyMap key_map_;

  //! the chunks will be changed in searcher, so need mutable
  //! data chunk include: vector, key, level 0 neighbors
  mutable std::vector<SparseChunk::Pointer> node_chunks_{};
  //! upper neighbor chunk inlude: UpperNeighborHeader + (1~level) neighbors
  mutable std::vector<SparseChunk::Pointer> upper_neighbor_chunks_{};
  //! chunk that holds up sparse part
  mutable std::vector<SparseChunk::Pointer> sparse_node_chunks_{};

  SparseChunkBroker::Pointer broker_{};  // chunk broker
};

}  // namespace core
}  // namespace zvec
