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

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>
#include <ailego/parallel/lock.h>
#include <zvec/ailego/utility/string_helper.h>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_meta.h>
#include <zvec/core/framework/index_storage.h>
#include <zvec/core/framework/index_streamer.h>
#include "flat_sparse_entity.h"
#include "flat_sparse_index_format.h"
#include "flat_sparse_utility.h"

namespace zvec {
namespace core {


/*! Flat Sparse Streamer Entity
 */
class FlatSparseStreamerEntity : public FlatSparseEntity {
 public:
  typedef std::shared_ptr<FlatSparseStreamerEntity> Pointer;

  using Chunk = IndexStorage::Segment;

  //! Constructor
  explicit FlatSparseStreamerEntity(IndexStreamer::Stats &stats);

  //! Destructor
  virtual ~FlatSparseStreamerEntity() = default;

  //! Disable them
  FlatSparseStreamerEntity(const FlatSparseStreamerEntity &) = delete;
  FlatSparseStreamerEntity &operator=(const FlatSparseStreamerEntity &) =
      delete;

  //! Open the entity with storage
  int open(IndexStorage::Pointer storage, const IndexMeta &meta);

  //! Close the entity
  int close();

  //! Flush linear index to storage
  int flush(uint64_t checkpoint);

  //! Dump index by dumper
  int dump(const IndexDumper::Pointer &dumper);

  //! Add sparse vector to linear index
  int add(uint64_t key, std::string_view sparse_vector,
          const uint32_t sparse_count);

  //! Add sparse vector to linear index with id
  int add_vector_with_id(uint32_t id, std::string_view sparse_vector,
                         uint32_t sparse_count);

  int prepare_add_with_id(uint32_t id, std::string_view sparse_vector,
                          uint32_t sparse_count,
                          std::shared_lock<ailego::SharedMutex> writer_guard,
                          std::unique_ptr<IndexStreamer::PreparedAdd> *out);

  //! Clone entity
  FlatSparseStreamerEntity::Pointer clone() const;

  int get_index_sparse_meta(IndexMeta *meta) const {
    return IndexHelper::DeserializeFromStorage(storage_.get(), meta);
  }

  int set_index_sparse_meta(const IndexMeta &meta) const {
    return IndexHelper::SerializeToStorage(meta, storage_.get());
  }

 public:
  inline uint32_t doc_cnt() const override {
    return published_doc_count_.load(std::memory_order_acquire);
  }

  inline uint32_t total_sparse_count() const override {
    return meta_.total_sparse_count;
  }

  size_t sparse_unit_size() const override {
    return sparse_unit_size_;
  }

  inline node_id_t get_id(uint64_t key) const override {
    std::shared_lock<ailego::SharedMutex> lock(*keys_map_lock_);
    auto it = keys_map_->find(key);
    if (it != keys_map_->end()) return it->second;
    if (!use_id_map_ && key < doc_cnt() &&
        get_key(static_cast<node_id_t>(key)) == key)
      return static_cast<node_id_t>(key);
    return kInvalidNodeId;
  }

  uint64_t get_key(node_id_t node_id) const override;

  int get_sparse_vector_ptr_by_id(node_id_t id, const void **sparse_vector,
                                  uint32_t *sparse_vector_len) const override;
  int get_sparse_vector_ptr_by_id(
      const node_id_t id, IndexStorage::MemoryBlock &sparse_vector_block,
      uint32_t *sparse_vector_len) const override;

  float get_search_distance(std::string_view vector,
                            node_id_t target_node_id) const override {
    float dist;
    IndexStorage::MemoryBlock target_vector;
    uint32_t target_vector_len;
    const int ret = get_sparse_vector_ptr_by_id(target_node_id, target_vector,
                                                &target_vector_len);
    if (ret != 0 || !target_vector.data())
      throw ReadError{ret != 0 ? ret : IndexError_ReadData};
    search_sparse_distance_(vector.data(), target_vector.data(), &dist);
    return dist;
  }

 private:
  void inc_doc_count() {
    published_doc_count_.store(++meta_.doc_cnt, std::memory_order_release);
  }
  void inc_total_sparse_count(uint32_t count) {
    meta_.total_sparse_count += count;
  }

  int init_metric(const IndexMeta &meta);

  int init_storage(IndexStorage::Pointer storage, const IndexMeta &meta);

  int load_storage(IndexStorage::Pointer storage, const IndexMeta &meta);

  static inline size_t AlignSize(size_t size) {
    return (size + 0x1F) & (~0x1F);
  }

  inline uint32_t offset_size_per_node() const {
    return 3 * sizeof(uint64_t);
  }

  inline uint32_t doc_cnt_per_offset_chunk() const {
    return streamer_meta_.offset_chunk_size / offset_size_per_node();
  }

  int alloc_new_offset_chunk(uint32_t chunk_id, Chunk::Pointer *out) {
    std::string segment_id = ailego::StringHelper::Concat(
        PARAM_FLAT_SPARSE_OFFSET_SEG_ID_PREFIX, chunk_id);
    // LOG_INFO("Alloc new offset chunk %s", segment_id.c_str());
    return alloc_new_chunk(segment_id, streamer_meta_.offset_chunk_size, out);
  }

  int alloc_new_data_chunk(uint32_t chunk_id, Chunk::Pointer *out) {
    std::string segment_id = ailego::StringHelper::Concat(
        PARAM_FLAT_SPARSE_DATA_SEG_ID_PREFIX, chunk_id);
    // LOG_INFO("Alloc new data chunk %s", segment_id.c_str());
    return alloc_new_chunk(segment_id, streamer_meta_.data_chunk_size, out);
  }

  int alloc_new_chunk(const std::string &segment_id, uint32_t size,
                      Chunk::Pointer *out) {
    // A previous append may have succeeded before acquiring its Segment
    // handle failed. Reuse that directory entry on retry.
    if (!storage_->has(segment_id)) {
      int ret = storage_->append(segment_id, size);
      if (ret != 0) return ret;
      *stats_.mutable_index_size() += size;
    }
    *out = storage_->get(segment_id);
    return *out ? 0 : IndexError_Runtime;
  }

  inline uint32_t get_offset_info_number_per_chunk() const {
    return streamer_meta_.offset_chunk_size / offset_size_per_node();
  }

  int write_sparse_vector_to_chunk(std::string_view sparse_vector,
                                   const uint32_t sparse_vector_len,
                                   uint32_t &sparse_data_chunk_index,
                                   uint32_t &sparse_data_chunk_offset);

  int get_sparse_data_slot(uint32_t sparse_vector_len, uint32_t &chunk_index,
                           uint32_t &chunk_offset);

  int get_new_sparse_offset_chunk(uint32_t &sparse_offset_chunk_index,
                                  uint32_t &sparse_offset_chunk_offset);

  int write_sparse_offset_to_chunk(const uint32_t sparse_offset_chunk_index,
                                   const uint32_t sparse_offset_chunk_offset,
                                   const uint64_t sparse_offset,
                                   const uint32_t sparse_vector_len,
                                   const uint64_t node_id);

  int write_sparse_vector_data(uint32_t chunk_index, uint64_t offset,
                               const void *data, uint32_t length);

  const void *get_sparse_vector_data(uint32_t chunk_index, uint64_t offset,
                                     uint32_t length) const;

  int get_sparse_vector_data(uint32_t chunk_index, uint64_t offset,
                             uint32_t length,
                             IndexStorage::MemoryBlock &block) const;

  int dump_sparse_vector_data(const void *data, uint32_t length,
                              IndexDumper *dumper);

  int dump_meta(IndexDumper *dumper);

  int dump_index_meta(IndexDumper *dumper);

  int dump_offset_data(IndexDumper *dumper);
  int read_key(node_id_t id, uint64_t *key) const;


 private:
  class PreparedInsert;
  using KeyMap =
      std::map<uint64_t, node_id_t, std::less<uint64_t>,
               ailego::BudgetedAllocator<std::pair<const uint64_t, node_id_t>>>;
  KeyMap::node_type prepare_key(uint64_t key, node_id_t id) {
    if (id == kInvalidNodeId || (!use_id_map_ && key == id)) return {};
    std::shared_lock<ailego::SharedMutex> lock(*keys_map_lock_);
    if (keys_map_->find(key) != keys_map_->end()) return {};
    KeyMap pending;
    pending.emplace(key, id);
    return pending.extract(key);
  }
  void publish_key(uint64_t key, node_id_t id, KeyMap::node_type pending) {
    if (id == kInvalidNodeId) return;
    std::unique_lock<ailego::SharedMutex> lock(*keys_map_lock_);
    if (!use_id_map_ && key == id) {
      keys_map_->erase(key);
      return;
    }
    if (pending)
      keys_map_->insert(std::move(pending));
    else
      keys_map_->find(key)->second = id;
  }
  FlatSparseStreamerEntity(
      IndexStreamer::Stats &stats, const FlatSparseMeta &meta,
      const FlatSparseStreamerMeta &streamer_meta,
      std::shared_ptr<ailego::SharedMutex> keys_map_lock,
      std::shared_ptr<KeyMap> keys_map,
      ailego::BudgetedVector<Chunk::Pointer> sparse_data_chunks,
      ailego::BudgetedVector<Chunk::Pointer> sparse_offset_chunks,
      bool use_id_map, size_t sparse_unit_size)
      : stats_(stats),
        meta_(meta),
        published_doc_count_(meta.doc_cnt),
        streamer_meta_(streamer_meta),
        keys_map_lock_(keys_map_lock),
        keys_map_(keys_map),
        sparse_data_chunks_(std::move(sparse_data_chunks)),
        sparse_offset_chunks_(std::move(sparse_offset_chunks)),
        use_id_map_(use_id_map),
        sparse_unit_size_(sparse_unit_size) {}

 private:
  IndexStorage::Pointer storage_{};
  IndexStreamer::Stats &stats_;

  // meta
  FlatSparseMeta meta_;
  std::atomic<uint32_t> published_doc_count_{0};
  FlatSparseStreamerMeta streamer_meta_;

  // metric
  IndexMetric::Pointer metric_{};
  IndexMetric::MatrixSparseDistance search_sparse_distance_{};

  std::mutex mutex_{};

  // keys map
  mutable std::shared_ptr<ailego::SharedMutex> keys_map_lock_{};
  std::shared_ptr<KeyMap> keys_map_{};

  // chunks
  mutable ailego::BudgetedVector<Chunk::Pointer> sparse_data_chunks_{};
  mutable ailego::BudgetedVector<Chunk::Pointer> sparse_offset_chunks_{};

  // config
  bool use_id_map_{true};
  uint32_t max_doc_cnt_{1 << 24U};  // 16 million
  uint32_t max_data_chunk_cnt_{
      1 << 10U};  // 1024, default single_data_chunk_size = 8M,
                  // default_total_max = 1024 * 8M = 8G

  size_t sparse_unit_size_{0U};
};

}  // namespace core
}  // namespace zvec
