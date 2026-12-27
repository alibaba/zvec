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

#include <utility>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_framework.h>
#include "diskann_read_memory.h"

namespace zvec {
namespace core {

using dist_t = float;
using diskann_key_t = uint64_t;
using diskann_id_t = uint32_t;
using DiskAnnBuildIds = ailego::ConditionalBudgetedVector<diskann_id_t>;

struct DiskAnnNeighborView {
  const diskann_id_t *ids;
  size_t count;

  const diskann_id_t *begin() const { return ids; }
  const diskann_id_t *end() const { return count ? ids + count : ids; }
  size_t size() const { return count; }
};

constexpr diskann_id_t kInvalidId = static_cast<diskann_id_t>(-1);
constexpr diskann_key_t kInvalidKey = static_cast<diskann_key_t>(-1);

struct VectorInfo {
  float dist_;
  diskann_id_t vector_slot_{kInvalidId};
  ailego::ConditionalBudgetedString vec_;

  VectorInfo() = default;
  VectorInfo(float dist, diskann_id_t slot) : dist_{dist}, vector_slot_{slot} {}
  VectorInfo(float dist, const char *vec, size_t size, bool buffered)
      : dist_{dist},
        vec_(vec, size,
             DiskAnnReadAllocator(buffered, ailego::AllocationBudget::kHeap)) {}
};

/*! Key Value Vecotr Heap Comparer
 */
struct KeyValueVectorHeapComparer {
  //! Function call
  bool operator()(const std::pair<diskann_id_t, VectorInfo> &lhs,
                  const std::pair<diskann_id_t, VectorInfo> &rhs) const {
    return compare_(lhs.second.dist_, rhs.second.dist_);
  }

 private:
  std::less<float> compare_;
};

/*! Key Value Vector Heap
 */
using TopkEntries = DiskAnnReadVector<std::pair<diskann_id_t, VectorInfo>>;
using TopkHeap = ailego::Heap<std::pair<diskann_id_t, VectorInfo>,
                              KeyValueVectorHeapComparer, TopkEntries>;

struct DiskAnnMetaHeader {
 public:
  uint64_t doc_cnt;
  uint64_t ndims;
  uint64_t medoid;
  uint64_t max_node_size;
  uint64_t max_degree;
  uint64_t node_per_sector;
  uint64_t vamana_frozen_num;
  uint64_t vamana_frozen_loc;
  uint64_t append_reorder_data;
  uint64_t index_size;
  uint8_t reserved[4016];  /// pad DiskAnnMetaHeader to 4096 bytes

  DiskAnnMetaHeader() {
    clear();
  }

  void reset() {
    doc_cnt = 0U;
  }

  void clear() {
    memset(this, 0, sizeof(DiskAnnMetaHeader));
  }
};

struct DiskAnnPqMeta {
 public:
  uint64_t quantizer_meta_buffer_size{0};
  uint64_t chunk_num{0};
  uint8_t reserved[144];

  DiskAnnPqMeta() {
    clear();
  }

  void clear() {
    memset(this, 0, sizeof(DiskAnnPqMeta));
  }
};

static_assert(sizeof(DiskAnnMetaHeader) == 4096,
              "DiskAnnMetaHeader size must stay 4096 bytes (on-disk format)");

static_assert(sizeof(DiskAnnPqMeta) % 32 == 0,
              "DiskAnnPqMeta size must be a multiple of 32 bytes");

//! PQ metadata of indexes dumped before the codebook moved into the turbo
//! quantizer's own serialization format.  It occupies the same bytes as
//! DiskAnnPqMeta, but the payload behind it is the raw codebook instead of a
//! quantizer meta buffer.  Read-only: nothing writes this layout anymore.
struct DiskAnnLegacyPqMeta {
 public:
  uint64_t full_pivot_data_size{0};
  uint64_t centroid_data_size{0};
  //! Never populated by the writers of this layout: always 0, so the chunk
  //! offset length has to be derived from chunk_num.
  uint64_t chunk_offsets_size{0};
  uint64_t chunk_num{0};
  uint8_t reserved[128];

  DiskAnnLegacyPqMeta() {
    memset(this, 0, sizeof(DiskAnnLegacyPqMeta));
  }
};

static_assert(sizeof(DiskAnnLegacyPqMeta) == sizeof(DiskAnnPqMeta),
              "DiskAnnLegacyPqMeta must overlay DiskAnnPqMeta exactly");

class DiskAnnEntity {
 public:
  DiskAnnEntity() = default;
  virtual ~DiskAnnEntity() = default;

  //! Constructor
  DiskAnnEntity(const DiskAnnMetaHeader &meta_header,
                const DiskAnnPqMeta &pq_meta) {
    meta_header_ = meta_header;
    pq_meta_ = pq_meta;
  }

  //! DiskAnnEntity Pointerd;
  typedef std::shared_ptr<DiskAnnEntity> Pointer;

 public:
  static size_t AlignSize(size_t size) {
    return (size + 0xFFF) & (~0xFFF);
  }

 public:
  virtual int add_vector(diskann_key_t /*key*/, const void * /*vec*/) {
    return IndexError_NotImplemented;
  }

  virtual const void *get_vector(diskann_id_t /*id*/) const {
    return nullptr;
  }

  //! Keep paged or temporary vector data alive for the caller's whole read.
  //! Legacy entities expose stable storage and need no owning handle.
  virtual int read_vector(diskann_id_t id,
                          IndexStorage::MemoryBlock &block) const {
    block = IndexStorage::MemoryBlock();
    const void *vector = get_vector(id);
    if (vector == nullptr) {
      return IndexError_ReadData;
    }
    block =
        IndexStorage::MemoryBlock::MakeBorrowedView(const_cast<void *>(vector));
    return 0;
  }

  // Select the query budget from the index storage. A global pool can
  // also be configured while this index uses MMAP.
  virtual bool uses_buffer_pool() const noexcept {
    return false;
  }

  // Only buffered builds charge graph and encoding workspaces to the page
  // pool. A configured process-wide pool can also exist for MMAP builds.
  virtual bool buffered_build() const {
    return false;
  }
  DiskAnnBuildIds::allocator_type build_allocator() const {
    return DiskAnnBuildIds::allocator_type(buffered_build());
  }

  // A bounded neighbor batch. All returned handles remain valid together;
  // failure releases every handle, including those filled before the error.
  static constexpr size_t kVectorReadBatchSize = 32;
  virtual bool prefer_vector_batch() const {
    return false;
  }
  virtual int read_vectors(const diskann_id_t *ids,
                           IndexStorage::MemoryBlock *blocks,
                           size_t count) const {
    if (count == 0) return 0;
    if (!ids || !blocks || count > kVectorReadBatchSize)
      return IndexError_InvalidArgument;
    for (size_t i = 0; i < count; ++i) blocks[i].reset();
    for (size_t i = 0; i < count; ++i) {
      const int ret = read_vector(ids[i], blocks[i]);
      if (ret != 0) {
        for (size_t j = 0; j < count; ++j) blocks[j].reset();
        return ret;
      }
    }
    return 0;
  }

  virtual std::pair<uint32_t, const diskann_id_t *> get_neighbors(
      diskann_id_t /*id*/) const {
    return std::make_pair(0, nullptr);
  }

  // In-memory rows are borrowed under the caller's node lock (or during
  // exclusive pruning/dump). A paged row lives in caller-owned scratch.
  int neighbor_view(diskann_id_t id, DiskAnnBuildIds &scratch,
                    DiskAnnNeighborView &view) const {
    if (!buffered_build()) {
      const auto row = get_neighbors(id);
      if (row.first && !row.second) return IndexError_ReadData;
      view = {row.second, row.first};
      return 0;
    }
    const int ret = read_neighbors(id, &scratch);
    if (ret != 0) return ret;
    view = {scratch.data(), scratch.size()};
    return 0;
  }

  //! Snapshot adjacency before releasing a page or changing another node.
  virtual int read_neighbors(diskann_id_t id, DiskAnnBuildIds *neighbors) const
      try {
    if (neighbors == nullptr) {
      return IndexError_InvalidArgument;
    }
    neighbors->clear();
    const auto view = get_neighbors(id);
    if (view.first != 0) {
      if (view.second == nullptr) {
        return IndexError_ReadData;
      }
      neighbors->assign(view.second, view.second + view.first);
    }
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  virtual int set_neighbors(diskann_id_t /*id*/,
                            const DiskAnnBuildIds & /*neighbor_ids*/) {
    return IndexError_NotImplemented;
  }

  virtual int add_neighbor(diskann_id_t /*id*/, diskann_id_t /*neighbor_id*/) {
    return IndexError_NotImplemented;
  }

  //! Get node id of primary key
  virtual diskann_id_t get_id(diskann_key_t key) const = 0;

  //! Get primary key of the node id
  virtual diskann_key_t get_key(diskann_id_t id) const = 0;

  // Checked accessors distinguish pageable-metadata I/O errors from a miss.
  virtual int read_key(diskann_id_t id, diskann_key_t *key) const {
    if (!key || id >= doc_cnt()) return IndexError_InvalidArgument;
    *key = get_key(id);
    return 0;
  }

  virtual int find_id(diskann_key_t key, diskann_id_t *id) const {
    if (!id) return IndexError_InvalidArgument;
    *id = get_id(key);
    return 0;
  }


 public:
  uint64_t max_node_size() const {
    return meta_header_.max_node_size;
  }

  uint64_t medoid() const {
    return meta_header_.medoid;
  }

  uint64_t *mutable_medoid() {
    return &meta_header_.medoid;
  }

  uint64_t node_per_sector() const {
    return meta_header_.node_per_sector;
  }

  uint64_t pq_chunk_num() {
    return pq_meta_.chunk_num;
  }

  uint64_t doc_cnt() const {
    return meta_header_.doc_cnt;
  }

  uint64_t *mutable_doc_cnt() {
    return &meta_header_.doc_cnt;
  }

  uint64_t max_degree() {
    return meta_header_.max_degree;
  }

  DiskAnnPqMeta *mutable_pq_meta() {
    return &pq_meta_;
  }

 public:
  virtual const DiskAnnEntity::Pointer clone() const {
    LOG_ERROR("Update neighbors not implemented");
    return DiskAnnEntity::Pointer();
  }

 public:
  const static std::string kDiskAnnVectorSegmentId;
  const static std::string kDiskAnnMetaSegmentId;
  const static std::string kDiskAnnPqMetaSegmentId;
  const static std::string kDiskAnnPqDataSegmentId;
  const static std::string kDiskAnnDummpySegmentId;
  const static std::string kDiskAnnMappingSegmentId;
  const static std::string kDiskAnnKeyMappingSegmentId;
  const static std::string kDiskAnnEntryPointSegmentId;
  const static std::string kDiskAnnKeySegmentId;

  constexpr static float kDefaultBFNegativeProbility = 0.001f;
  constexpr static float kDefaultGraphSlackFactor = 1.3f;
  constexpr static float kDefaultAlpha = 1.2f;
  constexpr static uint32_t kDefaultMaxOcclusionSize = 750;
  constexpr static uint32_t kDefaultMaxDegree = 100;
  constexpr static uint32_t kDefaultCompressBatchSize = 5000000;
  constexpr static uint32_t kRevision = 0U;

 protected:
  DiskAnnMetaHeader meta_header_{};
  DiskAnnPqMeta pq_meta_{};
};

}  // namespace core
}  // namespace zvec
