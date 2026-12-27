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
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/core/framework/index_holder.h>
#include "diskann_entity.h"
#include "diskann_neighbor_buffer.h"

namespace zvec {
namespace core {

// wrapper class aligned with diskann
class DiskAnnBuilderEntity : public DiskAnnEntity {
 public:
  using Pointer = std::shared_ptr<DiskAnnBuilderEntity>;

  DiskAnnBuilderEntity();
  ~DiskAnnBuilderEntity() override;

 public:
  void clear();

  int add_vector(diskann_key_t key, const void *vec) override;

  std::pair<uint32_t, const diskann_id_t *> get_neighbors(
      diskann_id_t id) const override;

  int set_neighbors(diskann_id_t id,
                    const DiskAnnBuildIds &neighbor_ids) override;

  int add_neighbor(diskann_id_t id, diskann_id_t neighbor_id) override;

  diskann_id_t get_id(diskann_key_t key) const override;
  diskann_key_t get_key(diskann_id_t id) const override;
  int read_key(diskann_id_t id, diskann_key_t *key) const override;
  const void *get_vector(diskann_id_t id) const override;
  int read_vector(diskann_id_t id,
                  IndexStorage::MemoryBlock &block) const override;
  int read_vectors(const diskann_id_t *ids, IndexStorage::MemoryBlock *blocks,
                   size_t count) const override;
  bool prefer_vector_batch() const override {
    return buffered_build();
  }
  int read_neighbors(diskann_id_t id,
                     DiskAnnBuildIds *neighbors) const override;

 public:
  int init(const IndexMeta &meta, uint32_t max_degree, uint32_t list_size,
           double memory_limit, uint32_t build_threads);

  int dump(IndexHolder::Pointer holder, IndexMeta &meta,
           const IndexDumper::Pointer &dumper, bool use_staged_vectors = false);

  int64_t dump_segment(const IndexDumper::Pointer &dumper,
                       const std::string &segment_id, const void *data,
                       size_t size) const;
  int dump_dummy_segment(const IndexDumper::Pointer &dumper) const;
  int dump_pq_meta_segment(const IndexDumper::Pointer &dumper) const;
  int dump_pq_data_segment(const IndexDumper::Pointer &dumper) const;
  int dump_key_mapping_segment(const IndexDumper::Pointer &dumper) const;
  int dump_entrypoint_segment(const IndexDumper::Pointer &dumper) const;
  int dump_key_segment(const IndexDumper::Pointer &dumper) const;

  // Keeps the storage behind borrowed vector pointers alive until
  // release_vectors(), even after the holder or iterator is destroyed.
  // The owner may be mmap storage, a holder, or an owned snapshot; the
  // shared_ptr retains its deleter without exposing its type here.
  // Buffered builds own staged bytes and do not require a stable source.
  int reserve_space(uint32_t docs, std::shared_ptr<const void> lifetime = {});

  // Use private temporary BufferStorage files for build vectors and the
  // mutable graph. The default in-memory build remains unchanged.
  int enable_buffered_build(const std::string &scratch_prefix);
  bool buffered_build() const override {
    return buffered_state_ != nullptr;
  }

  // PQ codes are generated sequentially. Buffered builds retain them on disk
  // until clear(), so a failed or repeated dump can read the same bytes again.
  int prepare_codes(size_t bytes);
  int append_codes(const void *data, size_t bytes);
  void finish_in_memory_codes() {
    ailego_assert(!buffered_state_);
    code_bytes_written_ = block_compressed_data_.size();
  }

  // After PQ encoding, only mutable merge dumps still need the staged rows.
  void release_vectors();

  // After staging, vector bytes are immutable throughout graph construction.
  int prepare_vectors_for_graph();
  int read_staged_vectors(size_t first, size_t count, size_t row_bytes,
                          uint8_t *output) const;

  ailego::ConditionalBudgetedString &pq_quantizer_meta_buffer() {
    return pq_quantizer_meta_buffer_;
  }

  // Call only after final pruning has joined all graph workers. Packs the
  // existing chunks in place and makes the adjacency read-only.
  int compact_neighbors();

  size_t neighbor_memory_size() const {
    return neighbor_pool_.memory_size();
  }


  std::vector<uint8_t> &block_compressed_data() {
    return block_compressed_data_;
  }

 private:
  void observe_degree(uint32_t degree);

  uint32_t max_degree_{0};
  uint32_t list_size_{0};
  double memory_limit_{0};
  uint32_t num_threads_{0};
  uint32_t max_build_degree_{0};
  std::atomic<uint32_t> max_observed_degree_{0};
  uint32_t neighbor_size_{0};
  uint32_t reserved_docs_{0};

  struct BufferedBuildState;
  std::unique_ptr<BufferedBuildState> buffered_state_;
  size_t code_bytes_{0};
  size_t code_bytes_written_{0};

  std::string mem_index_file_{""};
  std::string index_path_prefix_{""};

  std::shared_ptr<const void> vector_lifetime_{};
  std::vector<const void *> vector_ptrs_{};
  std::string keys_buffer_{};
  DiskAnnNeighborPool neighbor_pool_{};
  bool neighbors_compacted_{false};
  DiskAnnBuildIds entrypoints_{};

  IndexMeta meta_;

  ailego::ConditionalBudgetedString pq_quantizer_meta_buffer_;
  std::vector<uint8_t> block_compressed_data_;
};

}  // namespace core
}  // namespace zvec
