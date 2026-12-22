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

#include <turbo/quantizer/quantizer.h>
#include <zvec/ailego/parallel/thread_pool.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_holder.h>
#include "diskann_entity.h"
#include "diskann_file_reader.h"
#include "diskann_read_memory.h"

namespace zvec {
namespace core {

class DiskAnnSearcherEntity : public DiskAnnEntity {
 public:
  using Pointer = std::shared_ptr<DiskAnnSearcherEntity>;
  using SegmentPointer = IndexStorage::Segment::Pointer;

 public:
  DiskAnnSearcherEntity() = default;
  ~DiskAnnSearcherEntity() override = default;

 public:
  const DiskAnnEntity::Pointer clone() const override;

  void clear();
  void release_storage();
  int load(const IndexMeta &meta, IndexStorage::Pointer storage,
           bool document_ids = false, bool *has_out_of_range_keys = nullptr);
  int load_pq_segment();
  void prepare_pq();
  int load_header_segment();
  int load_vector_segment();
  int load_key_segment();
  int load_key_mapping_segment(bool document_ids, bool *has_out_of_range_keys);
  int load_entrypoint_segment();

  //! Read the serialized PQ quantizer meta buffer from the PQ meta segment.
  //! The quantizer itself is constructed by the searcher/streamer and handed
  //! to the indexer; the entity only owns the persisted bytes.  For a legacy
  //! layout the raw codebook is returned instead (see DiskAnnUtil).
  struct QuantizerMetaBuffer {
    DiskAnnReadReservation charge;
    std::string bytes;
  };
  int read_pq_quantizer_meta_buffer(QuantizerMetaBuffer *meta_buffer) const;

  bool legacy_pq_layout() const {
    return legacy_pq_layout_;
  }

  const uint8_t *pq_codes() const {
    return static_cast<const uint8_t *>(pq_codes_.data());
  }

  // Buffer-backed queries keep only the current neighbor batch in scratch.
  SegmentPointer paged_pq_codes() const {
    return pq_codes_.data() ? nullptr : pq_data_segment_;
  }

  IndexStorage::Pointer get_storage() {
    return storage_;
  }

  bool uses_buffer_pool() const noexcept {
    return uses_buffer_pool_;
  }

  SegmentPointer get_vector_segment() {
    return vector_segment_;
  }

  std::vector<diskann_id_t> &entrypoints() {
    return entrypoints_;
  }

  diskann_id_t get_id(diskann_key_t key) const override;
  diskann_key_t get_key(diskann_id_t id) const override;
  //! Physical addressable slots, including NULL gaps (compact + mapping).
  size_t slot_count() const override {
    return slot_count_;
  }
  int read_slot_id(size_t slot, diskann_id_t *id,
                   LegacyDocumentSlotCursor &cursor) const override;
  int read_key(diskann_id_t id, diskann_key_t *key) const override;
  int find_id(diskann_key_t key, diskann_id_t *id) const override;

 private:
  int read_mapping_id(size_t rank, diskann_id_t *id) const;
  IndexStorage::Pointer storage_{};

  SegmentPointer meta_segment_{nullptr};
  SegmentPointer pq_meta_segment_{nullptr};
  SegmentPointer pq_data_segment_{nullptr};
  SegmentPointer vector_segment_{nullptr};
  SegmentPointer key_segment_{nullptr};
  SegmentPointer key_mapping_segment_{nullptr};
  SegmentPointer entrypoint_segment_{nullptr};

  IndexMeta meta_;
  bool legacy_pq_layout_{false};
  size_t slot_count_{0};
  bool legacy_document_slots_{false};
  bool uses_buffer_pool_{false};

  //! Shared so that clone() stays cheap for every search context.
  IndexStorage::MemoryBlock pq_codes_;
  IndexStorage::MemoryBlock key_buffer_;
  IndexStorage::MemoryBlock key_mapping_buffer_;
  // Lossless compact forms, enabled only after validating every stored value.
  bool sequential_keys_{false};
  bool identity_mapping_{false};
  diskann_key_t first_key_{0};
  std::vector<diskann_id_t> entrypoints_;
};

}  // namespace core
}  // namespace zvec
