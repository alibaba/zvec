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

#include "diskann_searcher_entity.h"
#include <array>
#include <limits>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include "diskann_util.h"

namespace zvec {
namespace core {

namespace {

int load_owned_segment(IndexStorage::Segment &segment, size_t length,
                       IndexStorage::MemoryBlock &block) try {
  if (!length) {
    block.reset();
    return 0;
  }
  auto bytes = std::make_shared<ailego::BudgetedAlignedBuffer>();
  bytes->resize_process_rss(length, AILEGO_CACHE_LINE_SIZE);
  if (segment.fetch(0, bytes->data(), length) != length)
    return segment.read_error();
  block = IndexStorage::MemoryBlock::MakeSharedView(bytes->data(), bytes);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

}  // namespace

void DiskAnnSearcherEntity::clear() {
  release_storage();
  pq_codes_.reset();
  key_buffer_.reset();
  key_mapping_buffer_.reset();
  sequential_keys_ = false;
  identity_mapping_ = false;
  first_key_ = 0;
  entrypoints_.clear();
  meta_.clear();
  meta_header_ = {};
  pq_meta_ = {};
  legacy_pq_layout_ = false;
  slot_count_ = 0;
  deleted_count_ = 0;
  legacy_document_slots_ = false;
  uses_buffer_pool_ = false;
}

void DiskAnnSearcherEntity::release_storage() {
  storage_.reset();
  meta_segment_.reset();
  pq_meta_segment_.reset();
  pq_data_segment_.reset();
  vector_segment_.reset();
  key_segment_.reset();
  key_mapping_segment_.reset();
  entrypoint_segment_.reset();
}

const DiskAnnEntity::Pointer DiskAnnSearcherEntity::clone() const {
  std::unique_ptr<DiskAnnSearcherEntity> entity(new (std::nothrow)
                                                    DiskAnnSearcherEntity());
  if (ailego_unlikely(!entity)) {
    LOG_ERROR("DiskAnnSearcherEntity new failed");
    return DiskAnnEntity::Pointer();
  }

  entity->meta_header_ = meta_header_;
  entity->pq_meta_ = pq_meta_;
  entity->meta_ = meta_;
  entity->legacy_pq_layout_ = legacy_pq_layout_;
  entity->slot_count_ = slot_count_;
  entity->deleted_count_ = deleted_count_;
  entity->legacy_document_slots_ = legacy_document_slots_;
  entity->uses_buffer_pool_ = uses_buffer_pool_;
  entity->pq_codes_ = pq_codes_;
  if (!pq_codes_.data()) entity->pq_data_segment_ = pq_data_segment_;
  entity->key_buffer_ = key_buffer_;
  entity->key_mapping_buffer_ = key_mapping_buffer_;
  entity->sequential_keys_ = sequential_keys_;
  entity->identity_mapping_ = identity_mapping_;
  entity->first_key_ = first_key_;
  if (!sequential_keys_ && !key_buffer_.data())
    entity->key_segment_ = key_segment_;
  if (!identity_mapping_ && !key_mapping_buffer_.data())
    entity->key_mapping_segment_ = key_mapping_segment_;
  entity->entrypoints_ = entrypoints_;

  return DiskAnnEntity::Pointer(entity.release());
}

int DiskAnnSearcherEntity::load(const IndexMeta &meta,
                                IndexStorage::Pointer storage,
                                bool document_ids,
                                bool *has_out_of_range_keys) {
  if (has_out_of_range_keys) *has_out_of_range_keys = false;
  meta_ = meta;

  storage_ = storage;
  uses_buffer_pool_ = storage_ && storage_->vec_buffer_pool() != nullptr;

  int ret;
  ret = load_header_segment();
  if (ret != 0) {
    LOG_ERROR("Load Header Segment Failed, ret = %d", ret);

    return ret;
  }

  ret = load_pq_segment();
  if (ret != 0) {
    LOG_ERROR("Load PQ Meta Segment Failed, ret = %d", ret);

    return ret;
  }

  ret = load_key_segment();
  if (ret != 0) {
    LOG_ERROR("Load Key Segment Failed, ret = %d", ret);

    return ret;
  }

  ret = load_key_mapping_segment(document_ids, has_out_of_range_keys);
  if (ret != 0) {
    LOG_ERROR("Load Key Segment Failed, ret = %d", ret);

    return ret;
  }

  ret = load_entrypoint_segment();
  if (ret != 0) {
    LOG_WARN("Load EntryPoint Segment Failed, ret = %d", ret);

    return ret;
  }

  ret = load_vector_segment();
  if (ret != 0) {
    LOG_ERROR("Load Vector Segment Failed, ret = %d", ret);

    return ret;
  }

  return 0;
}

int DiskAnnSearcherEntity::load_pq_segment() {
  IndexStorage::MemoryBlock data;

  // load pq meta
  pq_meta_segment_ = storage_->get(DiskAnnEntity::kDiskAnnPqMetaSegmentId);
  if (!pq_meta_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              DiskAnnEntity::kDiskAnnPqMetaSegmentId.c_str());
    return IndexError_InvalidFormat;
  }

  size_t read_size;
  size_t offset = 0;

  // 1. read pq meta
  read_size = pq_meta_segment_->read(offset, data, sizeof(DiskAnnPqMeta));
  if (read_size != sizeof(DiskAnnPqMeta)) {
    LOG_ERROR("Read segment %s failed, expect: %zu, actual: %zu",
              DiskAnnEntity::kDiskAnnPqMetaSegmentId.c_str(),
              sizeof(DiskAnnPqMeta), read_size);

    return pq_meta_segment_->read_error();
  }

  memcpy(reinterpret_cast<uint8_t *>(&pq_meta_), data.data(),
         sizeof(DiskAnnPqMeta));
  offset += read_size;

  int ret =
      DiskAnnUtil::normalize_pq_meta(meta_, &pq_meta_, &legacy_pq_layout_);
  if (ret != 0) {
    return ret;
  }

  if (pq_meta_.chunk_num == 0 || meta_header_.doc_cnt == 0 ||
      pq_meta_.quantizer_meta_buffer_size == 0 ||
      pq_meta_.chunk_num > meta_.dimension()) {
    LOG_ERROR("Invalid empty DiskAnn PQ metadata");
    return IndexError_InvalidFormat;
  }

  // The serialized quantizer meta buffer follows the PQ meta in this segment;
  // it is NOT parsed here.  The searcher/streamer reads it on demand via
  // read_pq_quantizer_meta_buffer() and constructs the quantizer itself.

  // 2. load pq codes (uint8[chunk_num] per vector)
  pq_data_segment_ = storage_->get(DiskAnnEntity::kDiskAnnPqDataSegmentId);
  if (!pq_data_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              DiskAnnEntity::kDiskAnnPqDataSegmentId.c_str());
    return IndexError_InvalidFormat;
  }

  if (pq_meta_.chunk_num == 0 ||
      meta_header_.doc_cnt > pq_data_segment_->data_size() / pq_meta_.chunk_num)
    return IndexError_InvalidFormat;
  size_t code_bytes = meta_header_.doc_cnt * pq_meta_.chunk_num;
  if (code_bytes != pq_data_segment_->data_size())
    return IndexError_InvalidFormat;
  if (auto pool = storage_->vec_buffer_pool()) {
    pq_codes_.reset();
    if (pool->cache_enabled() && !pool->writable()) {
      // PQ is consulted for many more candidates than the graph is expanded.
      // Prefer retaining its pages over graph pages, without prefetching or
      // pinning them: a budget smaller than PQ must still support eviction.
      const size_t pq_offset = pq_data_segment_->data_offset();
      if (pq_offset > std::numeric_limits<size_t>::max() - code_bytes) {
        return IndexError_InvalidFormat;
      }
      const size_t first_page = pq_offset / ailego::kVectorPageSize;
      const size_t last_page =
          (pq_offset + code_bytes - 1) / ailego::kVectorPageSize;
      for (size_t page = first_page; page <= last_page; ++page) {
        if (!pool->set_page_priority(page,
                                     ailego::VecBufferPool::kHighPriority)) {
          return IndexError_InvalidFormat;
        }
      }
    }
    return 0;
  }

  return load_owned_segment(*pq_data_segment_, code_bytes, pq_codes_);
}

void DiskAnnSearcherEntity::prepare_pq() {
  if (!storage_ || !storage_->automatic_warmup_enabled() || !pq_data_segment_ ||
      pq_codes_.data())
    return;
  auto pool = storage_->vec_buffer_pool();
  if (!pool || !pool->cache_enabled() || pool->writable()) return;
  const size_t bytes = meta_header_.doc_cnt * pq_meta_.chunk_num;
  if (!bytes) return;
  const size_t offset = pq_data_segment_->data_offset();
  const size_t first = offset / ailego::kVectorPageSize;
  const size_t last = (offset + bytes - 1) / ailego::kVectorPageSize;
  const auto start = ailego::Monotime::MilliSeconds();
  const auto result = pool->prepare_pages_if_fits(first, last - first + 1);
  try {
    LOG_INFO(
        "DiskANN PQ preparation: status=%d pages=%zu/%zu read_bytes=%zu "
        "elapsed_ms=%llu",
        static_cast<int>(result.status), result.pages_loaded, last - first + 1,
        result.bytes_read,
        static_cast<unsigned long long>(ailego::Monotime::MilliSeconds() -
                                        start));
  } catch (...) {
    // Diagnostics must not prevent the index from opening.
  }
}

int DiskAnnSearcherEntity::read_pq_quantizer_meta_buffer(
    QuantizerMetaBuffer *meta_buffer) const try {
  if (!meta_buffer || !pq_meta_segment_) {
    return IndexError_InvalidArgument;
  }

  // The meta buffer is stored right after the DiskAnnPqMeta header in the
  // segment.
  // Read directly into the decoding input. A pointer read would retain a
  // second full model in the storage's thread-local scratch after load.
  QuantizerMetaBuffer candidate;
  if (pq_meta_.quantizer_meta_buffer_size >=
          std::numeric_limits<size_t>::max() ||
      pq_meta_segment_->data_size() < sizeof(DiskAnnPqMeta) ||
      pq_meta_.quantizer_meta_buffer_size >
          pq_meta_segment_->data_size() - sizeof(DiskAnnPqMeta) ||
      pq_meta_.quantizer_meta_buffer_size > candidate.bytes.max_size())
    return IndexError_InvalidFormat;
  const size_t bytes = pq_meta_.quantizer_meta_buffer_size;
  candidate.charge.resize(candidate.bytes, bytes);
  // The legacy quantizer API consumes std::string. Its capacity reservation
  // belongs to candidate and remains live until decoding has finished.
  size_t read_size = pq_meta_segment_->fetch(sizeof(DiskAnnPqMeta),
                                             candidate.bytes.data(), bytes);
  if (read_size != pq_meta_.quantizer_meta_buffer_size) {
    LOG_ERROR("Read segment %s failed, expect: %zu, actual: %zu",
              DiskAnnEntity::kDiskAnnPqMetaSegmentId.c_str(),
              (size_t)(pq_meta_.quantizer_meta_buffer_size), (size_t)read_size);
    return pq_meta_segment_->read_error();
  }

  *meta_buffer = std::move(candidate);
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

int DiskAnnSearcherEntity::load_header_segment() {
  IndexStorage::MemoryBlock data;
  meta_segment_ = storage_->get(kDiskAnnMetaSegmentId);
  if (!meta_segment_ ||
      meta_segment_->data_size() < sizeof(DiskAnnMetaHeader)) {
    LOG_ERROR("Miss or invalid segment %s", kDiskAnnMetaSegmentId.c_str());
    return IndexError_InvalidFormat;
  }
  if (meta_segment_->read(0, data, sizeof(DiskAnnMetaHeader)) !=
      sizeof(DiskAnnMetaHeader)) {
    LOG_ERROR("Read segment %s failed", kDiskAnnMetaSegmentId.c_str());
    return meta_segment_->read_error();
  }
  memcpy(reinterpret_cast<uint8_t *>(&meta_header_), data.data(),
         sizeof(DiskAnnMetaHeader));

  return 0;
}

int DiskAnnSearcherEntity::load_vector_segment() {
  vector_segment_ = storage_->get(kDiskAnnVectorSegmentId);
  if (!vector_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              DiskAnnEntity::kDiskAnnVectorSegmentId.c_str());
    return IndexError_InvalidFormat;
  }

  return 0;
}

int DiskAnnSearcherEntity::load_key_segment() {
  // load key
  key_segment_ = storage_->get(kDiskAnnKeySegmentId);
  if (!key_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              DiskAnnEntity::kDiskAnnKeySegmentId.c_str());
    return IndexError_InvalidFormat;
  }

  if (doc_cnt() > key_segment_->data_size() / sizeof(diskann_key_t))
    return IndexError_InvalidFormat;
  const size_t key_data_len = doc_cnt() * sizeof(diskann_key_t);
  if (storage_->vec_buffer_pool()) {
    key_buffer_.reset();
    sequential_keys_ = false;
    return 0;
  }
  // Probe in bounded chunks instead of allocating an index-sized temporary.
  // Sequential internal keys need only their first value; arbitrary keys keep
  // the original representation and lookup semantics.
  std::array<diskann_key_t, 512> chunk{};
  sequential_keys_ = doc_cnt() != 0;
  key_buffer_.reset();
  for (size_t begin = 0; begin < doc_cnt() && sequential_keys_;
       begin += chunk.size()) {
    const size_t count = std::min(chunk.size(), size_t(doc_cnt() - begin));
    const size_t bytes = count * sizeof(diskann_key_t);
    if (key_segment_->fetch(begin * sizeof(diskann_key_t), chunk.data(),
                            bytes) != bytes)
      return key_segment_->read_error();
    if (begin == 0) first_key_ = chunk[0];
    for (size_t i = 0; i < count; ++i) {
      if (chunk[i] < first_key_ || chunk[i] - first_key_ != begin + i) {
        sequential_keys_ = false;
        break;
      }
    }
  }
  if (sequential_keys_) return 0;

  return load_owned_segment(*key_segment_, key_data_len, key_buffer_);
}

int DiskAnnSearcherEntity::load_entrypoint_segment() {
  entrypoint_segment_ = storage_->get(kDiskAnnEntryPointSegmentId);
  if (!entrypoint_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              DiskAnnEntity::kDiskAnnEntryPointSegmentId.c_str());
    return IndexError_InvalidFormat;
  }

  IndexStorage::MemoryBlock data;

  if (entrypoint_segment_->read(0, data, sizeof(uint32_t)) !=
      sizeof(uint32_t)) {
    LOG_ERROR("Read segment %s failed", kDiskAnnEntryPointSegmentId.c_str());
    return entrypoint_segment_->read_error();
  }

  uint32_t entrypoint_cnt = 0;
  memcpy(&entrypoint_cnt, data.data(), sizeof(uint32_t));

  if (entrypoint_cnt != 0) {
    size_t entrypoint_data_len = entrypoint_cnt * sizeof(diskann_id_t);

    if (entrypoint_segment_->read(sizeof(uint32_t), data,
                                  entrypoint_data_len) != entrypoint_data_len) {
      LOG_ERROR("Read segment %s failed", kDiskAnnEntryPointSegmentId.c_str());
      return entrypoint_segment_->read_error();
    }

    entrypoints_.resize(entrypoint_cnt);
    memcpy(&(entrypoints_[0]), data.data(), entrypoint_data_len);
  }

  return 0;
}


int DiskAnnSearcherEntity::load_key_mapping_segment(
    bool document_ids, bool *has_out_of_range_keys) {
  key_mapping_segment_ = storage_->get(kDiskAnnKeyMappingSegmentId);
  if (!key_mapping_segment_) {
    LOG_ERROR("Miss or invalid segment %s",
              kDiskAnnKeyMappingSegmentId.c_str());
    return IndexError_InvalidFormat;
  }
  const size_t length = key_mapping_segment_->data_size();
  const size_t slots = length / sizeof(diskann_id_t);
  if (slots < doc_cnt() || length % sizeof(diskann_id_t) != 0 ||
      slots > UINT32_MAX)
    return IndexError_InvalidFormat;
  slot_count_ = slots;
  deleted_count_ = 0;
  legacy_document_slots_ = false;

  key_mapping_buffer_.reset();
  const bool paged = storage_->vec_buffer_pool() != nullptr;
  // Only a compact permutation can be implicit. A document map also has
  // entries for empty slots beyond the compact posting count.
  identity_mapping_ = !paged && slots == doc_cnt();
  std::array<diskann_id_t, 1024> chunk{};
  for (size_t begin = 0; begin < slots && identity_mapping_;
       begin += chunk.size()) {
    const size_t count = std::min(chunk.size(), slots - begin);
    const size_t bytes = count * sizeof(diskann_id_t);
    if (key_mapping_segment_->fetch(begin * sizeof(diskann_id_t), chunk.data(),
                                    bytes) != bytes)
      return key_mapping_segment_->read_error();
    for (size_t i = 0; i < count; ++i) {
      if (chunk[i] != begin + i) {
        identity_mapping_ = false;
        break;
      }
    }
  }
  if (!paged && !identity_mapping_) {
    const int ret =
        load_owned_segment(*key_mapping_segment_, length, key_mapping_buffer_);
    if (ret != 0) return ret;
  }
  if (slot_count() > doc_cnt()) {
    return ValidateDocumentSlotMapping(*key_mapping_segment_, doc_cnt(),
                                       key_buffer_.data(), key_segment_.get(),
                                       key_mapping_buffer_.data());
  }

  size_t span = 0;
  const auto read_ordered_key = [this](size_t rank, uint64_t *key) {
    diskann_id_t id;
    int ret = read_mapping_id(rank, &id);
    return ret != 0 ? ret : read_key(id, key);
  };
  const int ret =
      ReadCompactDocumentSpan(*storage_, slots, document_ids, read_ordered_key,
                              &deleted_count_, &span, has_out_of_range_keys);
  if (ret != 0) return ret;
  if (span != 0) {
    slot_count_ = span;
    legacy_document_slots_ = true;
  }
  return 0;
}

int DiskAnnSearcherEntity::read_slot_id(
    size_t slot, diskann_id_t *id, LegacyDocumentSlotCursor &cursor) const {
  if (!id) return IndexError_InvalidArgument;
  if (slot >= slot_count()) return IndexError_OutOfRange;
  if (legacy_document_slots_) {
    return cursor.read(
        slot, vector_count(),
        [this](size_t rank, uint32_t *local_id, uint64_t *key) {
          const int ret = read_mapping_id(rank, local_id);
          return ret == 0 ? read_key(*local_id, key) : ret;
        },
        id);
  }
  if (slot_count() == doc_cnt() && slot >= vector_count()) {
    *id = kInvalidId;
    return 0;
  }
  return read_mapping_id(slot, id);
}

int DiskAnnSearcherEntity::read_mapping_id(size_t rank, diskann_id_t *id) const
    try {
  if (!id) return IndexError_InvalidArgument;
  *id = kInvalidId;
  if (identity_mapping_) {
    if (rank >= doc_cnt()) return IndexError_InvalidFormat;
    *id = static_cast<diskann_id_t>(rank);
    return 0;
  }
  const size_t offset = rank * sizeof(*id);
  if (key_mapping_buffer_.data()) {
    std::memcpy(id,
                static_cast<const char *>(key_mapping_buffer_.data()) + offset,
                sizeof(*id));
  } else {
    IndexStorage::MemoryBlock block;
    if (!key_mapping_segment_) return IndexError_ReadData;
    if (key_mapping_segment_->read(offset, block, sizeof(*id)) != sizeof(*id))
      return key_mapping_segment_->read_error();
    if (!block.data()) return IndexError_ReadData;
    std::memcpy(id, block.data(), sizeof(*id));
  }
  if (*id == kInvalidId && !legacy_document_slots_ && slot_count() > doc_cnt())
    return 0;
  return *id < doc_cnt() ? 0 : IndexError_InvalidFormat;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_ReadData;
}

diskann_id_t DiskAnnSearcherEntity::get_id(diskann_key_t key) const {
  diskann_id_t id = kInvalidId;
  return find_id(key, &id) == 0 ? id : kInvalidId;
}

int DiskAnnSearcherEntity::find_id(diskann_key_t key, diskann_id_t *id) const {
  if (!id) return IndexError_InvalidArgument;
  *id = kInvalidId;
  if (key == kInvalidKey) return 0;
  if (!legacy_document_slots_ && slot_count() > doc_cnt()) {
    return key < slot_count() ? read_mapping_id(key, id) : 0;
  }
  if (sequential_keys_ && identity_mapping_) {
    if (key >= first_key_ && key - first_key_ < vector_count())
      *id = static_cast<diskann_id_t>(key - first_key_);
    return 0;
  }
  diskann_id_t start = 0;
  diskann_id_t end = vector_count();
  while (start < end) {
    const diskann_id_t mid = start + (end - start) / 2;
    diskann_id_t local_id;
    int ret = read_mapping_id(mid, &local_id);
    if (ret != 0) return ret;
    diskann_key_t local_key;
    ret = read_key(local_id, &local_key);
    if (ret != 0) return ret;
    if (local_key < key)
      start = mid + 1;
    else if (local_key > key)
      end = mid;
    else {
      *id = local_id;
      return 0;
    }
  }
  return 0;
}

diskann_key_t DiskAnnSearcherEntity::get_key(diskann_id_t id) const {
  diskann_key_t key = kInvalidKey;
  return read_key(id, &key) == 0 ? key : kInvalidKey;
}

int DiskAnnSearcherEntity::read_key(diskann_id_t id, diskann_key_t *key) const
    try {
  if (!key || id >= doc_cnt()) return IndexError_InvalidArgument;
  if (sequential_keys_) {
    *key = first_key_ + id;
    return 0;
  }
  const size_t offset = static_cast<size_t>(id) * sizeof(*key);
  if (key_buffer_.data()) {
    std::memcpy(key, static_cast<const char *>(key_buffer_.data()) + offset,
                sizeof(*key));
  } else {
    IndexStorage::MemoryBlock block;
    if (!key_segment_) return IndexError_ReadData;
    if (key_segment_->read(offset, block, sizeof(*key)) != sizeof(*key))
      return key_segment_->read_error();
    if (!block.data()) return IndexError_ReadData;
    std::memcpy(key, block.data(), sizeof(*key));
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_ReadData;
}

}  // namespace core
}  // namespace zvec
