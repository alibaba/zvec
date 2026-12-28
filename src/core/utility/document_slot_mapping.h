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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <vector>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_storage.h>
#include "utility/ordinal_access_holder.h"

namespace zvec::core {

// A batch index records whether its keys can be used as document IDs.
inline constexpr char kExternalVectorKeys[] = "external_vector_keys";

// A batch index with no postings needs only its document span in IndexMeta.
// This attribute is explicit: missing codebooks or posting segments are errors.
inline constexpr char kNullDocumentSlots[] = "null_document_slots";

// count() can return zero on a key read error. Only a clean end of live
// iteration proves that the entire document range is empty.
inline int ReadEmptySlotCount(const IndexHolder::Pointer &holder,
                              uint32_t *slots,
                              int nonempty_error = IndexError_Mismatch) {
  if (!holder) return IndexError_ReadData;
  IndexHolder::Iterator::Pointer iter;
  const int ret =
      CreateHolderIterator(holder.get(), &iter, IndexError_ReadData);
  if (ret != 0) return ret;
  const bool has_value = iter->is_valid();
  if (iter->status() != 0) return iter->status();
  if (has_value) return nonempty_error;
  const auto span = holder->slot_count();
  if (span > UINT32_MAX) return IndexError_Overflow;
  *slots = static_cast<uint32_t>(span);
  return 0;
}

// A zero span leaves the builder on its normal training or build path.
inline int ReadNullDocumentSlots(const IndexHolder::Pointer &holder,
                                 bool document_ids, uint32_t *slots) {
  *slots = 0;
  if (!document_ids || !holder || holder->count() != 0 ||
      holder->slot_count() == 0)
    return 0;
  return ReadEmptySlotCount(holder, slots, IndexError_ReadData);
}

inline uint32_t NullDocumentSlots(const IndexMeta &meta) {
  return meta.attributes().get_as_uint32(kNullDocumentSlots);
}

inline int ValidateNullDocumentRange(const IndexMeta &meta,
                                     const IndexMeta &configured,
                                     const char *builder) {
  if (!NullDocumentSlots(meta)) return IndexError_InvalidFormat;
  if (meta.builder_name() != builder ||
      meta.data_type() != configured.data_type() ||
      meta.dimension() != configured.dimension() ||
      meta.metric_name() != configured.metric_name())
    return IndexError_Mismatch;
  return 0;
}

// Native providers rebuild live postings. Document providers and holders that
// explicitly declare a span retain the empty rows as well.
inline size_t BuilderSlotCount(const IndexHolder &holder, bool document_ids) {
  if (document_ids || !dynamic_cast<const IndexProvider *>(&holder))
    return holder.slot_count();
  const auto count = holder.count();
  return count == size_t(-1) ? 0 : count;
}

// An implicit range has no on-disk mapping and never exposes a payload.
class NullSlotIterator final : public IndexHolder::Iterator {
 public:
  explicit NullSlotIterator(uint32_t slots) : remaining_(slots) {}
  const void *data() const override {
    return nullptr;
  }
  bool is_valid() const override {
    return remaining_ != 0;
  }
  uint64_t key() const override {
    return UINT64_MAX;
  }
  void next() override {
    if (remaining_) --remaining_;
  }

 private:
  uint32_t remaining_;
};

// Map each populated row to its posting after a builder reorders the vectors.
inline int BuildDocumentSlotMapping(const uint64_t *keys, size_t count,
                                    size_t slots,
                                    std::vector<uint32_t> *out) try {
  if (slots > UINT32_MAX) return IndexError_Overflow;
  out->assign(slots, UINT32_MAX);
  for (uint32_t id = 0; id < count; ++id) {
    if (keys[id] >= slots || (*out)[keys[id]] != UINT32_MAX)
      return IndexError_InvalidArgument;
    (*out)[keys[id]] = id;
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

// Every live slot must map back to its own document key exactly once.
// Sequential reads keep long NULL tails cheap even with the page cache off.
inline int ValidateDocumentSlotMapping(const IndexStorage::Segment &mapping,
                                       size_t vector_count, const void *keys,
                                       IndexStorage::Segment *key_segment,
                                       const void *mapping_data = nullptr) try {
  if (vector_count > SIZE_MAX / sizeof(uint64_t))
    return IndexError_InvalidFormat;
  std::array<uint32_t, 4096> ids;
  std::array<uint64_t, 2048> key_chunk;
  size_t key_chunk_begin = SIZE_MAX;
  size_t key_reads = 0;
  const size_t key_chunks =
      vector_count / key_chunk.size() + (vector_count % key_chunk.size() != 0);
  IndexStorage::MemoryBlock key_view;
  size_t values = 0;
  const size_t slots = mapping.data_size() / sizeof(ids[0]);
  for (size_t start = 0; start < slots;) {
    const size_t count = std::min(ids.size(), slots - start);
    const size_t bytes = count * sizeof(ids[0]);
    const size_t offset = start * sizeof(ids[0]);
    if (mapping_data) {
      std::memcpy(ids.data(), static_cast<const char *>(mapping_data) + offset,
                  bytes);
    } else if (mapping.fetch(offset, ids.data(), bytes) != bytes) {
      return mapping.read_error();
    }
    for (size_t i = 0; i < count; ++i) {
      const auto id = ids[i];
      if (id == UINT32_MAX) continue;
      if (id >= vector_count) return IndexError_InvalidFormat;
      const size_t begin = id - id % key_chunk.size();
      if (!keys && begin != key_chunk_begin) {
        if (!key_segment) return IndexError_ReadData;
        // A shuffled native holder may revisit key windows for every slot.
        // Borrow or budget one compact view once reads exceed a full scan.
        if (key_reads++ == key_chunks) {
          const size_t key_bytes = vector_count * sizeof(uint64_t);
          if (key_segment->read(0, key_view, key_bytes) == key_bytes) {
            if (!key_view.data()) return IndexError_ReadData;
            keys = key_view.data();
          } else {
            const int err = key_segment->read_error();
            if (err != IndexError_NoMemory) return err;
            key_view.reset();
          }
        }
        if (!keys) {
          const size_t size = std::min(key_chunk.size(), vector_count - begin) *
                              sizeof(uint64_t);
          if (key_segment->fetch(begin * sizeof(uint64_t), key_chunk.data(),
                                 size) != size)
            return key_segment->read_error();
          key_chunk_begin = begin;
        }
      }
      uint64_t key;
      if (keys)
        std::memcpy(&key, static_cast<const char *>(keys) + id * sizeof(key),
                    sizeof(key));
      else
        key = key_chunk[id - begin];
      if (key != start + i) return IndexError_InvalidFormat;
      ++values;
    }
    start += count;
  }
  return values == vector_count ? 0 : IndexError_InvalidFormat;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
} catch (const std::exception &) {
  return IndexError_ReadData;
}

}  // namespace zvec::core
