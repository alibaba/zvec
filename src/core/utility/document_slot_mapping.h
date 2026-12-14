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
#include <zvec/core/framework/index_helper.h>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// A batch index records whether its keys can be used as document IDs.
inline constexpr char kExternalVectorKeys[] = "external_vector_keys";

// Older native builders persisted this segment only for external keys.
inline constexpr char kLegacyExternalKeySlots[] = "PhysicalVectorSlots.v1";

// Native providers rebuild live postings. Document providers and holders that
// explicitly declare a span retain the empty rows as well.
inline size_t BuilderSlotCount(const IndexHolder &holder, bool document_ids) {
  if (document_ids || !dynamic_cast<const IndexProvider *>(&holder))
    return holder.slot_count();
  const auto count = holder.count();
  return count == size_t(-1) ? 0 : count;
}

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

// Compact legacy mappings sort deleted postings after all live keys.
template <class ReadOrderedKey>
int ReadCompactDocumentSpan(IndexStorage &storage, size_t count,
                            bool document_ids, ReadOrderedKey read_key,
                            size_t *deleted_count, size_t *document_span,
                            bool *has_out_of_range_keys) {
  *document_span = 0;
  *deleted_count = 0;
  if (count == 0) return 0;

  uint64_t last;
  int ret = read_key(count - 1, &last);
  if (ret != 0) return ret;
  if (last == UINT64_MAX) {
    size_t first = 0, end = count - 1;
    while (first < end) {
      const size_t mid = first + (end - first) / 2;
      uint64_t key;
      ret = read_key(mid, &key);
      if (ret != 0) return ret;
      if (key == UINT64_MAX)
        end = mid;
      else
        first = mid + 1;
    }
    *deleted_count = count - first;
    if (!document_ids || first == 0) return 0;
    ret = read_key(first - 1, &last);
    if (ret != 0) return ret;
  }
  if (!document_ids) return 0;
  if (last >= UINT32_MAX) {
    // These keys are usable in native reads but cannot identify document rows.
    if (has_out_of_range_keys) *has_out_of_range_keys = true;
    return 0;
  }
  if ((*deleted_count || last >= count) &&
      !storage.has(kLegacyExternalKeySlots)) {
    // Only infer missing rows when the writer did not declare external keys.
    IndexMeta meta;
    ret = IndexHelper::DeserializeFromStorage(&storage, &meta);
    if (ret != 0 && ret != IndexError_NoExist) return ret;
    if (!meta.attributes().get_as_bool(kExternalVectorKeys))
      *document_span = std::max(count, static_cast<size_t>(last + 1));
  }
  return 0;
}

// Slot iterators advance monotonically. Keep the next live legacy posting so
// a long gap only compares against its key, without another storage read.
class LegacyDocumentSlotCursor {
 public:
  template <class ReadOrderedKey>
  int read(size_t slot, size_t live, ReadOrderedKey read_key, uint32_t *id) {
    while (rank_ < live && (next_id_ == UINT32_MAX || next_key_ < slot)) {
      int ret = read_key(rank_++, &next_id_, &next_key_);
      if (ret != 0) return ret;
    }
    *id = next_key_ == slot ? next_id_ : UINT32_MAX;
    return 0;
  }

 private:
  size_t rank_{0};
  uint32_t next_id_{UINT32_MAX};
  uint64_t next_key_{UINT64_MAX};
};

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
