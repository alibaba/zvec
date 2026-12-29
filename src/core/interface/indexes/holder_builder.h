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
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_converter.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/interface/index.h>
#include "utility/stable_vector_holder.h"

namespace zvec::core_interface {

inline constexpr uint64_t kInvalidKey = std::numeric_limits<uint64_t>::max();

struct MemoryReservationOwner {
  ailego::MemoryReservation memory_;
};

// Populated before publishing as IndexHolder, then kept immutable while a
// builder borrows its vectors. Retaining the holder also retains every vector
// returned by its existing multi-pass iterators. MemoryReservationOwner is the
// first base class so the reservation is released only after features_ is
// freed.
template <core::IndexMeta::DataType DT>
class StableMultiPassIndexHolder
    : private MemoryReservationOwner,
      public core::MultiPassIndexHolder<DT>,
      public core::StableVectorHolder,
      public std::enable_shared_from_this<StableMultiPassIndexHolder<DT>> {
 public:
  using core::MultiPassIndexHolder<DT>::MultiPassIndexHolder;

  void reserve_budgeted(size_t count, size_t payload_bytes) {
    const size_t entry_bytes =
        sizeof(typename decltype(this->features_)::value_type);
    if (count > 0 && entry_bytes > std::numeric_limits<size_t>::max() / count) {
      throw std::bad_alloc();
    }
    const size_t array_bytes = count * entry_bytes;
    if (payload_bytes > std::numeric_limits<size_t>::max() - array_bytes) {
      throw std::bad_alloc();
    }
    const size_t total_bytes = array_bytes + payload_bytes;
    memory_.add_for_allocation(total_bytes, [&] { this->reserve(count); });
    budget_memory_ = true;
  }

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    if (!lifetime) return core::IndexError_InvalidArgument;
    auto owner = this->weak_from_this().lock();
    if (!owner) return core::IndexError_NoReady;
    *lifetime = std::move(owner);
    return 0;
  }

  bool budget_workspace() const override {
    return budget_memory_;
  }

  bool budget_borrowed_tables() const override {
    return budget_memory_;
  }

 private:
  bool budget_memory_{false};
};

// The cache allocator charges the new slot array before releasing the old one.
// Use the same budget policy for each separately allocated vector payload.
template <typename DocCache>
inline int AddToDocCache(DocCache &doc_cache,
                         std::atomic<uint32_t> &doc_cache_count,
                         uint32_t doc_id, const void *data,
                         size_t vec_bytes) try {
  if (doc_id == UINT32_MAX) return core::IndexError_InvalidArgument;
  if (!data && doc_id < doc_cache.size())
    return core::IndexError_InvalidArgument;
  // A collected row has the fixed width of the index. Overwrite its bytes
  // under the caller's cache lock without allocating a second payload.
  if (doc_id < doc_cache.size() && doc_cache[doc_id].first != kInvalidKey) {
    auto &existing = doc_cache[doc_id].second;
    if (existing.size() != vec_bytes) return core::IndexError_Mismatch;
    std::memmove(existing.data(), data, vec_bytes);
    return 0;
  }

  if (doc_id >= doc_cache.max_size()) {
    return core::IndexError_NoMemory;
  }
  using Entry = typename DocCache::value_type;
  using Payload = typename Entry::second_type;
  const typename Payload::allocator_type allocator(doc_cache.get_allocator());
  Payload payload(allocator);
  if (data) payload.assign(static_cast<const char *>(data), vec_bytes);
  const size_t needed_size = static_cast<size_t>(doc_id) + 1;
  if (needed_size > doc_cache.size()) {
    const size_t old_capacity = doc_cache.capacity();
    if (needed_size > old_capacity) {
      const size_t next_capacity = old_capacity <= doc_cache.max_size() / 2
                                       ? old_capacity * 2
                                       : needed_size;
      doc_cache.reserve((std::max)(needed_size, next_capacity));
    }
    doc_cache.resize(needed_size, Entry{kInvalidKey, Payload(allocator)});
  }
  if (data) {
    doc_cache[doc_id] = Entry{doc_id, std::move(payload)};
    doc_cache_count.fetch_add(1, std::memory_order_release);
  }
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

template <core::IndexMeta::DataType DT, typename T, typename DocCache>
inline int BuildMultiPassHolderImpl(
    uint32_t dimension, const DocCache &doc_cache, bool budget_memory,
    core::IndexHolder::Pointer *holder_out) try {
  size_t valid_count = 0;
  size_t payload_bytes = 0;
  for (const auto &doc : doc_cache) {
    if (doc.first == kInvalidKey) {
      continue;
    }
    ++valid_count;
    if (budget_memory) {
      if (doc.second.size() >
          std::numeric_limits<size_t>::max() - payload_bytes) {
        return core::IndexError_NoMemory;
      }
      payload_bytes += doc.second.size();
    }
  }
  auto holder = std::make_shared<StableMultiPassIndexHolder<DT>>(dimension);
  if (budget_memory) {
    holder->reserve_budgeted(valid_count, payload_bytes);
  } else {
    holder->reserve(valid_count);
  }
  for (const auto &doc : doc_cache) {
    if (doc.first == kInvalidKey) {
      continue;
    }
    ailego::NumericalVector<T> vec(
        std::string(doc.second.data(), doc.second.size()));
    if (!holder->emplace(doc.first, std::move(vec))) {
      LOG_ERROR("Failed to add vector");
      return core::IndexError_Runtime;
    }
  }
  holder->set_slot_count(doc_cache.size());
  *holder_out = holder;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

template <typename DocCache>
inline int BuildMultiPassHolder(DataType data_type, uint32_t dimension,
                                const DocCache &doc_cache,
                                const core::IndexConverter::Pointer &converter,
                                core::IndexHolder::Pointer *holder,
                                bool budget_memory = false) {
  int ret = 0;
  switch (data_type) {
    case DataType::DT_FP16:
      ret = BuildMultiPassHolderImpl<DataType::DT_FP16, uint16_t>(
          dimension, doc_cache, budget_memory, holder);
      break;
    case DataType::DT_FP32:
      ret = BuildMultiPassHolderImpl<DataType::DT_FP32, float>(
          dimension, doc_cache, budget_memory, holder);
      break;
    case DataType::DT_INT8:
      ret = BuildMultiPassHolderImpl<DataType::DT_INT8, uint8_t>(
          dimension, doc_cache, budget_memory, holder);
      break;
    default:
      LOG_ERROR("data_type is not support");
      return core::IndexError_Runtime;
  }
  if (ret != 0) {
    return ret;
  }
  if (converter && (*holder)->count() != 0) {
    ret = core::IndexConverter::TrainAndTransform(converter, *holder);
    if (ret != 0) return ret;
    *holder = converter->result();
    if (!*holder) return core::IndexError_Runtime;
    (*holder)->set_slot_count(doc_cache.size());
  }
  return 0;
}

}  // namespace zvec::core_interface
