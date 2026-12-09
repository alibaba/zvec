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
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/core/framework/index_converter.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/interface/index_param.h>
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

  bool budget_borrowed_tables() const override {
    return budget_memory_;
  }

 private:
  bool budget_memory_{false};
};

// Adds a dense vector into an in-memory doc_cache_. When doc_cache_memory is
// non-null (used by BufferPool overwrite fallback), both vector slot growth
// and payload bytes are accounted against MemoryLimitPool; when null (MMAP
// builds), allocations proceed without charging MemoryLimitPool.
inline int AddToDocCache(
    std::vector<std::pair<uint64_t, std::string>> *doc_cache,
    ailego::MemoryReservation *doc_cache_memory,
    std::atomic<uint32_t> &doc_cache_count, uint32_t doc_id, const void *data,
    size_t vec_bytes) try {
  const size_t old_cap = doc_cache->capacity();
  const size_t old_size = doc_cache->size();
  const bool replacing =
      doc_id < old_size && (*doc_cache)[doc_id].first != kInvalidKey;
  const size_t needed_size =
      doc_id >= old_size ? static_cast<size_t>(doc_id) + 1 : old_size;
  const size_t payload_delta = replacing ? 0 : vec_bytes;
  size_t next_cap = old_cap;
  if (needed_size > old_cap) {
    const size_t doubled = old_cap <= std::numeric_limits<size_t>::max() / 2
                               ? old_cap * 2
                               : needed_size;
    next_cap = (std::max)(needed_size, doubled);
  }
  const size_t slot_size = sizeof(std::pair<uint64_t, std::string>);
  const size_t cap_delta = next_cap - old_cap;
  if (cap_delta > std::numeric_limits<size_t>::max() / slot_size) {
    return core::IndexError_NoMemory;
  }
  const size_t slot_delta_bytes = cap_delta * slot_size;
  if (payload_delta > std::numeric_limits<size_t>::max() - slot_delta_bytes) {
    return core::IndexError_NoMemory;
  }
  const size_t total_delta = slot_delta_bytes + payload_delta;
  std::string out_vector_buffer;
  auto allocate = [&] {
    out_vector_buffer.assign(static_cast<const char *>(data), vec_bytes);
    if (needed_size > old_size) {
      if (next_cap > old_cap) {
        doc_cache->reserve(next_cap);
      }
      doc_cache->resize(needed_size,
                        std::make_pair(kInvalidKey, std::string{}));
    }
  };
  if (doc_cache_memory != nullptr) {
    doc_cache_memory->add_for_allocation(total_delta, allocate);
  } else {
    allocate();
  }
  (*doc_cache)[doc_id] = std::make_pair(doc_id, std::move(out_vector_buffer));
  if (!replacing) {
    doc_cache_count.fetch_add(1, std::memory_order_release);
  }
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

template <core::IndexMeta::DataType DT, typename T>
inline int BuildMultiPassHolderImpl(
    uint32_t dimension,
    const std::vector<std::pair<uint64_t, std::string>> &doc_cache,
    bool budget_memory, core::IndexHolder::Pointer *holder_out) try {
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
    ailego::NumericalVector<T> vec(doc.second);
    if (!holder->emplace(doc.first, std::move(vec))) {
      LOG_ERROR("Failed to add vector");
      return core::IndexError_Runtime;
    }
  }
  *holder_out = holder;
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

inline int BuildMultiPassHolder(
    DataType data_type, uint32_t dimension,
    const std::vector<std::pair<uint64_t, std::string>> &doc_cache,
    const core::IndexConverter::Pointer &converter,
    core::IndexHolder::Pointer *holder, bool budget_memory = false) {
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
  if (converter) {
    ret = core::IndexConverter::TrainAndTransform(converter, *holder);
    if (ret != 0) {
      return ret;
    }
    *holder = converter->result();
    if (!*holder) {
      return core::IndexError_Runtime;
    }
  }
  return 0;
}

}  // namespace zvec::core_interface
