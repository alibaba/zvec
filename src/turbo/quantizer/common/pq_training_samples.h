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
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_holder.h>
#include "core/utility/ordinal_access_holder.h"
#include "core/utility/stable_vector_holder.h"

namespace zvec::turbo {

// Reverse the seeded partial Fisher-Yates swaps to map input rows to
// training slots. Slots >= num are interchangeable because we skip them.
template <typename Ordinal>
class PqSampleSlots {
 public:
  PqSampleSlots(size_t count, size_t num, bool budgeted)
      : num_(num),
        head_(ailego::ConditionalBudgetedAllocator<Ordinal>(budgeted)),
        extra_(ailego::ConditionalBudgetedAllocator<Entry>(budgeted)) {
    if (count == num) return;

    // count <= 3 * num, without overflow. Both layouts use at most
    // three ordinals per selected row.
    const bool dense = (count - 1) / 3 < num;
    head_.resize(dense ? count : num);
    if (!dense) extra_.reserve(num);
    std::mt19937 rng(42);
    for (size_t i = 0; i < num; ++i) {
      std::uniform_int_distribution<size_t> dist(i, count - 1);
      const size_t j = dist(rng);
      head_[i] = static_cast<Ordinal>(j);
      if (j >= head_.size()) extra_.emplace_back(j, num);
    }
    // Tail rows start unselected. Only touched rows need sparse entries.
    std::fill(head_.begin() + num, head_.end(), static_cast<Ordinal>(num));
    std::sort(extra_.begin(), extra_.end());
    extra_.erase(std::unique(extra_.begin(), extra_.end()), extra_.end());

    // Every later swap touches only indices > i, so the saved draw at i
    // is still intact. Restore i's identity before applying its swap.
    for (size_t i = num; i-- > 0;) {
      const Ordinal j = head_[i];
      head_[i] = static_cast<Ordinal>(i);
      if (j < head_.size()) {
        std::swap(head_[i], head_[j]);
      } else {
        auto it = std::lower_bound(
            extra_.begin(), extra_.end(), j,
            [](const Entry &entry, Ordinal row) { return entry.first < row; });
        std::swap(head_[i], it->second);
      }
    }
  }

  // The holder visits each row exactly once in ascending order.
  size_t next(size_t row) {
    if (head_.empty()) return row;
    if (row < head_.size()) return head_[row];
    if (cursor_ < extra_.size() && extra_[cursor_].first == row)
      return extra_[cursor_++].second;
    return num_;
  }

 private:
  using Entry = std::pair<Ordinal, Ordinal>;
  const size_t num_;
  ailego::ConditionalBudgetedVector<Ordinal> head_;
  ailego::ConditionalBudgetedVector<Entry> extra_;
  size_t cursor_{0};
};

template <typename Ordinal, class WriteSample>
inline int VisitPqTrainingSamples(const core::IndexHolder::Pointer &holder,
                                  size_t input_count, size_t num, bool budgeted,
                                  WriteSample &write_sample) {
  PqSampleSlots<Ordinal> slots(input_count, num, budgeted);
  core::IndexHolder::Iterator::Pointer iter;
  if (const int ret = core::CreateHolderIterator(holder.get(), &iter);
      ret != 0) {
    return ret;
  }
  size_t row = 0, copied = 0;
  for (; iter->is_valid(); iter->next(), ++row) {
    if (iter->status() != 0) return iter->status();
    if (row >= input_count) return core::IndexError_Mismatch;
    const size_t slot = slots.next(row);
    if (slot >= num) continue;
    const void *data = iter->data();
    if (iter->status() != 0) return iter->status();
    if (!data) return core::IndexError_ReadData;
    const int status = write_sample(slot, data);
    if (status != 0) return status;
    ++copied;
  }
  if (iter->status() != 0) return iter->status();
  if (row != input_count || copied != num) return core::IndexError_Mismatch;
  return 0;
}

template <class WriteSample>
inline int CollectPqTrainingSamplesTo(const core::IndexHolder::Pointer &holder,
                                      size_t limit, size_t vec_bytes,
                                      WriteSample write_sample,
                                      bool budget_samples = false) {
  if (!holder || !limit || !vec_bytes || vec_bytes > holder->element_size())
    return core::IndexError_InvalidArgument;
  const size_t input_count = holder->count();
  if (input_count == static_cast<size_t>(-1))
    return core::IndexError_InvalidArgument;
  const size_t num = std::min(input_count, limit);
  if (!num || num > std::numeric_limits<size_t>::max() / vec_bytes)
    return core::IndexError_InvalidArgument;
  const bool budgeted = budget_samples;
  if (input_count <= std::numeric_limits<uint32_t>::max())
    return VisitPqTrainingSamples<uint32_t>(holder, input_count, num, budgeted,
                                            write_sample);
  return VisitPqTrainingSamples<size_t>(holder, input_count, num, budgeted,
                                        write_sample);
}

// Shared selection and traversal for copied bytes and borrowed pointers.
// Leave output unchanged on read failure, including sticky iterator errors.
template <typename Buffer, typename Store>
inline int CollectPqTrainingSamplesImpl(
    const core::IndexHolder::Pointer &holder, size_t limit, size_t vec_bytes,
    size_t items_per_sample, Buffer *output, Store store,
    bool budget_samples = false) try {
  if (!holder || !output || !limit || !vec_bytes)
    return core::IndexError_InvalidArgument;
  if (vec_bytes > holder->element_size())
    return core::IndexError_InvalidArgument;
  const size_t input_count = holder->count();
  if (input_count == static_cast<size_t>(-1))
    return core::IndexError_InvalidArgument;
  const size_t num = std::min(input_count, limit);
  if (!num || num > std::numeric_limits<size_t>::max() / vec_bytes)
    return core::IndexError_InvalidArgument;
  if (!items_per_sample ||
      num > std::numeric_limits<size_t>::max() / items_per_sample)
    return core::IndexError_InvalidArgument;
  Buffer all_data(output->get_allocator());
  all_data.resize(num * items_per_sample);
  int ret = CollectPqTrainingSamplesTo(
      holder, limit, vec_bytes,
      [&](size_t slot, const void *row) {
        store(all_data, slot, row);
        return 0;
      },
      budget_samples);
  if (ret == 0) *output = std::move(all_data);
  return ret;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

// Preserve legacy sampling order with O(limit * vector_size) copied data.
// Iterators may reuse their buffers. Leave output unchanged on read failure.
template <typename Alloc>
inline int ReadPqTrainingSamples(const core::IndexHolder::Pointer &holder,
                                 size_t limit, size_t vec_bytes,
                                 std::vector<uint8_t, Alloc> *output,
                                 bool budget_samples = false) {
  return CollectPqTrainingSamplesImpl(
      holder, limit, vec_bytes, vec_bytes, output,
      [vec_bytes](std::vector<uint8_t, Alloc> &data, size_t slot,
                  const void *row) {
        std::memcpy(data.data() + slot * vec_bytes, row, vec_bytes);
      },
      budget_samples);
}

inline int CollectPqTrainingSamplesStatus(
    const core::IndexHolder::Pointer &holder, size_t limit, size_t vec_bytes,
    std::vector<uint8_t> *output) {
  return ReadPqTrainingSamples(holder, limit, vec_bytes, output);
}

inline bool CollectPqTrainingSamples(const core::IndexHolder::Pointer &holder,
                                     size_t limit, size_t vec_bytes,
                                     std::vector<uint8_t> *output) {
  return ReadPqTrainingSamples(holder, limit, vec_bytes, output) == 0;
}

// Borrow only from sources that explicitly guarantee immutable, stable data.
// NotImplemented permits the copying fallback; other errors must propagate.
// On failure both outputs remain unchanged.
template <typename Alloc>
inline int BorrowPqTrainingSamples(const core::IndexHolder::Pointer &holder,
                                   size_t limit, size_t vec_bytes,
                                   std::vector<const void *, Alloc> *output,
                                   std::shared_ptr<const void> *lifetime,
                                   bool budget_samples = false) {
  if (!holder || !output || !lifetime || !limit || !vec_bytes)
    return core::IndexError_InvalidArgument;
  auto *stable = dynamic_cast<core::StableVectorHolder *>(holder.get());
  if (!stable) return core::IndexError_NotImplemented;
  std::shared_ptr<const void> owner;
  int ret = stable->retain_stable_data(&owner);
  if (ret != 0) return ret;
  if (!owner) return core::IndexError_Runtime;
  ret = CollectPqTrainingSamplesImpl(
      holder, limit, vec_bytes, 1, output,
      [](std::vector<const void *, Alloc> &data, size_t slot, const void *row) {
        data[slot] = row;
      },
      budget_samples);
  if (ret == 0) *lifetime = std::move(owner);
  return ret;
}

}  // namespace zvec::turbo
