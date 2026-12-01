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
#include <new>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/core/framework/index_provider.h>
#include "stable_vector_holder.h"

namespace zvec::core {

// Native providers can attach arbitrary primary keys to physical slots. Plain
// holders use document IDs as keys when their declared span includes holes.
struct ExternalVectorSlots {
  struct Row {
    uint64_t key;
    uint32_t slot;
  };
  std::vector<Row> rows;
  bool in_key_order{false};
  bool empty() const {
    return rows.empty() && !in_key_order;
  }
};
inline constexpr uint8_t kSlotsInKeyOrder = 1;
inline constexpr char kPhysicalVectorSlots[] = "PhysicalVectorSlots.v1";

// Reordering builders carry this live ordinal as their temporary posting key.
// The full slot iterator keeps distinct payloads with identical keys
// identifiable.
class PhysicalSlotOrdinalHolder final : public IndexHolder,
                                        public StableVectorHolder {
 public:
  explicit PhysicalSlotOrdinalHolder(IndexProvider::Pointer source)
      : source_(std::move(source)) {}
  size_t count() const override {
    return source_->count();
  }
  size_t slot_count() const override {
    return source_->slot_count();
  }
  size_t dimension() const override {
    return source_->dimension();
  }
  size_t element_size() const override {
    return source_->element_size();
  }
  IndexMeta::DataType data_type() const override {
    return source_->data_type();
  }
  bool multipass() const override {
    return source_->multipass();
  }
  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    auto *stable = dynamic_cast<StableVectorHolder *>(source_.get());
    return stable ? stable->retain_stable_data(lifetime)
                  : IndexError_NotImplemented;
  }
  IndexHolder::Iterator::Pointer create_iterator() override {
    auto iter = source_->create_slot_iterator();
    return iter ? std::make_unique<Iterator>(std::move(iter)) : nullptr;
  }

 private:
  class Iterator final : public IndexHolder::Iterator {
   public:
    explicit Iterator(IndexHolder::Iterator::Pointer iter)
        : iter_(std::move(iter)) {
      skip_empty();
    }
    const void *data() const override {
      return iter_->data();
    }
    bool is_valid() const override {
      return iter_->is_valid() && !iter_->status();
    }
    int status() const override {
      return iter_->status();
    }
    uint64_t key() const override {
      return ordinal_;
    }
    void next() override {
      ++ordinal_;
      iter_->next();
      skip_empty();
    }

   private:
    void skip_empty() {
      while (iter_->is_valid() && iter_->key() == UINT64_MAX &&
             !iter_->status())
        iter_->next();
    }
    IndexHolder::Iterator::Pointer iter_;
    uint32_t ordinal_{0};
  };
  IndexProvider::Pointer source_;
};

inline int ReadExternalVectorSlots(IndexHolder::Pointer &holder,
                                   ExternalVectorSlots *out) try {
  *out = {};
  auto provider = std::dynamic_pointer_cast<IndexProvider>(holder);
  if (!provider) return 0;
  const size_t slots = provider->slot_count();
  if (slots > UINT32_MAX) return IndexError_Overflow;
  auto iter = provider->create_slot_iterator();
  if (!iter) return IndexError_ReadData;
  size_t slot = 0;
  bool external = false;
  bool sorted = true;
  size_t live = 0;
  uint64_t previous = 0;
  for (; iter->is_valid(); iter->next(), ++slot) {
    const auto key = iter->key();
    if (iter->status()) return iter->status();
    if (slot >= slots) return IndexError_Mismatch;
    if (key == UINT64_MAX) continue;
    if (live++ && key <= previous) sorted = false;
    previous = key;
    if (key != slot) external = true;
  }
  if (iter->status()) return iter->status();
  if (slot != slots) return IndexError_Mismatch;
  // Legacy generic holders expose tombstone postings in both count and
  // iteration.
  if (live != provider->count())
    return slots == provider->count() ? 0 : IndexError_Mismatch;
  if (!external) return 0;
  if (live == slots && sorted) {
    // The ordinary sorted-key mapping is already the full slot iterator.
    // A small marker prevents legacy readers of this code from inferring gaps.
    out->in_key_order = previous < UINT32_MAX;
    return 0;
  }
  out->rows.reserve(live);
  iter = provider->create_slot_iterator();
  if (!iter) return IndexError_ReadData;
  for (slot = 0; iter->is_valid(); iter->next(), ++slot) {
    const auto key = iter->key();
    if (iter->status()) return iter->status();
    if (slot >= slots) return IndexError_Mismatch;
    if (key != UINT64_MAX)
      out->rows.push_back({key, static_cast<uint32_t>(slot)});
  }
  if (iter->status()) return iter->status();
  if (slot != slots || out->rows.size() != live) return IndexError_Mismatch;
  holder = std::make_shared<PhysicalSlotOrdinalHolder>(std::move(provider));
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

// Map both document IDs and external keys after the builder reorders postings.
inline int BuildPhysicalVectorSlots(const uint64_t *keys, size_t count,
                                    size_t slots,
                                    const ExternalVectorSlots &external,
                                    std::vector<uint32_t> *out,
                                    uint64_t *restored) try {
  out->assign(slots, UINT32_MAX);
  for (size_t id = 0; id < count; ++id) {
    uint64_t slot = keys[id];
    if (!external.rows.empty()) {
      if (slot >= external.rows.size()) return IndexError_Mismatch;
      const auto &row = external.rows[slot];
      restored[id] = row.key;
      slot = row.slot;
    }
    if (slot >= slots || (*out)[slot] != UINT32_MAX)
      return IndexError_InvalidArgument;
    (*out)[slot] = static_cast<uint32_t>(id);
  }
  return 0;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

inline int LoadPhysicalVectorSlots(IndexStorage &storage, size_t count,
                                   IndexStorage::Segment::Pointer *out) try {
  out->reset();
  if (!storage.has(kPhysicalVectorSlots)) return 0;
  *out = storage.get(kPhysicalVectorSlots);
  if (!*out) return IndexError_ReadData;
  const auto &segment = **out;
  if (segment.data_size() == sizeof(kSlotsInKeyOrder)) {
    uint8_t marker;
    if (segment.fetch(0, &marker, sizeof(marker)) != sizeof(marker))
      return segment.read_error();
    return marker == kSlotsInKeyOrder ? 0 : IndexError_InvalidFormat;
  }
  const size_t slots = segment.data_size() / sizeof(uint32_t);
  if (slots < count || slots > UINT32_MAX ||
      segment.data_size() % sizeof(uint32_t))
    return IndexError_InvalidFormat;
  // Each posting must occur exactly once in the physical layout.
  ailego::BudgetedVector<bool> seen(count);
  size_t live = 0;
  std::array<uint32_t, 4096> ids;
  for (size_t begin = 0; begin < slots;) {
    const size_t n = std::min(slots - begin, ids.size());
    const size_t bytes = n * sizeof(uint32_t);
    if (segment.fetch(begin * sizeof(uint32_t), ids.data(), bytes) != bytes)
      return segment.read_error();
    for (size_t i = 0; i < n; ++i) {
      const auto id = ids[i];
      if (id == UINT32_MAX) continue;
      if (id >= count || seen[id]) return IndexError_InvalidFormat;
      seen[id] = true;
      ++live;
    }
    begin += n;
  }
  return live == count ? 0 : IndexError_InvalidFormat;
} catch (const std::bad_alloc &) {
  return IndexError_NoMemory;
}

inline int ReadPhysicalVectorSlot(const IndexStorage::Segment &segment,
                                  size_t slot, uint32_t *id) {
  return segment.fetch(slot * sizeof(*id), id, sizeof(*id)) == sizeof(*id)
             ? 0
             : segment.read_error();
}

}  // namespace zvec::core
