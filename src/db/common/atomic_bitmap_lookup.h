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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <new>
#include <optional>

namespace zvec {

// A bounded point lookup for append-only global IDs. The owning bitmap
// serializes writers. Readers never acquire its mutex on a cache hit.
// Pages are allocated on demand and remain valid until the owner is destroyed.
class AtomicBitmapLookup {
 public:
  // Up to 8 MiB of words. Each covers 32 IDs and the high 32 bits name
  // the lap through the window. A single atomic load observes both together.
  static constexpr uint64_t kWindow = uint64_t{1} << 25;
  static constexpr uint64_t kPageIds = uint64_t{1} << 16;
  static constexpr uint64_t kLimit = kWindow << 32;

  explicit AtomicBitmapLookup(uint64_t maximum = 0)
      : first_(maximum < kWindow ? 0 : maximum - kWindow + 1) {}

  ~AtomicBitmapLookup() {
    for (auto &page : pages_) delete page.load(std::memory_order_relaxed);
  }

  uint64_t first() const {
    return first_;
  }

  std::optional<bool> contains(uint64_t id) const {
    if (id >= kLimit || id < first_) {
      return std::nullopt;
    }
    const auto *page = pages_[slot(id)].load(std::memory_order_acquire);
    if (!page) return false;
    const auto word = page->words[index(id)].load(std::memory_order_acquire);
    const auto tag = word >> 32;
    // Only the newest lap of a word is cached. Earlier laps must consult
    // Roaring, later laps have never received a deletion in this word.
    if (tag > id / kWindow) return std::nullopt;
    return tag == id / kWindow && (word & mask(id));
  }

  // False requires the owner to disable this lookup before releasing its lock.
  bool add(uint64_t id) {
    if (id >= kLimit || id < first_) return true;
    auto &entry = pages_[slot(id)];
    auto *page = entry.load(std::memory_order_relaxed);
    if (!page) {
      page = new (std::nothrow) Page{};
      if (!page) return false;
      entry.store(page, std::memory_order_release);
    }
    auto &word = page->words[index(id)];
    const auto old = word.load(std::memory_order_relaxed);
    const auto tag = id / kWindow;
    // Never retag a word backwards. That would lose previous bits from
    // an evicted lap when an out-of-order delete arrives.
    if ((old >> 32) > tag) return true;
    const auto value = (old >> 32) == tag ? old : tag << 32;
    word.store(value | mask(id), std::memory_order_release);
    return true;
  }

 private:
  struct Page {
    std::array<std::atomic<uint64_t>, kPageIds / 32> words{};
  };

  static size_t slot(uint64_t id) {
    return (id % kWindow) / kPageIds;
  }
  static size_t index(uint64_t id) {
    return (id % kPageIds) / 32;
  }
  static uint64_t mask(uint64_t id) {
    return uint64_t{1} << (id % 32);
  }

  const uint64_t first_;
  std::array<std::atomic<Page *>, kWindow / kPageIds> pages_{};
};

}  // namespace zvec
