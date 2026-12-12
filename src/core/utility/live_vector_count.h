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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <zvec/core/framework/index_storage.h>

namespace zvec::core {

// Entity clones share key writes, but may expose different slot bounds.
class LiveVectorCount {
 public:
  template <typename Entity>
  size_t get(const Entity &entity) const {
    return sum(entity, [](size_t, size_t *count) {
      ++*count;
      return true;
    });
  }

  template <typename Entity, typename Read>
  size_t sparse_elements(const Entity &entity, Read read) const {
    return sum(entity, [&](uint32_t id, size_t *count) {
      IndexStorage::MemoryBlock block;
      if (read(id, block) != 0 || !block.data()) return false;
      uint32_t nnz;
      std::memcpy(&nnz, block.data(), sizeof(nnz));
      *count += nnz;
      return true;
    });
  }

  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    revision_ = UINT64_MAX;
  }

 private:
  template <typename Entity, typename Add>
  size_t sum(const Entity &entity, Add add) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t revision = entity.key_revision();
    const size_t slots = entity.slot_count();
    if (revision_ != revision || slots_ != slots) {
      size_t count = 0;
      for (size_t id = 0; id < slots; ++id) {
        uint64_t key;
        if (entity.read_key(id, &key) != 0) return 0;
        if (key != UINT64_MAX && !add(id, &count)) return 0;
      }
      count_ = count;
      slots_ = slots;
      revision_ = revision;
    }
    return count_;
  }

  mutable std::mutex mutex_;
  mutable uint64_t revision_{UINT64_MAX};
  mutable size_t slots_{0};
  mutable size_t count_{0};
};

}  // namespace zvec::core
