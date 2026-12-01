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

#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sparsehash/dense_hash_map>
#include <zvec/core/framework/index_error.h>

namespace zvec::core {

// Optional external-key lookup. Copies share the map with entity clones.
// Identity addressing and node existence are handled by the entity, so an
// identity index allocates no hash table and never performs a hash lookup.
class NodeKeyMap {
 public:
  void set_enabled(bool enabled) {
    enabled_ = enabled;
    if (enabled && !state_) state_ = std::make_shared<State>();
  }

  bool enabled() const {
    return enabled_;
  }

  uint64_t key_for_slot(uint32_t slot, uint64_t stored_key) const {
    return enabled_ || stored_key == UINT64_MAX ? stored_key : slot;
  }

  uint32_t find(uint64_t key) const {
    if (!enabled_ || !state_ || key == UINT64_MAX) return UINT32_MAX;
    std::shared_lock lock(state_->mutex);
    auto it = state_->nodes.find(key);
    return it == state_->nodes.end() ? UINT32_MAX : it->second;
  }

  template <typename Entity>
  int lookup(const Entity &entity, uint64_t key, uint32_t *id) const {
    *id = UINT32_MAX;
    if (key == UINT64_MAX) return 0;
    const uint64_t slot = enabled_ ? find(key) : key;
    if (slot >= entity.doc_cnt()) return 0;
    uint64_t stored_key;
    const int ret = entity.read_key(static_cast<uint32_t>(slot), &stored_key);
    if (ret == 0 && stored_key == key) *id = static_cast<uint32_t>(slot);
    return ret;
  }

  void insert(uint64_t key, uint32_t id) {
    if (!enabled_ || key == UINT64_MAX) return;
    if (!state_) state_ = std::make_shared<State>();
    std::unique_lock lock(state_->mutex);
    state_->nodes[key] = id;
  }

  // A positional write cannot reassign another slot's key or another key's
  // slot.
  template <typename Entity>
  int check_slot_write(const Entity &entity, uint32_t id,
                       bool require_new) const {
    if (!enabled_ && !require_new) return 0;
    if (enabled_) {
      const uint32_t owner = find(id);
      if (owner != UINT32_MAX && owner != id) return IndexError_Duplicate;
    }
    if (id >= entity.doc_cnt()) return 0;
    uint64_t key;
    int ret = entity.read_key(id, &key);
    if (ret != 0) return ret;
    if (key != UINT64_MAX && (require_new || key != id))
      return IndexError_Duplicate;
    return 0;
  }

  // Rebuild the optional lookup and verify entryless graphs in one slot scan.
  template <typename Entity>
  int restore(const Entity &entity, bool require_empty) {
    if (!enabled_ && !require_empty) return 0;
    clear();
    for (uint32_t id = 0; id < entity.doc_cnt(); ++id) {
      uint64_t key;
      const int ret = entity.read_key(id, &key);
      if (ret != 0) return ret;
      if (key == UINT64_MAX) continue;
      if (require_empty) return IndexError_InvalidFormat;
      insert(key, id);
    }
    return 0;
  }

  void clear() {
    if (!state_) return;
    std::unique_lock lock(state_->mutex);
    state_->nodes.clear();
  }

 private:
  struct State {
    State() {
      nodes.set_empty_key(UINT64_MAX);
    }
    mutable std::shared_mutex mutex;
    google::dense_hash_map<uint64_t, uint32_t> nodes;
  };
  bool enabled_{true};
  std::shared_ptr<State> state_;
};

}  // namespace zvec::core
