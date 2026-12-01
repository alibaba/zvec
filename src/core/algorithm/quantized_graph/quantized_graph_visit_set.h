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
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_set>
#include <vector>
#include <turbo/distance/common/quantized_graph_search.h>

namespace zvec::core {

class QuantizedGraphVisitSet {
 public:
  using NodeId = uint32_t;

  void reset(size_t expect, size_t domain = 0) {
    const size_t words = domain / 32 + (domain % 32 != 0);

    constexpr size_t small_bitmap_words = (256 * 1024) / sizeof(uint32_t);
    if (words && words <= size_t{kEmpty} / 32 &&
        (words <= small_bitmap_words ||
         words / 32 + (words % 32 != 0) <= expect)) {
      if (dense_.size() != words)
        dense_.assign(words, 0);
      else
        for (uint32_t word : touched_) dense_[word] = 0;
      touched_.clear();
      overflow_.clear();
      return;
    }

    dense_.clear();
    touched_.clear();

    size_t cap = 64;
    while (cap < expect * 8) cap *= 2;
    if (table_.size() != cap)
      table_.assign(cap, kEmpty);
    else
      std::fill(table_.begin(), table_.end(), kEmpty);

    mask_ = cap - 1;
    overflow_.clear();
  }

  bool visited(NodeId id) const {
    if (!dense_.empty()) {
      if (id / 32 < dense_.size())
        return (dense_[id / 32] & (uint32_t{1} << (id % 32))) != 0;
      return id == kEmpty || overflow_.find(id) != overflow_.end();
    }

    size_t i = id & mask_;
    for (size_t n = 0; n <= mask_; ++n) {
      const NodeId v = table_[i];
      if (v == id) return true;
      if (v == kEmpty) return false;
      i = (i + 1) & mask_;
    }

    return id == kEmpty || overflow_.find(id) != overflow_.end();
  }

  template <bool Dispatched = false>
  uint32_t unvisited_batch(const NodeId *ids, const float *distances,
                           size_t count, uint32_t eligible = UINT32_MAX) const {
    return turbo::quantized_graph_unvisited_batch<Dispatched>(
        ids, distances, count, dense_.data(), dense_.size(), table_.data(),
        mask_, [this](NodeId id) { return visited(id); }, eligible);
  }

  bool set_visited(NodeId id) {
    if (id == kEmpty) return false;

    if (!dense_.empty()) {
      if (id / 32 < dense_.size()) {
        uint32_t &word = dense_[id / 32];
        const uint32_t mask = uint32_t{1} << (id % 32);
        if (word & mask) return false;
        if (word == 0) touched_.push_back(id / 32);
        word |= mask;
        return true;
      }

      return overflow_.insert(id).second;
    }

    size_t i = id & mask_;
    for (size_t n = 0; n <= mask_; ++n) {
      const NodeId v = table_[i];
      if (v == id) return false;
      if (v == kEmpty) {
        table_[i] = id;
        return true;
      }

      i = (i + 1) & mask_;
    }

    return overflow_.insert(id).second;
  }

 private:
  static constexpr NodeId kEmpty = 0xFFFFFFFFu;
  std::vector<uint32_t> dense_, touched_;
  std::vector<NodeId> table_;
  std::unordered_set<NodeId> overflow_;
  size_t mask_{0};
};

}  // namespace zvec::core
