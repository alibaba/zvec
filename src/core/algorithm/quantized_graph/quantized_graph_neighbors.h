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
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <utility>
#include <vector>
#include <zvec/core/framework/index_error.h>

namespace zvec::core {

template <class Graph>
int SelectQuantizedGraphNeighbors(const Graph &entity, uint32_t id,
                                  const float *center_ptr, size_t dimension,
                                  size_t max_neighbors,
                                  std::vector<uint32_t> &neighbors_out,
                                  std::vector<float> &selection_cache) {
  using NodeId = uint32_t;
  constexpr NodeId kInvalidNodeId = UINT32_MAX;

  neighbors_out.clear();
  const auto &neighbors = entity.neighbors(id);
  neighbors_out.reserve(neighbors.size());
  for (uint32_t i = 0; i < neighbors.size(); ++i) {
    if (entity.valid(neighbors[i])) {
      neighbors_out.push_back(neighbors[i]);
    }
  }

  const size_t original_neighbor_count = neighbors_out.size();

  if (neighbors_out.size() < max_neighbors) {
    const size_t original = neighbors_out.size();
    std::array<NodeId, 512> seen;
    seen.fill(kInvalidNodeId);

    const auto mark_seen = [&](NodeId node) {
      const size_t mask = seen.size() - 1;
      size_t slot = (uint64_t(node) * 2654435761U) & mask;
      while (seen[slot] != kInvalidNodeId && seen[slot] != node)
        slot = (slot + 1) & mask;
      if (seen[slot] == node) return false;

      seen[slot] = node;
      return true;
    };

    for (NodeId node : neighbors_out) mark_seen(node);

    const size_t seeds = std::min(original, size_t{8});
    for (size_t j = 0; j < seeds && neighbors_out.size() < 256; ++j) {
      const NodeId seed = neighbors_out[j * original / seeds];
      const auto children = entity.neighbors(seed);
      const size_t samples = std::min(size_t(children.size()), size_t{16});
      for (size_t k = 0; k < samples && neighbors_out.size() < 256; ++k) {
        const NodeId node = children[k * children.size() / samples];
        if (node != id && entity.valid(node) && mark_seen(node))
          neighbors_out.push_back(node);
      }
    }
  }

  const size_t kMaxBlockNeighbors = max_neighbors;
  if (neighbors_out.size() > kMaxBlockNeighbors) {
    const size_t cnt = neighbors_out.size();
    const auto *center = center_ptr;
    selection_cache.assign(cnt * dimension, 0.0f);
    std::vector<float> dists(cnt);
    for (size_t i = 0; i < cnt; ++i) {
      typename Graph::Vector raw;
      const int ret = entity.get_vector(neighbors_out[i], raw);
      if (ret != 0) {
        return ret;
      }

      if (raw.data() == nullptr) {
        return IndexError_Mismatch;
      }

      const auto *v = static_cast<const float *>(raw.data());
      std::copy(v, v + dimension, selection_cache.begin() + i * dimension);
      float d = 0.0f;
      for (size_t k = 0; k < dimension; ++k) {
        const float diff = v[k] - center[k];
        d += diff * diff;
      }

      dists[i] = d;
    }

    std::vector<uint32_t> order(cnt);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](uint32_t a, uint32_t b) { return dists[a] < dists[b]; });
    const float *cache = selection_cache.data();
    auto sq_dist = [&](uint32_t a, uint32_t b) {
      const float *x = cache + a * dimension;
      const float *y = cache + b * dimension;
      float d = 0.0f;
      for (size_t k = 0; k < dimension; ++k) {
        const float diff = x[k] - y[k];
        d += diff * diff;
      }

      return d;
    };

    std::vector<uint32_t> selected;
    selected.reserve(kMaxBlockNeighbors);
    if (original_neighbor_count < kMaxBlockNeighbors)
      for (uint32_t i = 0; i < original_neighbor_count; ++i)
        selected.push_back(i);

    for (uint32_t idx : order) {
      if (selected.size() == kMaxBlockNeighbors) break;
      if (original_neighbor_count < kMaxBlockNeighbors &&
          idx < original_neighbor_count)
        continue;

      bool diverse = true;
      for (uint32_t s : selected) {
        if (sq_dist(idx, s) < dists[idx]) {
          diverse = false;
          break;
        }
      }

      if (diverse) selected.push_back(idx);
    }

    if (selected.size() < kMaxBlockNeighbors) {
      std::vector<char> taken(cnt, 0);
      for (uint32_t idx : selected) taken[idx] = 1;
      for (uint32_t idx : order) {
        if (selected.size() == kMaxBlockNeighbors) break;
        if (!taken[idx]) selected.push_back(idx);
      }
    }

    std::vector<NodeId> pruned;
    pruned.reserve(kMaxBlockNeighbors);
    for (uint32_t idx : selected) pruned.push_back(neighbors_out[idx]);
    neighbors_out = std::move(pruned);
  }

  return 0;
}

}  // namespace zvec::core
