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
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <utility>
#include <vector>
#include <turbo/quantized_graph/quantized_graph_kernels.h>
#include "quantized_graph_router_format.h"

namespace zvec::core {

class QuantizedGraphIntegerRouter {
 public:
  static constexpr uint32_t kTransform = 0x53514701;
  static constexpr size_t kWidth = turbo::QuantizedGraphRouterCenters::kWidth,
                          kMaxBeam = 4;
  static constexpr int32_t kInvalid = INT32_MIN;

  using Query = turbo::QuantizedGraphRouterQuery;

  struct alignas(64) Group {
    turbo::QuantizedGraphRouterCenters centers;
    int32_t target[kWidth]{};
    uint32_t count = 0;
  };

  void clear() {
    groups_.clear();
  }

  bool empty() const {
    return groups_.empty();
  }

  bool cosine() const {
    return format_.metric == 0;
  }

  template <class Graph, class Codec>
  bool load_data(std::string_view data, std::vector<float> &mean,
                 const Graph &entity, size_t docs, const Codec &codec,
                 bool cosine) {
    clear();

    QuantizedGraphRouterReader read{data};
    QuantizedGraphRouterFormat header;
    bool ok = header.read_bytes(read) && header.docs == docs &&
              header.dimension == mean.size() &&
              header.metric == (cosine ? 0u : 1u);
    const uint64_t expected =
        read.offset +
        uint64_t(header.dimension + header.rotated) * sizeof(float) + 4 +
        uint64_t(header.groups) * (4 + 16 * 16 + uint64_t(16) * header.stride);
    ok = ok && data.size() == expected;

    const auto *kernels =
        ok ? turbo::QuantizedGraphKernels::select(header.stride) : nullptr;
    if (!kernels) return false;

    std::vector<float> stored_mean(ok ? header.dimension : 0);
    ok = ok && read(stored_mean.data(), stored_mean.size() * sizeof(float));
    for (float v : stored_mean) ok = ok && std::isfinite(v);

    std::vector<float> rotated_mean;
    if (ok) codec.transform(stored_mean.data(), rotated_mean);
    uint32_t tag = 0;
    std::vector<float> projected_mean(ok ? header.rotated : 0);
    ok = ok && rotated_mean.size() == header.rotated &&
         read(&tag, sizeof(tag)) && tag == kTransform &&
         read(projected_mean.data(), projected_mean.size() * sizeof(float)) &&
         std::memcmp(projected_mean.data(), rotated_mean.data(),
                     projected_mean.size() * sizeof(float)) == 0;
    for (float v : projected_mean) ok = ok && std::isfinite(v);

    std::vector<Group> parsed(ok ? header.groups : 0);
    std::vector<unsigned> parents(parsed.size(), 0), depth(parsed.size(), 0);
    for (size_t i = 0; ok && i < parsed.size(); ++i) {
      Group &g = parsed[i];
      g.centers.codes.resize(kWidth * header.stride);
      ok = read(&g.count, sizeof(g.count)) && g.count > 0 &&
           g.count <= kWidth && read(g.target, sizeof(g.target)) &&
           read(g.centers.scale, sizeof(g.centers.scale)) &&
           read(g.centers.offset, sizeof(g.centers.offset)) &&
           read(g.centers.mean_dot, sizeof(g.centers.mean_dot)) &&
           read(g.centers.codes.data(), g.centers.codes.size());

      for (size_t j = 0; ok && j < g.count; ++j) {
        ok = std::isfinite(g.centers.scale[j]) && g.centers.scale[j] >= 0 &&
             std::isfinite(g.centers.offset[j]) &&
             std::isfinite(g.centers.mean_dot[j]);
        const int32_t t = g.target[j];
        if (t >= 0) {
          ok = ok && size_t(t) > i && size_t(t) < parsed.size();
          if (ok) {
            ok = ++parents[t] == 1;
            depth[t] = depth[i] + 1;
            ok = ok && depth[t] < 16;
          }
        } else {
          const uint32_t id = uint32_t(-int64_t(t) - 1);
          ok = ok && t != kInvalid && id < docs && entity.valid(id);
        }
      }

      if (ok && i > 0) ok = parents[i] == 1;
    }

    ok = ok && read.offset == data.size();
    if (ok) {
      mean = std::move(stored_mean);
      kernels_ = kernels;
      format_ = header;
      projected_mean_ = std::move(projected_mean);
      groups_ = std::move(parsed);
    }

    return ok;
  }

  bool prepare_projected(const float *rotated_query, Query &q) const {
    return rotated_query && !empty() &&
           kernels_->prepare_router_query(rotated_query, projected_mean_.data(),
                                          format_.projected, format_.stride, q);
  }

  uint32_t choose(const Query &q, size_t beam) const {
    if (empty() || q.codes.size() != format_.stride) return UINT32_MAX;

    beam = std::clamp(beam, size_t{1}, kMaxBeam);
    std::array<uint32_t, kMaxBeam> current{};
    size_t count = 1;
    std::pair<float, uint32_t> best{std::numeric_limits<float>::infinity(),
                                    UINT32_MAX};

    const float factor = float(format_.rotated) / format_.projected;
    for (size_t level = 0; level < 16 && count; ++level) {
      std::array<std::pair<float, uint32_t>, kMaxBeam> next;
      next.fill({std::numeric_limits<float>::infinity(), UINT32_MAX});
      for (size_t i = 0; i < count; ++i) {
        const Group &g = groups_[current[i]];
        alignas(64) float values[16];
        kernels_->score_router(g.centers, q, format_.stride, g.count, factor,
                               cosine(), values);
        for (size_t j = 0; j < g.count; ++j) {
          if (g.target[j] < 0) {
            best = std::min(
                best,
                std::make_pair(values[j], uint32_t(-int64_t(g.target[j]) - 1)));
          } else {
            const auto candidate =
                std::make_pair(values[j], uint32_t(g.target[j]));
            if (candidate >= next[beam - 1]) continue;

            size_t pos = beam - 1;
            while (pos && candidate < next[pos - 1]) {
              next[pos] = next[pos - 1];
              --pos;
            }

            next[pos] = candidate;
          }
        }
      }

      count = 0;
      for (size_t j = 0; j < beam && next[j].second != UINT32_MAX; ++j)
        current[count++] = next[j].second;
    }

    return best.second;
  }

 private:
  std::vector<Group> groups_;
  std::vector<float> projected_mean_;
  QuantizedGraphRouterFormat format_;
  const turbo::QuantizedGraphKernels *kernels_{nullptr};
};

}  // namespace zvec::core
