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
#include "algorithm/quantized_graph/quantized_graph_visit_set.h"
#include <array>
#include <limits>
#include <random>
#include <unordered_set>
#include <gtest/gtest.h>

namespace zvec::core {
TEST(QuantizedGraphVisitSet,
     BatchesMatchMembershipThroughCollisionsAndOverflow) {
  std::mt19937 random(917);
  QuantizedGraphVisitSet visited;
  for (size_t expected : {1, 16, 128}) {
    visited.reset(expected);
    std::unordered_set<uint32_t> reference;
    for (uint32_t iteration = 0; iteration < 400; ++iteration) {
      const uint32_t key = iteration % 2 ? random() : iteration * 65536;
      if (key != UINT32_MAX) reference.insert(key);
      visited.set_visited(key);
      std::array<uint32_t, 32> ids;
      std::array<float, 32> distances;
      for (size_t lane = 0; lane < ids.size(); ++lane) {
        ids[lane] = lane % 3 ? random() : key;
        distances[lane] = float(int(lane) - 16);
      }
      ids[0] = UINT32_MAX;
      distances[1] = std::numeric_limits<float>::infinity();
      distances[2] = -std::numeric_limits<float>::infinity();
      distances[3] = std::numeric_limits<float>::quiet_NaN();
      uint32_t mask = 0;
      for (size_t count = 0; count <= ids.size(); ++count) {
        ASSERT_EQ(mask,
                  visited.unvisited_batch(ids.data(), distances.data(), count))
            << expected << ":" << iteration << ":" << count;
        if (count < ids.size() && ids[count] != UINT32_MAX &&
            std::isfinite(distances[count]) && !reference.count(ids[count]))
          mask |= uint32_t{1} << count;
      }
      ASSERT_TRUE(visited.visited(key));
    }
    visited.reset(expected);
    for (uint32_t id : reference) ASSERT_FALSE(visited.visited(id));
  }
}

TEST(QuantizedGraphVisitSet, DenseAndHashResetsMatchReference) {
  QuantizedGraphVisitSet visited;
  std::mt19937 random(20261105);
  for (size_t expected : {1, 16, 128}) {
    for (size_t domain : {0, 31, 32, 33, 1024, 4096}) {
      visited.reset(expected, domain);
      std::unordered_set<uint32_t> reference;
      for (uint32_t iteration = 0; iteration < 400; ++iteration) {
        uint32_t key = iteration % 3 == 0 ? random() : iteration * 65536;
        if (domain && iteration % 3 == 1) key = random() % domain;
        if (iteration % 13 == 0) key = UINT32_MAX;
        if (key != UINT32_MAX) reference.insert(key);
        visited.set_visited(key);
        visited.set_visited(key);
        std::array<uint32_t, 32> ids;
        std::array<float, 32> distances;
        for (size_t lane = 0; lane < ids.size(); ++lane) {
          ids[lane] = lane % 3 ? random() : key;
          if (domain && lane % 3 == 1) ids[lane] %= domain;
          distances[lane] = float(int(lane) - 16);
        }
        ids[0] = UINT32_MAX;
        distances[1] = std::numeric_limits<float>::infinity();
        distances[2] = -std::numeric_limits<float>::infinity();
        distances[3] = std::numeric_limits<float>::quiet_NaN();
        uint32_t mask = 0;
        for (size_t count = 0; count <= ids.size(); ++count) {
          ASSERT_EQ(mask, visited.unvisited_batch(ids.data(), distances.data(),
                                                  count))
              << expected << ":" << domain << ":" << iteration << ":" << count;
          const uint32_t eligible = random();
          ASSERT_EQ(mask & eligible,
                    visited.unvisited_batch(ids.data(), distances.data(), count,
                                            eligible));
          if (count < ids.size() && ids[count] != UINT32_MAX &&
              std::isfinite(distances[count]) && !reference.count(ids[count]))
            mask |= uint32_t{1} << count;
        }
        ASSERT_TRUE(visited.visited(key));
        for (uint32_t id : reference) ASSERT_TRUE(visited.visited(id));
      }
      visited.reset(expected, domain);
      for (uint32_t id : reference) ASSERT_FALSE(visited.visited(id));
      ASSERT_TRUE(visited.visited(UINT32_MAX));
    }
  }
}
}  // namespace zvec::core
