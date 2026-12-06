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
#include <cmath>
#include <limits>

namespace zvec::core {

// Graph search minimizes distance. Keep a NaN entry traversable, but rank it
// last so it cannot poison the heap order or prevent a finite improvement.
// Once full, the existing strict distance < worst test rejects NaN directly.
template <typename T>
inline T canonical_graph_distance(T distance) {
  return std::isnan(distance) ? std::numeric_limits<T>::infinity() : distance;
}

// A traversal-only node must not create a group or consume its quota.
inline bool is_graph_hit(float distance) {
  return distance < std::numeric_limits<float>::infinity();
}

// Even an unbounded query must not export +infinity as a match. Clamp once
// per result set so the sorted export loop still needs just one comparison.
inline float graph_result_threshold(float threshold) {
  return (std::min)(std::numeric_limits<float>::max(), threshold);
}

}  // namespace zvec::core
