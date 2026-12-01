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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace zvec::turbo {

struct QuantizedGraphCenterQuery {
  std::vector<int16_t> codes;
  float scale = 0, error = 0, residual_norm = 0, coded_norm = 0;
  int32_t code_sum = 0;
  double mean_dot = 0, norm = 0;
};

inline float quantized_graph_upper_norm(double squared) {
  return std::nextafter(float(std::sqrt(squared) + 1e-12),
                        std::numeric_limits<float>::infinity());
}

bool quantized_graph_quantize_center_query(const float *q, const float *mean,
                                           size_t n,
                                           QuantizedGraphCenterQuery &out);

}  // namespace zvec::turbo
