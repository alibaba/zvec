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
#include <vector>

namespace zvec::turbo {

struct QuantizedGraphRouterQuery {
  std::vector<int8_t> codes;
  float scale = 0;
  int32_t code_sum = 0;
};

struct QuantizedGraphRouterCenters {
  static constexpr size_t kWidth = 16;
  std::vector<uint8_t> codes;
  float scale[kWidth]{}, offset[kWidth]{}, mean_dot[kWidth]{};
};

struct QuantizedGraphRouterKernels {
  using Score = void (*)(const QuantizedGraphRouterCenters &,
                         const QuantizedGraphRouterQuery &, size_t stride,
                         size_t count, float factor, bool cosine,
                         float *scores);
  using Prepare = bool (*)(const float *, const float *, size_t projected,
                           size_t stride, QuantizedGraphRouterQuery &);

  Score score;
  Prepare prepare;
};

const QuantizedGraphRouterKernels *quantized_graph_router_kernels(
    size_t stride);

}  // namespace zvec::turbo
