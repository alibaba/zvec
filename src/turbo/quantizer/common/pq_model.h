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
#include <vector>
#include "pq_quantizer/pq_opq.h"

namespace zvec::turbo {

// Pointers in the cache point into centroids. Move the two together and
// never copy the pointers into a different codebook.
struct PqModel {
  PqModel() = default;
  PqModel(PqModel &&) = default;
  PqModel &operator=(PqModel &&) = default;

  // Consecutive [kNumCentroids][chunk_dim(m)] blocks of fp32 or fp16.
  std::vector<uint8_t> centroids;
  std::vector<float> centroid;  // Optional global mean.
  PqOpq opq;
  std::vector<std::vector<const void *>> centroid_ptrs_cache;
  std::vector<float> sub_centroid_norms;
  std::shared_ptr<const std::vector<float>>
      dist_table;  // Only populated for SDC; shared with sym_distance handles.
};

}  // namespace zvec::turbo
