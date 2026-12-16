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
#include <cstring>
#include <vector>
#include <zvec/core/framework/index_meta.h>

namespace zvec::core {

inline bool IsFloatingPointCosine(const IndexMeta &meta) {
  return meta.metric_name() == "Cosine" &&
         (meta.data_type() == IndexMeta::DT_FP32 ||
          meta.data_type() == IndexMeta::DT_FP16);
}

// Legacy Cosine counts the trailing float in dimension(). Turbo records the
// same bytes separately. A zero result denotes an invalid or empty layout.
inline size_t CosineCoordinateCount(const IndexMeta &meta) {
  const auto type = meta.data_type();
  if (!IsFloatingPointCosine(meta) ||
      meta.unit_size() != IndexMeta::UnitSizeof(type)) {
    return 0;
  }
  if (meta.extra_meta_size() == sizeof(float)) return meta.dimension();
  if (meta.extra_meta_size() != 0) return 0;
  const size_t tail = sizeof(float) / meta.unit_size();
  return meta.dimension() > tail ? meta.dimension() - tail : 0;
}

// Normalize before rounding to the storage type. Leave the previous record
// intact if the accumulated vectors do not define a finite direction.
template <typename T>
inline bool WriteCosineCoordinates(const std::vector<double> &sums, char *dst) {
  double squared_norm = 0;
  for (double value : sums) {
    squared_norm += value * value;
  }
  if (squared_norm == 0 || !std::isfinite(squared_norm)) return false;

  const double scale = 1.0 / std::sqrt(squared_norm);
  for (double value : sums) {
    const T coordinate = static_cast<float>(value * scale);
    std::memcpy(dst, &coordinate, sizeof(T));
    dst += sizeof(T);
  }
  return true;
}

template <typename T>
inline void WriteCosineDirection(const std::vector<double> &sums, char *dst) {
  if (!WriteCosineCoordinates<T>(sums, dst)) return;
  // The trailing float can be unaligned for odd FP16 dimensions.
  constexpr float unit = 1.f;
  std::memcpy(dst + sums.size() * sizeof(T), &unit, sizeof(unit));
}

}  // namespace zvec::core
