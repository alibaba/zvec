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
#include <zvec/ailego/utility/float_helper.h>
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

// A routing record contains a unit direction and a trailing float, which can
// be unaligned for FP16. Keep the previous direction if there is no new one.
template <typename T, typename Input>
inline bool WriteCosineDirection(const Input *src, size_t dim, T *dst) {
  double squared_norm = 0;
  for (size_t i = 0; i < dim; ++i) {
    const double value = static_cast<double>(src[i]);
    squared_norm += value * value;
  }
  if (!std::isfinite(squared_norm)) return false;
  if (squared_norm == 0) return true;
  const double scale = 1.0 / std::sqrt(squared_norm);
  for (size_t i = 0; i < dim; ++i) {
    dst[i] = static_cast<float>(static_cast<double>(src[i]) * scale);
  }
  constexpr float unit = 1.f;
  std::memcpy(static_cast<void *>(dst + dim), &unit, sizeof(unit));
  return true;
}

inline void NormalizeCosineDirection(IndexMeta::DataType type, size_t dim,
                                     void *record) {
  if (type == IndexMeta::DT_FP32) {
    auto *v = static_cast<float *>(record);
    WriteCosineDirection(v, dim, v);
  } else {
    auto *v = static_cast<ailego::Float16 *>(record);
    WriteCosineDirection(v, dim, v);
  }
}

}  // namespace zvec::core
