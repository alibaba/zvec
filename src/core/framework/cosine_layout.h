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

#include <zvec/core/framework/index_meta.h>

namespace zvec::core {

// Legacy Cosine counts the trailing float in dimension(). Turbo records the
// same bytes separately. A zero result denotes an invalid or empty layout.
inline size_t CosineCoordinateCount(const IndexMeta &meta) {
  const auto type = meta.data_type();
  if (meta.metric_name() != "Cosine" ||
      (type != IndexMeta::DT_FP32 && type != IndexMeta::DT_FP16) ||
      meta.unit_size() != IndexMeta::UnitSizeof(type)) {
    return 0;
  }
  if (meta.extra_meta_size() == sizeof(float)) return meta.dimension();
  if (meta.extra_meta_size() != 0) return 0;
  const size_t tail = sizeof(float) / meta.unit_size();
  return meta.dimension() > tail ? meta.dimension() - tail : 0;
}

}  // namespace zvec::core
