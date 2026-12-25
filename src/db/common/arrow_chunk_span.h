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
#include <optional>
#include <arrow/array/data.h>
#include <arrow/buffer.h>
#include <arrow/type_traits.h>

namespace zvec {

struct ArrowChunkLocation {
  int chunk_index;  // Index into spans() and arrays(); empty chunks skipped.
  int64_t offset;   // Row within that chunk, before Arrow's array offset.
};

// Non-owning CPU buffers for one non-empty, validated flat Arrow chunk.
// The raw buffers retain Arrow's slice offset, including for bitmaps.
struct ArrowChunkSpan {
  const uint8_t *validity;
  const uint8_t *values;
  const uint8_t *offsets;  // Binary layouts only.
  int64_t offset;
  // First logical fixed-width value or binary offset. Unused for bitmaps.
  const uint8_t *row_data;

  // byte_width is the fixed-width value size in bytes, or zero for bitmaps
  // and binary layouts. The caller owns the array and validates its layout.
  static std::optional<ArrowChunkSpan> Make(const arrow::ArrayData &array,
                                            int byte_width) {
    if (array.buffers.size() < 2) return std::nullopt;
    const auto cpu_data = [](const std::shared_ptr<arrow::Buffer> &buffer) {
      return buffer && buffer->is_cpu() ? buffer->data() : nullptr;
    };
    ArrowChunkSpan span{cpu_data(array.buffers[0]), nullptr, nullptr,
                        array.offset, nullptr};
    if (array.buffers[0] && !span.validity) return std::nullopt;

    const auto *first = cpu_data(array.buffers[1]);
    if (!first) return std::nullopt;
    const auto id = array.type->id();
    if (arrow::is_binary_like(id) || arrow::is_large_binary_like(id)) {
      if (array.buffers.size() < 3) return std::nullopt;
      const auto &bytes = array.buffers[2];
      // An all-empty binary chunk may have no payload buffer.
      static constexpr uint8_t empty_value = 0;
      span.values =
          !bytes || bytes->size() == 0 ? &empty_value : cpu_data(bytes);
      if (!span.values) return std::nullopt;
      span.offsets = first;
      const int width =
          arrow::is_large_binary_like(id) ? sizeof(int64_t) : sizeof(int32_t);
      span.row_data = first + array.offset * width;
    } else {
      span.values = first;
      if (byte_width > 0) span.row_data = first + array.offset * byte_width;
    }
    return span;
  }
};

}  // namespace zvec
