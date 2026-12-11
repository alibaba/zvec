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

#include "validation.h"
#include <arrow/util/align_util.h>

namespace zvec::row_interpreter::internal {
namespace {
arrow::Status CheckCpu(const arrow::ArrayData &data, unsigned depth) {
  if (!data.type) return arrow::Status::Invalid("Missing Arrow array type");
  if (depth > 128)
    return arrow::Status::CapacityError("Arrow array nesting exceeds 128");
  for (const auto &buffer : data.buffers) {
    if (buffer && !buffer->is_cpu()) {
      return arrow::Status::NotImplemented(
          "The row interpreter requires CPU-accessible buffers");
    }
    if (buffer && (buffer->size() < 0 || (buffer->size() && !buffer->data()))) {
      return arrow::Status::Invalid("Invalid CPU buffer");
    }
  }
  for (const auto &child : data.child_data) {
    if (!child) return arrow::Status::Invalid("Missing Arrow array child");
    ARROW_RETURN_NOT_OK(CheckCpu(*child, depth + 1));
  }
  if (data.dictionary) return CheckCpu(*data.dictionary, depth + 1);
  return arrow::Status::OK();
}
}  // namespace

arrow::Status CheckReadable(const arrow::ArrayData &data) {
  ARROW_RETURN_NOT_OK(CheckCpu(data, 0));
  if (!arrow::util::CheckAlignment(data, arrow::util::kValueAlignment)) {
    return arrow::Status::Invalid("Arrow buffer lacks natural value alignment");
  }
  return arrow::Status::OK();
}
}  // namespace zvec::row_interpreter::internal
