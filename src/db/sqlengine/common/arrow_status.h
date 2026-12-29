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

#include <arrow/status.h>
#include <zvec/db/status.h>

namespace zvec::sqlengine {

// Maps Arrow errors to zvec Status, preserving OutOfMemory as
// StatusCode::RESOURCE_EXHAUSTED.
inline Status status_from_arrow(const arrow::Status &status,
                                const char *prefix) {
  if (status.IsOutOfMemory()) {
    return Status(StatusCode::RESOURCE_EXHAUSTED, status.message());
  }
  return Status::InternalError(prefix, status.ToString());
}

}  // namespace zvec::sqlengine
