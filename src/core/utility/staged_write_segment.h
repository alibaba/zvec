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
#include <functional>
#include <zvec/core/framework/index_storage.h>

namespace zvec {
namespace core {

// Internal capability for segments that support synchronous staged batch
// writes without altering the public IndexStorage::Segment ABI/vtable.
class StagedWriteSegment {
 public:
  virtual ~StagedWriteSegment() = default;

  // Invokes on_prepared only after all destination pages are pinned and
  // immediately before modifying bytes.
  virtual bool write_batch_staged(const IndexStorage::SegmentData *writes,
                                  size_t count,
                                  const std::function<void()> &on_prepared) = 0;
};

inline bool WriteSegmentBatchStaged(IndexStorage::Segment *segment,
                                    const IndexStorage::SegmentData *writes,
                                    size_t count,
                                    const std::function<void()> &on_prepared) {
  if (!segment) return false;
  if (auto *staged = dynamic_cast<StagedWriteSegment *>(segment)) {
    return staged->write_batch_staged(writes, count, on_prepared);
  }
  if (on_prepared) on_prepared();
  return segment->write_batch(writes, count);
}

}  // namespace core
}  // namespace zvec
