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

namespace zvec {
namespace core {

// Internal capability for file-backed dumpers; does not change the public
// IndexDumper ABI. Allows closing the file handle on error or exception
// without invoking IndexPacker::finish() (which allocates).
class AbortableFileDumper {
 public:
  virtual ~AbortableFileDumper() = default;

  // Close the file handle and reset packer state without packing or allocating
  // memory. Safe during stack unwinding under sustained OOM.
  virtual void abort() noexcept = 0;
};

}  // namespace core
}  // namespace zvec
