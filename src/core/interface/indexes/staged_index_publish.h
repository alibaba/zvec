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

#include <functional>
#include <string>
#include <zvec/core/framework/index_dumper.h>

namespace zvec::core_interface {

// Stage an index dump to a temporary file before replacing target_path.
// - Follows symlinks so the symlink itself is preserved and its target file is
//   updated.
// - Writable parent directory: writes and closes a sibling staging file,
//   preserves existing regular file permissions, and atomically renames over
//   the resolved target. Any failure before rename leaves the target untouched.
// - Read-only parent directory with an existing writable regular target:
//   stages the complete dump in the system temp directory so all paged input
//   reads finish before overwriting the target in place; if no writable temp
//   directory is available, falls back to direct writing for compatibility.
int PublishDumpedIndex(
    const std::string &target_path,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents);

}  // namespace zvec::core_interface
