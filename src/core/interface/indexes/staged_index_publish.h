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

namespace testing {
int &builder_reset_skip();
int &builder_reset_failures();
int &post_publish_open_failures();
}  // namespace testing

// Publish an index dump to target_path:
// - If the resolved target (after following symlinks) does not exist, or if
//   dump() no longer reads an external paged input / borrowed merge source,
//   writes directly via FileDumper::create(target_path), preserving baseline
//   symlink, permission, and read-only-parent behavior.
// - If the resolved target already exists and dump() still reads an external
//   source, stages the dump inside a 0700 private directory (with the staged
//   file pre-created at 0600 before any index bytes are written):
//     * Writable parent directory: verifies target writability, restores
//       existing permissions, and atomically replaces the resolved target
//       (keeping symlinks intact).
//     * Unwritable parent directory: stages under the system temp directory so
//       all external reads complete before overwriting the target in place.
//     * Both parent and temp directories unavailable: returns CreateFile
//       without truncating or modifying the existing target file.
int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents);

}  // namespace zvec::core_interface
