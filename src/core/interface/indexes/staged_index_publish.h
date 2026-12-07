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
int &staged_replace_failures();
}  // namespace testing

// Publish an index dump to target_path:
// - If the resolved target (after following symlinks) does not exist, writes
//   directly to the resolved target via FileDumper and removes only the newly
//   created file (verified by file identity) if dumping fails, preserving any
//   caller-owned symlink.
// - If the resolved target already exists and dump() no longer reads an
//   external paged input or borrowed merge source, writes directly via
//   FileDumper::create(target_path), preserving baseline behavior.
// - If the resolved target already exists and dump() still reads an external
//   source (such as BufferedInput or a borrowed merge source), publishes only
//   via atomic replacement from a same-directory 0700 private staging
//   directory (with the staged file pre-created at 0600 before any index bytes
//   are written):
//     * Single-link writable regular file (following symlinks so the symlink
//       itself is preserved): writes the full dump to the sibling staged file,
//       re-verifies the target identity and single-link status, restores target
//       ownership (UID/GID), permissions, POSIX extended attributes, and macOS
//       extended ACLs (Windows uses ReplaceFileW), and atomically replaces the
//       resolved target. Allocation failures return IndexError_NoMemory without
//       modifying the existing target.
//     * Hard-linked target (link_count > 1): returns IndexError_Unsupported
//       without modifying the target or any hard-link alias.
//     * Unwritable or non-cleanable parent directory, path-length overflow,
//       non-writable/non-regular target, or replace failure: returns
//       IndexError_CreateFile without truncating or modifying the existing
//       target (no TMPDIR fallback and no in-place truncate-and-copy).
int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents);

}  // namespace zvec::core_interface
