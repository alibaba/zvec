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
int &acl_restore_failures();
int &staged_size_query_failures();
}  // namespace testing

// Publish an index dump to target_path:
// - Pre-checks target_path via the OS lookup path so excessive symlink chains
//   (ELOOP across parent directories + leaf) fail immediately before any
//   directory creation, file creation, or target modification.
// - If the resolved target (after following up to 40 symlinks) does not exist,
//   writes directly to the resolved target via FileDumper and removes only the
//   newly created file (verified by file identity) if dumping fails, preserving
//   any caller-owned symlink.
// - If the resolved target already exists and dump() no longer reads an
//   external paged input or borrowed merge source, writes directly via
//   FileDumper::create(target_path), preserving baseline behavior.
// - If the resolved target already exists and dump() still reads an external
//   source (such as BufferedInput or a borrowed merge source):
//     * Single-link writable regular file in a writable parent directory:
//       writes the full dump to a same-directory 0700/0600 sibling staged file,
//       re-verifies target identity and single-link status, restores target
//       ownership (UID/GID), exact 07777 permissions (verified via fstat),
//       POSIX extended attributes, and explicit ACL presence OR absence
//       (clearing any inherited ACL on Linux/macOS; Windows uses ReplaceFileW),
//       and atomically replaces the resolved target. Any read/restore/replace
//       failure returns an error without modifying the existing target.
//     * Hard-linked target (link_count > 1) or unwritable parent directory:
//       - When allow_in_place_fallback is true (only for a build produced from
//         a private BufferedInput that cannot alias target_path): stages the
//         complete dump in a 0700/0600 private TMPDIR file first so any dump
//         failure leaves the existing target untouched, then opens the verified
//         existing target without truncation, truncates it, and copies the
//         staged bytes into the existing inode (matching baseline in-place
//         overwrite semantics across hard-link aliases; non-atomic past the
//         truncation boundary).
//       - When allow_in_place_fallback is false (e.g. borrowed merge sources):
//         refuses hard-linked targets with IndexError_Unsupported and
//         unwritable parents with IndexError_CreateFile without modifying the
//         existing target.
int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents,
    bool allow_in_place_fallback = false);

}  // namespace zvec::core_interface
