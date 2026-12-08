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

// Returns true when target_path already resolves to an existing entry (or
// cannot be probed cleanly, e.g. ELOOP/EACCES), in which case callers keep the
// legacy in-memory build and in-place FileDumper overwrite path instead of
// streaming external sources during dump().
bool TargetPathExistsForOverwrite(const std::string &target_path);

// Publish an index dump to target_path using baseline FileDumper::create()
// semantics (preserving in-place overwrite, hard links, permissions, ACLs,
// read-only parent directories, symlinks, and OS error reporting). On dump or
// close failure (including sustained OOM), aborts and closes the dumper handle
// without unlinking target_path by name, avoiding POSIX rollback TOCTOU races
// against concurrently swapped files and allowing same-object retries.
int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents);

}  // namespace zvec::core_interface
