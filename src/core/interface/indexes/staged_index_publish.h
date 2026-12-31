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

// Returns true when target_path already resolves to an existing non-directory
// entry (or cannot be probed cleanly, e.g. ELOOP/EACCES), in which case callers
// keep the in-memory build and direct FileDumper overwrite path instead of
// streaming external sources during dump().
bool TargetPathExistsForOverwrite(const std::string &target_path);

// The callback chooses when to create (and truncate) the file. Keep abort
// and close handling identical to ordinary publication.
int WithFileDumper(const std::function<int(const core::IndexDumper::Pointer &)>
                       &write_contents);

// Write an index dump to target_path via FileDumper::create(). On dump or close
// failure (including OOM), aborts and closes the dumper handle without
// unlinking target_path by name, allowing same-object retries.
int PublishDumpedIndex(
    const std::string &target_path,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents);

}  // namespace zvec::core_interface
