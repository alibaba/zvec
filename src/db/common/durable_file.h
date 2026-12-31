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
#include <string_view>
#include <zvec/ailego/io/file.h>
#include <zvec/db/status.h>

namespace zvec {

// Callers must serialize replacements of a given destination. Independent
// creators may race to publish a new name from private staging paths.
// Hooks run before each operation and are instance-local fault injection.
// No callback may start another publication to the same destination.
class DurableFile {
 public:
  enum class Stage {
    kWrite,
    kFileSync,
    kClose,
    kRename,
    kDirectorySync,
    kOpenReader
  };
  enum class DirectorySync { kBestEffort, kRequired };
  using Hook = std::function<Status(Stage, const std::string &)>;
  struct Outcome {
    Status status;
    // A failure after rename is uncertain: retain both generations and stop
    // dependent writes until recovery confirms the authoritative record.
    bool renamed{false};
  };

  // Writes destination + ".pending", syncs, atomically replaces destination,
  // then syncs its directory. A stale private .pending is safe to overwrite.
  static Outcome Replace(const std::string &destination,
                         std::string_view contents, const Hook &hook = {},
                         DirectorySync policy = DirectorySync::kBestEffort);

  // Write in a private workspace and publish only if the name is still free.
  static Outcome CreateNew(const std::string &destination,
                           std::string_view contents, const Hook &hook = {});

  // Publish a closed file produced by an external dumper in private staging.
  static Outcome PublishNew(const std::string &prepared,
                            const std::string &destination,
                            const Hook &hook = {});
  // Publish an already-open writer produced in private staging, syncing and
  // closing the original file descriptor before renaming.
  static Outcome PublishNew(ailego::File writer, const std::string &prepared,
                            const std::string &destination,
                            const Hook &hook = {});

  // Flush pending writes to persistent storage.
  static Status Sync(ailego::File &file, const std::string &path);
  static Status SyncPath(const std::string &path);

  // Sync the directory entry before a manifest can reference the file.
  // An unsupported directory flush is distinct from a failed write.
  static Status SyncDirectory(const std::string &path);

  // Claim a fresh filename for a closed private file. The caller owns
  // source cleanup and chooses the file and directory sync boundary.
  static Status InstallNew(const std::string &prepared,
                           const std::string &destination);

 private:
  friend class DurableFileTest;

  // Sync and close the original writer. Replacements must be siblings.
  // New files can come from a private workspace on the same filesystem.
  // The caller owns unique naming and cleanup of any leftover.
  static Outcome Publish(ailego::File writer, const std::string &prepared,
                         const std::string &destination, const Hook &hook,
                         bool replace);
};

}  // namespace zvec
