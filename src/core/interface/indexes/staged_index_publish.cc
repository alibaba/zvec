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

#include "staged_index_publish.h"
#include <filesystem>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "utility/file_dumper_control.h"

namespace zvec::core_interface {

namespace fs = std::filesystem;

int WithFileDumper(const std::function<int(const core::IndexDumper::Pointer &)>
                       &write_contents) try {
  if (!write_contents) return core::IndexError_InvalidArgument;
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  if (!dumper) return core::IndexError_NoExist;
  auto *abortable = dynamic_cast<core::AbortableFileDumper *>(dumper.get());
  bool committed = false;
  AILEGO_DEFER([&] {
    if (!committed && dumper) {
      if (abortable) {
        abortable->abort();
      } else {
        try {
          (void)dumper->close();
        } catch (...) {
        }
      }
    }
  });

  int ret = write_contents(dumper);
  if (ret != 0) return ret;

  ret = dumper->close();
  if (ret != 0) return ret;
  committed = true;
  dumper.reset();
  return 0;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

bool TargetPathExistsForOverwrite(const std::string &target_path) {
  if (target_path.empty()) return false;
  std::error_code ec;
  const fs::file_status st =
      fs::status(ailego::FileHelper::PathFromUtf8(target_path), ec);
  if (st.type() == fs::file_type::not_found ||
      ec == std::errc::no_such_file_or_directory ||
      ec == std::errc::not_a_directory) {
    return false;
  }
  if (ec) {
    // Preserve legacy FileDumper::create() error reporting on ELOOP / EACCES /
    // invalid paths instead of creating directories or streaming external data.
    return true;
  }
  if (fs::is_directory(st)) {
    // A directory is not an overwriteable index file; let the new-target path
    // retain BufferedInput and fail cleanly with IndexError_CreateFile until
    // the blocking directory is removed.
    return false;
  }
  return fs::exists(st);
}

int PublishDumpedIndex(
    const std::string &target_path,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents) try {
  if (target_path.empty() || !write_contents) {
    return core::IndexError_InvalidArgument;
  }
  return WithFileDumper([&](const core::IndexDumper::Pointer &dumper) {
    int ret = dumper->create(target_path);
    return ret != 0 ? ret : write_contents(dumper);
  });
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

}  // namespace zvec::core_interface
