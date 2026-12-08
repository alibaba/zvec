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
#include <cerrno>
#include <filesystem>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include "utility/file_dumper_control.h"
#if !defined(_WIN32) && !defined(_WIN64)
#include <sys/stat.h>
#endif

namespace zvec::core_interface {

namespace {

namespace fs = std::filesystem;

bool ResolveSymlinkTarget(const fs::path &input, fs::path *resolved) {
  fs::path current = input;
  for (int depth = 0; depth <= 40; ++depth) {
    std::error_code ec;
    const auto status = fs::symlink_status(current, ec);
    if (ec || !fs::is_symlink(status)) {
      *resolved = current;
      return true;
    }
    if (depth == 40) return false;
    const fs::path link_target = fs::read_symlink(current, ec);
    if (ec) return false;
    current = link_target.is_absolute()
                  ? link_target
                  : (current.parent_path() / link_target);
  }
  return false;
}

int DumpToPath(const std::string &output_utf8,
               const std::function<int(const core::IndexDumper::Pointer &)>
                   &write_contents,
               bool exclusive_create = false,
               ailego::File::Identity *created_identity = nullptr) {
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

  int ret = 0;
  if (exclusive_create) {
    if (!abortable) return core::IndexError_Unsupported;
    ret = abortable->create_exclusive(output_utf8, created_identity);
  } else {
    ret = dumper->create(output_utf8);
  }
  if (ret != 0) return ret;

  ret = write_contents(dumper);
  if (ret != 0) return ret;

  ret = dumper->close();
  if (ret != 0) return ret;
  committed = true;
  dumper.reset();
  return 0;
}

}  // namespace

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
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents) try {
  if (target_path.empty() || !write_contents) {
    return core::IndexError_InvalidArgument;
  }

#if !defined(_WIN32) && !defined(_WIN64)
  // Pre-check ELOOP on the original path via OS lookup (which counts symlink
  // hops across both parent directories and the leaf) before creating any
  // directory, creating any file, or modifying an existing target.
  {
    struct stat orig_st {};
    if (::stat(target_path.c_str(), &orig_st) != 0 && errno == ELOOP) {
      LOG_ERROR("Too many levels of symbolic links for %s",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
  }
#endif

  const fs::path requested = ailego::FileHelper::PathFromUtf8(target_path);
  fs::path dest;
  if (!ResolveSymlinkTarget(requested, &dest)) {
    LOG_ERROR("Failed to resolve symlink target for %s", target_path.c_str());
    return core::IndexError_CreateFile;
  }

  std::error_code dir_ec;
  if (fs::is_directory(dest, dir_ec) && !dir_ec) {
    LOG_ERROR("Failed to create file %s, Is a directory", target_path.c_str());
    return core::IndexError_CreateFile;
  }

  std::error_code status_ec;
  const fs::file_status existing_status = fs::status(dest, status_ec);
  const bool dest_exists = !status_ec && fs::exists(existing_status);
  if (!dest_exists) {
    // Scope directory creation to the caller's original request path (never
    // auto-creating missing parent directories behind a dangling symlink), then
    // exclusively create the resolved target so a racing pre-existing file is
    // neither truncated nor deleted on rollback. Register the zero-alloc
    // cleanup guard before creation so the handle identity recorded upon open
    // is removed even if dumping or packing throws under sustained OOM.
    if (requested.has_parent_path()) {
      const fs::path requested_parent = requested.parent_path();
      if (!requested_parent.empty()) {
        ailego::File::MakePath(
            ailego::FileHelper::PathToUtf8(requested_parent));
      }
    }
    const std::string dest_utf8 = ailego::FileHelper::PathToUtf8(dest);
    ailego::File::Identity created_identity{};
    bool committed = false;
    AILEGO_DEFER([&] {
      if (!committed && created_identity.valid) {
        ailego::File::DeleteIfSameNative(dest.c_str(), created_identity);
      }
    });
    const int ret = DumpToPath(dest_utf8, write_contents,
                               /*exclusive_create=*/true, &created_identity);
    if (ret == 0) {
      committed = true;
    }
    return ret;
  }

  if (dump_reads_external_source) {
    // Streaming dump builds are only selected for new targets; if a file
    // concurrently appeared at target_path before dump(), refuse to truncate
    // it so the pre-existing file stays intact.
    LOG_ERROR("Refusing to truncate existing target %s while dump reads "
              "external source",
              target_path.c_str());
    return core::IndexError_CreateFile;
  }
  return DumpToPath(target_path, write_contents);
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

}  // namespace zvec::core_interface
