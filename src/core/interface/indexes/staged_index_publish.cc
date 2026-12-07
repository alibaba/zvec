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
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>

namespace zvec::core_interface {

namespace testing {
int &builder_reset_skip() {
  thread_local int skip = 0;
  return skip;
}

int &builder_reset_failures() {
  thread_local int remaining = 0;
  return remaining;
}

int &post_publish_open_failures() {
  thread_local int remaining = 0;
  return remaining;
}
}  // namespace testing

namespace {

namespace fs = std::filesystem;

bool ResolveSymlinkTarget(const fs::path &input, fs::path *resolved) {
  fs::path current = input;
  for (int depth = 0; depth < 40; ++depth) {
    std::error_code ec;
    const auto status = fs::symlink_status(current, ec);
    if (ec || !fs::is_symlink(status)) {
      *resolved = current;
      return true;
    }
    const fs::path link_target = fs::read_symlink(current, ec);
    if (ec) return false;
    current = link_target.is_absolute()
                  ? link_target
                  : (current.parent_path() / link_target);
  }
  return false;
}

bool IsExistingWritableRegularFile(const fs::path &path,
                                   const std::string &path_utf8) {
  std::error_code ec;
  const fs::file_status st = fs::status(path, ec);
  if (ec || !fs::is_regular_file(st)) return false;
  ailego::File probe;
  if (!probe.open(path_utf8.c_str(), /*rdonly=*/false, /*direct=*/false)) {
    return false;
  }
  probe.close();
  return true;
}

int PrecreateRestrictedStagingFile(const std::string &staging_utf8) {
  ailego::File file;
  if (!file.create_exclusive(staging_utf8.c_str())) {
    LOG_ERROR("Failed to create staged output file %s: %s",
              staging_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
  file.close();

  std::error_code perm_ec;
  fs::permissions(ailego::FileHelper::PathFromUtf8(staging_utf8),
                  fs::perms::owner_read | fs::perms::owner_write,
                  fs::perm_options::replace, perm_ec);
  if (perm_ec) {
    LOG_ERROR("Failed to set 0600 permissions on staged file %s: %s",
              staging_utf8.c_str(), perm_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  return 0;
}

bool PrepareRestrictedStagingTarget(
    const std::string &directory_utf8,
    std::unique_ptr<ailego::StagedPath> *out_staged) {
  auto candidate = std::make_unique<ailego::StagedPath>();
  if (!candidate->prepare_in_directory(directory_utf8)) {
    return false;
  }
  if (PrecreateRestrictedStagingFile(candidate->path()) != 0) {
    // Release now so the empty private directory is cleaned up before any
    // fallback directory is attempted.
    candidate.reset();
    return false;
  }
  *out_staged = std::move(candidate);
  return true;
}

int DumpToPath(const std::string &output_utf8,
               const std::function<int(const core::IndexDumper::Pointer &)>
                   &write_contents) {
  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  if (!dumper) return core::IndexError_NoExist;
  int ret = dumper->create(output_utf8);
  if (ret != 0) return ret;
  AILEGO_DEFER([&] {
    if (dumper) dumper->close();
  });

  ret = write_contents(dumper);
  if (ret != 0) return ret;

  ret = dumper->close();
  if (ret != 0) return ret;
  dumper.reset();
  return 0;
}

int OverwriteExistingFileFromStaging(const std::string &staging_utf8,
                                     const std::string &dest_utf8) {
  ailego::File src;
  if (!src.open(staging_utf8.c_str(), /*rdonly=*/true, /*direct=*/false)) {
    return core::IndexError_OpenFile;
  }
  ailego::File dst;
  if (!dst.open(dest_utf8.c_str(), /*rdonly=*/false, /*direct=*/false)) {
    return core::IndexError_CreateFile;
  }
  if (!dst.truncate(0)) {
    return core::IndexError_WriteData;
  }
  dst.reset();

  const size_t total_size = src.size();
  size_t copied = 0;
  char buf[65536];
  while (copied < total_size) {
    const size_t want = std::min(sizeof(buf), total_size - copied);
    const size_t bytes_read = src.read(buf, want);
    if (bytes_read == 0) {
      return core::IndexError_ReadData;
    }
    if (dst.write(buf, bytes_read) != bytes_read) {
      return core::IndexError_WriteData;
    }
    copied += bytes_read;
  }
  if (!dst.flush()) {
    return core::IndexError_WriteData;
  }
  dst.close();
  return 0;
}

}  // namespace

int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents) {
  if (target_path.empty() || !write_contents) {
    return core::IndexError_InvalidArgument;
  }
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
  const std::string dest_utf8 = ailego::FileHelper::PathToUtf8(dest);
  if (!dest_exists) {
    const int ret = DumpToPath(target_path, write_contents);
    if (ret != 0) {
      ailego::FileHelper::DeleteFile(dest_utf8.c_str());
    }
    return ret;
  }
  if (!dump_reads_external_source) {
    return DumpToPath(target_path, write_contents);
  }

  if (!IsExistingWritableRegularFile(dest, dest_utf8)) {
    LOG_ERROR("Existing target %s is not a writable regular file",
              target_path.c_str());
    return core::IndexError_CreateFile;
  }
  const fs::perms existing_perms =
      existing_status.permissions() & fs::perms::all;

  const fs::path parent =
      dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  const std::string parent_utf8 = ailego::FileHelper::PathToUtf8(parent);

  std::unique_ptr<ailego::StagedPath> staged;
  bool overwrite_in_place = false;
  if (!PrepareRestrictedStagingTarget(parent_utf8, &staged)) {
    std::error_code tmp_ec;
    const fs::path temp_dir = fs::temp_directory_path(tmp_ec);
    const std::string temp_dir_utf8 =
        tmp_ec ? std::string() : ailego::FileHelper::PathToUtf8(temp_dir);
    if (tmp_ec || temp_dir_utf8.empty() ||
        !PrepareRestrictedStagingTarget(temp_dir_utf8, &staged)) {
      LOG_ERROR(
          "Failed to prepare staged output in parent or temp dir for %s; "
          "leaving existing target intact",
          target_path.c_str());
      return core::IndexError_CreateFile;
    }
    overwrite_in_place = true;
  }

  int ret = DumpToPath(staged->path(), write_contents);
  if (ret != 0) return ret;

  // Re-verify target writability immediately before publishing.
  if (!IsExistingWritableRegularFile(dest, dest_utf8)) {
    LOG_ERROR("Target %s is no longer a writable regular file",
              target_path.c_str());
    return core::IndexError_CreateFile;
  }

  if (overwrite_in_place) {
    return OverwriteExistingFileFromStaging(staged->path(), dest_utf8);
  }

  std::error_code restore_ec;
  fs::permissions(ailego::FileHelper::PathFromUtf8(staged->path()),
                  existing_perms, fs::perm_options::replace, restore_ec);
  if (restore_ec) {
    LOG_ERROR("Failed to restore permissions on staged file %s: %s",
              staged->path().c_str(), restore_ec.message().c_str());
    return core::IndexError_CreateFile;
  }

  if (!staged->replace(dest_utf8)) {
    LOG_ERROR("Failed to publish index %s from %s: %s", target_path.c_str(),
              staged->path().c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
  return 0;
}

}  // namespace zvec::core_interface
