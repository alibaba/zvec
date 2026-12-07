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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>

namespace zvec::core_interface {

namespace {

namespace fs = std::filesystem;

std::string MakeStagedOutputName() {
  static std::atomic<uint64_t> counter{0};
  const auto stamp = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
  return ".zvec-publish-" + std::to_string(stamp) + "-" + std::to_string(seq) +
         ".tmp";
}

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

bool CreateUniqueStagingFile(const fs::path &directory, fs::path *out_path,
                             std::string *out_utf8) {
  if (!out_path || !out_utf8) return false;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const fs::path candidate = directory / MakeStagedOutputName();
    const std::string candidate_utf8 = ailego::FileHelper::PathToUtf8(candidate);
    ailego::File file;
    if (file.create_exclusive(candidate_utf8.c_str())) {
      file.close();
      *out_path = candidate;
      *out_utf8 = candidate_utf8;
      return true;
    }
    if (ailego::FileHelper::IsExist(candidate_utf8.c_str())) {
      continue;
    }
    return false;
  }
  return false;
}

bool IsExistingWritableRegularFile(const std::string &path_utf8,
                                   bool exists_regular) {
  if (!exists_regular) return false;
  ailego::File probe;
  if (!probe.open(path_utf8.c_str(), /*rdonly=*/false, /*direct=*/false)) {
    return false;
  }
  probe.close();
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
    const std::string &target_path,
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

  const std::string dest_utf8 = ailego::FileHelper::PathToUtf8(dest);
  std::error_code status_ec;
  const fs::file_status existing_status = fs::status(dest, status_ec);
  const bool dest_exists_regular =
      !status_ec && fs::is_regular_file(existing_status);
  const fs::perms existing_perms =
      dest_exists_regular ? existing_status.permissions() : fs::perms::none;

  const fs::path parent =
      dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  if (dest.has_parent_path()) {
    std::error_code exists_ec;
    if (!fs::exists(parent, exists_ec)) {
      std::error_code mkdir_ec;
      fs::create_directories(parent, mkdir_ec);
      if (mkdir_ec && !fs::is_directory(parent, exists_ec)) {
        LOG_ERROR("Failed to create parent directory for %s: %s",
                  target_path.c_str(), mkdir_ec.message().c_str());
        return core::IndexError_CreateFile;
      }
    }
  }

  enum class PublishMode { kSiblingRename, kTempOverwrite, kDirectFallback };
  PublishMode mode = PublishMode::kSiblingRename;
  fs::path staging_path;
  std::string staging_utf8;

  if (!CreateUniqueStagingFile(parent, &staging_path, &staging_utf8)) {
    if (!IsExistingWritableRegularFile(dest_utf8, dest_exists_regular)) {
      LOG_ERROR("Failed to create staged output for %s", target_path.c_str());
      return core::IndexError_CreateFile;
    }
    std::error_code tmp_ec;
    const fs::path temp_dir = fs::temp_directory_path(tmp_ec);
    if (!tmp_ec &&
        CreateUniqueStagingFile(temp_dir, &staging_path, &staging_utf8)) {
      mode = PublishMode::kTempOverwrite;
    } else {
      // Neither the target's parent directory nor the system temp directory is
      // writable, while the existing target file itself is writable. Preserve
      // baseline behavior by dumping directly into the resolved target file.
      mode = PublishMode::kDirectFallback;
    }
  }

  if (mode == PublishMode::kDirectFallback) {
    return DumpToPath(dest_utf8, write_contents);
  }

  bool renamed_to_dest = false;
  AILEGO_DEFER([&] {
    if (!renamed_to_dest && !staging_utf8.empty()) {
      ailego::FileHelper::DeleteFile(staging_utf8.c_str());
    }
  });

  int ret = DumpToPath(staging_utf8, write_contents);
  if (ret != 0) return ret;

  if (mode == PublishMode::kTempOverwrite) {
    return OverwriteExistingFileFromStaging(staging_utf8, dest_utf8);
  }

  if (dest_exists_regular) {
    std::error_code perm_ec;
    fs::permissions(staging_path, existing_perms, fs::perm_options::replace,
                    perm_ec);
  }
  if (!ailego::FileHelper::RenameFile(staging_utf8.c_str(),
                                      dest_utf8.c_str())) {
    LOG_ERROR("Failed to publish index %s from %s: %s", target_path.c_str(),
              staging_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
  renamed_to_dest = true;
  return 0;
}

}  // namespace zvec::core_interface
