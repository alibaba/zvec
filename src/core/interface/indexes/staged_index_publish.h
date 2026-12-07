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

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_dumper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace zvec::core_interface {

namespace detail {

inline std::string MakeStagedOutputName() {
  static std::atomic<uint64_t> counter{0};
  const auto stamp = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
  return ".zvec-publish-" + std::to_string(stamp) + "-" + std::to_string(seq) +
         ".tmp";
}

inline int CreateUniqueStagingFile(const std::filesystem::path &directory,
                                   std::filesystem::path *out_path,
                                   bool *permission_denied) {
  if (permission_denied) *permission_denied = false;
  if (!out_path) return core::IndexError_InvalidArgument;
  for (int attempt = 0; attempt < 64; ++attempt) {
    const auto candidate = directory / MakeStagedOutputName();
#if defined(_WIN32)
    HANDLE handle = ::CreateFileW(
        candidate.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle != INVALID_HANDLE_VALUE) {
      ::CloseHandle(handle);
      *out_path = candidate;
      return 0;
    }
    const DWORD err = ::GetLastError();
    if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) continue;
    if (permission_denied &&
        (err == ERROR_ACCESS_DENIED || err == ERROR_WRITE_PROTECT)) {
      *permission_denied = true;
    }
    return core::IndexError_CreateFile;
#else
    const int fd =
        ::open(candidate.c_str(), O_CREAT | O_EXCL | O_RDWR, S_IRUSR | S_IWUSR |
                                                                  S_IRGRP |
                                                                  S_IROTH);
    if (fd >= 0) {
      ::close(fd);
      *out_path = candidate;
      return 0;
    }
    if (errno == EEXIST) continue;
    if (permission_denied &&
        (errno == EACCES || errno == EROFS || errno == EPERM)) {
      *permission_denied = true;
    }
    return core::IndexError_CreateFile;
#endif
  }
  return core::IndexError_CreateFile;
}

inline bool IsExistingWritableFile(const std::filesystem::path &path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
#if defined(_WIN32)
  HANDLE handle = ::CreateFileW(path.c_str(), GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return false;
  ::CloseHandle(handle);
  return true;
#else
  return ::access(path.c_str(), W_OK) == 0;
#endif
}

inline int OverwriteExistingFileFromStaging(
    const std::filesystem::path &staging, const std::filesystem::path &dest) {
#if defined(_WIN32)
  HANDLE src =
      ::CreateFileW(staging.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (src == INVALID_HANDLE_VALUE) return core::IndexError_OpenFile;
  AILEGO_DEFER([&] { ::CloseHandle(src); });

  HANDLE dst = ::CreateFileW(dest.c_str(), GENERIC_WRITE, 0, nullptr,
                             TRUNCATE_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (dst == INVALID_HANDLE_VALUE) return core::IndexError_CreateFile;
  AILEGO_DEFER([&] { ::CloseHandle(dst); });

  char buf[65536];
  for (;;) {
    DWORD bytes_read = 0;
    if (!::ReadFile(src, buf, sizeof(buf), &bytes_read, nullptr)) {
      return core::IndexError_ReadData;
    }
    if (bytes_read == 0) break;
    DWORD offset = 0;
    while (offset < bytes_read) {
      DWORD written = 0;
      if (!::WriteFile(dst, buf + offset, bytes_read - offset, &written,
                       nullptr) ||
          written == 0) {
        return core::IndexError_WriteData;
      }
      offset += written;
    }
  }
  return 0;
#else
  const int src_fd = ::open(staging.c_str(), O_RDONLY);
  if (src_fd < 0) return core::IndexError_OpenFile;
  AILEGO_DEFER([&] { ::close(src_fd); });

  int dst_fd = ::open(dest.c_str(), O_WRONLY | O_TRUNC);
  if (dst_fd < 0) return core::IndexError_CreateFile;
  AILEGO_DEFER([&] {
    if (dst_fd >= 0) ::close(dst_fd);
  });

  char buf[65536];
  for (;;) {
    ssize_t bytes_read = 0;
    do {
      bytes_read = ::read(src_fd, buf, sizeof(buf));
    } while (bytes_read < 0 && errno == EINTR);
    if (bytes_read < 0) return core::IndexError_ReadData;
    if (bytes_read == 0) break;

    ssize_t offset = 0;
    while (offset < bytes_read) {
      ssize_t written = 0;
      do {
        written = ::write(dst_fd, buf + offset,
                          static_cast<size_t>(bytes_read - offset));
      } while (written < 0 && errno == EINTR);
      if (written <= 0) return core::IndexError_WriteData;
      offset += written;
    }
  }
  const int close_fd = dst_fd;
  dst_fd = -1;
  if (::close(close_fd) != 0) return core::IndexError_WriteData;
  return 0;
#endif
}

}  // namespace detail

// Stage an index dump to a temporary file before replacing target_path.
// - Writable parent directory: writes and closes a sibling staging file, then
//   atomically renames it over target_path. Any failure before rename leaves
//   target_path untouched and removes the staging file.
// - Read-only parent directory with an existing writable target_path: stages
//   the complete dump in the system temp directory so all paged input reads
//   finish before overwriting target_path, then removes the staging file.
inline int PublishDumpedIndex(
    const std::string &target_path,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents) {
  if (target_path.empty() || !write_contents) {
    return core::IndexError_InvalidArgument;
  }
  const auto dest = ailego::FileHelper::PathFromUtf8(target_path);
  std::error_code ec;
  if (std::filesystem::is_directory(dest, ec) && !ec) {
    LOG_ERROR("Failed to create file %s, Is a directory", target_path.c_str());
    return core::IndexError_CreateFile;
  }

  const auto parent =
      dest.has_parent_path() ? dest.parent_path() : std::filesystem::path(".");
  if (dest.has_parent_path()) {
    std::error_code exists_ec;
    if (!std::filesystem::exists(parent, exists_ec)) {
      std::error_code mkdir_ec;
      std::filesystem::create_directories(parent, mkdir_ec);
      if (mkdir_ec && !std::filesystem::is_directory(parent, exists_ec)) {
        LOG_ERROR("Failed to create parent directory for %s: %s",
                  target_path.c_str(), mkdir_ec.message().c_str());
        return core::IndexError_CreateFile;
      }
    }
  }

  std::filesystem::path staging_path;
  bool permission_denied = false;
  bool overwrite_in_place = false;
  int ret = detail::CreateUniqueStagingFile(parent, &staging_path,
                                            &permission_denied);
  if (ret != 0) {
    if (!permission_denied || !detail::IsExistingWritableFile(dest)) {
      LOG_ERROR("Failed to create staged output for %s", target_path.c_str());
      return core::IndexError_CreateFile;
    }
    std::error_code tmp_ec;
    const auto temp_dir = std::filesystem::temp_directory_path(tmp_ec);
    if (tmp_ec) {
      LOG_ERROR("Failed to locate temp directory for %s: %s",
                target_path.c_str(), tmp_ec.message().c_str());
      return core::IndexError_CreateFile;
    }
    ret = detail::CreateUniqueStagingFile(temp_dir, &staging_path, nullptr);
    if (ret != 0) {
      LOG_ERROR("Failed to create temp staged output for %s",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    overwrite_in_place = true;
  }

  bool renamed_to_dest = false;
  AILEGO_DEFER([&] {
    if (!renamed_to_dest && !staging_path.empty()) {
      std::error_code remove_ec;
      std::filesystem::remove(staging_path, remove_ec);
    }
  });

  auto dumper = core::IndexFactory::CreateDumper("FileDumper");
  if (!dumper) return core::IndexError_NoExist;
  ret = dumper->create(ailego::FileHelper::PathToUtf8(staging_path));
  if (ret != 0) return ret;
  AILEGO_DEFER([&] {
    if (dumper) dumper->close();
  });

  ret = write_contents(dumper);
  if (ret != 0) return ret;

  ret = dumper->close();
  if (ret != 0) return ret;
  dumper.reset();

  if (overwrite_in_place) {
    return detail::OverwriteExistingFileFromStaging(staging_path, dest);
  }

#if defined(_WIN32)
  if (!::MoveFileExW(staging_path.c_str(), dest.c_str(),
                     MOVEFILE_REPLACE_EXISTING)) {
    const DWORD err = ::GetLastError();
    LOG_ERROR("Failed to publish index %s (winerr=%lu)", target_path.c_str(),
              static_cast<unsigned long>(err));
    return (err == ERROR_ACCESS_DENIED || err == ERROR_PATH_NOT_FOUND ||
            err == ERROR_FILE_NOT_FOUND)
               ? core::IndexError_CreateFile
               : core::IndexError_WriteData;
  }
#else
  if (::rename(staging_path.c_str(), dest.c_str()) != 0) {
    const int err = errno;
    LOG_ERROR("Failed to publish index %s: %s", target_path.c_str(),
              std::strerror(err));
    return (err == EISDIR || err == EACCES || err == EROFS || err == ENOENT ||
            err == ENOTDIR)
               ? core::IndexError_CreateFile
               : core::IndexError_WriteData;
  }
#endif
  renamed_to_dest = true;
  return 0;
}

}  // namespace zvec::core_interface
