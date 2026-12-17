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

#include "durable_file.h"
#include <filesystem>
#include <system_error>
#include <utility>
#include <zvec/ailego/io/file.h>

#if defined(_WIN32) || defined(_WIN64)
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#endif

namespace zvec {
namespace {

std::error_code LastIoError() {
#if defined(_WIN32) || defined(_WIN64)
  return {static_cast<int>(::GetLastError()), std::system_category()};
#else
  return {errno, std::generic_category()};
#endif
}

Status IoError(const char *operation, const std::string &path,
               std::error_code error = LastIoError()) {
  return {StatusCode::UNAVAILABLE, std::string(operation) + " failed for " +
                                       path + ": " + error.message()};
}

Status Before(const DurableFile::Hook &hook, DurableFile::Stage stage,
              const std::string &path) {
  return hook ? hook(stage, path) : Status::OK();
}

Status WriteContents(ailego::File &file, const std::string &path,
                     std::string_view contents) {
  if (!file.create_exclusive(path.c_str())) {
    return IoError("Create", path);
  }
  if (file.write(contents.data(), contents.size()) != contents.size()) {
    auto error = IoError("Write", path);
    file.close();
    ailego::File::Delete(path);
    return error;
  }
  return Status::OK();
}

#if !defined(_WIN32) && !defined(_WIN64)
Status SyncDirectoryPath(const std::string &path) {
  const auto native = ailego::FileHelper::PathFromUtf8(path);
  int fd;
  do {
    fd = ::open(native.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) {
    return IoError("Open for sync", path);
  }
  int result;
  do {
    result = ::fsync(fd);
  } while (result < 0 && errno == EINTR);
  auto status = result == 0 ? Status::OK() : IoError("Sync", path);
  ::close(fd);
  return status;
}
#endif

}  // namespace

DurableFile::Outcome DurableFile::Replace(const std::string &destination,
                                          std::string_view contents,
                                          const Hook &hook) {
  auto status = Before(hook, Stage::kWrite, destination);
  if (!status.ok()) {
    return {status, false};
  }
  const std::string pending = destination + ".pending";
  // Unlink a stale private name instead of truncating the inode it points to.
  if (ailego::File::IsExist(pending) && !ailego::File::Delete(pending)) {
    return {Status::InternalError("Remove stale file ", pending, ": ",
                                  ailego::FileHelper::GetLastErrorString()),
            false};
  }
  ailego::File writer;
  status = WriteContents(writer, pending, contents);
  if (!status.ok()) {
    return {status, false};
  }
  auto outcome = PublishPrepared(std::move(writer), pending, destination, hook);
  if (!outcome.status.ok() && !outcome.renamed) {
    ailego::File::Delete(pending);
  }
  return outcome;
}

DurableFile::Outcome DurableFile::CreateNew(const std::string &destination,
                                            std::string_view contents,
                                            const Hook &hook) {
  auto status = Before(hook, Stage::kWrite, destination);
  if (!status.ok()) {
    return {status, false};
  }
  ailego::StagedPath staged;
  if (!staged.prepare(destination)) {
    return {Status::InternalError("Stage file ", destination, ": ",
                                  ailego::FileHelper::GetLastErrorString()),
            false};
  }
  ailego::File writer;
  status = WriteContents(writer, staged.path(), contents);
  if (!status.ok()) {
    return {status, false};
  }
  return PublishNew(std::move(writer), staged.path(), destination, hook);
}

DurableFile::Outcome DurableFile::PublishPrepared(
    ailego::File writer, const std::string &prepared,
    const std::string &destination, const Hook &hook) {
  return Publish(writer, prepared, destination, hook, true);
}

DurableFile::Outcome DurableFile::PublishNew(ailego::File writer,
                                             const std::string &prepared,
                                             const std::string &destination,
                                             const Hook &hook) {
  return Publish(writer, prepared, destination, hook, false);
}

Status DurableFile::InstallNew(const std::string &prepared,
                               const std::string &destination) {
  if (ailego::FileHelper::RenameNoReplace(prepared, destination)) {
    return Status::OK();
  }
#if defined(_WIN32) || defined(_WIN64)
  auto error = LastIoError();
#else
  // Some POSIX filesystems lack exclusive rename. Linking the inode installs
  // a fresh name atomically; the private workspace still owns the source.
  std::error_code error;
  std::filesystem::create_hard_link(
      ailego::FileHelper::PathFromUtf8(prepared),
      ailego::FileHelper::PathFromUtf8(destination), error);
  if (!error) {
    return Status::OK();
  }
#endif
  if (error == std::errc::file_exists) {
    return Status::AlreadyExists("File already exists: ", destination);
  }
  return IoError("Publish new file", destination, error);
}

DurableFile::Outcome DurableFile::Publish(ailego::File &writer,
                                          const std::string &prepared,
                                          const std::string &destination,
                                          const Hook &hook, bool replace) {
  const auto source = ailego::FileHelper::PathFromUtf8(prepared);
  const auto target = ailego::FileHelper::PathFromUtf8(destination);
  if (source == target || !writer.is_valid() ||
      !(writer.identity() == ailego::File::IdentifyPath(prepared)) ||
      (replace && source.parent_path() != target.parent_path())) {
    return {Status::InvalidArgument("Invalid publication paths"), false};
  }
  // Reopening by path can miss writeback errors recorded on the writer.
  // POSIX durability here is limited to the filesystem's fsync guarantees.
  auto status = Before(hook, Stage::kFileSync, destination);
  if (status.ok()) {
    status = Sync(writer, prepared);
  }
  if (status.ok()) {
    status = Before(hook, Stage::kClose, destination);
  }
  if (!writer.close_checked() && status.ok()) {
    status = IoError("Close", prepared);
  }
  if (!status.ok()) {
    return {status, false};
  }
  status = Before(hook, Stage::kRename, destination);
  if (!status.ok()) {
    return {status, false};
  }
  if (!replace) {
    status = InstallNew(prepared, destination);
    if (!status.ok()) {
      return {status, false};
    }
  } else {
#if defined(_WIN32) || defined(_WIN64)
    // No cross-volume copy fallback: publication must be an atomic rename.
    // Use write-through for the rename and flush the parent directory below.
    if (!::MoveFileExW(source.c_str(), target.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      // Conservatively retain both versions when the combined rename/flush
      // operation cannot confirm completion.
      return {IoError("Rename", destination), true};
    }
#else
    std::error_code error;
    std::filesystem::rename(source, target, error);
    if (error) {
      return {IoError("Rename", destination, error), false};
    }
#endif
  }
  status = Before(hook, Stage::kDirectorySync, destination);
  if (!status.ok()) {
    return {status, true};
  }
  const auto parent = target.has_parent_path() ? target.parent_path()
                                               : std::filesystem::path(".");
  status = SyncDirectory(parent.u8string());
  if (!status.ok()) {
    return {status, true};
  }
  return {Status::OK(), true};
}

Status DurableFile::SyncDirectory(const std::string &path) {
#if defined(_WIN32) || defined(_WIN64)
  const auto native = ailego::FileHelper::PathFromUtf8(path);
  HANDLE directory = ::CreateFileW(
      native.c_str(), GENERIC_WRITE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (directory == INVALID_HANDLE_VALUE) {
    return IoError("Open directory", path);
  }
  BY_HANDLE_FILE_INFORMATION info{};
  wchar_t filesystem[MAX_PATH]{};
  Status status;
  if (!::GetFileInformationByHandle(directory, &info) ||
      !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
      !::GetVolumeInformationByHandleW(directory, nullptr, 0, nullptr, nullptr,
                                       nullptr, filesystem, MAX_PATH)) {
    status = IoError("Inspect directory", path);
  } else if (::CompareStringOrdinal(filesystem, -1, L"NTFS", -1, TRUE) !=
             CSTR_EQUAL) {
    // MS-FSA 2.1.5.7 specifies persistence of directory entries on NTFS.
    status = Status::NotSupported("Directory synchronization requires NTFS");
  } else if (!::FlushFileBuffers(directory)) {
    status = IoError("Directory sync", path);
  }
  ::CloseHandle(directory);
  return status;
#else
  return SyncDirectoryPath(path);
#endif
}

Status DurableFile::Sync(ailego::File &file, const std::string &path) {
  if (!file.is_valid()) {
    return Status::InvalidArgument("Cannot sync a closed file: ", path);
  }
  while (!file.flush()) {
#if !defined(_WIN32) && !defined(_WIN64)
    if (errno == EINTR) continue;
#endif
    return IoError("File sync", path);
  }
  return Status::OK();
}

}  // namespace zvec
