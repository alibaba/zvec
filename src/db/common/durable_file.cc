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
#include <mutex>
#include <system_error>
#include <utility>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>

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
  return Status::InternalError(operation, " failed for ", path, ": ",
                               error.message());
}

Status Before(const DurableFile::Hook &hook, DurableFile::Stage stage,
              const std::string &path) {
  return hook ? hook(stage, path) : Status::OK();
}

bool ValidDestination(const std::string &destination) {
  if (destination.empty() || destination.find('\0') != std::string::npos) {
    return false;
  }
  auto name = ailego::FileHelper::PathFromUtf8(destination).filename();
  return !name.empty() && name != "." && name != "..";
}

std::filesystem::path ParentDirectory(const std::filesystem::path &path) {
  return path.has_parent_path() ? path.parent_path()
                                : std::filesystem::path(".");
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
Status SyncDirectoryNative(const std::filesystem::path &native,
                           const std::string &path) {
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
  Status status = Status::OK();
  if (result != 0) {
    if (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP) {
      status = Status(StatusCode::NOT_SUPPORTED, std::string{});
    } else {
      status = IoError("Sync", path);
    }
  }
  ::close(fd);
  return status;
}

Status SyncDirectoryPath(const std::string &path) {
  return SyncDirectoryNative(ailego::FileHelper::PathFromUtf8(path), path);
}
#else
Status SyncDirectoryNative(const std::filesystem::path &native,
                           const std::string &path) {
  HANDLE directory = ::CreateFileW(
      native.c_str(), GENERIC_WRITE | FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
  if (directory == INVALID_HANDLE_VALUE) {
    return IoError("Open directory", path);
  }
  BY_HANDLE_FILE_INFORMATION info{};
  Status status;
  if (!::GetFileInformationByHandle(directory, &info)) {
    status = IoError("Inspect directory", path);
  } else if (!(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
    status = Status::InvalidArgument("Expected directory: ", path);
  } else if (!::FlushFileBuffers(directory)) {
    // Probe the operation on the validated directory instead of assuming
    // support from the volume name. Keep permission and device errors fatal.
    const auto error = LastIoError();
    if (error.value() == ERROR_INVALID_FUNCTION ||
        error.value() == ERROR_NOT_SUPPORTED ||
        error.value() == ERROR_INVALID_PARAMETER) {
      status = Status(StatusCode::NOT_SUPPORTED, std::string{});
    } else {
      status = IoError("Directory sync", path, error);
    }
  }
  ::CloseHandle(directory);
  return status;
}
#endif

DurableFile::Outcome AllowUnsupportedDirectorySync(
    DurableFile::Outcome outcome, const std::string &destination) {
  const auto &status = outcome.status;
  if (outcome.renamed && status.code() == StatusCode::NOT_SUPPORTED) {
    // The file has been synced and published. Only directory sync may be
    // unavailable, so keep the snapshot usable and warn once per process.
    static std::once_flag warned;
    std::call_once(warned, [&] {
      LOG_WARN(
          "Directory sync unsupported for [%s], continuing with best-effort "
          "directory durability: %s",
          destination.c_str(), status.message().c_str());
    });
    return {Status::OK(), true};
  }
  return outcome;
}

}  // namespace

DurableFile::Outcome DurableFile::Replace(const std::string &destination,
                                          std::string_view contents,
                                          const Hook &hook,
                                          DirectorySync policy) {
  if (!ValidDestination(destination)) {
    return {Status::InvalidArgument("Invalid destination: ", destination),
            false};
  }
  auto status = Before(hook, Stage::kWrite, destination);
  if (!status.ok()) {
    return {std::move(status), false};
  }
  const std::string pending = destination + ".pending";
  // Unlink a stale private name instead of truncating the inode it points to.
  if (ailego::File::IsExist(pending) && !ailego::File::Delete(pending)) {
    return {Status::InternalError("Remove stale file ", pending, ": ",
                                  ailego::FileHelper::GetLastErrorString()),
            false};
  }
  // Declared before `writer` so the file handle closes before cleanup on
  // failure or exception (required on Windows).
  struct PendingGuard {
    const std::string &path;
    bool active = false;
    ~PendingGuard() noexcept {
      if (!active) {
        return;
      }
      try {
        ailego::File::Delete(path);
      } catch (...) {
      }
    }
  } pending_guard{pending};

  ailego::File writer;
  status = WriteContents(writer, pending, contents);
  if (!status.ok()) {
    return {std::move(status), false};
  }
  pending_guard.active = true;
  auto outcome = Publish(std::move(writer), pending, destination, hook, true);
  if (outcome.status.ok() || outcome.renamed) {
    pending_guard.active = false;
  }
  if (policy == DirectorySync::kBestEffort) {
    return AllowUnsupportedDirectorySync(std::move(outcome), destination);
  }
  return outcome;
}

DurableFile::Outcome DurableFile::CreateNew(const std::string &destination,
                                            std::string_view contents,
                                            const Hook &hook) {
  if (!ValidDestination(destination)) {
    return {Status::InvalidArgument("Invalid destination: ", destination),
            false};
  }
  auto status = Before(hook, Stage::kWrite, destination);
  if (!status.ok()) {
    return {std::move(status), false};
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
    return {std::move(status), false};
  }
  return AllowUnsupportedDirectorySync(
      Publish(std::move(writer), staged.path(), destination, hook, false),
      destination);
}

DurableFile::Outcome DurableFile::PublishNew(const std::string &prepared,
                                             const std::string &destination,
                                             const Hook &hook) {
  if (!ValidDestination(prepared) || !ValidDestination(destination)) {
    return {Status::InvalidArgument("Invalid publication paths"), false};
  }
  ailego::File file;
  if (!file.open(prepared, false)) {
    return {IoError("Open for publication", prepared), false};
  }
  return Publish(std::move(file), prepared, destination, hook, false);
}

DurableFile::Outcome DurableFile::PublishNew(ailego::File writer,
                                             const std::string &prepared,
                                             const std::string &destination,
                                             const Hook &hook) {
  if (!ValidDestination(prepared) || !ValidDestination(destination)) {
    return {Status::InvalidArgument("Invalid publication paths"), false};
  }
  return Publish(std::move(writer), prepared, destination, hook, false);
}

Status DurableFile::SyncPath(const std::string &path) {
  ailego::File file;
#if defined(_WIN32) || defined(_WIN64)
  // FlushFileBuffers requires a writable handle.
  constexpr bool read_only = false;
#else
  constexpr bool read_only = true;
#endif
  if (!file.open(path, read_only)) {
    return IoError("Open for sync", path);
  }
  auto status = Sync(file, path);
  if (!file.close_checked() && status.ok()) {
    return IoError("Close", path);
  }
  return status;
}

Status DurableFile::InstallNew(const std::string &prepared,
                               const std::string &destination) {
  if (ailego::FileHelper::RenameNoReplace(prepared, destination)) {
    return Status::OK();
  }
  auto error = LastIoError();
#if !defined(_WIN32) && !defined(_WIN64)
  // Some POSIX filesystems lack exclusive rename. Linking the inode installs
  // a fresh name atomically. Preserve collisions and other native errors.
  if (error.value() == ENOSYS || error.value() == EINVAL ||
      error.value() == ENOTSUP || error.value() == EOPNOTSUPP) {
    std::filesystem::create_hard_link(
        ailego::FileHelper::PathFromUtf8(prepared),
        ailego::FileHelper::PathFromUtf8(destination), error);
    if (!error) {
      // Drop the extra link before the parent sync. The private workspace
      // retries cleanup on destruction if unlink fails.
      ::unlink(prepared.c_str());
      return Status::OK();
    }
  }
#endif
  if (error == std::errc::file_exists) {
    return Status::AlreadyExists("File already exists: ", destination);
  }
  return IoError("Publish new file", destination, error);
}

DurableFile::Outcome DurableFile::Publish(ailego::File writer,
                                          const std::string &prepared,
                                          const std::string &destination,
                                          const Hook &hook, bool replace) {
  const auto source = ailego::FileHelper::PathFromUtf8(prepared);
  const auto target = ailego::FileHelper::PathFromUtf8(destination);
  const auto target_parent = ParentDirectory(target);
  const auto target_parent_utf8 = ailego::FileHelper::PathToUtf8(target_parent);
  if (!writer.is_valid() || source == target ||
      (replace && ParentDirectory(source) != target_parent)) {
    return {Status::InvalidArgument("Invalid publication paths"), false};
  }
  const auto writer_id = writer.identity();
  if (!(writer_id == ailego::File::IdentifyPath(prepared))) {
    return {Status::InvalidArgument("Writer does not match prepared file"),
            false};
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
    return {std::move(status), false};
  }
  status = Before(hook, Stage::kRename, destination);
  if (!status.ok()) {
    return {std::move(status), false};
  }
  if (!replace) {
    status = InstallNew(prepared, destination);
    if (!status.ok()) {
      return {std::move(status), false};
    }
  } else {
#if defined(_WIN32) || defined(_WIN64)
    // No cross-volume copy fallback: publication must be an atomic rename.
    // Use write-through for the rename and flush the parent directory below.
    if (!::MoveFileExW(source.c_str(), target.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
      const auto error = LastIoError();
      // A sharing violation can leave the writer at its original name.
      // Retain both versions if the combined rename/flush is still uncertain,
      // including if OOM prevents proving the file was left unpublished.
      bool unpublished = false;
      try {
        unpublished = ailego::File::IdentifyPath(prepared) == writer_id &&
                      !(ailego::File::IdentifyPath(destination) == writer_id);
        return {IoError("Rename", destination, error), !unpublished};
      } catch (const std::bad_alloc &) {
        return {Status(StatusCode::RESOURCE_EXHAUSTED, std::string{}),
                !unpublished};
      }
    }
#else
    std::error_code error;
    std::filesystem::rename(source, target, error);
    if (error) {
      return {IoError("Rename", destination, error), false};
    }
#endif
  }
  try {
    status = Before(hook, Stage::kDirectorySync, destination);
    if (status.ok()) {
      status = SyncDirectoryNative(target_parent, target_parent_utf8);
    }
  } catch (const std::bad_alloc &) {
    // The file is already renamed into place; preserve renamed=true so
    // callers mark recovery required instead of deleting committed files.
    status = Status(StatusCode::RESOURCE_EXHAUSTED, std::string{});
  }
  return {std::move(status), true};
}

Status DurableFile::SyncDirectory(const std::string &path) {
#if defined(_WIN32) || defined(_WIN64)
  return SyncDirectoryNative(ailego::FileHelper::PathFromUtf8(path), path);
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
