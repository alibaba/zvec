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
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_format.h>
#include "utility/file_dumper_control.h"
#if !defined(_WIN32) && !defined(_WIN64)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#include <sys/unistd.h>
#include <sys/xattr.h>
#if !defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE
#include <sys/acl.h>
#define ZVEC_STAGED_PUBLISH_MACOS_ACL 1
#endif
#elif defined(__linux__)
#include <sys/xattr.h>
#endif
#else
#include <Windows.h>
#endif

namespace zvec::core_interface {

namespace testing {
int &staged_replace_failures() {
  thread_local int remaining = 0;
  return remaining;
}

int &acl_restore_failures() {
  thread_local int remaining = 0;
  return remaining;
}

int &staged_size_query_failures() {
  thread_local int remaining = 0;
  return remaining;
}
}  // namespace testing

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

bool OpenWritableRegularFile(const fs::path &path,
                             const std::string &path_utf8,
                             ailego::File *out_file,
                             ailego::File::Identity *out_identity) {
  std::error_code ec;
  const fs::file_status st = fs::status(path, ec);
  if (ec || !fs::is_regular_file(st)) return false;
  if (!out_file->open(path_utf8.c_str(), /*rdonly=*/false, /*direct=*/false)) {
    return false;
  }
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat fd_st {};
  if (::fstat(out_file->native_handle(), &fd_st) != 0 ||
      !S_ISREG(fd_st.st_mode)) {
    out_file->close();
    return false;
  }
#else
  BY_HANDLE_FILE_INFORMATION info{};
  if (::GetFileType(out_file->native_handle()) != FILE_TYPE_DISK ||
      !::GetFileInformationByHandle(out_file->native_handle(), &info) ||
      (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    out_file->close();
    return false;
  }
#endif
  const auto identity = out_file->identity();
  if (!identity.valid) {
    out_file->close();
    return false;
  }
  if (out_identity) *out_identity = identity;
  return true;
}

bool OpenSameWritableRegularFile(const fs::path &path,
                                 const std::string &path_utf8,
                                 const ailego::File::Identity &expected,
                                 ailego::File *out_file) {
  if (!expected.valid) return false;
  ailego::File::Identity current{};
  if (!OpenWritableRegularFile(path, path_utf8, out_file, &current)) {
    return false;
  }
  if (!(current == expected)) {
    out_file->close();
    return false;
  }
  return true;
}

#if defined(__APPLE__) || defined(__linux__)
struct ExtendedAttribute {
  std::string name;
  std::vector<char> value;
};

bool IsXattrUnsupportedError(int err) {
  return err == ENOTSUP || err == EOPNOTSUPP
#ifdef ENOSYS
         || err == ENOSYS
#endif
      ;
}

bool IsXattrMissingError(int err) {
  return false
#ifdef ENOATTR
         || err == ENOATTR
#endif
#ifdef ENODATA
         || err == ENODATA
#endif
      ;
}

bool IsProtectedSystemXattr(std::string_view name) {
#if defined(__APPLE__)
  return name == "com.apple.macl" || name == "com.apple.provenance";
#elif defined(__linux__)
  return name.rfind("user.", 0) != 0;
#else
  (void)name;
  return false;
#endif
}

bool ReadExtendedAttributes(ailego::File::NativeHandle fd,
                            std::vector<ExtendedAttribute> *out_attrs) {
  out_attrs->clear();
  std::vector<char> names;
  for (int attempt = 0; attempt < 4; ++attempt) {
#if defined(__APPLE__)
    const ssize_t list_size = ::flistxattr(fd, nullptr, 0, 0);
#else
    const ssize_t list_size = ::flistxattr(fd, nullptr, 0);
#endif
    if (list_size < 0) {
      return IsXattrUnsupportedError(errno);
    }
    if (list_size == 0) {
      return true;
    }
    names.resize(static_cast<size_t>(list_size));
#if defined(__APPLE__)
    const ssize_t actual =
        ::flistxattr(fd, names.data(), names.size(), 0);
#else
    const ssize_t actual = ::flistxattr(fd, names.data(), names.size());
#endif
    if (actual >= 0) {
      names.resize(static_cast<size_t>(actual));
      break;
    }
    if (errno == ERANGE) continue;
    return IsXattrUnsupportedError(errno);
  }

  size_t pos = 0;
  while (pos < names.size()) {
    const char *raw_name = names.data() + pos;
    const size_t len = ::strnlen(raw_name, names.size() - pos);
    pos += len + 1;
    if (len == 0) continue;

    ExtendedAttribute attr;
    attr.name.assign(raw_name, len);
#if defined(__linux__)
    // POSIX access ACLs are captured and restored explicitly (including
    // preserving absence by removing inherited ACLs) rather than through the
    // generic xattr copy loop.
    if (attr.name == "system.posix_acl_access") continue;
#endif

    bool fetched = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
#if defined(__APPLE__)
      const ssize_t val_size =
          ::fgetxattr(fd, attr.name.c_str(), nullptr, 0, 0, 0);
#else
      const ssize_t val_size = ::fgetxattr(fd, attr.name.c_str(), nullptr, 0);
#endif
      if (val_size < 0) {
        if (IsXattrMissingError(errno)) {
          fetched = true;
          attr.name.clear();
          break;
        }
        if ((errno == EPERM || errno == EACCES) &&
            IsProtectedSystemXattr(attr.name)) {
          fetched = true;
          attr.name.clear();
          break;
        }
        return IsXattrUnsupportedError(errno);
      }
      attr.value.resize(static_cast<size_t>(val_size));
      if (val_size == 0) {
        fetched = true;
        break;
      }
#if defined(__APPLE__)
      const ssize_t actual = ::fgetxattr(fd, attr.name.c_str(),
                                         attr.value.data(), attr.value.size(),
                                         0, 0);
#else
      const ssize_t actual = ::fgetxattr(fd, attr.name.c_str(),
                                         attr.value.data(), attr.value.size());
#endif
      if (actual >= 0) {
        attr.value.resize(static_cast<size_t>(actual));
        fetched = true;
        break;
      }
      if (errno == ERANGE) continue;
      if (IsXattrMissingError(errno)) {
        fetched = true;
        attr.name.clear();
        break;
      }
      if ((errno == EPERM || errno == EACCES) &&
          IsProtectedSystemXattr(attr.name)) {
        fetched = true;
        attr.name.clear();
        break;
      }
      return IsXattrUnsupportedError(errno);
    }
    if (!fetched) return false;
    if (!attr.name.empty()) {
      out_attrs->push_back(std::move(attr));
    }
  }
  return true;
}

bool ApplyExtendedAttributes(const std::string &path_utf8,
                             const std::vector<ExtendedAttribute> &attrs) {
  for (const auto &attr : attrs) {
    const void *data = attr.value.empty() ? "" : attr.value.data();
#if defined(__APPLE__)
    const int ret = ::setxattr(path_utf8.c_str(), attr.name.c_str(), data,
                               attr.value.size(), 0, 0);
#else
    const int ret = ::setxattr(path_utf8.c_str(), attr.name.c_str(), data,
                               attr.value.size(), 0);
#endif
    if (ret != 0) {
      if (IsXattrUnsupportedError(errno)) {
        return true;
      }
      if ((errno == EPERM || errno == EACCES) &&
          IsProtectedSystemXattr(attr.name)) {
        continue;
      }
      LOG_ERROR("Failed to preserve extended attribute %s on %s: %s",
                attr.name.c_str(), path_utf8.c_str(), std::strerror(errno));
      return false;
    }
  }
  return true;
}
#endif

#if defined(__linux__)
constexpr char kLinuxPosixAclAccessXattr[] = "system.posix_acl_access";

enum class LinuxPosixAclState { kUnsupported, kAbsent, kPresent };

bool ReadLinuxPosixAccessAcl(ailego::File::NativeHandle fd,
                             LinuxPosixAclState *out_state,
                             std::vector<char> *out_bytes) {
  *out_state = LinuxPosixAclState::kUnsupported;
  out_bytes->clear();
  for (int attempt = 0; attempt < 4; ++attempt) {
    const ssize_t val_size =
        ::fgetxattr(fd, kLinuxPosixAclAccessXattr, nullptr, 0);
    if (val_size < 0) {
      if (IsXattrMissingError(errno)) {
        *out_state = LinuxPosixAclState::kAbsent;
        return true;
      }
      if (IsXattrUnsupportedError(errno)) {
        *out_state = LinuxPosixAclState::kUnsupported;
        return true;
      }
      return false;
    }
    out_bytes->resize(static_cast<size_t>(val_size));
    if (val_size == 0) {
      *out_state = LinuxPosixAclState::kPresent;
      return true;
    }
    const ssize_t actual = ::fgetxattr(fd, kLinuxPosixAclAccessXattr,
                                       out_bytes->data(), out_bytes->size());
    if (actual >= 0) {
      out_bytes->resize(static_cast<size_t>(actual));
      *out_state = LinuxPosixAclState::kPresent;
      return true;
    }
    if (errno == ERANGE) continue;
    if (IsXattrMissingError(errno)) {
      out_bytes->clear();
      *out_state = LinuxPosixAclState::kAbsent;
      return true;
    }
    if (IsXattrUnsupportedError(errno)) {
      out_bytes->clear();
      *out_state = LinuxPosixAclState::kUnsupported;
      return true;
    }
    return false;
  }
  return false;
}

bool RestoreLinuxPosixAccessAclAndMode(int staged_fd,
                                       const std::string &staged_utf8,
                                       LinuxPosixAclState state,
                                       const std::vector<char> &acl_bytes,
                                       mode_t target_mode) {
  if (state == LinuxPosixAclState::kAbsent) {
    const ssize_t staged_acl_size =
        ::fgetxattr(staged_fd, kLinuxPosixAclAccessXattr, nullptr, 0);
    if (staged_acl_size >= 0) {
      if (int &fail = testing::acl_restore_failures(); fail > 0) {
        --fail;
        LOG_ERROR("Injected ACL clear failure on staged file %s",
                  staged_utf8.c_str());
        return false;
      }
      if (::fremovexattr(staged_fd, kLinuxPosixAclAccessXattr) != 0 &&
          !IsXattrMissingError(errno) && !IsXattrUnsupportedError(errno)) {
        LOG_ERROR("Failed to clear inherited ACL on staged file %s: %s",
                  staged_utf8.c_str(), std::strerror(errno));
        return false;
      }
    } else if (!IsXattrMissingError(errno) && !IsXattrUnsupportedError(errno)) {
      LOG_ERROR("Failed to inspect ACL on staged file %s: %s",
                staged_utf8.c_str(), std::strerror(errno));
      return false;
    }
    if (::fchmod(staged_fd, target_mode) != 0) {
      LOG_ERROR("Failed to restore permissions on staged file %s: %s",
                staged_utf8.c_str(), std::strerror(errno));
      return false;
    }
    return true;
  }

  if (::fchmod(staged_fd, target_mode) != 0) {
    LOG_ERROR("Failed to restore permissions on staged file %s: %s",
              staged_utf8.c_str(), std::strerror(errno));
    return false;
  }
  if (state == LinuxPosixAclState::kPresent) {
    if (int &fail = testing::acl_restore_failures(); fail > 0) {
      --fail;
      LOG_ERROR("Injected ACL restore failure on staged file %s",
                staged_utf8.c_str());
      return false;
    }
    const void *data = acl_bytes.empty() ? "" : acl_bytes.data();
    if (::fsetxattr(staged_fd, kLinuxPosixAclAccessXattr, data, acl_bytes.size(),
                    0) != 0) {
      LOG_ERROR(
          "Failed to restore POSIX access ACL on staged file %s: %s; leaving "
          "existing target intact",
          staged_utf8.c_str(), std::strerror(errno));
      return false;
    }
    if ((target_mode & 07000) != 0 && ::fchmod(staged_fd, target_mode) != 0) {
      LOG_ERROR("Failed to restore special mode bits on staged file %s: %s",
                staged_utf8.c_str(), std::strerror(errno));
      return false;
    }
  }
  return true;
}
#endif

#if defined(__APPLE__)
bool CheckDarwinAccessX(const std::string &path_utf8, int flags) {
  if (path_utf8.empty()) return false;
  const size_t name_bytes = path_utf8.size() + 1;
  const size_t total_bytes = sizeof(struct accessx_descriptor) + name_bytes;
  if (total_bytes > ACCESSX_MAX_TABLESIZE) return false;
  std::vector<char> buf(total_bytes, '\0');
  struct accessx_descriptor desc {};
  desc.ad_name_offset = static_cast<unsigned int>(sizeof(desc));
  desc.ad_flags = flags;
  std::memcpy(buf.data(), &desc, sizeof(desc));
  std::memcpy(buf.data() + sizeof(desc), path_utf8.c_str(), name_bytes);
  int result = 0;
  if (::accessx_np(
          reinterpret_cast<const struct accessx_descriptor *>(buf.data()),
          total_bytes, &result, ::geteuid()) != 0) {
    return errno != EACCES && errno != EPERM;
  }
  return result == 0;
}
#endif

// Returns false when we can detect upfront that staging or cleanup/replacement
// inside parent_utf8 is forbidden (e.g., sticky directory for another owner's
// file or macOS delete_child/delete ACL denial), avoiding leaked empty staging
// directories in parent_utf8.
bool CanStageAndReplaceInParent(const std::string &parent_utf8,
                                const std::string &dest_utf8) {
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat parent_st {};
  struct stat dest_st {};
  if (::stat(parent_utf8.c_str(), &parent_st) == 0 &&
      ::stat(dest_utf8.c_str(), &dest_st) == 0) {
    const uid_t euid = ::geteuid();
    if ((parent_st.st_mode & S_ISVTX) != 0 && dest_st.st_uid != euid &&
        parent_st.st_uid != euid) {
      return false;
    }
  }
#if defined(__APPLE__)
  // Require both creating and removing children in parent_utf8 so StagedPath's
  // private directory can always be cleaned up, plus delete permission on dest.
  if (!CheckDarwinAccessX(parent_utf8, _RMFILE_OK | _APPEND_OK | _WRITE_OK)) {
    return false;
  }
  if (!CheckDarwinAccessX(dest_utf8, _DELETE_OK)) {
    return false;
  }
#endif
#else
  (void)parent_utf8;
  (void)dest_utf8;
#endif
  return true;
}

#if !defined(_WIN32) && !defined(_WIN64)
bool ClearAndVerifyNoStagingAcl(int fd, const std::string &path_utf8,
                                bool is_directory) {
#if defined(__linux__)
  const char *xattr_names[2] = {nullptr, nullptr};
  size_t count = 0;
  if (is_directory) {
    xattr_names[count++] = "system.posix_acl_default";
  }
  xattr_names[count++] = kLinuxPosixAclAccessXattr;
  for (size_t i = 0; i < count; ++i) {
    const char *name = xattr_names[i];
    const ssize_t sz = ::fgetxattr(fd, name, nullptr, 0);
    if (sz >= 0) {
      if (int &fail = testing::acl_restore_failures(); fail > 0) {
        --fail;
        LOG_ERROR("Injected staging ACL clear failure (%s) on %s", name,
                  path_utf8.c_str());
        return false;
      }
      if (::fremovexattr(fd, name) != 0 && !IsXattrMissingError(errno) &&
          !IsXattrUnsupportedError(errno)) {
        LOG_ERROR("Failed to clear inherited staging ACL (%s) on %s: %s", name,
                  path_utf8.c_str(), std::strerror(errno));
        return false;
      }
      const ssize_t verify_sz = ::fgetxattr(fd, name, nullptr, 0);
      if (verify_sz >= 0 || (!IsXattrMissingError(errno) &&
                             !IsXattrUnsupportedError(errno))) {
        LOG_ERROR("Staging path %s still retains ACL (%s) after clearing",
                  path_utf8.c_str(), name);
        return false;
      }
    } else if (!IsXattrMissingError(errno) && !IsXattrUnsupportedError(errno)) {
      LOG_ERROR("Failed to inspect staging ACL (%s) on %s: %s", name,
                path_utf8.c_str(), std::strerror(errno));
      return false;
    }
  }
#elif defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
  (void)is_directory;
  errno = 0;
  acl_t existing = ::acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
  if (existing != nullptr) {
    ::acl_free(existing);
    if (int &fail = testing::acl_restore_failures(); fail > 0) {
      --fail;
      LOG_ERROR("Injected staging ACL clear failure on %s", path_utf8.c_str());
      return false;
    }
    acl_t empty = ::acl_init(0);
    if (empty == nullptr) {
      return false;
    }
    const int rc = ::acl_set_fd_np(fd, empty, ACL_TYPE_EXTENDED);
    const int err = errno;
    ::acl_free(empty);
    if (rc != 0) {
      LOG_ERROR("Failed to clear inherited staging ACL on %s: %s",
                path_utf8.c_str(), std::strerror(err));
      return false;
    }
    errno = 0;
    acl_t verify = ::acl_get_fd_np(fd, ACL_TYPE_EXTENDED);
    if (verify != nullptr) {
      ::acl_free(verify);
      LOG_ERROR("Staging path %s still retains extended ACL after clearing",
                path_utf8.c_str());
      return false;
    }
    if (errno != 0 && errno != ENOENT && errno != ENOTSUP &&
        errno != EOPNOTSUPP) {
      LOG_ERROR("Failed to verify cleared staging ACL on %s: %s",
                path_utf8.c_str(), std::strerror(errno));
      return false;
    }
  } else if (errno != 0 && errno != ENOENT && errno != ENOTSUP &&
             errno != EOPNOTSUPP) {
    LOG_ERROR("Failed to inspect staging ACL on %s: %s", path_utf8.c_str(),
              std::strerror(errno));
    return false;
  }
#else
  (void)fd;
  (void)path_utf8;
  (void)is_directory;
#endif
  return true;
}

bool RestrictStagingDirectoryPermissions(const std::string &dir_utf8) {
  const int dir_fd =
      ::open(dir_utf8.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dir_fd < 0) {
    LOG_ERROR("Failed to open staging directory %s to restrict permissions: %s",
              dir_utf8.c_str(), std::strerror(errno));
    return false;
  }
  AILEGO_DEFER([&] { ::close(dir_fd); });
  if (!ClearAndVerifyNoStagingAcl(dir_fd, dir_utf8, /*is_directory=*/true)) {
    return false;
  }
  struct stat st {};
  if (::fstat(dir_fd, &st) != 0) {
    LOG_ERROR("Failed to stat staging directory %s: %s", dir_utf8.c_str(),
              std::strerror(errno));
    return false;
  }
  const mode_t desired = (st.st_mode & S_ISGID) | S_IRWXU;
  if ((st.st_mode & 0777) != S_IRWXU && ::fchmod(dir_fd, desired) != 0) {
    LOG_ERROR("Failed to enforce 0700 on staging directory %s: %s",
              dir_utf8.c_str(), std::strerror(errno));
    return false;
  }
  if (::fstat(dir_fd, &st) != 0 || (st.st_mode & 0777) != S_IRWXU) {
    LOG_ERROR("Staging directory %s effective mode (0%04o) is not 0700",
              dir_utf8.c_str(), static_cast<unsigned>(st.st_mode & 0777));
    return false;
  }
  return true;
}
#endif

int PrecreateRestrictedStagingFile(const std::string &staging_utf8) {
  ailego::File file;
  if (!file.create_exclusive(staging_utf8.c_str())) {
    LOG_ERROR("Failed to create staged output file %s: %s",
              staging_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
#if !defined(_WIN32) && !defined(_WIN64)
  // Clear any inherited ACL and enforce 0600 on the exclusive fd before any
  // index bytes are written, then verify the effective mode.
  const bool acl_ok = ClearAndVerifyNoStagingAcl(
      file.native_handle(), staging_utf8, /*is_directory=*/false);
  if (!acl_ok) {
    file.close();
    return core::IndexError_CreateFile;
  }
  const bool chmod_ok =
      (::fchmod(file.native_handle(), S_IRUSR | S_IWUSR) == 0);
  const int chmod_err = errno;
  struct stat verify_st {};
  const bool stat_ok =
      chmod_ok && (::fstat(file.native_handle(), &verify_st) == 0);
  const int stat_err = errno;
  file.close();
  if (!chmod_ok) {
    LOG_ERROR("Failed to set 0600 permissions on staged file %s: %s",
              staging_utf8.c_str(), std::strerror(chmod_err));
    return core::IndexError_CreateFile;
  }
  if (!stat_ok || (verify_st.st_mode & 0777) != (S_IRUSR | S_IWUSR)) {
    LOG_ERROR("Staged file %s effective mode (0%04o) is not 0600: %s",
              staging_utf8.c_str(),
              static_cast<unsigned>(verify_st.st_mode & 0777),
              stat_ok ? "mode mismatch" : std::strerror(stat_err));
    return core::IndexError_CreateFile;
  }
#else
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
#endif
  return 0;
}

bool PrepareRestrictedStagingTarget(
    const std::string &directory_utf8,
    std::unique_ptr<ailego::StagedPath> *out_staged,
    bool *out_parent_unwritable = nullptr) {
  if (out_parent_unwritable) *out_parent_unwritable = false;
  auto candidate = std::make_unique<ailego::StagedPath>();
  if (!candidate->prepare_in_directory(directory_utf8)) {
    if (out_parent_unwritable) {
#if !defined(_WIN32) && !defined(_WIN64)
      *out_parent_unwritable =
          (errno == EACCES || errno == EPERM || errno == EROFS);
#else
      const DWORD err = ::GetLastError();
      *out_parent_unwritable =
          (err == ERROR_ACCESS_DENIED || err == ERROR_WRITE_PROTECT);
#endif
    }
    return false;
  }
#if !defined(_WIN32) && !defined(_WIN64)
  const std::string staging_dir_utf8 = ailego::FileHelper::PathToUtf8(
      ailego::FileHelper::PathFromUtf8(candidate->path()).parent_path());
  if (!RestrictStagingDirectoryPermissions(staging_dir_utf8)) {
    // Release now so the empty private directory is cleaned up immediately.
    candidate.reset();
    return false;
  }
#endif
  if (PrecreateRestrictedStagingFile(candidate->path()) != 0) {
    // Release now so the empty private directory is cleaned up immediately.
    candidate.reset();
    return false;
  }
  *out_staged = std::move(candidate);
  return true;
}

bool QueryStagedFileSize(const ailego::File &staged_file,
                         const std::string &staged_utf8, uint64_t *out_size) {
  *out_size = 0;
  if (int &fail = testing::staged_size_query_failures(); fail > 0) {
    --fail;
    LOG_ERROR("Injected staged file size query failure on %s",
              staged_utf8.c_str());
    return false;
  }
  uint64_t size = 0;
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat st {};
  if (::fstat(staged_file.native_handle(), &st) != 0) {
    LOG_ERROR("Failed to stat staged index %s: %s", staged_utf8.c_str(),
              std::strerror(errno));
    return false;
  }
  if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
    LOG_ERROR("Staged index %s is not a non-empty regular file (size=%lld)",
              staged_utf8.c_str(), static_cast<long long>(st.st_size));
    return false;
  }
  size = static_cast<uint64_t>(st.st_size);
#else
  LARGE_INTEGER li{};
  if (::GetFileType(staged_file.native_handle()) != FILE_TYPE_DISK ||
      !::GetFileSizeEx(staged_file.native_handle(), &li) || li.QuadPart <= 0) {
    LOG_ERROR("Failed to query staged index size for %s: %s",
              staged_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return false;
  }
  size = static_cast<uint64_t>(li.QuadPart);
#endif
  constexpr uint64_t kMinPackagedIndexBytes =
      sizeof(core::IndexFormat::MetaHeader) +
      sizeof(core::IndexFormat::MetaFooter);
  if (size < kMinPackagedIndexBytes) {
    LOG_ERROR("Staged index %s is shorter than minimum package header/footer "
              "(%llu < %llu)",
              staged_utf8.c_str(), static_cast<unsigned long long>(size),
              static_cast<unsigned long long>(kMinPackagedIndexBytes));
    return false;
  }
  *out_size = size;
  return true;
}

int CopyStagedFileToTargetInPlace(
    const std::string &staged_utf8, const fs::path &dest,
    const std::string &dest_utf8,
    const ailego::File::Identity &expected_identity) {
  ailego::File staged_file;
  if (!staged_file.open(staged_utf8.c_str(), /*rdonly=*/true,
                        /*direct=*/false)) {
    LOG_ERROR("Failed to open staged index %s for in-place write-back: %s",
              staged_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_ReadData;
  }
  uint64_t expected_size = 0;
  if (!QueryStagedFileSize(staged_file, staged_utf8, &expected_size)) {
    return core::IndexError_ReadData;
  }

  // Open target without truncation and verify regular file + exact identity on
  // the same handle before crossing the truncation boundary.
  ailego::File target_file;
  if (!OpenSameWritableRegularFile(dest, dest_utf8, expected_identity,
                                   &target_file)) {
    LOG_ERROR("Target %s changed or is no longer a writable regular file",
              dest_utf8.c_str());
    return core::IndexError_CreateFile;
  }

  if (!target_file.truncate(0)) {
    LOG_ERROR("Failed to truncate target %s before in-place write-back: %s",
              dest_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_WriteData;
  }
  target_file.reset();

  char buf[8192];
  uint64_t total_copied = 0;
  while (total_copied < expected_size) {
    const size_t want = static_cast<size_t>(
        (std::min)(static_cast<uint64_t>(sizeof(buf)),
                   expected_size - total_copied));
    const size_t got = staged_file.read(buf, want);
    if (got == 0) {
      LOG_ERROR("Short read from staged index %s (%llu/%llu)",
                staged_utf8.c_str(),
                static_cast<unsigned long long>(total_copied),
                static_cast<unsigned long long>(expected_size));
      return core::IndexError_ReadData;
    }
    size_t written = 0;
    while (written < got) {
      const size_t chunk = target_file.write(buf + written, got - written);
      if (chunk == 0) {
        LOG_ERROR("Short write copying staged index to %s (%llu/%llu)",
                  dest_utf8.c_str(),
                  static_cast<unsigned long long>(total_copied + written),
                  static_cast<unsigned long long>(expected_size));
        return core::IndexError_WriteData;
      }
      written += chunk;
    }
    total_copied += got;
  }
  target_file.close();
  staged_file.close();
  return 0;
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

int PublishDumpedIndex(
    const std::string &target_path, bool dump_reads_external_source,
    const std::function<int(const core::IndexDumper::Pointer &)>
        &write_contents,
    bool allow_in_place_fallback) try {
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
  const std::string dest_utf8 = ailego::FileHelper::PathToUtf8(dest);
  if (!dest_exists) {
    // Scope directory creation to the caller's original request path (never
    // auto-creating missing parent directories behind a dangling symlink),
    // then exclusively create the resolved target so a racing pre-existing file
    // is neither truncated nor deleted on rollback. Register the zero-alloc
    // cleanup guard before creation so handle identity recorded upon open is
    // removed even if header setup, dumping, or packing throws under sustained
    // OOM (closing the handle via abort() first in LIFO order).
    if (requested.has_parent_path()) {
      const fs::path requested_parent = requested.parent_path();
      if (!requested_parent.empty()) {
        ailego::File::MakePath(ailego::FileHelper::PathToUtf8(requested_parent));
      }
    }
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
  if (!dump_reads_external_source) {
    return DumpToPath(target_path, write_contents);
  }

  ailego::File::Identity existing_identity{};
  {
    ailego::File probe;
    if (!OpenWritableRegularFile(dest, dest_utf8, &probe, &existing_identity)) {
      LOG_ERROR("Existing target %s is not a writable regular file",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    probe.close();
  }
  const fs::perms existing_perms =
      existing_status.permissions() & fs::perms::all;
  std::error_code link_ec;
  const std::uintmax_t link_count = fs::hard_link_count(dest, link_ec);
  if (link_ec) {
    LOG_ERROR("Failed to inspect hard-link count for %s: %s",
              target_path.c_str(), link_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  const bool hard_linked = (link_count > 1);
  if (hard_linked && !allow_in_place_fallback) {
    LOG_ERROR("Refusing to replace hard-linked index target %s "
              "(link_count=%ju); leaving existing target and aliases intact",
              target_path.c_str(), static_cast<uintmax_t>(link_count));
    return core::IndexError_Unsupported;
  }

  const fs::path parent =
      dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  const std::string parent_utf8 = ailego::FileHelper::PathToUtf8(parent);

  std::unique_ptr<ailego::StagedPath> staged;
  bool use_in_place_fallback = false;
  if (hard_linked) {
    use_in_place_fallback = true;
  } else if (!CanStageAndReplaceInParent(parent_utf8, dest_utf8)) {
    if (!allow_in_place_fallback) {
      LOG_ERROR("Failed to prepare same-directory staged output for %s; "
                "leaving existing target intact",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    use_in_place_fallback = true;
  } else {
    bool parent_unwritable = false;
    if (!PrepareRestrictedStagingTarget(parent_utf8, &staged,
                                        &parent_unwritable)) {
      if (!allow_in_place_fallback || !parent_unwritable) {
        LOG_ERROR("Failed to prepare same-directory staged output for %s; "
                  "leaving existing target intact",
                  target_path.c_str());
        return core::IndexError_CreateFile;
      }
      use_in_place_fallback = true;
    }
  }

  if (use_in_place_fallback) {
    std::error_code tmp_ec;
    const fs::path temp_dir = fs::temp_directory_path(tmp_ec);
    if (tmp_ec || temp_dir.empty() ||
        !PrepareRestrictedStagingTarget(ailego::FileHelper::PathToUtf8(temp_dir),
                                        &staged)) {
      LOG_ERROR("Failed to prepare private temp staging output for %s; "
                "leaving existing target intact",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
    const int dump_ret = DumpToPath(staged->path(), write_contents);
    if (dump_ret != 0) return dump_ret;
    return CopyStagedFileToTargetInPlace(staged->path(), dest, dest_utf8,
                                         existing_identity);
  }

  const int ret = DumpToPath(staged->path(), write_contents);
  if (ret != 0) return ret;

  // Re-verify via a writable handle that the target is still the exact same
  // single-link regular file before committing, and capture its ownership,
  // mode, ACL presence/absence, and extended attributes while the single
  // verification handle is open.
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat target_stat {};
#endif
#if defined(__linux__)
  LinuxPosixAclState linux_acl_state = LinuxPosixAclState::kUnsupported;
  std::vector<char> linux_acl_bytes;
#endif
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
  enum class MacosAclState { kUnsupported, kAbsent, kPresent };
  MacosAclState macos_acl_state = MacosAclState::kUnsupported;
  acl_t existing_acl = nullptr;
  AILEGO_DEFER([&] {
    if (existing_acl != nullptr) {
      ::acl_free(existing_acl);
      existing_acl = nullptr;
    }
  });
#endif
#if defined(__APPLE__) || defined(__linux__)
  std::vector<ExtendedAttribute> existing_xattrs;
#endif
  {
    ailego::File target_handle;
    if (!OpenSameWritableRegularFile(dest, dest_utf8, existing_identity,
                                     &target_handle)) {
      LOG_ERROR("Target %s changed or is no longer a writable regular file",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
#if !defined(_WIN32) && !defined(_WIN64)
    if (::fstat(target_handle.native_handle(), &target_stat) != 0) {
      LOG_ERROR("Failed to stat existing target %s: %s", target_path.c_str(),
                std::strerror(errno));
      target_handle.close();
      return core::IndexError_CreateFile;
    }
#endif
#if defined(__linux__)
    if (!ReadLinuxPosixAccessAcl(target_handle.native_handle(),
                                 &linux_acl_state, &linux_acl_bytes)) {
      LOG_ERROR("Failed to read POSIX access ACL from %s: %s",
                target_path.c_str(), std::strerror(errno));
      target_handle.close();
      return core::IndexError_CreateFile;
    }
#endif
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
    errno = 0;
    existing_acl =
        ::acl_get_fd_np(target_handle.native_handle(), ACL_TYPE_EXTENDED);
    if (existing_acl != nullptr) {
      macos_acl_state = MacosAclState::kPresent;
    } else if (errno == 0 || errno == ENOENT) {
      macos_acl_state = MacosAclState::kAbsent;
    } else if (errno == ENOTSUP || errno == EOPNOTSUPP) {
      macos_acl_state = MacosAclState::kUnsupported;
    } else {
      LOG_ERROR("Failed to read ACL from %s: %s", target_path.c_str(),
                std::strerror(errno));
      target_handle.close();
      return core::IndexError_CreateFile;
    }
#endif
#if defined(__APPLE__) || defined(__linux__)
    const bool xattrs_ok =
        ReadExtendedAttributes(target_handle.native_handle(), &existing_xattrs);
    target_handle.close();
    if (!xattrs_ok) {
      LOG_ERROR("Failed to read extended attributes from %s",
                target_path.c_str());
      return core::IndexError_CreateFile;
    }
#else
    target_handle.close();
#endif
  }
  std::error_code recheck_link_ec;
  const std::uintmax_t recheck_link_count =
      fs::hard_link_count(dest, recheck_link_ec);
  if (recheck_link_ec) {
    LOG_ERROR("Failed to re-check hard-link count for %s: %s",
              target_path.c_str(), recheck_link_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
  if (recheck_link_count > 1) {
    LOG_ERROR("Target %s became hard-linked (link_count=%ju) before publish; "
              "leaving existing target and aliases intact",
              target_path.c_str(), static_cast<uintmax_t>(recheck_link_count));
    return core::IndexError_Unsupported;
  }

#if !defined(_WIN32) && !defined(_WIN64)
  (void)existing_perms;
  {
    int staged_fd =
        ::open(staged->path().c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (staged_fd < 0) {
      LOG_ERROR("Failed to open staged file %s to restore attributes: %s",
                staged->path().c_str(), std::strerror(errno));
      return core::IndexError_CreateFile;
    }
    AILEGO_DEFER([&] { ::close(staged_fd); });
    struct stat staged_stat {};
    if (::fstat(staged_fd, &staged_stat) != 0) {
      LOG_ERROR("Failed to stat staged file %s: %s", staged->path().c_str(),
                std::strerror(errno));
      return core::IndexError_CreateFile;
    }
    if (staged_stat.st_uid != target_stat.st_uid ||
        staged_stat.st_gid != target_stat.st_gid) {
      const uid_t next_uid = staged_stat.st_uid == target_stat.st_uid
                                 ? static_cast<uid_t>(-1)
                                 : target_stat.st_uid;
      const gid_t next_gid = staged_stat.st_gid == target_stat.st_gid
                                 ? static_cast<gid_t>(-1)
                                 : target_stat.st_gid;
      if (::fchown(staged_fd, next_uid, next_gid) != 0) {
        LOG_ERROR(
            "Failed to preserve ownership (uid=%u gid=%u) on staged file %s: "
            "%s; leaving existing target intact",
            static_cast<unsigned>(target_stat.st_uid),
            static_cast<unsigned>(target_stat.st_gid), staged->path().c_str(),
            std::strerror(errno));
        return core::IndexError_CreateFile;
      }
    }
    const mode_t target_mode = target_stat.st_mode & 07777;
#if defined(__linux__)
    if (!RestoreLinuxPosixAccessAclAndMode(staged_fd, staged->path(),
                                           linux_acl_state, linux_acl_bytes,
                                           target_mode)) {
      return core::IndexError_CreateFile;
    }
#else
    if (::fchmod(staged_fd, target_mode) != 0) {
      LOG_ERROR("Failed to restore permissions on staged file %s: %s",
                staged->path().c_str(), std::strerror(errno));
      return core::IndexError_CreateFile;
    }
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
    if (macos_acl_state == MacosAclState::kPresent) {
      if (int &fail = testing::acl_restore_failures(); fail > 0) {
        --fail;
        LOG_ERROR("Injected ACL restore failure on staged file %s",
                  staged->path().c_str());
        return core::IndexError_CreateFile;
      }
      if (::acl_set_fd_np(staged_fd, existing_acl, ACL_TYPE_EXTENDED) != 0) {
        LOG_ERROR(
            "Failed to restore ACL on staged file %s: %s; leaving existing "
            "target intact",
            staged->path().c_str(), std::strerror(errno));
        return core::IndexError_CreateFile;
      }
    } else if (macos_acl_state == MacosAclState::kAbsent) {
      errno = 0;
      acl_t staged_acl = ::acl_get_fd_np(staged_fd, ACL_TYPE_EXTENDED);
      if (staged_acl != nullptr) {
        ::acl_free(staged_acl);
        if (int &fail = testing::acl_restore_failures(); fail > 0) {
          --fail;
          LOG_ERROR("Injected ACL clear failure on staged file %s",
                    staged->path().c_str());
          return core::IndexError_CreateFile;
        }
        acl_t empty_acl = ::acl_init(0);
        if (empty_acl == nullptr) {
          return core::IndexError_NoMemory;
        }
        AILEGO_DEFER([&] { ::acl_free(empty_acl); });
        if (::acl_set_fd_np(staged_fd, empty_acl, ACL_TYPE_EXTENDED) != 0) {
          LOG_ERROR(
              "Failed to clear inherited ACL on staged file %s: %s; leaving "
              "existing target intact",
              staged->path().c_str(), std::strerror(errno));
          return core::IndexError_CreateFile;
        }
      } else if (errno != 0 && errno != ENOENT && errno != ENOTSUP &&
                 errno != EOPNOTSUPP) {
        LOG_ERROR("Failed to inspect ACL on staged file %s: %s",
                  staged->path().c_str(), std::strerror(errno));
        return core::IndexError_CreateFile;
      }
    }
#endif
#endif
    struct stat final_stat {};
    if (::fstat(staged_fd, &final_stat) != 0) {
      LOG_ERROR("Failed to verify final permissions on staged file %s: %s",
                staged->path().c_str(), std::strerror(errno));
      return core::IndexError_CreateFile;
    }
    if ((final_stat.st_mode & 07777) != target_mode) {
      LOG_ERROR(
          "Final permissions on staged file %s (0%04o) do not match target "
          "mode (0%04o); leaving existing target intact",
          staged->path().c_str(),
          static_cast<unsigned>(final_stat.st_mode & 07777),
          static_cast<unsigned>(target_mode));
      return core::IndexError_CreateFile;
    }
  }
#else
  std::error_code restore_ec;
  fs::permissions(ailego::FileHelper::PathFromUtf8(staged->path()),
                  existing_perms, fs::perm_options::replace, restore_ec);
  if (restore_ec) {
    LOG_ERROR("Failed to restore permissions on staged file %s: %s",
              staged->path().c_str(), restore_ec.message().c_str());
    return core::IndexError_CreateFile;
  }
#endif
#if defined(__APPLE__) || defined(__linux__)
  if (!existing_xattrs.empty() &&
      !ApplyExtendedAttributes(staged->path(), existing_xattrs)) {
    return core::IndexError_CreateFile;
  }
#endif

  bool replaced = false;
  if (int &fail_replace = testing::staged_replace_failures();
      fail_replace > 0) {
    --fail_replace;
  } else {
    replaced = staged->replace(dest_utf8);
  }
  if (replaced) {
    return 0;
  }

  LOG_ERROR("Failed to atomically publish index %s from %s: %s",
            target_path.c_str(), staged->path().c_str(),
            ailego::FileHelper::GetLastErrorString().c_str());
  return core::IndexError_CreateFile;
} catch (const std::bad_alloc &) {
  return core::IndexError_NoMemory;
}

}  // namespace zvec::core_interface
