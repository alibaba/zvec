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
#endif

namespace zvec::core_interface {

namespace testing {
int &staged_replace_failures() {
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

int PrecreateRestrictedStagingFile(const std::string &staging_utf8) {
  ailego::File file;
  if (!file.create_exclusive(staging_utf8.c_str())) {
    LOG_ERROR("Failed to create staged output file %s: %s",
              staging_utf8.c_str(),
              ailego::FileHelper::GetLastErrorString().c_str());
    return core::IndexError_CreateFile;
  }
#if !defined(_WIN32) && !defined(_WIN64)
  // Ensure 0600 on the exclusive fd regardless of process umask (e.g. 0200).
  const bool chmod_ok =
      (::fchmod(file.native_handle(), S_IRUSR | S_IWUSR) == 0);
  const int chmod_err = errno;
  file.close();
  if (!chmod_ok) {
    LOG_ERROR("Failed to set 0600 permissions on staged file %s: %s",
              staging_utf8.c_str(), std::strerror(chmod_err));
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
    std::unique_ptr<ailego::StagedPath> *out_staged) {
  auto candidate = std::make_unique<ailego::StagedPath>();
  if (!candidate->prepare_in_directory(directory_utf8)) {
    return false;
  }
  if (PrecreateRestrictedStagingFile(candidate->path()) != 0) {
    // Release now so the empty private directory is cleaned up immediately.
    candidate.reset();
    return false;
  }
  *out_staged = std::move(candidate);
  return true;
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
        &write_contents) try {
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
  if (link_count > 1) {
    LOG_ERROR("Refusing to replace hard-linked index target %s "
              "(link_count=%ju); leaving existing target and aliases intact",
              target_path.c_str(), static_cast<uintmax_t>(link_count));
    return core::IndexError_Unsupported;
  }

  const fs::path parent =
      dest.has_parent_path() ? dest.parent_path() : fs::path(".");
  const std::string parent_utf8 = ailego::FileHelper::PathToUtf8(parent);

  std::unique_ptr<ailego::StagedPath> staged;
  if (!CanStageAndReplaceInParent(parent_utf8, dest_utf8) ||
      !PrepareRestrictedStagingTarget(parent_utf8, &staged)) {
    LOG_ERROR("Failed to prepare same-directory staged output for %s; "
              "leaving existing target intact",
              target_path.c_str());
    return core::IndexError_CreateFile;
  }

  const int ret = DumpToPath(staged->path(), write_contents);
  if (ret != 0) return ret;

  // Re-verify via a writable handle that the target is still the exact same
  // single-link regular file before committing, and capture its ownership,
  // mode, and extended attributes while the single verification handle is open.
#if !defined(_WIN32) && !defined(_WIN64)
  struct stat target_stat {};
#endif
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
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
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
    errno = 0;
    existing_acl =
        ::acl_get_fd_np(target_handle.native_handle(), ACL_TYPE_EXTENDED);
    if (existing_acl == nullptr && errno != 0 && errno != ENOENT &&
        errno != ENOTSUP && errno != EOPNOTSUPP) {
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
    if (::fchmod(staged_fd, target_mode) != 0) {
      LOG_ERROR("Failed to restore permissions on staged file %s: %s",
                staged->path().c_str(), std::strerror(errno));
      return core::IndexError_CreateFile;
    }
#if defined(ZVEC_STAGED_PUBLISH_MACOS_ACL)
    if (existing_acl != nullptr &&
        ::acl_set_fd_np(staged_fd, existing_acl, ACL_TYPE_EXTENDED) != 0) {
      LOG_ERROR(
          "Failed to restore ACL on staged file %s: %s; leaving existing "
          "target intact",
          staged->path().c_str(), std::strerror(errno));
      return core::IndexError_CreateFile;
    }
#endif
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
