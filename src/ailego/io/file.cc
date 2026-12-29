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

#include <atomic>
#include <chrono>
#include <limits>
#include <ailego/io/temporary_file.h>
#include <ailego/pattern/defer.h>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/logger/logger.h>
#if !defined(_WIN64) && !defined(_WIN32)
#include <sys/mman.h>
#include <sys/stat.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>
#else
#include <Windows.h>
#include <cstring>
#include <string>
#endif

namespace zvec {
namespace ailego {

namespace {

size_t FileMappingOffsetAlignment() {
#if defined(_WIN32)
  static const size_t granularity = [] {
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    return info.dwAllocationGranularity;
  }();
  return granularity;
#else
  return MemoryLimitPool::page_buffer_size();
#endif
}

size_t MappedPageBytes(size_t bytes, size_t prefix) {
  const size_t page = MemoryLimitPool::page_buffer_size();
  if (!bytes ||
      bytes > (std::numeric_limits<size_t>::max)() - prefix - (page - 1)) {
    return 0;
  }
  return ((prefix + bytes + page - 1) / page) * page;
}

size_t ReserveMappedPages(size_t bytes, size_t page_offset = 0) {
  const size_t rounded = MappedPageBytes(bytes, page_offset);
  if (!rounded) return 0;
  auto &pool = MemoryLimitPool::get_instance();
  return pool.try_reserve_materialization(rounded) ? rounded : 0;
}

size_t ReserveMappedPages(const void *addr, size_t bytes) {
  return ReserveMappedPages(bytes, reinterpret_cast<uintptr_t>(addr) %
                                       MemoryLimitPool::page_buffer_size());
}

void FinishMappedPages(size_t bytes, bool materialized) {
  if (!bytes) return;
#if defined(_WIN64) || defined(_WIN32)
  const auto error = ::GetLastError();
#else
  const int error = errno;
#endif
  MemoryLimitPool::get_instance().finish_materialization(bytes, materialized);
#if defined(_WIN64) || defined(_WIN32)
  ::SetLastError(error);
#else
  errno = error;
#endif
}

}  // namespace

bool File::DeleteIfSame(const std::string &path,
                        const Identity &identity) noexcept {
  return DeleteIfSameAt(-1, path, identity);
}

bool File::close_checked() {
  if (!is_valid()) return true;
  const auto handle = native_handle_;
  native_handle_ = InvalidHandle;
#if defined(_WIN32) || defined(_WIN64)
  return ::CloseHandle(handle) != 0;
#else
  // A failed close can already have released the descriptor. Retrying could
  // close an unrelated file opened by another thread.
  return ::close(handle) == 0;
#endif
}

size_t File::MemoryMapFootprint(size_t offset, size_t len) {
  return MappedPageBytes(len, offset % FileMappingOffsetAlignment());
}

bool File::TryMemoryUnmapFile(void *addr, size_t len, size_t offset) {
  const size_t alignment = FileMappingOffsetAlignment();
  const size_t excess = offset % alignment;
  if (!addr || !len ||
      reinterpret_cast<uintptr_t>(addr) % alignment != excess ||
      len > (std::numeric_limits<size_t>::max)() - excess) {
    return false;
  }
  return TryMemoryUnmap(static_cast<char *>(addr) - excess, len + excess);
}

bool File::create_temporary(std::filesystem::path parent,
                            TemporaryPath &scratch, std::error_code &error,
                            bool *creation_started) {
  if (creation_started) *creation_started = false;
  if (is_valid() || !scratch.path.empty() || scratch.parent_fd >= 0) {
    error = std::make_error_code(std::errc::invalid_argument);
    return false;
  }
#if defined(_WIN32)
  // Reopening after seal must not depend on the current working directory.
  if (!parent.is_absolute()) {
    parent = parent.empty() ? std::filesystem::current_path(error)
                            : std::filesystem::absolute(parent, error);
    if (error) return false;
  }
#endif
  // Caller-owned parents can be missing when scratch precedes the index dump.
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, error);
    if (error) return false;
  }
  // Keep the parent across name collisions within this call only. Roll back
  // before closing the owner, including on allocation failure during a retry.
  bool ready = false;
  const auto rollback = ScopeGuard::Make([&] {
    if (creation_started) *creation_started = !scratch.path.empty();
    if (ready) return;
#if !defined(_WIN32)
    UnlinkTemporary(scratch, /*final_attempt=*/true);
    scratch.directory.clear();
    scratch.directory_identity = {};
#endif
    close_checked();
    scratch.path.clear();
    scratch.identity = {};
  });
  static std::atomic<uint64_t> sequence{0};
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  for (size_t attempt = 0; attempt < 64; ++attempt) {
    const auto unique = sequence.fetch_add(1, std::memory_order_relaxed);
    const auto name = ".zvec-buffer-build-" + std::to_string(stamp) + "-" +
                      std::to_string(unique);
    if (create_scratch_file(parent, name, scratch, error)) {
      ready = true;
      error.clear();
      return true;
    }
    if (!scratch.path.empty() || error != std::errc::file_exists) return false;
  }
  return false;
}

#if !defined(_WIN64) && !defined(_WIN32)

template <typename Operation>
static int RetryOnEintr(Operation op) {
  int result;
  do {
    result = op();
  } while (result == -1 && errno == EINTR);
  return result;
}

static void LogTemporaryCleanupFailure(const char *path, int code) noexcept {
  try {
    LOG_WARN("Could not clean up temporary entry %s, errno=%d", path, code);
  } catch (...) {
    // Logging must not interrupt rollback.
  }
}

static File::Identity StatIdentity(const struct stat &st) {
  return {static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino),
          true};
}

// Preserve the first hard error. A second query on the still-open descriptor
// can recover the identity for rollback, never for continuing initialization.
static int StatCreated(int fd, struct stat &st, File::Identity &identity,
                       const char *path) {
  const auto query = [&] {
    if (auto hook = internal::temporary_fstat_for_test) return hook(fd, &st);
    return ::fstat(fd, &st);
  };
  const int code = RetryOnEintr(query) == 0 ? 0 : errno;
  if (code && RetryOnEintr(query) != 0) {
    LogTemporaryCleanupFailure(path, errno);
    return code;
  }
  identity = StatIdentity(st);
  return code;
}

static File::Identity IdentifyHandle(File::NativeHandle handle,
                                     bool require_empty) {
  struct stat st {};
  if (::fstat(handle, &st) != 0 || (require_empty && st.st_size != 0)) {
    return {};
  }
  return StatIdentity(st);
}

File::Identity File::IdentifyPath(const std::string &path) {
  struct stat st {};
  if (::lstat(path.c_str(), &st) != 0) return {};
  return {static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino),
          true};
}

// Keep the caller's directory anchor and never follow a replacement symlink.
// POSIX has no atomic compare-and-unlink, so callers still need a private
// directory or external serialization against concurrent renames.
static bool UnlinkIfSameAt(int dir_fd, const char *path,
                           const File::Identity &identity,
                           bool directory) noexcept {
  if (!identity.valid) return false;
  const int result = RetryOnEintr([&] {
    struct stat st {};
    if (::fstatat(dir_fd, path, &st, AT_SYMLINK_NOFOLLOW) != 0) return -1;
    if (!(StatIdentity(st) == identity)) return 0;
    return ::unlinkat(dir_fd, path, directory ? AT_REMOVEDIR : 0);
  });
  return result == 0 || errno == ENOENT;
}

bool File::DeleteIfSameAt(int dir_fd, const std::string &path,
                          const Identity &identity, bool directory) noexcept {
  return UnlinkIfSameAt(dir_fd == -1 ? AT_FDCWD : dir_fd, path.c_str(),
                        identity, directory);
}

static void UnlinkTemporaryEntry(int dir_fd, const char *path,
                                 File::Identity &identity, bool directory,
                                 bool final_attempt) noexcept {
  if (!identity.valid) return;
  // Early unlink can defer a failure to teardown. On rollback or teardown
  // retry once before giving up the anchor, rechecking identity each time.
  const int attempts = final_attempt ? 2 : 1;
  for (int i = 0; i < attempts; ++i) {
    if (UnlinkIfSameAt(dir_fd, path, identity, directory)) {
      identity = {};
      return;
    }
  }
  if (final_attempt) LogTemporaryCleanupFailure(path, errno);
}

static inline int OpenSafely(const char *path, int flags) {
  // Set close-on-exec atomically with open: a later fcntl can race with a
  // concurrent process launch and leave the child holding collection locks.
  flags |= O_CLOEXEC;
  int fd = open(path, flags, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
  while (fd == -1 && errno == EINTR) {
    fd = open(path, flags, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
  }
  return fd;
}

static inline void CloseSafely(int fd) {
  int ret = close(fd);
  while (ret == -1 && errno == EINTR) {
    ret = close(fd);
  }
}

static inline ssize_t ReadSafely(int fd, void *buf, size_t count) {
  ssize_t ret = read(fd, buf, count);
  while (ret == -1 && errno == EINTR) {
    ret = read(fd, buf, count);
  }
  return ret;
}

static inline ssize_t PreadSafely(int fd, void *buf, size_t count,
                                  ssize_t offset) {
  ssize_t ret = pread(fd, buf, count, offset);
  while (ret == -1 && errno == EINTR) {
    ret = pread(fd, buf, count, offset);
  }
  return ret;
}

static inline ssize_t WriteSafely(int fd, const void *buf, size_t count) {
  ssize_t ret = write(fd, buf, count);
  while (ret == -1 && errno == EINTR) {
    ret = write(fd, buf, count);
  }
  return ret;
}

static inline ssize_t PwriteSafely(int fd, const void *buf, size_t count,
                                   ssize_t offset) {
  ssize_t ret = pwrite(fd, buf, count, offset);
  while (ret == -1 && errno == EINTR) {
    ret = pwrite(fd, buf, count, offset);
  }
  return ret;
}

static inline size_t ReadAll(int fd, void *buf, size_t count) {
  size_t rdlen = 0;
  while (rdlen < count) {
    ssize_t ret = ReadSafely(fd, (char *)buf + rdlen, count - rdlen);
    if (ret <= 0) {
      break;
    }
    rdlen += ret;
  }
  return rdlen;
}

static inline size_t PreadAll(int fd, void *buf, size_t count, ssize_t offset) {
  size_t rdlen = 0;
  while (rdlen < count) {
    ssize_t ret =
        PreadSafely(fd, (char *)buf + rdlen, count - rdlen, offset + rdlen);
    if (ret <= 0) {
      break;
    }
    rdlen += ret;
  }
  return rdlen;
}

static inline size_t WriteAll(int fd, const void *buf, size_t count) {
  size_t wrlen = 0;
  while (wrlen < count) {
    ssize_t ret = WriteSafely(fd, (const char *)buf + wrlen, count - wrlen);
    if (ret <= 0) {
      break;
    }
    wrlen += ret;
  }
  return wrlen;
}

static inline size_t PwriteAll(int fd, const void *buf, size_t count,
                               ssize_t offset) {
  size_t wrlen = 0;
  while (wrlen < count) {
    ssize_t ret = PwriteSafely(fd, (const char *)buf + wrlen, count - wrlen,
                               offset + wrlen);
    if (ret <= 0) {
      break;
    }
    wrlen += ret;
  }
  return wrlen;
}

bool File::create(const char *path, size_t len, bool direct) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);

  // Try opening or creating a file
  int flags = O_RDWR | O_CREAT;
#ifdef O_DIRECT
  if (direct) {
    flags |= O_DIRECT;
  }
#else
  (void)direct;
#endif

  int fd = OpenSafely(path, flags);
  ailego_false_if_lt_zero(fd);

#ifdef F_NOCACHE
  // Direct IO canonical solution for Mac OSX
  if (direct) {
    ailego_false_if_ne_zero(fcntl(fd, F_NOCACHE, 1));
  }
#endif

  // Truncate the file to the specified size
  ailego_do_if_ne_zero(ftruncate(fd, len)) {
    CloseSafely(fd);
    return false;
  }

  read_only_ = false;
  native_handle_ = fd;
  return true;
}

bool File::create_exclusive(const char *path) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);
  int fd = OpenSafely(path, O_RDWR | O_CREAT | O_EXCL);
  ailego_false_if_lt_zero(fd);
  read_only_ = false;
  native_handle_ = fd;
  return true;
}

bool File::create_exclusive_at(int dir_fd, const char *path) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && dir_fd >= 0 &&
                        path);
  const int fd = RetryOnEintr([&] {
    return ::openat(dir_fd, path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC,
                    S_IRUSR | S_IWUSR);
  });
  ailego_false_if_lt_zero(fd);
  // Restore 0600 on the exclusive handle so reopening the private file with
  // O_RDWR succeeds even under restrictive process umasks (e.g. umask 0200).
  if (RetryOnEintr([&] { return ::fchmod(fd, S_IRUSR | S_IWUSR); }) != 0) {
    const int err = errno;
    Identity created;
    struct stat st {};
    StatCreated(fd, st, created, path);
    UnlinkTemporaryEntry(dir_fd, path, created, /*directory=*/false,
                         /*final_attempt=*/true);
    ::close(fd);
    errno = err;
    return false;
  }
  read_only_ = false;
  native_handle_ = fd;
  return true;
}

bool File::create_scratch_file(const std::filesystem::path &parent,
                               const std::string &name, TemporaryPath &scratch,
                               std::error_code &error) {
  // Keep relative parents relative, even when the cwd exceeds PATH_MAX.
#if defined(O_SEARCH)
  constexpr int kAccess = O_SEARCH;
#elif defined(O_PATH)
  constexpr int kAccess = O_PATH;
#else
  constexpr int kAccess = O_RDONLY;
#endif
  auto fail = [&](int code) {
    error.assign(code, std::generic_category());
    return false;
  };
  scratch.directory = name;
  auto &parent_fd = scratch.parent_fd;
  if (parent_fd < 0) {
    parent_fd = RetryOnEintr([&] {
      return ::open(parent.empty() ? "." : parent.c_str(),
                    kAccess | O_DIRECTORY | O_CLOEXEC);
    });
    if (parent_fd < 0) return fail(errno);
  }
  auto path = name + "/data";
  if (RetryOnEintr(
          [&] { return ::mkdirat(parent_fd, name.c_str(), S_IRWXU); }) != 0) {
    return fail(errno);
  }
  scratch.path = std::move(path);

  // Restore owner access under a restrictive umask, preserving inherited
  // setgid.
  struct stat st {};
  const int fd = RetryOnEintr([&] {
    return ::openat(parent_fd, name.c_str(),
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  });
  const int open_error = errno;
  if (fd >= 0) {
    AILEGO_DEFER([&] { ::close(fd); });
    const int code =
        StatCreated(fd, st, scratch.directory_identity, name.c_str());
    if (code) return fail(code);
    if (!S_ISDIR(st.st_mode)) return fail(ENOTDIR);
    const mode_t desired = (st.st_mode & S_ISGID) | S_IRWXU;
    if ((st.st_mode & S_IRWXU) != S_IRWXU &&
        RetryOnEintr([&] { return ::fchmod(fd, desired); }) != 0) {
      return fail(errno);
    }
  } else {
    // Even on EMFILE we need the identity to roll back the empty directory.
    if (RetryOnEintr([&] {
          return ::fstatat(parent_fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW);
        }) != 0) {
      const int code = errno;
      LogTemporaryCleanupFailure(name.c_str(), code);
      return fail(code);
    }
    if (!S_ISDIR(st.st_mode)) return fail(ENOTDIR);
    scratch.directory_identity = StatIdentity(st);
    if (open_error != EACCES) return fail(open_error);
    const mode_t desired = (st.st_mode & S_ISGID) | S_IRWXU;
    if (RetryOnEintr([&] {
          return ::fchmodat(parent_fd, name.c_str(), desired, 0);
        }) != 0)
      return fail(errno);
  }
  if (!create_exclusive_at(parent_fd, scratch.path.c_str())) return fail(errno);
  const int code =
      StatCreated(native_handle_, st, scratch.identity, scratch.path.c_str());
  if (code) return fail(code);
  return true;
}

void File::UnlinkTemporary(TemporaryPath &scratch,
                           bool final_attempt) noexcept {
  if (scratch.parent_fd < 0) return;
  UnlinkTemporaryEntry(scratch.parent_fd, scratch.path.c_str(),
                       scratch.identity, /*directory=*/false, final_attempt);
  if (!scratch.identity.valid) {
    UnlinkTemporaryEntry(scratch.parent_fd, scratch.directory.c_str(),
                         scratch.directory_identity, /*directory=*/true,
                         final_attempt);
  }
  if (final_attempt || !scratch.directory_identity.valid) {
    ::close(scratch.parent_fd);
    scratch.parent_fd = -1;
  }
}

void File::detach_temporary(TemporaryPath &scratch,
                            bool final_attempt) noexcept {
  UnlinkTemporary(scratch, final_attempt);
  close();
}

bool File::open_at(int dir_fd, const char *path, bool rdonly, bool direct) {
  if (dir_fd == -1) return open(path, rdonly, direct);
  ailego_false_if_false(native_handle_ == File::InvalidHandle && dir_fd >= 0 &&
                        path);
  int flags = (rdonly ? O_RDONLY : O_RDWR) | O_CLOEXEC;
#ifdef O_DIRECT
  if (direct) {
    flags |= O_DIRECT;
  }
#else
  (void)direct;
#endif
  int fd = ::openat(dir_fd, path, flags, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH);
  ailego_false_if_lt_zero(fd);
#ifdef F_NOCACHE
  if (direct) {
    ailego_false_if_ne_zero(fcntl(fd, F_NOCACHE, 1));
  }
#endif
  read_only_ = rdonly;
  native_handle_ = fd;
  return true;
}

bool File::open(const char *path, bool rdonly, bool direct) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);

  // Try opening the file
  int flags = rdonly ? O_RDONLY : O_RDWR;
#ifdef O_DIRECT
  if (direct) {
    flags |= O_DIRECT;
  }
#else
  (void)direct;
#endif

  int fd = OpenSafely(path, flags);
  ailego_false_if_lt_zero(fd);

#ifdef F_NOCACHE
  // Direct IO canonical solution for Mac OSX
  if (direct) {
    ailego_false_if_ne_zero(fcntl(fd, F_NOCACHE, 1));
  }
#endif

  read_only_ = rdonly;
  native_handle_ = fd;
  return true;
}

void File::close() {
  ailego_return_if_false(native_handle_ != File::InvalidHandle);
  CloseSafely(native_handle_);
  native_handle_ = File::InvalidHandle;
}

void File::reset() {
  ailego_return_if_false(native_handle_ != File::InvalidHandle);
  lseek(native_handle_, 0, SEEK_SET);
}

size_t File::write(const void *data, size_t len) {
  const size_t block_size = 0x40000000u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    size_t wrlen =
        WriteAll(native_handle_, (const uint8_t *)data + total, block_size);
    if (wrlen != block_size) {
      return (total + wrlen);
    }
    total += block_size;
  }
  if (len > 0) {
    total += WriteAll(native_handle_, (const uint8_t *)data + total, len);
  }
  return total;
}

size_t File::write(ssize_t off, const void *data, size_t len) {
  const size_t block_size = 0x40000000u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    size_t wrlen = PwriteAll(native_handle_, (const uint8_t *)data + total,
                             block_size, off + total);
    if (wrlen != block_size) {
      return (total + wrlen);
    }
    total += block_size;
  }
  if (len > 0) {
    total += PwriteAll(native_handle_, (const uint8_t *)data + total, len,
                       off + total);
  }
  return total;
}

size_t File::read(void *buf, size_t len) {
  const size_t block_size = 0x40000000u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    size_t rdlen = ReadAll(native_handle_, (uint8_t *)buf + total, block_size);
    if (rdlen != block_size) {
      return (total + rdlen);
    }
    total += block_size;
  }
  if (len > 0) {
    total += ReadAll(native_handle_, (uint8_t *)buf + total, len);
  }
  return total;
}

size_t File::read(ssize_t off, void *buf, size_t len) {
  const size_t block_size = 0x40000000u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    size_t rdlen = PreadAll(native_handle_, (uint8_t *)buf + total, block_size,
                            off + total);
    if (rdlen != block_size) {
      return (total + rdlen);
    }
    total += block_size;
  }
  if (len > 0) {
    total += PreadAll(native_handle_, (uint8_t *)buf + total, len, off + total);
  }
  return total;
}

bool File::flush() {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);
  return (fsync(native_handle_) == 0);
}

bool File::seek(ssize_t off, Origin origin) {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);
  ailego_false_if_false(lseek(native_handle_, off, (int)origin) != (off_t)-1);
  return true;
}

bool File::truncate(size_t len) {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);
  ailego_false_if_ne_zero(ftruncate(native_handle_, (off_t)len));
  return true;
}

size_t File::size() const {
  struct stat fs;
  ailego_zero_if_false(native_handle_ != File::InvalidHandle &&
                       fstat(native_handle_, &fs) == 0);
  return (fs.st_size);
}

ssize_t File::offset() const {
  off_t off;
  ailego_zero_if_false(native_handle_ != File::InvalidHandle &&
                       (off = lseek(native_handle_, 0, SEEK_CUR)) != -1);
  return off;
}

void *File::MemoryMap(NativeHandle handle, ssize_t off, size_t len, int opts) {
  if (off < 0 || len == 0) {
    errno = EINVAL;
    return nullptr;
  }
  // A file can have been written on a machine with a smaller page size.
  // Keep the logical offset independent of the OS mapping boundary.
  const size_t excess = static_cast<size_t>(off) % FileMappingOffsetAlignment();
  if (len > std::numeric_limits<size_t>::max() - excess ||
      ((opts & File::MMAP_HUGE_PAGE) && excess != 0)) {
    errno = EINVAL;
    return nullptr;
  }
  int prot =
      ((opts & File::MMAP_READONLY) ? PROT_READ : PROT_READ | PROT_WRITE);
  int flags = (opts & File::MMAP_SHARED) ? MAP_SHARED : MAP_PRIVATE;

#if defined(MAP_POPULATE)
  // Populating the mapping is optional. Keep lazy access available when
  // process pressure leaves no room to fault in the whole extent.
  const size_t populate =
      (opts & File::MMAP_POPULATE) ? ReserveMappedPages(len + excess) : 0;
  if (populate) {
    flags |= MAP_POPULATE;
  }
#endif

#if defined(MAP_HUGETLB)
  if (opts & File::MMAP_HUGE_PAGE) {
    flags |= MAP_HUGETLB;
  }
#endif

  void *base = mmap(nullptr, len + excess, prot, flags, handle, off - excess);
#if defined(MAP_POPULATE)
  FinishMappedPages(populate, base != MAP_FAILED);
#endif
  ailego_null_if_false(base != MAP_FAILED);
  void *addr = static_cast<char *>(base) + excess;

  const bool locked = (opts & File::MMAP_LOCKED) && MemoryLock(addr, len);
  if (!locked && (opts & File::MMAP_WARMUP)) {
    File::MemoryWarmup(addr, len);
  }
  return addr;
}

#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#endif

void *File::MemoryMap(size_t len, int opts) {
#if defined(MAP_ANONYMOUS)
  int prot =
      ((opts & File::MMAP_READONLY) ? PROT_READ : PROT_READ | PROT_WRITE);
  int flags = (opts & File::MMAP_SHARED) ? MAP_SHARED | MAP_ANONYMOUS
                                         : MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(MAP_POPULATE)
  const size_t populate =
      (opts & File::MMAP_POPULATE) ? ReserveMappedPages(len) : 0;
  if (populate) {
    flags |= MAP_POPULATE;
  }
#endif
#if defined(MAP_HUGETLB)
  if (opts & File::MMAP_HUGE_PAGE) {
    flags |= MAP_HUGETLB;
  }
#endif
  void *addr = mmap(nullptr, len, prot, flags, -1, 0);
#if defined(MAP_POPULATE)
  FinishMappedPages(populate, addr != MAP_FAILED);
#endif
  ailego_null_if_false(addr != MAP_FAILED);
  return addr;
#else
  (void)len;
  (void)opts;
  return nullptr;
#endif  // MAP_ANONYMOUS
}

void *File::MemoryRemap(void *oldptr, size_t oldsize, void *newptr,
                        size_t newsize) {
#if defined(__linux__) || defined(__linux) || defined(__NetBSD__)
  const size_t page_size = getpagesize();
  const size_t excess = reinterpret_cast<uintptr_t>(oldptr) % page_size;
  if (!oldptr || oldsize == 0 || newsize == 0 ||
      oldsize > std::numeric_limits<size_t>::max() - excess ||
      newsize > std::numeric_limits<size_t>::max() - excess ||
      (newptr && reinterpret_cast<uintptr_t>(newptr) % page_size != excess)) {
    errno = EINVAL;
    return nullptr;
  }
  void *oldbase = static_cast<char *>(oldptr) - excess;
  void *newbase = newptr ? static_cast<char *>(newptr) - excess : nullptr;
  void *base;
#if defined(__linux) || defined(__linux__)
  if (newbase == oldbase) {
    base = mremap(oldbase, oldsize + excess, newsize + excess, 0);
  } else if (newbase) {
    base = mremap(oldbase, oldsize + excess, newsize + excess,
                  MREMAP_FIXED | MREMAP_MAYMOVE, newbase);
  } else {
    base = mremap(oldbase, oldsize + excess, newsize + excess, MREMAP_MAYMOVE);
  }
#elif defined(__NetBSD__)
  base = mremap(oldbase, oldsize + excess, newbase, newsize + excess,
                newbase ? MAP_FIXED : 0);
#endif
  return base == MAP_FAILED ? nullptr : static_cast<char *>(base) + excess;
#else
  (void)oldptr;
  (void)oldsize;
  (void)newptr;
  (void)newsize;
  errno = ENOTSUP;
  return nullptr;
#endif
}

void File::MemoryUnmap(void *addr, size_t len) {
  TryMemoryUnmap(addr, len);
}

bool File::TryMemoryUnmap(void *addr, size_t len) {
  return addr && len && ::munmap(addr, len) == 0;
}

bool File::MemoryFlush(void *addr, size_t len) {
  ailego_false_if_false(addr);
  const size_t excess = reinterpret_cast<uintptr_t>(addr) % getpagesize();
  return (msync(static_cast<char *>(addr) - excess, len + excess, MS_ASYNC) ==
          0);
}

bool File::MemoryUnlock(void *addr, size_t len) {
  ailego_false_if_false(addr && len);
  return (munlock(addr, len) == 0);
}

#else

namespace {

bool Utf8PathOk(const char *path, const std::wstring &wide) {
  return path && path[0] != '\0' && !wide.empty();
}

}  // namespace

//! Create a local file
bool File::create(const char *path, size_t len, bool direct) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);

  const std::wstring wpath = FileHelper::Utf8ToWide(path);
  ailego_false_if_false(Utf8PathOk(path, wpath));

  // Try opening or creating the file
  // Null security attributes make this handle and the direct-I/O reopen below
  // non-inheritable, even when the child process enables handle inheritance.
  HANDLE file_handle =
      ::CreateFileW(wpath.c_str(), GENERIC_WRITE | GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
  ailego_false_if_false(file_handle != INVALID_HANDLE_VALUE);

  // Truncate the file to the specified size
  LARGE_INTEGER file_size;
  file_size.QuadPart = len;
  ailego_do_if_false(
      SetFilePointerEx(file_handle, file_size, nullptr, FILE_BEGIN) &&
      SetEndOfFile(file_handle)) {
    CloseHandle(file_handle);
    return false;
  }

  if (!direct) {
    // Reset the file pointer
    SetFilePointer(file_handle, 0, nullptr, FILE_BEGIN);
  } else {
    // Close and reopen file
    CloseHandle(file_handle);
    file_handle = ::CreateFileW(
        wpath.c_str(), GENERIC_WRITE | GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING, nullptr);
    ailego_false_if_false(file_handle != INVALID_HANDLE_VALUE);
  }

  read_only_ = false;
  native_handle_ = file_handle;
  return true;
}

static HANDLE CreateExclusiveFile(const wchar_t *path, DWORD flags) {
  return ::CreateFileW(path, GENERIC_WRITE | GENERIC_READ,
                       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                       nullptr, CREATE_NEW, flags, nullptr);
}

bool File::create_exclusive(const char *path) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);
  const std::wstring wpath = FileHelper::Utf8ToWide(path);
  ailego_false_if_false(Utf8PathOk(path, wpath));
  native_handle_ = CreateExclusiveFile(wpath.c_str(), FILE_ATTRIBUTE_NORMAL);
  ailego_false_if_false(is_valid());
  read_only_ = false;
  return true;
}

bool File::create_scratch_file(const std::filesystem::path &parent,
                               const std::string &name, TemporaryPath &scratch,
                               std::error_code &error) {
  const auto path = parent / name;
  auto utf8 = FileHelper::PathToUtf8(path);
  native_handle_ = CreateExclusiveFile(
      path.c_str(), FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE);
  if (!is_valid()) {
    error.assign(static_cast<int>(::GetLastError()), std::system_category());
    return false;
  }
  scratch.path = std::move(utf8);
  read_only_ = false;
  scratch.identity = identity();
  if (!scratch.identity.valid) {
    error = std::make_error_code(std::errc::io_error);
    return false;
  }
  return true;
}

void File::detach_temporary(TemporaryPath &, bool final_attempt) noexcept {
  // The delete-on-close handle must survive the writer-to-reader transition.
  if (final_attempt) close();
}

bool File::open_at(int dir_fd, const char *path, bool rdonly, bool direct) {
  return dir_fd == -1 && open(path, rdonly, direct);
}

static File::Identity IdentifyHandle(File::NativeHandle handle,
                                     bool require_empty) {
  BY_HANDLE_FILE_INFORMATION info{};
  if (!::GetFileInformationByHandle(handle, &info) ||
      (require_empty && (info.nFileSizeHigh != 0 || info.nFileSizeLow != 0))) {
    return {};
  }
  const uint64_t index =
      (static_cast<uint64_t>(info.nFileIndexHigh) << 32) | info.nFileIndexLow;
  return {info.dwVolumeSerialNumber, index, true};
}

File::Identity File::IdentifyPath(const std::string &path) {
  const auto wpath = FileHelper::Utf8ToWide(path);
  if (!Utf8PathOk(path.c_str(), wpath)) return {};
  const HANDLE handle = ::CreateFileW(
      wpath.c_str(), FILE_READ_ATTRIBUTES,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
      nullptr);
  if (handle == INVALID_HANDLE_VALUE) return {};
  const auto identity = Identify(handle);
  ::CloseHandle(handle);
  return identity;
}

bool File::DeleteIfSameAt(int dir_fd, const std::string &path,
                          const Identity &identity, bool directory) noexcept {
  if (dir_fd != -1 || !identity.valid) return false;
  std::wstring wpath;
  try {
    wpath = FileHelper::Utf8ToWide(path);
  } catch (...) {
    // UTF-8 conversion may allocate while unwinding a failed creation.
    return false;
  }
  if (!Utf8PathOk(path.c_str(), wpath)) return false;
  const DWORD flags = FILE_FLAG_OPEN_REPARSE_POINT |
                      (directory ? FILE_FLAG_BACKUP_SEMANTICS : 0);
  const HANDLE handle =
      ::CreateFileW(wpath.c_str(), DELETE | FILE_READ_ATTRIBUTES,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr, OPEN_EXISTING, flags, nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    const auto error = ::GetLastError();
    return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
  }
  const auto current = Identify(handle);
  bool ok = current.valid;
  if (current == identity) {
    FILE_DISPOSITION_INFO disposition{TRUE};
    ok = ::SetFileInformationByHandle(handle, FileDispositionInfo, &disposition,
                                      sizeof(disposition));
  }
  ::CloseHandle(handle);
  return ok;
}

//! Open a local file
bool File::open(const char *path, bool rdonly, bool direct) {
  ailego_false_if_false(native_handle_ == File::InvalidHandle && path);

  const std::wstring wpath = FileHelper::Utf8ToWide(path);
  ailego_false_if_false(Utf8PathOk(path, wpath));

  // Try opening the file
  DWORD flags = FILE_ATTRIBUTE_NORMAL;
  if (direct) {
    flags |= FILE_FLAG_NO_BUFFERING;
  }
  // Null security attributes keep this handle non-inheritable.
  HANDLE file_handle = ::CreateFileW(
      wpath.c_str(), (rdonly ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE),
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, flags, nullptr);
  ailego_false_if_false(file_handle != INVALID_HANDLE_VALUE);

  read_only_ = rdonly;
  native_handle_ = file_handle;
  return true;
}

void File::close() {
  ailego_return_if_false(native_handle_ != File::InvalidHandle);
  CloseHandle(native_handle_);
  native_handle_ = File::InvalidHandle;
}

void File::reset() {
  ailego_return_if_false(native_handle_ != File::InvalidHandle);
  SetFilePointer(native_handle_, 0, nullptr, FILE_BEGIN);
}

size_t File::write(const void *data, size_t len) {
  const DWORD block_size = 0x40000000u;
  DWORD wrlen = 0u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    if (!WriteFile(native_handle_, (const uint8_t *)data + total, block_size,
                   &wrlen, nullptr)) {
      return total;
    }
    if (wrlen != block_size) {
      return (total + wrlen);
    }
    total += block_size;
  }
  if (len > 0 && WriteFile(native_handle_, (const uint8_t *)data + total,
                           (DWORD)len, &wrlen, nullptr)) {
    total += wrlen;
  }
  return total;
}

size_t File::write(ssize_t off, const void *data, size_t len) {
  const DWORD block_size = 0x40000000u;
  DWORD wrlen = 0u;
  size_t total = 0u;

  OVERLAPPED overlapped;
  memset(&overlapped, 0, sizeof(OVERLAPPED));

  for (; len >= block_size; len -= block_size) {
    uint64_t current = off + total;
    overlapped.OffsetHigh = (DWORD)(current >> 32);
    overlapped.Offset = (DWORD)(current & 0xffffffffu);

    if (!WriteFile(native_handle_, (const uint8_t *)data + total, block_size,
                   &wrlen, &overlapped)) {
      return total;
    }
    if (wrlen != block_size) {
      return (total + wrlen);
    }
    total += block_size;
  }
  if (len > 0) {
    uint64_t current = off + total;
    overlapped.OffsetHigh = (DWORD)(current >> 32);
    overlapped.Offset = (DWORD)(current & 0xffffffffu);

    if (WriteFile(native_handle_, (const uint8_t *)data + total, (DWORD)len,
                  &wrlen, &overlapped)) {
      total += wrlen;
    }
  }
  return total;
}

size_t File::read(void *buf, size_t len) {
  const DWORD block_size = 0x40000000u;
  DWORD rdlen = 0u;
  size_t total = 0u;

  for (; len >= block_size; len -= block_size) {
    if (!ReadFile(native_handle_, (uint8_t *)buf + total, block_size, &rdlen,
                  nullptr)) {
      return total;
    }
    if (rdlen != block_size) {
      return (total + rdlen);
    }
    total += block_size;
  }
  if (len > 0 && ReadFile(native_handle_, (uint8_t *)buf + total, (DWORD)len,
                          &rdlen, nullptr)) {
    total += rdlen;
  }
  return total;
}

size_t File::read(ssize_t off, void *buf, size_t len) {
  const DWORD block_size = 0x40000000u;
  DWORD rdlen = 0u;
  size_t total = 0u;

  OVERLAPPED overlapped;
  memset(&overlapped, 0, sizeof(OVERLAPPED));

  for (; len >= block_size; len -= block_size) {
    uint64_t current = off + total;
    overlapped.OffsetHigh = (DWORD)(current >> 32);
    overlapped.Offset = (DWORD)(current & 0xffffffffu);

    if (!ReadFile(native_handle_, (uint8_t *)buf + total, block_size, &rdlen,
                  &overlapped)) {
      return total;
    }
    if (rdlen != block_size) {
      return (total + rdlen);
    }
    total += block_size;
  }
  if (len > 0) {
    uint64_t current = off + total;
    overlapped.OffsetHigh = (DWORD)(current >> 32);
    overlapped.Offset = (DWORD)(current & 0xffffffffu);

    if (ReadFile(native_handle_, (uint8_t *)buf + total, (DWORD)len, &rdlen,
                 &overlapped)) {
      total += rdlen;
    }
  }
  return total;
}

bool File::flush() {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);
  return (!!FlushFileBuffers(native_handle_));
}

bool File::seek(ssize_t off, Origin origin) {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);

  LARGE_INTEGER file_offset;
  file_offset.QuadPart = off;
  ailego_false_if_false(SetFilePointerEx(native_handle_, file_offset, nullptr,
                                         (DWORD)origin) != 0);
  return true;
}

bool File::truncate(size_t len) {
  ailego_false_if_false(native_handle_ != File::InvalidHandle);

  LARGE_INTEGER file_size, orig_file_size;
  file_size.QuadPart = 0;
  orig_file_size.QuadPart = 0;
  ailego_false_if_false(SetFilePointerEx(native_handle_, file_size,
                                         &orig_file_size, FILE_CURRENT));

  // Truncate the file to the specified size
  file_size.QuadPart = len;
  ailego_false_if_false(
      SetFilePointerEx(native_handle_, file_size, nullptr, FILE_BEGIN) &&
      SetEndOfFile(native_handle_));

  // Reset the file pointer
  SetFilePointerEx(native_handle_, orig_file_size, nullptr, FILE_BEGIN);
  return true;
}

size_t File::size() const {
  LARGE_INTEGER file_size;
  ailego_zero_if_false(native_handle_ != File::InvalidHandle &&
                       GetFileSizeEx(native_handle_, &file_size));
  return (size_t)file_size.QuadPart;
}

ssize_t File::offset() const {
  LARGE_INTEGER file_size;
  LARGE_INTEGER file_size_new;
  file_size.QuadPart = 0;
  ailego_zero_if_false(native_handle_ != File::InvalidHandle &&
                       SetFilePointerEx(native_handle_, file_size,
                                        &file_size_new, FILE_CURRENT));
  return (size_t)file_size_new.QuadPart;
}

void *File::MemoryMap(NativeHandle handle, ssize_t off, size_t len, int opts) {
  // Root cause: Windows MapViewOfFile requires the file offset to be aligned to
  // the allocation granularity (64 KB), but segment offsets were only
  // page-aligned (4 KB). Also, CreateFileMapping was using len instead of
  // off + len as the max size.
  //
  // Fix: Align the view offset down to allocation granularity, adjust the map
  // length, and return base + excess. MemoryUnmap recovers the base by rounding
  // down to granularity.

  const auto granularity = static_cast<ssize_t>(FileMappingOffsetAlignment());
  const ssize_t aligned_off = (off / granularity) * granularity;
  const size_t excess = static_cast<size_t>(off - aligned_off);

  LARGE_INTEGER max_size;
  max_size.QuadPart = off + len;

  DWORD protection = PAGE_READONLY;
  DWORD desired_access = FILE_MAP_READ;
  if (!(opts & File::MMAP_READONLY)) {
    const bool shared = (opts & File::MMAP_SHARED) != 0;
    protection = shared ? PAGE_READWRITE : PAGE_WRITECOPY;
    desired_access = shared ? FILE_MAP_WRITE : FILE_MAP_COPY;
  }
  HANDLE file_mapping =
      CreateFileMapping(handle, nullptr, protection, max_size.HighPart,
                        max_size.LowPart, nullptr);
  ailego_null_if_false(file_mapping != nullptr);

  LARGE_INTEGER view_offset;
  view_offset.QuadPart = aligned_off;
  size_t view_len = len + excess;

  void *base = MapViewOfFile(file_mapping, desired_access, view_offset.HighPart,
                             view_offset.LowPart, view_len);
  CloseHandle(file_mapping);

  ailego_null_if_false(base);
  void *addr = (char *)base + excess;
  const bool locked = (opts & File::MMAP_LOCKED) && MemoryLock(addr, len);
  if (!locked && (opts & File::MMAP_WARMUP)) {
    File::MemoryWarmup(addr, len);
  }
  return addr;
}

void *File::MemoryMap(size_t len, int opts) {
  void *addr =
      VirtualAlloc(nullptr, len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  ailego_null_if_false(addr);
  const bool locked = (opts & File::MMAP_LOCKED) && MemoryLock(addr, len);
  if (!locked && (opts & File::MMAP_WARMUP)) {
    File::MemoryWarmup(addr, len);
  }
  return addr;
}

void *File::MemoryRemap(void *, size_t, void *, size_t) {
  return nullptr;
}

void File::MemoryUnmap(void *addr, size_t len) {
  TryMemoryUnmap(addr, len);
}

bool File::TryMemoryUnmap(void *addr, size_t /*len*/) {
  MEMORY_BASIC_INFORMATION mbi{};
  if (!addr || !::VirtualQuery(addr, &mbi, sizeof(mbi))) return false;
  if (mbi.Type == MEM_MAPPED) return ::UnmapViewOfFile(mbi.AllocationBase) != 0;
  return ::VirtualFree(mbi.AllocationBase, 0, MEM_RELEASE) != 0;
}

bool File::MemoryFlush(void *addr, size_t /*len*/) {
  ailego_false_if_false(addr);
  return (!!FlushViewOfFile(addr, 0));
}

bool File::MemoryUnlock(void *addr, size_t len) {
  ailego_false_if_false(addr && len);
  return (!!VirtualUnlock(addr, len));
}

#endif

File::Identity File::Identify(NativeHandle handle) {
  return IdentifyHandle(handle, /*require_empty=*/false);
}

bool File::matches_empty_file(const Identity &expected) const {
  return IdentifyHandle(native_handle_, /*require_empty=*/true) == expected;
}

bool File::MemoryLock(void *addr, size_t len) {
  const size_t reserved = addr ? ReserveMappedPages(addr, len) : 0;
  if (!reserved) return false;
#if defined(_WIN64) || defined(_WIN32)
  const bool locked = ::VirtualLock(addr, len) != 0;
#else
  const bool locked = ::mlock(addr, len) == 0;
#endif
  // A failed lock need not leave the working set unchanged.
  FinishMappedPages(reserved, true);
  return locked;
}

void File::MemoryWarmup(void *addr, size_t len) {
  const size_t reserved = addr ? ReserveMappedPages(addr, len) : 0;
  if (!reserved) return;

  const size_t page = MemoryLimitPool::page_buffer_size();
  const auto *bytes = static_cast<const uint8_t *>(addr);
  size_t step = page - reinterpret_cast<uintptr_t>(addr) % page;
  volatile uint8_t touched = 0;
  for (size_t offset = 0;; step = page) {
    touched ^= bytes[offset];
    if (len - offset <= step) break;
    offset += step;
  }
  FinishMappedPages(reserved, true);
}

}  // namespace ailego
}  // namespace zvec
