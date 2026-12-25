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

#include <filesystem>
#include <system_error>
#include <zvec/ailego/internal/platform.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/export.h>

namespace zvec {
namespace ailego {

/*! File Utility
 */
class ZVEC_AILEGO_API File {
 public:
  //! Native Handle in OS
  typedef FileHelper::NativeHandle NativeHandle;

  struct Identity {
    uint64_t volume{0};
    uint64_t file{0};
    bool valid{false};

    bool operator==(const Identity &other) const {
      return valid && other.valid && volume == other.volume &&
             file == other.file;
    }
  };

  //! Invalid Handle
  static constexpr NativeHandle InvalidHandle = (NativeHandle)(-1);

  //! Specifies the position in a file to use for seeking.
  enum struct Origin { Begin = 0, Current = 1, End = 2 };

  //! Options of memory mapping
  enum {
    MMAP_READONLY = 1,
    MMAP_SHARED = 2,
    MMAP_LOCKED = 4,
    MMAP_WARMUP = 8,
    MMAP_POPULATE = 16,
    MMAP_HUGE_PAGE = 32,
  };

  //! Constructor
  File() : native_handle_(File::InvalidHandle), read_only_(false) {}

  //! Constructor
  File(File &&rhs) {
    read_only_ = rhs.read_only_;
    native_handle_ = rhs.native_handle_;
    rhs.read_only_ = false;
    rhs.native_handle_ = File::InvalidHandle;
  }

  //! Destructor
  ~File() {
    this->close();
  }

  //! Assignment
  File &operator=(File &&rhs) {
    read_only_ = rhs.read_only_;
    native_handle_ = rhs.native_handle_;
    rhs.read_only_ = false;
    rhs.native_handle_ = File::InvalidHandle;
    return *this;
  }

  //! Test if the file is valid
  bool is_valid() const {
    return (native_handle_ != File::InvalidHandle);
  }

  //! Retrieve non-zero if memory region is read only
  bool read_only() const {
    return read_only_;
  }

  //! Retrieve native handle
  NativeHandle native_handle() const {
    return native_handle_;
  }

  Identity identity() const {
    return Identify(native_handle_);
  }

  //! True only if one handle query confirms both identity and zero length.
  bool matches_empty_file(const Identity &expected) const;

  static Identity Identify(NativeHandle handle);
  static Identity IdentifyPath(const std::string &path);
  //! Safe for rollback guards. Missing or replaced names need no more cleanup.
  static bool DeleteIfSame(const std::string &path,
                           const Identity &identity) noexcept;
  //! Use -1 for an ordinary path, or an open parent directory on POSIX.
  static bool DeleteIfSameAt(int dir_fd, const std::string &path,
                             const Identity &identity,
                             bool directory = false) noexcept;

  //! Create a local file
  bool create(const char *path, size_t size, bool direct);

  //! Create an empty file only when the path is unused.
  bool create_exclusive(const char *path);

  // Only scratch files need a name and a directory anchor during admission.
  struct TemporaryPath {
    TemporaryPath() = default;
    TemporaryPath(const TemporaryPath &) = delete;
    TemporaryPath &operator=(const TemporaryPath &) = delete;
    std::string path;
    int parent_fd{-1};
    Identity identity;
#if !defined(_WIN32)
    std::string directory;
    Identity directory_identity;
    ~TemporaryPath() {
      if (parent_fd >= 0) UnlinkTemporary(*this, true);
    }
#endif
  };

  //! Create exclusive scratch storage. Keep the owner through all reopens.
  //! On failure a fresh owner and scratch can be reused. creation_started
  //! distinguishes failures after creating the private directory or file.
  bool create_temporary(std::filesystem::path parent, TemporaryPath &scratch,
                        std::error_code &error,
                        bool *creation_started = nullptr);
  //! Detach after opening the I/O channels. Retry on teardown before close.
  void detach_temporary(TemporaryPath &scratch, bool final_attempt) noexcept;

  //! Open a local file
  bool open(const char *path, bool rdonly, bool direct);

  //! Open relative to an anchor, or use an ordinary path for -1.
  bool open_at(int dir_fd, const char *path, bool rdonly, bool direct);

#if !defined(_WIN32)
  //! Create an empty file relative to an open directory descriptor.
  bool create_exclusive_at(int dir_fd, const char *path);
#endif

  //! Close the local file
  void close();

  //! Consume the handle and report deferred errors from the final close.
  bool close_checked();

  //! Reset the file
  void reset();

  //! Write data into the file
  size_t write(const void *data, size_t len);

  //! Write data into the file
  size_t write(ssize_t off, const void *data, size_t len);

  //! Read data from the file
  size_t read(void *buf, size_t len);

  //! Read data from the file
  size_t read(ssize_t off, void *buf, size_t len);

  //! Synchronize memory with physical storage
  bool flush();

  //! Sets the current position of the file to the given value
  bool seek(ssize_t off, Origin origin);

  //! Truncate the file to a specified length
  bool truncate(size_t len);

  //! Retrieve size of file
  size_t size() const;

  //! Retrieve offset of file
  ssize_t offset() const;

  //! Create a local file
  bool create(const char *path, size_t len) {
    return this->create(path, len, false);
  }

  //! Create a local file
  bool create(const std::string &path, size_t len, bool direct) {
    return this->create(path.c_str(), len, direct);
  }

  //! Create a local file
  bool create(const std::string &path, size_t len) {
    return this->create(path.c_str(), len);
  }

  //! Open a local file
  bool open(const char *path, bool rdonly) {
    return this->open(path, rdonly, false);
  }

  //! Open a local file
  bool open(const std::string &path, bool rdonly, bool direct) {
    return this->open(path.c_str(), rdonly, direct);
  }

  //! Open a local file
  bool open(const std::string &path, bool rdonly) {
    return this->open(path.c_str(), rdonly);
  }

  //! Map a region of file into memory
  void *map(ssize_t off, size_t len, int opts) {
    if (read_only_) {
      opts |= File::MMAP_READONLY;
    }
    return File::MemoryMap(native_handle_, off, len, opts);
  }

  //! Map a region of file into memory. Ordinary mappings accept arbitrary
  //! byte offsets. Use TryMemoryUnmapFile with the original offset to release
  //! a file view whose offset may be unaligned.
  static void *MemoryMap(NativeHandle handle, ssize_t off, size_t len,
                         int opts);

  //! Bytes covered by an ordinary file mapping after native alignment.
  //! Returns zero for an empty or unrepresentable extent.
  static size_t MemoryMapFootprint(size_t offset, size_t len);

  //! Map an anonymous region into memory
  static void *MemoryMap(size_t len, int opts);

  //! Remap the region into memory
  static void *MemoryRemap(void *oldptr, size_t oldsize, void *newptr,
                           size_t newsize);

  //! Unmap a mapping region
  static void MemoryUnmap(void *addr, size_t len);
  // Report success before callers refund mapped-backing RSS ownership.
  static bool TryMemoryUnmap(void *addr, size_t len);

  //! Unmap the logical address and length returned for a given file offset.
  static bool TryMemoryUnmapFile(void *addr, size_t len, size_t offset);

  //! Synchronize a memory map
  static bool MemoryFlush(void *addr, size_t len);

  //! Lock the memory region into RAM
  static bool MemoryLock(void *addr, size_t len);

  //! Unlock the memory region in RAM
  static bool MemoryUnlock(void *addr, size_t len);

  //! Warm up a memory region
  static void MemoryWarmup(void *addr, size_t len);

  //! Delete a name and possibly the file it refers to
  static bool Delete(const char *path) {
    return FileHelper::DeleteFile(path);
  }

  //! Delete a name and possibly the file it refers to
  static bool Delete(const std::string &path) {
    return FileHelper::DeleteFile(path.c_str());
  }

  //! Change the name or location of a file
  static bool Rename(const char *oldpath, const char *newpath) {
    return FileHelper::RenameFile(oldpath, newpath);
  }

  //! Change the name or location of a file
  static bool Rename(const std::string &oldpath, const std::string &newpath) {
    return FileHelper::RenameFile(oldpath.c_str(), newpath.c_str());
  }

  //! Retrieve the base name from a path
  static const char *BaseName(const char *path) {
    return FileHelper::BaseName(path);
  }

  //! Retrieve the base name from a path
  static const char *BaseName(const std::string &path) {
    return BaseName(path.c_str());
  }

  //! Make directories' path
  static bool MakePath(const char *path) {
    return FileHelper::MakePath(path);
  }

  //! Make directories' path
  static bool MakePath(const std::string &path) {
    return FileHelper::MakePath(path.c_str());
  }

  //! Remove a file or a directory (includes files & subdirectories)
  static bool RemovePath(const char *path) {
    return FileHelper::RemovePath(path);
  }

  //! Remove a file or a directory (includes files & subdirectories)
  static bool RemovePath(const std::string &path) {
    return FileHelper::RemovePath(path.c_str());
  }

  //! Remove a directory (includes files & subdirectories)
  static bool RemoveDirectory(const char *path) {
    return FileHelper::RemoveDirectory(path);
  }

  //! Remove a directory (includes files & subdirectories)
  static bool RemoveDirectory(const std::string &path) {
    return FileHelper::RemoveDirectory(path.c_str());
  }

  //! Retrieve non-zero if the path exists
  static bool IsExist(const char *path) {
    return FileHelper::IsExist(path);
  }

  //! Retrieve non-zero if the path exists
  static bool IsExist(const std::string &path) {
    return FileHelper::IsExist(path.c_str());
  }

  //! Retrieve non-zero if the path is a regular file
  static bool IsRegular(const char *path) {
    return FileHelper::IsRegular(path);
  }

  //! Retrieve non-zero if the path is a regular file
  static bool IsRegular(const std::string &path) {
    return FileHelper::IsRegular(path.c_str());
  }

  //! Retrieve non-zero if the path is a directory
  static bool IsDirectory(const char *path) {
    return FileHelper::IsDirectory(path);
  }

  //! Retrieve non-zero if the path is a directory
  static bool IsDirectory(const std::string &path) {
    return FileHelper::IsDirectory(path.c_str());
  }

  //! Retrieve non-zero if the path is a symbolic link
  static bool IsSymbolicLink(const char *path) {
    return FileHelper::IsSymbolicLink(path);
  }

  //! Retrieve non-zero if the path is a symbolic link
  static bool IsSymbolicLink(const std::string &path) {
    return FileHelper::IsSymbolicLink(path.c_str());
  }

  //! Retrieve non-zero if two paths are pointing to the same file
  static bool IsSame(const char *path1, const char *path2) {
    return FileHelper::IsSame(path1, path2);
  }

  //! Retrieve non-zero if two paths are pointing to the same file
  static bool IsSame(const std::string &path1, const std::string &path2) {
    return FileHelper::IsSame(path1.c_str(), path2.c_str());
  }

  //! Disable them
  File(const File &) = delete;
  File &operator=(const File &) = delete;

 private:
#if !defined(_WIN32)
  static void UnlinkTemporary(TemporaryPath &scratch,
                              bool final_attempt) noexcept;
#endif
  bool create_scratch_file(const std::filesystem::path &parent,
                           const std::string &name, TemporaryPath &scratch,
                           std::error_code &error);

  //! Members
  NativeHandle native_handle_;
  bool read_only_;
};

}  // namespace ailego
}  // namespace zvec
