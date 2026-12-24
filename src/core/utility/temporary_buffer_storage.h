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
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/io/file.h>
#include <zvec/ailego/utility/file_helper.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_factory.h>
#include <zvec/core/framework/index_storage.h>

#if defined(_WIN32)
#include <io.h>
#else
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace zvec::core {

// An exclusively owned Buffer Pool file for fixed or appendable build scratch.
// On POSIX the file and its private directory are unlinked immediately after
// open so the OS reclaims them even on abnormal process exit; on Windows they
// are removed when the storage is destroyed.
class TemporaryBufferStorage {
 public:
  using Pointer = std::shared_ptr<TemporaryBufferStorage>;

  TemporaryBufferStorage(const TemporaryBufferStorage &) = delete;
  TemporaryBufferStorage &operator=(const TemporaryBufferStorage &) = delete;

  // Minimum Buffer Pool overhead for a single-segment temporary workspace:
  // file header + segment page table + striped page locks + one
  // resident page + conservative page-aligned cold-start overhead (storage
  // descriptors, eviction queue, and page allocator structures).
  static size_t EstimatedOverheadBytes(size_t payload_bytes) {
    if (payload_bytes == 0) return 0;
    auto sat_add = [](size_t a, size_t b) {
      return a <= std::numeric_limits<size_t>::max() - b
                 ? a + b
                 : std::numeric_limits<size_t>::max();
    };
    constexpr size_t kHeaderBytes = 4096UL;
    const size_t file_bytes = sat_add(payload_bytes, kHeaderBytes);
    const size_t page_count = (file_bytes - 1) / ailego::kVectorPageSize + 1;
    const size_t metadata =
        ailego::VecBufferPool::metadata_bytes_for_page_count(page_count, true,
                                                             true);
    const size_t page = ailego::MemoryLimitPool::page_buffer_size();
    constexpr size_t kColdStartMinBytes = 192UL << 10;
    const size_t cold_start =
        page != 0 ? ((kColdStartMinBytes + page - 1) / page) * page
                  : kColdStartMinBytes;
    return sat_add(metadata, sat_add(page, cold_start));
  }

  static int CreateEmptyWithDefault(const std::string &prefix,
                                    const std::string &default_name,
                                    Pointer *out, bool allow_current_dir) try {
    if (!out || default_name.empty()) return IndexError_InvalidArgument;
    bool directory_unwritable = false;
    if (!prefix.empty()) {
      const int ret = CreateEmpty(prefix, out, &directory_unwritable);
      if (ret != IndexError_OpenFile || !directory_unwritable) {
        return ret;
      }
    }
    std::error_code error;
    const auto temp_dir = std::filesystem::temp_directory_path(error);
    if (!error) {
      const int ret =
          CreateEmpty(ailego::FileHelper::PathToUtf8(temp_dir / default_name),
                      out, &directory_unwritable);
      if (ret != IndexError_OpenFile || !directory_unwritable) {
        return ret;
      }
    }
    if (!allow_current_dir) return IndexError_OpenFile;
    return CreateEmpty(ailego::FileHelper::PathToUtf8(
                           std::filesystem::path(".") / default_name),
                       out);
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_Runtime;
  }

  static int CreateWithDefault(const std::string &prefix,
                               const std::string &default_name, size_t bytes,
                               Pointer *out) try {
    if (!out || bytes == 0 ||
        bytes > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
      return IndexError_InvalidArgument;
    }
    Pointer candidate;
    int ret = CreateEmptyWithDefault(prefix, default_name, &candidate,
                                     /*allow_current_dir=*/true);
    if (ret != 0) return ret;
    constexpr const char *kWorkspace = "workspace";
    ret = candidate->storage_->append(kWorkspace, bytes);
    if (ret != 0) return ret;
    candidate->segment_ = candidate->storage_->get(kWorkspace);
    if (!candidate->segment_) return IndexError_ReadData;
    candidate->size_ = bytes;
    *out = std::move(candidate);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  } catch (const std::exception &) {
    return IndexError_Runtime;
  }

  static int CreateEmpty(const std::string &prefix, Pointer *out,
                         bool *directory_unwritable = nullptr) {
    if (directory_unwritable) *directory_unwritable = false;
    if (!out || prefix.empty()) return IndexError_InvalidArgument;
    try {
      Pointer candidate(new TemporaryBufferStorage());
      int ret = candidate->init(prefix, directory_unwritable);
      if (ret != 0) return ret;
      *out = std::move(candidate);
      return 0;
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    } catch (const std::exception &) {
      return IndexError_Runtime;
    }
  }

  // Use write() or the IndexStorage and Segment APIs for mutations.
  // Never write data or metadata directly through vec_buffer_pool().
  const IndexStorage::Pointer &storage() const {
    return storage_;
  }

  // One-way transition. The caller must have exclusive access throughout
  // seal() and release all external pool handles, segments and pins first.
  // Sealed storage cannot be reopened. Its segments reject writes and keep
  // their published sizes and checksums unchanged.
  // Flush or descriptor capture failure leaves the writer usable. Once the
  // writer retires, failure to reopen leaves this scratch storage closed.
  ZVEC_CORE_API int seal();

#if defined(_WIN32)
  // Test-only hook between closing the writer and reopening the reader.
  using BeforeReopenHook = void (*)(const std::string &path);
  static ZVEC_CORE_API BeforeReopenHook &before_reopen_hook();
#else
  // Test-only hook invoked after open_temporary() and before the early unlink.
  using BeforeEarlyUnlinkHook = void (*)(int parent_fd,
                                         const std::string &directory_name,
                                         const std::string &relative_path);
  static BeforeEarlyUnlinkHook &before_early_unlink_hook() {
    static thread_local BeforeEarlyUnlinkHook hook = nullptr;
    return hook;
  }
#endif

  ~TemporaryBufferStorage() {
#if !defined(_WIN32)
    // Retry before dropping the descriptors that keep the inode alive.
    cleanup(/*final_attempt=*/true);
#endif
    segment_.reset();
    if (storage_) storage_->close();
    storage_.reset();
#if defined(_WIN32)
    cleanup(/*final_attempt=*/true);
#endif
  }

  int read(size_t offset, void *out, size_t bytes) const {
    if (!segment_) return IndexError_NoReady;
    if (offset > size_ || bytes > size_ - offset || (!out && bytes)) {
      return IndexError_InvalidArgument;
    }
    if (bytes == 0 || segment_->fetch(offset, out, bytes) == bytes) return 0;
    return segment_->read_error();
  }

  int write(size_t offset, const void *data, size_t bytes) {
    if (!segment_) return IndexError_NoReady;
    if (offset > size_ || bytes > size_ - offset || (!data && bytes)) {
      return IndexError_InvalidArgument;
    }
    // A zero byte count cannot distinguish a rejected write from success.
    if (bytes == 0) {
      const auto pool = storage_->vec_buffer_pool();
      return pool && pool->writable() ? 0 : IndexError_NoReady;
    }
    if (segment_->write(offset, data, bytes) == bytes) return 0;
    return segment_->write_error();
  }

  int flush() {
    try {
      return storage_->flush();
    } catch (const std::bad_alloc &) {
      return IndexError_NoMemory;
    } catch (const std::exception &) {
      return IndexError_WriteData;
    }
  }

 private:
  TemporaryBufferStorage() = default;

  // Forget a missing or replaced name permanently. Only transient errors
  // keep the original identity and parent descriptor for a teardown retry.
  void cleanup(bool final_attempt) noexcept {
    if (identity_.valid &&
        ailego::File::DeleteIfSameAt(parent_fd_, path_, identity_)) {
      identity_ = {};
    }
    if (!identity_.valid && directory_identity_.valid &&
        ailego::File::DeleteIfSameAt(parent_fd_, directory_,
                                     directory_identity_,
                                     /*directory=*/true)) {
      directory_identity_ = {};
    }
#if !defined(_WIN32)
    if (parent_fd_ >= 0 && (final_attempt || !directory_identity_.valid)) {
      ::close(parent_fd_);
      parent_fd_ = -1;
    }
#else
    (void)final_attempt;
#endif
  }

  int init(const std::string &prefix, bool *directory_unwritable) {
    // FileDumper normally creates the output's parent directories. Scratch is
    // needed before dump, so preserve that behavior here, including UTF-8
    // paths on Windows. These caller-owned parents are never removed by us.
    auto parent = ailego::FileHelper::PathFromUtf8(prefix).parent_path();
    std::error_code error;
#if defined(_WIN32)
    // Keep cleanup tied to the creation directory even if the process moves.
    if (!parent.is_absolute()) {
      parent = parent.empty() ? std::filesystem::current_path(error)
                              : std::filesystem::absolute(parent, error);
      if (error) return IndexError_OpenFile;
    }
    std::filesystem::create_directories(parent, error);
    if (error) {
      if (directory_unwritable && (error == std::errc::permission_denied ||
                                   error == std::errc::read_only_file_system)) {
        *directory_unwritable = true;
      }
      return IndexError_OpenFile;
    }
#else
    // Keep relative parents relative on POSIX so deeply nested working
    // directories (> PATH_MAX) do not fail with ENAMETOOLONG. All scratch
    // operations use parent_fd_ directly.
    if (!parent.empty()) {
      std::filesystem::create_directories(parent, error);
      if (error) {
        if (directory_unwritable &&
            (error == std::errc::permission_denied ||
             error == std::errc::read_only_file_system)) {
          *directory_unwritable = true;
        }
        return IndexError_OpenFile;
      }
    }
    // Search permission is sufficient when the platform supports it.
#if defined(O_SEARCH)
    constexpr int kAccess = O_SEARCH;
#elif defined(O_PATH)
    constexpr int kAccess = O_PATH;
#else
    constexpr int kAccess = O_RDONLY;
#endif
    const char *open_parent = parent.empty() ? "." : parent.c_str();
    parent_fd_ = ::open(open_parent, kAccess | O_DIRECTORY | O_CLOEXEC);
    if (parent_fd_ == -1) {
      if (directory_unwritable && (errno == EACCES || errno == EPERM)) {
        *directory_unwritable = true;
      }
      return IndexError_OpenFile;
    }
#endif
    static std::atomic<uint64_t> sequence{0};
    const auto stamp =
        std::chrono::steady_clock::now().time_since_epoch().count();
    for (size_t attempt = 0; attempt < 64; ++attempt) {
      const auto unique = sequence.fetch_add(1, std::memory_order_relaxed);
      auto name = ".zvec-buffer-build-" + std::to_string(stamp) + "-" +
                  std::to_string(unique);
#if defined(_WIN32)
      auto directory = parent / name;
      auto path = ailego::FileHelper::PathToUtf8(directory / "data");
      name = ailego::FileHelper::PathToUtf8(directory);
      const bool created = std::filesystem::create_directory(directory, error);
      if (!created && error && error != std::errc::file_exists) {
        if (directory_unwritable &&
            (error == std::errc::permission_denied ||
             error == std::errc::read_only_file_system)) {
          *directory_unwritable = true;
        }
        return IndexError_OpenFile;
      }
#else
      auto path = name + "/data";
      const bool created = ::mkdirat(parent_fd_, name.c_str(), S_IRWXU) == 0;
      if (!created && errno != EEXIST) {
        if (directory_unwritable &&
            (errno == EACCES || errno == EPERM || errno == EROFS)) {
          *directory_unwritable = true;
        }
        return IndexError_OpenFile;
      }
#endif
      if (!created) continue;
#if defined(_WIN32)
      directory_identity_ = ailego::File::IdentifyPath(name);
      if (!directory_identity_.valid) return IndexError_OpenFile;
#else
      // Ensure owner rwx on the private staging directory regardless of
      // process umask (e.g. umask 0200), while preserving any inherited
      // S_ISGID bit from a setgid parent directory.
      struct stat dir_st {};
      bool dir_chmod_ok = false;
      const int dir_fd =
          ::openat(parent_fd_, name.c_str(),
                   O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (dir_fd >= 0) {
        if (::fstat(dir_fd, &dir_st) == 0) {
          const mode_t desired = (dir_st.st_mode & S_ISGID) | S_IRWXU;
          dir_chmod_ok = ((dir_st.st_mode & S_IRWXU) == S_IRWXU) ||
                         (::fchmod(dir_fd, desired) == 0);
        }
        ::close(dir_fd);
      } else {
        // Capture the directory identity for rollback even on EMFILE.
        const bool permission_denied = errno == EACCES;
        if (::fstatat(parent_fd_, name.c_str(), &dir_st, AT_SYMLINK_NOFOLLOW) !=
                0 ||
            !S_ISDIR(dir_st.st_mode)) {
          return IndexError_CreateFile;
        }
        if (permission_denied) {
          const mode_t desired = (dir_st.st_mode & S_ISGID) | S_IRWXU;
          dir_chmod_ok =
              (::fchmodat(parent_fd_, name.c_str(), desired, 0) == 0);
        }
      }
      if (S_ISDIR(dir_st.st_mode)) {
        directory_identity_ = {static_cast<uint64_t>(dir_st.st_dev),
                               static_cast<uint64_t>(dir_st.st_ino), true};
      }
#endif
      directory_ = std::move(name);
      path_ = std::move(path);
#if !defined(_WIN32)
      if (!dir_chmod_ok) return IndexError_CreateFile;
#endif
      storage_ = IndexFactory::CreateStorage("BufferStorage");
      if (!storage_) return IndexError_NoExist;
      int ret = storage_->init(ailego::Params{});
      if (ret != 0) return ret;
      ret = storage_->open_temporary(path_, parent_fd_);
      if (ret != 0) return ret;
      // The open verified this descriptor against the exclusively created file.
      const int fd = storage_->vec_buffer_pool()->file_descriptor();
#if defined(_WIN32)
      identity_ = ailego::File::Identify(
          reinterpret_cast<ailego::File::NativeHandle>(_get_osfhandle(fd)));
#else
      identity_ = ailego::File::Identify(fd);
#endif
      if (!identity_.valid) return IndexError_OpenFile;
#if !defined(_WIN32)
      if (auto *hook = before_early_unlink_hook()) {
        hook(parent_fd_, directory_, path_);
      }
      // Unlink while the BufferStorage descriptors are open so abnormal exit
      // cannot leave scratch files behind. BufferStorage never reopens by path.
      cleanup(/*final_attempt=*/false);
#endif
      return 0;
    }
    return IndexError_OpenFile;
  }

  int parent_fd_{-1};
  std::string directory_;
  std::string path_;
  ailego::File::Identity directory_identity_;
  ailego::File::Identity identity_;
  IndexStorage::Pointer storage_;
  IndexStorage::Segment::Pointer segment_;
  size_t size_{0};
};

}  // namespace zvec::core
