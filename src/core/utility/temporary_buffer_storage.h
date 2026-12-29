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

namespace zvec::core {

// An exclusively owned Buffer Pool file for fixed or appendable build scratch.
// On POSIX the file and its private directory are unlinked immediately after
// open. Windows deletes the scratch file when its last handle closes.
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
  // Test-only hook invoked after open and before the early unlink.
  using BeforeEarlyUnlinkHook = void (*)(int parent_fd,
                                         const std::string &directory_name,
                                         const std::string &relative_path);
  static BeforeEarlyUnlinkHook &before_early_unlink_hook() {
    static thread_local BeforeEarlyUnlinkHook hook = nullptr;
    return hook;
  }
#endif

  ~TemporaryBufferStorage() {
    temporary_file_.detach_temporary(scratch_, /*final_attempt=*/true);
    segment_.reset();
    if (storage_) storage_->close();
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
  static constexpr const char *kWorkspace = "workspace";

  TemporaryBufferStorage() = default;

  ZVEC_CORE_API int open_temporary_file();

  int init(const std::string &prefix, bool *directory_unwritable) {
    auto parent = ailego::FileHelper::PathFromUtf8(prefix).parent_path();
    std::error_code error;
    bool creation_started = false;
    if (!temporary_file_.create_temporary(std::move(parent), scratch_, error,
                                          &creation_started)) {
      if (!creation_started && directory_unwritable &&
          (error == std::errc::permission_denied ||
           error == std::errc::operation_not_permitted ||
           error == std::errc::read_only_file_system)) {
        *directory_unwritable = true;
      }
      return creation_started ? IndexError_CreateFile : IndexError_OpenFile;
    }
    storage_ = IndexFactory::CreateStorage("BufferStorage");
    if (!storage_) return IndexError_NoExist;
    int ret = storage_->init(ailego::Params{});
    if (ret != 0) return ret;
    ret = open_temporary_file();
    if (ret != 0) return ret;
#if !defined(_WIN32)
    if (auto *hook = before_early_unlink_hook()) {
      hook(scratch_.parent_fd, scratch_.directory, scratch_.path);
    }
#endif
    temporary_file_.detach_temporary(scratch_, /*final_attempt=*/false);
    return 0;
  }

  ailego::File temporary_file_;
  ailego::File::TemporaryPath scratch_;
  IndexStorage::Pointer storage_;
  IndexStorage::Segment::Pointer segment_;
  size_t size_{0};
};

}  // namespace zvec::core
