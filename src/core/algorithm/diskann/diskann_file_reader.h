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

#define MAX_IO_DEPTH 128

#include <fcntl.h>
#include <array>
#include <atomic>

#if defined(__linux__) && !defined(__ANDROID__)
#include <ailego/io/iouring_loader.h>  // raw-syscall io_uring wrapper (IoUringRing)
#include <ailego/io/libaio_loader.h>  // dlopen-based libaio wrapper
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#elif defined(_WIN32) || defined(_WIN64)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0600
#endif
#include <Windows.h>

// Do not leak Win32's function-like aliases into headers included below.
// They otherwise rewrite qualified names such as FileHelper::DeleteFile().
#ifdef DeleteFile
#undef DeleteFile
#endif
#ifdef RemoveDirectory
#undef RemoveDirectory
#endif
#endif

#if !defined(_WIN32) && !defined(_WIN64)
#include <unistd.h>
#endif
#include <memory>
#include <string>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/io/io_backend.h>
#include <zvec/core/framework/index_context.h>
#include "diskann_read_memory.h"
#include "diskann_util.h"
#if defined(__APPLE__)
#include "diskann_read_cache.h"
#include "diskann_read_executor.h"
#endif

namespace zvec {
namespace ailego {
class VecBufferPool;
}
namespace core {

// IoBackend holds the selected backend for each thread. On Linux it also owns
// the resources required by the asynchronous backends. The priority is:
//   1. io_uring  (raw kernel syscalls — zero dependency)
//   2. libaio    (dlopen — soft dependency)
//   3. pread     (always available — synchronous fallback)
//
// macOS uses a real context with type kPread so that the active backend can be
// inspected and reported consistently instead of using an opaque placeholder.
// Windows stores a private file handle, completion port, and stable OVERLAPPED
// request slots in each I/O context. Keeping completion ports private prevents
// one context from consuming another context's completions.
// IOContext is a pointer to IoBackend; nullptr means uninitialised.
struct PendingBatch;
struct BufferReadBatch;

struct IoBackend {
  DiskAnnReadReservation memory;
  ailego::IOBackendType type{ailego::IOBackendType::kPread};

#if defined(__linux__) && !defined(__ANDROID__)
  ailego::IoUringRing ring{};
  io_context_t aio_ctx{nullptr};
  LibAioLoader::RingMemory aio_memory;
  std::unique_ptr<ailego::BudgetedMappedBuffer> aio_staging;
  const PendingBatch *aio_batch{nullptr};
  bool aio_active{false};
  bool aio_quarantined{false};
  const PendingBatch *ring_batch{nullptr};
#elif defined(_WIN32) || defined(_WIN64)
  std::array<OVERLAPPED, MAX_IO_DEPTH> reqs{};
  std::array<uint8_t, MAX_IO_DEPTH> active_requests{};
  HANDLE file_handle{INVALID_HANDLE_VALUE};
  HANDLE completion_port{nullptr};
  std::wstring file_path;
  uint64_t file_identity{0};
  const PendingBatch *iocp_batch{nullptr};
  uint32_t outstanding_count{0};
  uint64_t generation{0};
#endif
};

typedef IoBackend *IOContext;

int setup_io_ctx(IOContext &ctx);
int destroy_io_ctx(IOContext &ctx);

// Log the current DiskAnn I/O backend (io_uring, libaio, or pread). Probes the
// backend on first call. Android and iOS always use synchronous pread.
void log_diskann_io_backend();

#if defined(__linux__) && !defined(__ANDROID__)
using AlignedRead = ailego::IoUringRead;
#else
struct AlignedRead {
  uint64_t offset;
  uint64_t len;
  void *buf;
#if defined(__APPLE__)
  // Optional enclosing disk transfer. The logical request above remains the
  // cache key/payload; its destination must be the matching subrange here.
  uint64_t enclosing_offset{0}, enclosing_len{0};
  void *enclosing_buf{nullptr};
#endif

  AlignedRead() : offset(0), len(0), buf(nullptr) {}

  AlignedRead(uint64_t offset, uint64_t len, void *buf)
      : offset(offset), len(len), buf(buf) {
#if defined(__linux__) && !defined(__ANDROID__)
    // O_DIRECT requires 512-byte alignment on Linux.
    ailego_assert(static_cast<size_t>(offset) % 512 == 0);
    ailego_assert(static_cast<size_t>(len) % 512 == 0);
    ailego_assert(reinterpret_cast<size_t>(buf) % 512 == 0);
#endif
  }
};
#endif

struct PendingBatch {
  std::shared_ptr<BufferReadBatch> buffer;
#if defined(__linux__) && !defined(__ANDROID__)
  DiskAnnReadReservation ring_memory;
  std::vector<AlignedRead> ring_reads;
  ailego::OptionalBudgetedVector<struct iocb> cbs;
  ailego::OptionalBudgetedVector<struct iocb *> cb_ptrs;
  ailego::OptionalBudgetedVector<struct io_event> events;
  ailego::OptionalBudgetedVector<void *> destinations;
#elif defined(_WIN32) || defined(_WIN64)
  std::array<uint64_t, MAX_IO_DEPTH> expected_lengths;
  std::array<uint8_t, MAX_IO_DEPTH> completed;
  uint64_t generation{0};
#endif
  uint32_t n_submitted{0};
  uint32_t n_reaped{0};
  bool used_pread{false};

  bool has_async_requests() const {
    return !used_pread && n_reaped < n_submitted;
  }
};

class AlignedFileReader {
 public:
  virtual ~AlignedFileReader() = default;

  virtual void open(const std::string &fname) = 0;
  virtual void close() = 0;

  virtual int read(std::vector<AlignedRead> &read_reqs, IOContext &ctx,
                   bool async = false) = 0;

  virtual int submit(PendingBatch &batch, std::vector<AlignedRead> &read_reqs,
                     IOContext &ctx) = 0;

  virtual int get_completed(PendingBatch &batch, IOContext &ctx,
                            int min_completed,
                            std::vector<uint32_t> &completed_indices) = 0;

  // Release any lazy per-context file resources at an operation boundary.
  // POSIX backends keep their process-local queue resources for reuse; Windows
  // overrides this to close private file and completion-port handles.
  virtual void release_io_ctx(IOContext &ctx) = 0;

  virtual bool requires_io_context() const {
    return true;
  }
};

// POSIX reader implementation. Linux selects io_uring, libaio, or pread;
// macOS x86_64 and ARM64 use synchronous pread.
#if !defined(_WIN32) && !defined(_WIN64)
class LinuxAlignedFileReader : public AlignedFileReader {
 private:
  int file_desc;
#if defined(__APPLE__)
  std::unique_ptr<DiskAnnReadCache> read_cache_;
  std::shared_ptr<DiskAnnReadExecutor> read_executor_;
  bool profile_reads_{false};
  std::atomic<uint64_t> profile_batches_{0}, profile_requests_{0},
      profile_requested_bytes_{0}, profile_misses_{0}, profile_read_bytes_{0},
      profile_syscalls_{0}, profile_read_ns_{0}, profile_batch_ns_{0};
  int read_cached(const AlignedRead &req);
#endif

 public:
  LinuxAlignedFileReader();
  LinuxAlignedFileReader(int file_desc);
  LinuxAlignedFileReader(const LinuxAlignedFileReader &) = delete;
  LinuxAlignedFileReader &operator=(const LinuxAlignedFileReader &) = delete;
  ~LinuxAlignedFileReader() override;

 public:
  void open(const std::string &fname) override;
  // Duplicate an already-open descriptor so metadata and graph reads stay on
  // the same file object even if fname is atomically replaced.
  int open_from_handle(const std::string &fname, int source_fd);
  void close() override;
#if defined(__APPLE__)
  // Configure only while no operations are active; open/close discard cached
  // data so sectors can never leak across different file identities.
  int configure_read_cache(
      size_t budget_bytes,
      size_t record_bytes = DiskAnnReadCache::kSectorBytes);
  int configure_read_workers(size_t workers);
  size_t read_workers() const {
    return read_executor_ ? read_executor_->workers() : 1;
  }
  // Copy a cached node without scheduling I/O; callers may expand it before
  // choosing the rest of the disk frontier. No cache-owned pointer escapes.
  bool try_read_cached(const AlignedRead &req) {
    return read_cache_ && read_cache_->try_read(req.offset, req.len, req.buf);
  }
  size_t read_cache_bytes() const {
    return read_cache_ ? read_cache_->allocated_bytes() : 0;
  }
#endif

  int read(std::vector<AlignedRead> &read_reqs, IOContext &ctx,
           bool async = false) override;

  int submit(PendingBatch &batch, std::vector<AlignedRead> &read_reqs,
             IOContext &ctx) override;

  int get_completed(PendingBatch &batch, IOContext &ctx, int min_completed,
                    std::vector<uint32_t> &completed_indices) override;
  void release_io_ctx(IOContext &ctx) override;
};
#else
class WindowsAlignedFileReader : public AlignedFileReader {
 private:
  friend class WindowsAlignedFileReaderTestPeer;

  std::wstring file_path_;
  HANDLE stable_file_handle_{INVALID_HANDLE_VALUE};
  uint64_t file_identity_{0};

  int prepare_io_ctx(IOContext &ctx);
  void reset_io_ctx(IOContext &ctx);

 public:
  WindowsAlignedFileReader() = default;
  WindowsAlignedFileReader(const WindowsAlignedFileReader &) = delete;
  WindowsAlignedFileReader &operator=(const WindowsAlignedFileReader &) =
      delete;
  ~WindowsAlignedFileReader() override;

  void open(const std::string &fname) override;
  // Capture the same file object as an already-open buffered handle. This is
  // used while loading an index so metadata and later graph reads cannot come
  // from different files if fname is atomically replaced between the two.
  int open_from_handle(const std::string &fname, HANDLE source_handle);
  void close() override;

  int read(std::vector<AlignedRead> &read_reqs, IOContext &ctx,
           bool async = false) override;
  int submit(PendingBatch &batch, std::vector<AlignedRead> &read_reqs,
             IOContext &ctx) override;
  int get_completed(PendingBatch &batch, IOContext &ctx, int min_completed,
                    std::vector<uint32_t> &completed_indices) override;
  void release_io_ctx(IOContext &ctx) override;
};
#endif

#if defined(_WIN32) || defined(_WIN64)
using PlatformAlignedFileReader = WindowsAlignedFileReader;
#else
using PlatformAlignedFileReader = LinuxAlignedFileReader;
#endif

class BufferPoolAlignedFileReader : public AlignedFileReader {
 public:
  explicit BufferPoolAlignedFileReader(
      std::shared_ptr<ailego::VecBufferPool> pool);
  ~BufferPoolAlignedFileReader() override;

  void open(const std::string &fname) override;
  //! Capture the pool's file, not a potentially replaced pathname. Also works
  //! when the pool cannot reserve page-table memory and uses bypass-only I/O.
  int open_from_pool(const std::string &fname);
  void close() override;
  int read(std::vector<AlignedRead> &read_reqs, IOContext &ctx,
           bool async = false) override;
  int submit(PendingBatch &batch, std::vector<AlignedRead> &read_reqs,
             IOContext &ctx) override;
  // Copy only each requested node into its original sector-buffer position.
  // Returns false without writing destinations when any source is not resident;
  // the caller must then submit the complete sector reads normally.
  bool try_submit_cached_nodes(PendingBatch &batch,
                               const std::vector<AlignedRead> &read_reqs,
                               IOContext &ctx, const uint32_t *node_ids,
                               size_t node_size, size_t nodes_per_sector);
  int get_completed(PendingBatch &batch, IOContext &ctx, int min_completed,
                    std::vector<uint32_t> &completed_indices) override;
  void release_io_ctx(IOContext &ctx) override;

  bool requires_io_context() const override {
    return false;
  }

 private:
  std::shared_ptr<ailego::VecBufferPool> pool_;
  PlatformAlignedFileReader bypass_reader_;
  bool opened_{false};
};

}  // namespace core
}  // namespace zvec
