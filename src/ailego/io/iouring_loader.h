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

// Raw-syscall wrapper for Linux io_uring: queue lifecycle via
// io_uring_setup/io_uring_enter + mmap, with zero dependency on liburing.
//
// setup() returns false when the kernel lacks the io_uring features we
// need (pre-5.6, missing IORING_OP_READ, or disabled), letting callers
// fall back to libaio or pread.
//
// Not thread-safe: each I/O thread must own its IoUringRing instance.

#pragma once

#if (defined(__linux) || defined(__linux__)) && !defined(__ANDROID__)

#include <sys/mman.h>
#include <unistd.h>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>
#include <ailego/io/iouring_def.h>
#include <zvec/ailego/buffer/process_rss_budget.h>

namespace zvec {
namespace ailego {

// Generic aligned read request shared by DiskANN and Buffer Storage.
// expected_len may be smaller than len for the final page of a file: the
// kernel still receives an O_DIRECT-aligned length, while execute() accepts
// the expected short read and zero-fills the rest of the destination.
struct IoUringRead {
  uint64_t offset{0};
  uint64_t len{0};
  void *buf{nullptr};
  uint64_t expected_len{0};

  IoUringRead() = default;

  IoUringRead(uint64_t offset, uint64_t len, void *buf,
              uint64_t expected_len = 0)
      : offset(offset),
        len(len),
        buf(buf),
        expected_len(expected_len == 0 ? len : expected_len) {
    assert(static_cast<size_t>(offset) % 512 == 0);
    assert(static_cast<size_t>(len) % 512 == 0);
    assert(reinterpret_cast<size_t>(buf) % 512 == 0);
    assert(this->expected_len <= len);
  }
};

// Generic aligned write request. execute_writes() copies every source into
// ring-owned staging before submission, so caller buffers are no longer
// referenced once the method returns, including on a drained failure.
struct IoUringWrite {
  uint64_t offset{0};
  uint64_t len{0};
  const void *buf{nullptr};

  IoUringWrite() = default;

  IoUringWrite(uint64_t offset, uint64_t len, const void *buf)
      : offset(offset), len(len), buf(buf) {
    assert(static_cast<size_t>(offset) % 512 == 0);
    assert(static_cast<size_t>(len) % 512 == 0);
  }
};

// Max SQEs submitted per io_uring_enter() call.
static constexpr uint32_t kIoUringMaxBatch = 128;

// Staging slot alignment — keeps O_DIRECT reads legal.
static constexpr size_t kIoUringStagingAlign = 4096;

class IoUringRing {
 public:
  IoUringRing();
  ~IoUringRing();

  IoUringRing(const IoUringRing &) = delete;
  IoUringRing &operator=(const IoUringRing &) = delete;

  // Create an io_uring with `entries` queue slots.  Returns false if the
  // kernel lacks io_uring or setup failed.  In iouring_loader.cc.
  bool setup(uint32_t entries);
  enum class SetupResult { kReady, kUnavailable, kNoMemory };
  SetupResult setup_with_status(uint32_t entries);

  // munmap all regions, close the ring fd, free staging.  Closing the fd
  // only *starts* asynchronous cancellation of in-flight requests, so call
  // this only when the ring is quiesced — or after abandon_staging().
  // In iouring_loader.cc.
  void teardown();

  // Grow the ring-owned staging pool to at least `bytes`.  Only safe while
  // the ring is quiesced (the old pool is freed here).  In iouring_loader.cc.
  bool ensure_staging(size_t bytes);

  // Keep admitted read backing across batches of one bounded search.
  void set_read_workspace_size(size_t bytes) {
    read_workspace_size_ = bytes;
  }
  bool prepare_search_read(size_t workspace_bytes, size_t batch_bytes) {
    set_read_workspace_size(workspace_bytes);
    return prepare_read_staging(batch_bytes);
  }
  bool has_read_workspace() const {
    return read_workspace_size_ != 0;
  }
  void release_read_workspace();

  // Take ownership of an existing metadata reservation for writeback staging.
  // Must be called before staging allocation. No second charge is taken.
  void adopt_staging_reservation(size_t bytes);

  // Deliberately leak the staging pool when in-flight requests cannot be
  // drained: the kernel may keep writing into it after the fd is closed.
  // Caller buffers are never handed to the kernel and remain safe.
  void abandon_staging() {
    if (!staging_) return;
    staging_ = nullptr;
    staging_size_ = 0;
    // The allocation has not been freed. Leave its charge quarantined too.
    staging_charge_ = 0;
    staging_projection_ = {};
    prepaid_staging_bytes_ = 0;
  }

  bool is_valid() const {
    return ring_fd_ >= 0;
  }

  // Execute a batch of aligned reads via io_uring. Returns 0 on success and
  // kReadWorkspaceUnavailable if the next search read cannot fit, or -1
  // on other failures. The caller may always fall back to pread because the
  // kernel only writes into the ring-owned staging pool.
  int execute(int fd, const IoUringRead *read_reqs, size_t count,
              size_t *completed_prefix = nullptr);

  int execute(int fd, const std::vector<IoUringRead> &read_reqs) {
    return execute(fd, read_reqs.data(), read_reqs.size());
  }

  // One bounded batch may remain in flight while the caller computes.
  // Requests are copied and the kernel only sees charged ring-owned staging.
  // Destinations must remain alive until completion or cancel_reads().
  int submit_reads(int fd, const IoUringRead *reads, size_t count);
  int get_completed_reads(size_t minimum, uint32_t *indices, size_t capacity);
  void cancel_reads();
  bool has_pending_reads() const;

  // Execute a batch of aligned writes via io_uring. The call blocks until all
  // accepted requests have completed, but the requests execute concurrently
  // in the kernel. A quarantined write can still modify the file after return.
  static constexpr int kQuarantined = -2;
  // No SQE was published for the uncompleted suffix.
  static constexpr int kReadWorkspaceUnavailable = -3;
  int execute_writes(int fd, const IoUringWrite *write_reqs, size_t count);

  int execute_writes(int fd, const std::vector<IoUringWrite> &write_reqs) {
    return execute_writes(fd, write_reqs.data(), write_reqs.size());
  }

 private:
  friend class IoUringStagingTestPeer;
  SetupResult map_control_regions(const io_uring_params &params);
  bool release_staging();
  int execute_impl(int fd, const IoUringRead *read_reqs,
                   const IoUringWrite *write_reqs, size_t count,
                   size_t *completed_prefix = nullptr);
  struct AsyncReads;
  std::unique_ptr<AsyncReads> async_reads_;
  std::unique_ptr<AsyncReads> idle_reads_;
  size_t read_workspace_size_{0};
  void finish_read_batch();
  bool prepare_read_staging(size_t bytes);
  int reap_reads(size_t minimum, uint32_t *indices, size_t capacity,
                 bool deliver);
  int enter(unsigned submit, unsigned minimum, unsigned flags);
  int (*enter_override_)(int, unsigned, unsigned, unsigned){nullptr};

  int ring_fd_{-1};

  // mmap'd region bases (needed for munmap).
  void *sq_ring_ptr_{nullptr};
  struct io_uring_sqe *sqes_ptr_{nullptr};
  void *cq_ring_ptr_{nullptr};
  size_t sq_ring_size_{0};
  size_t sqes_size_{0};
  size_t cq_ring_size_{0};
  ProcessRssBudget::MaterializationStamp sq_ring_projection_{};
  ProcessRssBudget::MaterializationStamp sqes_projection_{};
  ProcessRssBudget::MaterializationStamp cq_ring_projection_{};

  // SQ ring field pointers (into sq_ring_ptr_).
  unsigned *sq_head_{nullptr};
  unsigned *sq_tail_{nullptr};
  unsigned *sq_ring_mask_{nullptr};
  unsigned *sq_ring_entries_{nullptr};
  unsigned *sq_flags_{nullptr};
  unsigned *sq_dropped_{nullptr};
  unsigned *sq_array_{nullptr};

  // CQ ring field pointers (into cq_ring_ptr_).
  unsigned *cq_head_{nullptr};
  unsigned *cq_tail_{nullptr};
  unsigned *cq_ring_mask_{nullptr};
  unsigned *cq_ring_entries_{nullptr};
  unsigned *cq_overflow_{nullptr};
  struct io_uring_cqe *cqes_{nullptr};

  struct io_uring_sqe *sqes_{nullptr};

  // Ring-owned staging pool: the kernel reads into it and execute() copies
  // verified completions out, decoupling caller buffer lifetime from async
  // io_uring teardown (see abandon_staging()).
  char *staging_{nullptr};
  size_t staging_size_{0};
  size_t staging_charge_{0};
  ProcessRssBudget::MaterializationStamp staging_projection_{};
  size_t prepaid_staging_bytes_{0};

  unsigned sq_entries_{0};
  unsigned cq_entries_{0};
};

}  // namespace ailego
}  // namespace zvec

#endif  // __linux__
