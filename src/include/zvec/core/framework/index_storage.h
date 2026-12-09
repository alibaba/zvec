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

#include <cstring>
#include <memory>
#include <new>
#include <vector>
#include <zvec/ailego/buffer/budgeted_buffer.h>
#include <zvec/ailego/buffer/memory_reservation.h>
#include <zvec/ailego/buffer/vector_page_table.h>
#include <zvec/ailego/container/params.h>
#include <zvec/ailego/io/file.h>
#include <zvec/core/framework/index_error.h>
#include <zvec/core/framework/index_module.h>

namespace zvec {
namespace core {

/*! Index Storage
 */
class IndexStorage : public IndexModule {
 public:
  //! Index Storage Pointer
  typedef std::shared_ptr<IndexStorage> Pointer;

  struct OpenOptions {
    bool create_if_missing{false};
    bool read_only{true};
    // Set only after this open exclusively creates and opens a new file.
    ailego::File::Identity *created_file{nullptr};
    // Let an owning Index finish algorithm initialization before publishing.
    bool defer_publication{false};
  };

  struct MemoryBlock {
    // A cached allocation may be recycled only after all MemoryBlock views
    // release their leases. This is independent of shared_ptr::use_count():
    // cache owners and weak-pointer promotions do not represent readers.
    class ScratchLease {
     public:
      virtual ~ScratchLease() = default;
      virtual void retain() noexcept = 0;
      virtual void release() noexcept = 0;
      virtual bool reusable(size_t bytes, size_t alignment) const noexcept = 0;
    };

    enum MemoryBlockType {
      MBT_UNKNOWN = 0,
      MBT_MMAP = 1,
      MBT_BUFFERPOOL = 2,
      MBT_HEAP_SCRATCH = 3,
      MBT_SHARED_SCRATCH = 4,
      MBT_REUSABLE_SCRATCH = 5,
    };

    MemoryBlock() = default;
    MemoryBlock(ailego::VecBufferPoolHandle *buffer_pool_handle,
                size_t block_id, void *data)
        : type_(MemoryBlockType::MBT_BUFFERPOOL) {
      buffer_pool_handle_ = buffer_pool_handle;
      buffer_block_id_ = block_id;
      data_ = data;
    }
    MemoryBlock(
        const std::shared_ptr<ailego::VecBufferPoolHandle> &buffer_pool_handle,
        size_t block_id, void *data)
        : type_(MemoryBlockType::MBT_BUFFERPOOL),
          data_(data),
          buffer_pool_handle_owner_(buffer_pool_handle),
          buffer_pool_handle_(buffer_pool_handle.get()),
          buffer_block_id_(block_id) {}
    MemoryBlock(void *data) : type_(MemoryBlockType::MBT_MMAP), data_(data) {}

    //! Build an owned heap block; size enables safe deep copies.
    static MemoryBlock MakeOwned(void *owned, size_t size) {
      MemoryBlock mb;
      mb.type_ = MemoryBlockType::MBT_HEAP_SCRATCH;
      mb.data_ = owned;
      mb.scratch_size_ = size;
      mb.scratch_capacity_ = size;
      return mb;
    }

    //! Reserve before allocating; the charge follows ownership, including
    //! copies and blocks that outlive their storage. Zero alignment uses
    //! malloc.
    static MemoryBlock AllocateOwned(size_t size, size_t alignment = 0) {
      return AllocateOwnedImpl(size, alignment, true);
    }

    //! Allocate an owned heap block without charging MemoryLimitPool (for
    //! plain MMAP paths that preserve baseline heap allocation). Zero
    //! alignment uses malloc.
    static MemoryBlock AllocateUnbudgetedOwned(size_t size,
                                               size_t alignment = 0) {
      return AllocateOwnedImpl(size, alignment, false);
    }

    // The caller has acquired one reader lease. Heap copies remain deep;
    // mapping copies acquire leases. Moves transfer the existing lease.
    static MemoryBlock MakeReusedScratch(
        void *data, const std::shared_ptr<ScratchLease> &owner,
        bool deep_copy) {
      MemoryBlock mb;
      mb.type_ = MBT_REUSABLE_SCRATCH;
      mb.data_ = data;
      mb.scratch_lease_ = owner;
      mb.scratch_deep_copy_ = deep_copy;
      return mb;
    }

    bool can_reuse_scratch(size_t bytes, size_t alignment) const noexcept {
      // A slice owns a lease but cannot use the full arena's writable extent
      // or alignment from its own starting address.
      if (scratch_lease_) {
        return type_ == MBT_REUSABLE_SCRATCH &&
               scratch_lease_->reusable(bytes, alignment);
      }
      return type_ == MBT_HEAP_SCRATCH && data_ && scratch_capacity_ >= bytes &&
             (!alignment ||
              reinterpret_cast<uintptr_t>(data_) % alignment == 0);
    }

    //! Build a non-owning view over caller-managed memory (e.g. a query-level
    //! scratch arena). The block frees and pins nothing on destruction, so the
    //! backing buffer must outlive every copy of this block. Uses the MMAP
    //! representation whose destructor is a no-op.
    static MemoryBlock MakeBorrowedView(void *data) {
      MemoryBlock mb;
      mb.type_ = MemoryBlockType::MBT_MMAP;
      mb.data_ = data;
      return mb;
    }

    //! Keep a shared backing allocation alive while a slice is in use.
    //! Owned snapshots can retain the existing deep-copy behavior.
    static MemoryBlock MakeSharedView(void *data,
                                      const std::shared_ptr<void> &owner,
                                      bool deep_copy = false) {
      MemoryBlock mb;
      mb.type_ = MemoryBlockType::MBT_SHARED_SCRATCH;
      mb.data_ = data;
      mb.scratch_owner_ = owner;
      mb.scratch_deep_copy_ = deep_copy;
      return mb;
    }

    // A bounded scratch slice and its copies keep the backing alive.
    MemoryBlock share_scratch_slice(size_t offset, size_t bytes) const {
      if ((type_ != MBT_SHARED_SCRATCH && type_ != MBT_REUSABLE_SCRATCH) ||
          (!scratch_owner_ && !scratch_lease_) || !data_ ||
          offset > scratch_size_ || bytes > scratch_size_ - offset) {
        return {};
      }
      MemoryBlock slice;
      slice.type_ = MBT_SHARED_SCRATCH;
      slice.data_ = static_cast<char *>(data_) + offset;
      slice.scratch_owner_ = scratch_owner_;
      slice.scratch_size_ = bytes;
      slice.scratch_lease_ = scratch_lease_;
      if (slice.scratch_lease_) slice.scratch_lease_->retain();
      return slice;
    }

    MemoryBlock(const MemoryBlock &rhs) {
      switch (rhs.type_) {
        case MemoryBlockType::MBT_MMAP:
          this->reset(rhs.data_);
          break;
        case MemoryBlockType::MBT_BUFFERPOOL:
          if (rhs.buffer_pool_handle_owner_) {
            this->reset(rhs.buffer_pool_handle_owner_, rhs.buffer_block_id_,
                        rhs.data_);
          } else {
            this->reset(rhs.buffer_pool_handle_, rhs.buffer_block_id_,
                        rhs.data_);
          }
          buffer_pool_handle_->acquire_one(buffer_block_id_);
          break;
        case MemoryBlockType::MBT_HEAP_SCRATCH:
          // Heap blocks do not share ownership.
          deep_copy_from(rhs);
          break;
        case MemoryBlockType::MBT_REUSABLE_SCRATCH:
        case MemoryBlockType::MBT_SHARED_SCRATCH:
          if (rhs.scratch_deep_copy_) {
            deep_copy_from(rhs);
            break;
          }
          type_ = rhs.type_;
          data_ = rhs.data_;
          scratch_owner_ = rhs.scratch_owner_;
          scratch_size_ = rhs.scratch_size_;
          scratch_lease_ = rhs.scratch_lease_;
          if (scratch_lease_) scratch_lease_->retain();
          break;
        default:
          break;
      }
    }

    MemoryBlock(MemoryBlock &&rhs) noexcept {
      switch (rhs.type_) {
        case MemoryBlockType::MBT_MMAP:
          this->reset(rhs.data_);
          break;
        case MemoryBlockType::MBT_BUFFERPOOL:
          type_ = MemoryBlockType::MBT_BUFFERPOOL;
          data_ = rhs.data_;
          buffer_pool_handle_owner_ = std::move(rhs.buffer_pool_handle_owner_);
          buffer_pool_handle_ = rhs.buffer_pool_handle_;
          buffer_block_id_ = rhs.buffer_block_id_;
          rhs.buffer_pool_handle_ = nullptr;
          rhs.data_ = nullptr;
          rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
          break;
        case MemoryBlockType::MBT_HEAP_SCRATCH:
          type_ = MemoryBlockType::MBT_HEAP_SCRATCH;
          data_ = rhs.data_;
          scratch_size_ = rhs.scratch_size_;
          scratch_capacity_ = rhs.scratch_capacity_;
          scratch_charge_ = std::move(rhs.scratch_charge_);
          scratch_budgeted_ = rhs.scratch_budgeted_;
          rhs.data_ = nullptr;
          rhs.scratch_size_ = 0;
          rhs.scratch_budgeted_ = true;
          rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
          break;
        case MemoryBlockType::MBT_REUSABLE_SCRATCH:
        case MemoryBlockType::MBT_SHARED_SCRATCH:
          type_ = rhs.type_;
          data_ = rhs.data_;
          scratch_owner_ = std::move(rhs.scratch_owner_);
          scratch_size_ = rhs.scratch_size_;
          scratch_lease_ = std::exchange(rhs.scratch_lease_, nullptr);
          scratch_deep_copy_ = rhs.scratch_deep_copy_;
          rhs.data_ = nullptr;
          rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
          break;
        default:
          break;
      }
    }

    MemoryBlock &operator=(const MemoryBlock &rhs) {
      if (this != &rhs) {
        switch (rhs.type_) {
          case MemoryBlockType::MBT_MMAP:
            this->reset(rhs.data_);
            break;
          case MemoryBlockType::MBT_BUFFERPOOL:
            if (rhs.buffer_pool_handle_owner_) {
              this->reset(rhs.buffer_pool_handle_owner_, rhs.buffer_block_id_,
                          rhs.data_);
            } else {
              this->reset(rhs.buffer_pool_handle_, rhs.buffer_block_id_,
                          rhs.data_);
            }
            buffer_pool_handle_->acquire_one(buffer_block_id_);
            break;
          case MemoryBlockType::MBT_HEAP_SCRATCH:
            release_current();
            deep_copy_from(rhs);
            break;
          case MemoryBlockType::MBT_REUSABLE_SCRATCH:
          case MemoryBlockType::MBT_SHARED_SCRATCH:
            if (rhs.scratch_deep_copy_) {
              release_current();
              deep_copy_from(rhs);
              break;
            }
            release_current();
            type_ = rhs.type_;
            data_ = rhs.data_;
            scratch_owner_ = rhs.scratch_owner_;
            scratch_size_ = rhs.scratch_size_;
            scratch_lease_ = rhs.scratch_lease_;
            if (scratch_lease_) scratch_lease_->retain();
            break;
          default:
            release_current();
            break;
        }
      }
      return *this;
    }

    MemoryBlock &operator=(MemoryBlock &&rhs) noexcept {
      if (this != &rhs) {
        switch (rhs.type_) {
          case MemoryBlockType::MBT_MMAP:
            this->reset(rhs.data_);
            break;
          case MemoryBlockType::MBT_BUFFERPOOL:
            release_current();
            type_ = MemoryBlockType::MBT_BUFFERPOOL;
            data_ = rhs.data_;
            buffer_pool_handle_owner_ =
                std::move(rhs.buffer_pool_handle_owner_);
            buffer_pool_handle_ = rhs.buffer_pool_handle_;
            buffer_block_id_ = rhs.buffer_block_id_;
            rhs.buffer_pool_handle_ = nullptr;
            rhs.data_ = nullptr;
            rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
            break;
          case MemoryBlockType::MBT_HEAP_SCRATCH:
            release_current();
            type_ = MemoryBlockType::MBT_HEAP_SCRATCH;
            data_ = rhs.data_;
            scratch_size_ = rhs.scratch_size_;
            scratch_capacity_ = rhs.scratch_capacity_;
            scratch_charge_ = std::move(rhs.scratch_charge_);
            scratch_budgeted_ = rhs.scratch_budgeted_;
            rhs.data_ = nullptr;
            rhs.scratch_size_ = 0;
            rhs.scratch_budgeted_ = true;
            rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
            break;
          case MemoryBlockType::MBT_REUSABLE_SCRATCH:
          case MemoryBlockType::MBT_SHARED_SCRATCH:
            release_current();
            type_ = rhs.type_;
            data_ = rhs.data_;
            scratch_owner_ = std::move(rhs.scratch_owner_);
            scratch_size_ = rhs.scratch_size_;
            scratch_lease_ = std::exchange(rhs.scratch_lease_, nullptr);
            scratch_deep_copy_ = rhs.scratch_deep_copy_;
            rhs.data_ = nullptr;
            rhs.type_ = MemoryBlockType::MBT_UNKNOWN;
            break;
          default:
            release_current();
            break;
        }
      }
      return *this;
    }

    ~MemoryBlock() {
      switch (type_) {
        case MemoryBlockType::MBT_MMAP:
          break;
        case MemoryBlockType::MBT_BUFFERPOOL:
          if (buffer_pool_handle_) {
            buffer_pool_handle_->release_one(buffer_block_id_);
          }
          break;
        case MemoryBlockType::MBT_HEAP_SCRATCH:
          release_owned();
          break;
        case MemoryBlockType::MBT_REUSABLE_SCRATCH:
        case MemoryBlockType::MBT_SHARED_SCRATCH:
          if (scratch_lease_) scratch_lease_->release();
          break;
        default:
          break;
      }
      data_ = nullptr;
      scratch_size_ = 0;
    }

    const void *data() const {
      return data_;
    }

    void reset() {
      release_current();
    }

    void reset(ailego::VecBufferPoolHandle *buffer_pool_handle, size_t block_id,
               void *data) {
      release_current();
      type_ = MemoryBlockType::MBT_BUFFERPOOL;
      buffer_pool_handle_ = buffer_pool_handle;
      buffer_block_id_ = block_id;
      data_ = data;
    }

    void reset(
        const std::shared_ptr<ailego::VecBufferPoolHandle> &buffer_pool_handle,
        size_t block_id, void *data) {
      release_current();
      type_ = MemoryBlockType::MBT_BUFFERPOOL;
      buffer_pool_handle_owner_ = buffer_pool_handle;
      buffer_pool_handle_ = buffer_pool_handle.get();
      buffer_block_id_ = block_id;
      data_ = data;
    }

    void reset(void *data) {
      release_current();
      type_ = MemoryBlockType::MBT_MMAP;
      data_ = data;
    }

    MemoryBlockType type_{MBT_UNKNOWN};
    void *data_{nullptr};
    std::shared_ptr<ailego::VecBufferPoolHandle> buffer_pool_handle_owner_{};
    mutable ailego::VecBufferPoolHandle *buffer_pool_handle_{nullptr};
    size_t buffer_block_id_{0};
    //! Byte size used to copy heap scratch blocks.
    size_t scratch_size_{0};
    //! Shared allocation backing a scratch slice, independent of storage.
    std::shared_ptr<void> scratch_owner_{};

   private:
    void release_owned() {
      if (data_) {
        ailego_free(data_);
        data_ = nullptr;
      }
      scratch_size_ = 0;
      scratch_charge_.retain_at_most(0);
    }

    //! Release the current representation and reset the block.
    void release_current() {
      switch (type_) {
        case MemoryBlockType::MBT_BUFFERPOOL:
          if (buffer_pool_handle_) {
            buffer_pool_handle_->release_one(buffer_block_id_);
            buffer_pool_handle_ = nullptr;
          }
          buffer_pool_handle_owner_.reset();
          break;
        case MemoryBlockType::MBT_HEAP_SCRATCH:
          release_owned();
          break;
        case MemoryBlockType::MBT_REUSABLE_SCRATCH:
        case MemoryBlockType::MBT_SHARED_SCRATCH:
          if (scratch_lease_) scratch_lease_->release();
          scratch_lease_ = nullptr;
          scratch_deep_copy_ = false;
          scratch_owner_.reset();
          break;
        default:
          break;
      }
      data_ = nullptr;
      scratch_size_ = 0;
      type_ = MemoryBlockType::MBT_UNKNOWN;
      scratch_capacity_ = 0;
      scratch_deep_copy_ = false;
      scratch_budgeted_ = true;
    }

    static MemoryBlock AllocateOwnedImpl(size_t size, size_t alignment,
                                         bool budgeted) {
      MemoryBlock mb;
      mb.type_ = MemoryBlockType::MBT_HEAP_SCRATCH;
      mb.scratch_budgeted_ = budgeted;
      if (!size) return mb;
      auto alloc = [&] {
        mb.data_ = alignment ? ailego_aligned_malloc(size, alignment)
                             : ailego_malloc(size);
        if (!mb.data_) throw std::bad_alloc();
      };
      if (budgeted) {
        mb.scratch_charge_.add_for_allocation(size, alloc);
      } else {
        alloc();
      }
      mb.scratch_size_ = size;
      mb.scratch_capacity_ = size;
      return mb;
    }

    //! Deep-copy heap scratch ownership.
    void deep_copy_from(const MemoryBlock &rhs) {
      const bool budgeted = rhs.type_ != MemoryBlockType::MBT_HEAP_SCRATCH ||
                            rhs.scratch_budgeted_;
      auto copy =
          AllocateOwnedImpl(rhs.data_ ? rhs.scratch_size_ : 0, 0, budgeted);
      if (rhs.data_ && rhs.scratch_size_)
        std::memcpy(copy.data_, rhs.data_, rhs.scratch_size_);
      *this = std::move(copy);
    }

    ailego::MemoryReservation scratch_charge_;
    size_t scratch_capacity_{0};
    std::shared_ptr<ScratchLease> scratch_lease_;
    bool scratch_deep_copy_{false};
    bool scratch_budgeted_{true};
  };

  struct SegmentData {
    //! Constructor
    SegmentData() : offset(0u), length(0u), data(nullptr) {}

    //! Constructor
    SegmentData(size_t off, size_t len)
        : offset(off), length(len), data(nullptr) {}

    SegmentData(size_t off, size_t len, const void *ptr)
        : offset(off), length(len), data(ptr) {}

    //! Members
    size_t offset;
    size_t length;
    const void *data;
  };

  /*! Index Storage Segment
   */
  struct Segment {
    //! Index Storage Pointer
    typedef std::shared_ptr<Segment> Pointer;

    //! Cache admission/eviction hint. Backends without an evictable cache
    //! ignore it; page-backed storage maps it to its eviction queues.
    enum class CachePriority : uint8_t {
      kLow = 0,
      kNormal = 1,
      kHigh = 2,
    };

    //! One contiguous portion of a scatter read.
    struct ReadSpan {
      const uint8_t *data{nullptr};
      size_t size{0};
    };

    //! A bounded-lifetime scatter read. Page-backed implementations may
    //! return independently pinned spans; contiguous backends use fallback.
    struct ScatterBlock {
      using Spans = ailego::BudgetedVector<ReadSpan>;

      // Backends may retain charged descriptors without retaining page pins.
      // A separately copied lease must keep its pins until its last owner dies.
      struct Workspace {
        virtual ~Workspace() = default;
        virtual void reset() noexcept = 0;
      };

      ScatterBlock() = default;
      ScatterBlock(const ScatterBlock &) = delete;
      ScatterBlock &operator=(const ScatterBlock &) = delete;
      ScatterBlock(ScatterBlock &&) = default;
      ScatterBlock &operator=(ScatterBlock &&) = default;

      // Capacity remains charged across reset(), which retains it for reuse.
      Spans spans{};
      std::shared_ptr<void> lease{};
      MemoryBlock fallback{};
      size_t size{0};
      std::shared_ptr<Workspace> workspace{};

      void reset() {
        spans.clear();
        lease.reset();
        if (workspace) {
          if (workspace.use_count() == 1) {
            workspace->reset();
          } else {
            workspace.reset();
          }
        }
        fallback.reset();
        size = 0;
      }

      void reset_contiguous(MemoryBlock block, size_t length) {
        reset();
        fallback = std::move(block);
        size = length;
        if (length != 0) {
          spans.push_back(
              {static_cast<const uint8_t *>(fallback.data()), length});
        }
      }

      void reset_scattered(Spans read_spans, std::shared_ptr<void> read_lease,
                           size_t length) {
        reset();
        spans = std::move(read_spans);
        lease = std::move(read_lease);
        size = length;
      }
    };

    //! One bounded-lifetime read in a batch. Requests may reference different
    //! segments owned by the same storage so backends can merge their page
    //! misses into one I/O submission.
    struct BorrowedRead {
      BorrowedRead() = default;
      BorrowedRead(Segment *segment_arg, size_t offset_arg, size_t length_arg,
                   MemoryBlock *block_arg)
          : segment(segment_arg),
            offset(offset_arg),
            length(length_arg),
            block(block_arg) {}

      Segment *segment;
      size_t offset;
      size_t length;
      MemoryBlock *block;
    };

    //! Destructor
    virtual ~Segment() = default;

    //! Retrieve size of data
    virtual size_t data_size() const = 0;

    //! Retrieve offset of data
    virtual size_t data_offset() const {
      return 0;
    }

    //! Retrieve crc of data
    virtual uint32_t data_crc() const = 0;

    //! Retrieve size of padding
    virtual size_t padding_size() const = 0;

    //! Retrieve capacity of segment
    virtual size_t capacity() const = 0;

    //! Copy into caller-owned memory. Dynamic destinations must be admitted
    //! before allocation; fetch does not charge them again. Storage backends
    //! are responsible for budgeting any intermediate buffers they allocate.
    virtual size_t fetch(size_t offset, void *buf, size_t len) const = 0;

    //! Inspect immediately after a failed read/fetch on this thread. Backends
    //! with only byte-count APIs may expose a more specific failure reason.
    virtual int read_error() const {
      return IndexError_ReadData;
    }
    //! Read data from segment. Keep the block alive while using its data.
    //! Resetting or destroying the block releases owned buffers/cache pins;
    //! mmap and memory-backed views still require their segment to stay alive.
    virtual size_t read(size_t offset, MemoryBlock &data, size_t len) = 0;

    //! Read bytes that the caller guarantees will never be modified after
    //! publication. Page-backed writable storage may safely return a pinned
    //! direct view instead of copying the range for snapshot isolation.
    virtual size_t read_immutable(size_t offset, MemoryBlock &data,
                                  size_t len) {
      return read(offset, data, len);
    }

    //! Borrowed read; release the block before this Segment. The default keeps
    //! the owning read behavior.
    virtual size_t read_borrowed(size_t offset, MemoryBlock &data, size_t len) {
      return read(offset, data, len);
    }

    //! Borrowed-handle variant of read_immutable().
    virtual size_t read_borrowed_immutable(size_t offset, MemoryBlock &data,
                                           size_t len) {
      return read_immutable(offset, data, len);
    }

    //! Whether batching is currently preferable to scalar borrowed reads.
    virtual bool prefer_borrowed_batch() const {
      return false;
    }

    //! Batch borrowed reads. The default preserves compatibility by issuing
    //! scalar reads; page-backed implementations may override this to batch
    //! misses while keeping each returned MemoryBlock pinned independently.
    virtual bool read_borrowed_batch(BorrowedRead *reads, size_t count) {
      if (count == 0) {
        return true;
      }
      if (reads == nullptr) {
        return false;
      }
      for (size_t i = 0; i < count; ++i) {
        if (reads[i].segment == nullptr || reads[i].block == nullptr) {
          return false;
        }
      }
      for (size_t i = 0; i < count; ++i) {
        reads[i].block->reset();
      }
      for (size_t i = 0; i < count; ++i) {
        BorrowedRead &request = reads[i];
        if (request.segment->read_borrowed(request.offset, *request.block,
                                           request.length) != request.length) {
          for (size_t j = 0; j < count; ++j) {
            reads[j].block->reset();
          }
          return false;
        }
      }
      return true;
    }

    virtual bool read(SegmentData *, size_t) {
      return false;
    }

    //! Write data into the storage with offset
    virtual size_t write(size_t offset, const void *data, size_t len) = 0;

    //! Resize size of data
    virtual size_t resize(size_t size) = 0;

    //! Update crc of data
    virtual void update_data_crc(uint32_t crc) = 0;

    //! Clone the segment
    virtual Pointer clone() = 0;

    //! Retrieve the stable base data pointer if the storage backend supports
    //! it (e.g. mmap-backed storage). Returns nullptr for backends with
    //! mutable/evictable buffers (e.g. BufferStorage). When non-null the
    //! caller may compute element addresses as base_data() + offset directly,
    //! avoiding the full pointer chain through chunk->read().
    virtual const uint8_t *base_data() const {
      return nullptr;
    }

    virtual size_t abs_data_offset() const {
      return 0;
    }

    virtual void prefetch(size_t offset, size_t len,
                          CachePriority priority = CachePriority::kLow) {
      (void)offset;
      (void)len;
      (void)priority;
    }

    //! Apply ordered writes to this segment. Kept at the end of the vtable so
    //! existing method slots remain stable. Backends may share pins/latches;
    //! the default preserves the scalar write contract.
    virtual bool write_batch(const SegmentData *writes, size_t count) {
      if (count == 0) {
        return true;
      }
      if (writes == nullptr) {
        return false;
      }
      for (size_t i = 0; i < count; ++i) {
        if (writes[i].length == 0) {
          continue;
        }
        if (writes[i].data == nullptr ||
            write(writes[i].offset, writes[i].data, writes[i].length) !=
                writes[i].length) {
          return false;
        }
      }
      return true;
    }

    //! Size-aware batch preference. The default retains the backend's existing
    //! policy; page-backed writable storage can account for cross-page cost.
    virtual bool prefer_borrowed_batch_for(size_t value_size) const {
      (void)value_size;
      return prefer_borrowed_batch();
    }

    //! Immutable counterpart of read_borrowed_batch(). Writable page-backed
    //! storage may safely batch and pin ranges that will never be modified
    //! after publication.
    virtual bool read_borrowed_batch_immutable(BorrowedRead *reads,
                                               size_t count) {
      if (count == 0) {
        return true;
      }
      if (reads == nullptr) {
        return false;
      }
      for (size_t i = 0; i < count; ++i) {
        if (reads[i].segment == nullptr || reads[i].block == nullptr) {
          return false;
        }
      }
      for (size_t i = 0; i < count; ++i) {
        reads[i].block->reset();
      }
      for (size_t i = 0; i < count; ++i) {
        BorrowedRead &request = reads[i];
        if (request.segment->read_borrowed_immutable(
                request.offset, *request.block, request.length) !=
            request.length) {
          for (size_t j = 0; j < count; ++j) {
            reads[j].block->reset();
          }
          return false;
        }
      }
      return true;
    }

    //! Read a logical range as one or more stable spans. The returned pointers
    //! remain valid until ScatterBlock::reset() or destruction. The default
    //! preserves compatibility by returning one contiguous MemoryBlock.
    virtual size_t read_scatter(size_t offset, ScatterBlock &data, size_t len) {
      data.reset();
      MemoryBlock block;
      const size_t read_size = read(offset, block, len);
      if (read_size != 0) {
        data.reset_contiguous(std::move(block), read_size);
      }
      return read_size;
    }

    //! Inspect immediately after a failed write or write_batch on this thread.
    virtual int write_error() const {
      return IndexError_WriteData;
    }

    class PreparedWrite {
     public:
      virtual ~PreparedWrite() = default;
      virtual void commit() noexcept = 0;
    };

    // A successful preparation owns the input bytes and all required page
    // pins. Destroying the result cancels it without marking data dirty.
    // Keep the storage open until all prepared write results are destroyed.
    virtual int prepare_write_batch(const SegmentData *, size_t,
                                    std::unique_ptr<PreparedWrite> *) {
      return IndexError_Unsupported;
    }
  };

  //! Destructor
  ~IndexStorage() override = default;

  //! Initialize storage
  virtual int init(const ailego::Params &params) = 0;

  //! Cleanup storage
  virtual int cleanup() = 0;

  //! Open storage
  virtual int open(const std::string &path, bool create_if_missing) = 0;

  //! Open with independent creation and access permissions. Implementations
  //! that have not opted in return Unsupported instead of ignoring access.
  int open(const std::string &path, const OpenOptions &options) {
    if (options.created_file) *options.created_file = {};
    if (options.create_if_missing && options.read_only) {
      return IndexError_InvalidArgument;
    }
    return open_with_options(path, options);
  }

  //! Flush storage
  virtual int flush() = 0;

  //! Close storage
  virtual int close() = 0;

  //! Append a segment into storage
  virtual int append(const std::string &id, size_t size) = 0;

  //! Refresh meta information (checksum, update time, etc.)
  virtual void refresh(uint64_t check_point) = 0;

  //! Retrieve check point of storage
  virtual uint64_t check_point() const = 0;

  //! Retrieve a segment by id
  virtual Segment::Pointer get(const std::string &id, int level = -1) = 0;

  virtual std::map<std::string, Segment::Pointer> get_all() const {
    // LOG_ERROR("get_all() Not Implemented");
    std::map<std::string, Segment::Pointer> result;
    return result;
  }

  //! Test if it a segment exists
  virtual bool has(const std::string &id) const = 0;

  //! Retrieve magic number of index
  virtual uint32_t magic() const = 0;

  //! huge page
  virtual bool is_huge_page() const {
    return false;
  }

  //! Retrieve the memory block type of this storage
  virtual MemoryBlock::MemoryBlockType memory_block_type() const {
    return MemoryBlock::MBT_MMAP;
  }

  //! Return the backing pool, including bypass-only mode. Check cache_enabled()
  //! before using its page cache; its backing file is available in either mode.
  virtual std::shared_ptr<ailego::VecBufferPool> vec_buffer_pool() const {
    return nullptr;
  }

  //! Test if the storage has unflushed data
  virtual bool is_dirty() const {
    return false;
  }

  //! Retrieve file ptr if has
  virtual std::shared_ptr<ailego::File> file() const {
    return nullptr;
  }

  virtual std::string file_path() const {
    return "";
  }

 protected:
  //! Separate dispatch keeps legacy open() overrides source-compatible.
  virtual int open_with_options(const std::string &, const OpenOptions &) {
    return IndexError_Unsupported;
  }

 public:
  virtual int publish_creation() {
    return 0;
  }

  //! Let a reader prepare its read-only working set when explicitly selected.
  virtual bool automatic_warmup_enabled() const {
    return false;
  }

 private:
  friend class TemporaryBufferStorage;
  // The owner of an exclusively created scratch directory can discard its data.
  virtual int open_temporary(const std::string &, int /*parent_fd*/ = -1) {
    return IndexError_Unsupported;
  }
};

}  // namespace core
}  // namespace zvec
