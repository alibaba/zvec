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

#include <algorithm>
#include <limits>
#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include <zvec/ailego/buffer/budgeted_mapped_buffer.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_provider.h>
#include "utility_params.h"

namespace zvec {
namespace core {

// Internal capability for holders and providers to declare whether temporary
// build/export workspaces (such as FlatBuilder's column-major transpose
// buffers) should be charged against MemoryLimitPool. Public IndexHolder and
// IndexProvider ABIs remain unchanged.
class BudgetedInputPolicy {
 public:
  // Sentinel indicating a storage-backed input whose iterator workspace cost
  // has not been modeled explicitly. Callers must not assume a resident matrix
  // fits under this sentinel when auto-paging can save memory.
  static constexpr size_t kUnknownIteratorWorkspace =
      std::numeric_limits<size_t>::max();

  virtual ~BudgetedInputPolicy() = default;

  // Return true when temporary build/export workspaces operating on this input
  // should be charged against MemoryLimitPool (BufferPool-backed inputs).
  // Plain MMAP and plain-heap inputs return false to preserve baseline heap
  // allocation.
  virtual bool budget_workspace() const = 0;

  // Minimum MemoryLimitPool bytes required by one sequential iterator while
  // reading a row or batch (0 for direct in-memory/MMAP inputs). Storage-backed
  // holders that do not override this method report kUnknownIteratorWorkspace
  // so auto-paging does not underestimate large block or transpose buffers.
  virtual size_t iterator_workspace_bytes() const noexcept {
    return budget_workspace() ? kUnknownIteratorWorkspace : 0;
  }
};

// Minimum MemoryLimitPool bytes charged for a single MemoryBlock read of
// `read_bytes` from a BufferReadStorage / BufferStorage segment (cross-page
// allocation plus one buffer-pool / O_DIRECT I/O page).
inline size_t StorageBlockReadWorkspaceBytes(size_t read_bytes) noexcept {
  if (read_bytes == 0) return 0;
  const size_t page_bytes = ailego::MemoryLimitPool::page_buffer_size();
  if (page_bytes == 0) return 0;
  auto sat_add = [](size_t a, size_t b) {
    return a <= std::numeric_limits<size_t>::max() - b
               ? a + b
               : std::numeric_limits<size_t>::max();
  };
  constexpr size_t kAlign = kBufferReadCopyAlignment;
  if (read_bytes > std::numeric_limits<size_t>::max() - (kAlign - 1)) {
    return std::numeric_limits<size_t>::max();
  }
  const size_t alloc_size = (read_bytes + (kAlign - 1UL)) & ~(kAlign - 1UL);
  size_t block_charge = 0;
  if (alloc_size >= 2 * page_bytes) {
    // BufferReadStorage::read_owned wraps large cross-page blocks in
    // allocate_shared<BudgetedMappedBuffer>(...). Include both the mapped
    // buffer charge and its budgeted shared_ptr control block.
    using MappedBuf = ailego::BudgetedMappedBuffer;
    const size_t control_block =
        sat_add(ailego::BudgetedAllocator<MappedBuf>::allocation_bytes(1),
                3 * sizeof(void *));
    block_charge = sat_add(MappedBuf::charged_bytes(alloc_size), control_block);
  } else {
    // Smaller cross-page reads allocate aligned heap scratch (alloc_size);
    // single-page reads pin one buffer-pool page.
    block_charge = std::max(alloc_size, page_bytes);
  }
  // Cold reads via VecBufferPoolHandle::read_range may also acquire one
  // buffer-pool page (or a 1-page O_DIRECT bypass scratch on Linux).
  const size_t io_page =
      ailego::BudgetedMappedBuffer::charged_bytes(page_bytes);
  return sat_add(block_charge, io_page);
}

// Internal base for all storage-backed IndexProvider implementations. The
// mandatory constructor parameter enforces at compile time that every
// storage-backed provider receives its backend budget policy from the factory
// owning the storage handle instead of silently defaulting.
class StorageBackedIndexProvider : public IndexProvider,
                                   public virtual BudgetedInputPolicy {
 public:
  explicit StorageBackedIndexProvider(bool budget_workspace) noexcept
      : budget_workspace_(budget_workspace) {}

  bool budget_workspace() const override {
    return budget_workspace_;
  }

 private:
  bool budget_workspace_;
};

inline bool ShouldBudgetWorkspace(const IndexHolder *holder) noexcept {
  if (!holder) return false;
  const auto *policy = dynamic_cast<const BudgetedInputPolicy *>(holder);
  return policy != nullptr && policy->budget_workspace();
}

inline size_t HolderIteratorWorkspaceBytes(const IndexHolder *holder) noexcept {
  if (!holder) return 0;
  const auto *policy = dynamic_cast<const BudgetedInputPolicy *>(holder);
  return policy != nullptr ? policy->iterator_workspace_bytes() : 0;
}

}  // namespace core
}  // namespace zvec
