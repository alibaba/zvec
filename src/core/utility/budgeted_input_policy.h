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

#include <zvec/ailego/buffer/block_eviction_queue.h>
#include <zvec/core/framework/index_holder.h>
#include <zvec/core/framework/index_provider.h>

namespace zvec {
namespace core {

// Internal capability for holders and providers to declare whether temporary
// build/export workspaces (such as FlatBuilder's column-major transpose
// buffers) should be charged against MemoryLimitPool. Public IndexHolder and
// IndexProvider ABIs remain unchanged.
class BudgetedInputPolicy {
 public:
  virtual ~BudgetedInputPolicy() = default;

  // Return true when temporary build/export workspaces operating on this input
  // should be charged against MemoryLimitPool (BufferPool-backed inputs).
  // Plain MMAP and plain-heap inputs return false to preserve baseline heap
  // allocation.
  virtual bool budget_workspace() const = 0;

  // Minimum MemoryLimitPool bytes required by one sequential iterator while
  // reading a row (0 for direct in-memory holders). Storage-backed holders
  // default to one buffer-pool page; holders that also own a budgeted row
  // buffer (e.g. BufferedInput) override to include it.
  virtual size_t iterator_workspace_bytes() const noexcept {
    return budget_workspace() ? ailego::MemoryLimitPool::page_buffer_size() : 0;
  }
};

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
