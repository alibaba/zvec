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

#include "utility/reusable_read_scratch.h"
#include "utility/stable_vector_holder.h"
#include "flat_distance_matrix.h"
#include "flat_searcher.h"
#include "flat_streamer.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

/*! Brute Force Streamer Provider
 */

template <size_t BATCH_SIZE>
class FlatStreamerProvider : public IndexProvider, public StableVectorHolder {
 public:
  //! Constructor
  FlatStreamerProvider(const FlatStreamer<BATCH_SIZE> *owner) {
    total_vector_count_ = owner->entity().vector_count();
    owner_ = owner;
    directory_ =
        owner->entity().prepare_provider_directory(total_vector_count_);
  }

  //! Create a new iterator
  IndexProvider::Iterator::Pointer create_iterator() override {
    return owner_->entity().creater_iterator();
  }

  int retain_stable_data(std::shared_ptr<const void> *lifetime) override {
    return owner_->entity().retain_stable_data(lifetime);
  }

  //! Retrieve count of vectors
  size_t count() const override {
    return total_vector_count_;
  }

  //! Retrieve dimension of vector
  size_t dimension() const override {
    return owner_->meta().dimension();
  }

  //! Retrieve type of vector
  IndexMeta::DataType data_type() const override {
    return owner_->meta().data_type();
  }

  //! Retrieve vector size in bytes
  size_t element_size() const override {
    return owner_->meta().element_size();
  }

  //! Retrieve a vector using a primary key
  const void *get_vector(uint64_t key) const override {
    return this->get_vector_by_key(key);
  }

  int get_vector(const uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    return this->get_vector_by_key(key, block);
  }

  int get_vectors(
      const uint64_t *keys, uint32_t count,
      std::vector<IndexStorage::MemoryBlock> &blocks) const override {
    return get_vectors_impl(keys, count, blocks);
  }
  int get_vectors(const uint64_t *keys, uint32_t count,
                  IndexProvider::VectorBlocks &blocks) const override {
    return get_vectors_impl(keys, count, blocks);
  }

 private:
  template <typename Blocks>
  int get_vectors_impl(const uint64_t *keys, uint32_t count,
                       Blocks &blocks) const try {
    const bool fuse_snapshots = owner_->entity().supports_direct_snapshots();
    int ret = IndexError_NotImplemented;
    if (directory_) {
      ret = owner_->entity().get_directory_vectors(
          keys, count, blocks, *directory_,
          fuse_snapshots ? &snapshots_ : nullptr);
      if (ret != 0 && ret != IndexError_NotImplemented) {
        blocks.clear();
        return ret;
      }
      if (ret == 0 && fuse_snapshots) return 0;
      if (ret == IndexError_NotImplemented) blocks.clear();
    }
    if (ret == IndexError_NotImplemented && fuse_snapshots) {
      ret = owner_->entity().get_vector_snapshots(keys, count, blocks,
                                                  snapshots_);
      if (ret != IndexError_NotImplemented) {
        if (ret != 0) blocks.clear();
        return ret;
      }
    }
    if (ret == IndexError_NotImplemented)
      ret = owner_->entity().get_vectors_by_key(keys, count, blocks);
    if (ret != 0) {
      blocks.clear();
      return ret;
    }
    size_t snapshots = 0;
    for (const auto &block : blocks) {
      snapshots += block.type_ == IndexStorage::MemoryBlock::MBT_MMAP;
    }
    if (!snapshots) return 0;

    // Mapped/scratch views need independent snapshots, but admitting and
    // freeing each vector separately serializes parallel graph builders on
    // the process budget. One charged, aligned arena owns this entire batch.
    // Copies of individual results still deep-copy their complete record.
    constexpr size_t alignment = AILEGO_CACHE_LINE_SIZE;
    const size_t bytes = element_size();
    if (bytes > SIZE_MAX - (alignment - 1)) throw std::bad_alloc();
    const size_t stride = (bytes + alignment - 1) & ~(alignment - 1);
    if (stride && snapshots > SIZE_MAX / stride) throw std::bad_alloc();
    const size_t arena_bytes = snapshots * stride;
    auto allocate = [&] {
      auto backing = std::allocate_shared<ailego::BudgetedAlignedBuffer>(
          ailego::BudgetedAllocator<ailego::BudgetedAlignedBuffer>{},
          arena_bytes, alignment);
      return IndexStorage::MemoryBlock::MakeSharedView(backing->data(),
                                                       backing);
    };
    IndexStorage::MemoryBlock arena;
    try {
      arena = ailego::MemoryLimitPool::get_instance().capacity()
                  ? snapshots_.acquire(arena_bytes, alignment, true, allocate)
                  : allocate();
    } catch (const std::bad_alloc &) {
      // Exact-size owned rows still fit when the aligned arena does not.
    }
    arena.scratch_size_ = arena_bytes;
    size_t offset = 0;
    for (auto &block : blocks) {
      if (block.type_ == IndexStorage::MemoryBlock::MBT_MMAP) {
        auto snapshot = arena.data()
                            ? arena.share_scratch_slice(offset, bytes)
                            : IndexStorage::MemoryBlock::AllocateOwned(bytes);
        std::memcpy(snapshot.data_, block.data(), bytes);
        block = std::move(snapshot);
        offset += stride;
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    blocks.clear();
    return IndexError_NoMemory;
  }

 public:
  //! Retrieve the owner class
  const std::string &owner_class() const override {
    return owner_->name();
  }

 protected:
  //! Retrieve a vector via primary key
  const void *get_vector_by_key(uint64_t key) const {
    return owner_->get_vector_by_key(key);
  }

  int get_vector_by_key(const uint64_t key,
                        IndexStorage::MemoryBlock &block) const {
    return owner_->get_vector_by_key(key, block);
  }

 private:
  //! Members
  const FlatStreamer<BATCH_SIZE> *owner_{nullptr};
  std::unique_ptr<FlatStreamerEntity::ProviderDirectory> directory_;
  uint32_t total_vector_count_{0};
  mutable ReusableReadScratch snapshots_;
};

}  // namespace core
}  // namespace zvec
