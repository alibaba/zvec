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
#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <numeric>
#include <string>
#include <vector>
#include <zvec/core/framework/index_searcher.h>
#include "utility/budgeted_input_policy.h"
#include "ivf_entity.h"

namespace zvec {
namespace core {

/*! IVF IndexProvider
 */
class IVFIndexProvider : public StorageBackedIndexProvider {
 public:
  IVFIndexProvider(const IndexMeta &meta, const IVFEntity::Pointer &entity,
                   const std::string &owner, bool budget_workspace)
      : StorageBackedIndexProvider(budget_workspace),
        meta_(meta),
        entity_(entity),
        owner_class_(owner) {}

  IVFIndexProvider(const IVFIndexProvider &) = delete;
  IVFIndexProvider &operator=(const IVFIndexProvider &) = delete;

 public:
  //! Create a new iterator
  Iterator::Pointer create_iterator() override {
    return Iterator::Pointer(new (std::nothrow) SortedIterator(
        entity_, read_mutex_, element_size()));
  }

  //! Retrieve count of vectors
  size_t count() const override {
    return entity_->vector_count();
  }

  //! Retrieve dimension of vector
  size_t dimension() const override {
    return meta_.dimension();
  }

  //! Retrieve type of vector
  IndexMeta::DataType data_type() const override {
    return meta_.data_type();
  }

  //! Retrieve vector size in bytes
  size_t element_size() const override {
    return meta_.element_size();
  }

  // Returned bytes survive reads on other threads/providers. They remain valid
  // until this thread's next pointer-returning get_vector() on this provider,
  // provider destruction, or thread exit.
  const void *get_vector(uint64_t key) const override {
    try {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      auto &buffer = thread_result_buffer();
      IndexStorage::MemoryBlock data;
      if (entity_->get_vector_by_key(key, data) != 0) {
        return nullptr;
      }
      return CopyVector(entity_, data.data(), element_size(), &buffer) == 0
                 ? buffer.value.data()
                 : nullptr;
    } catch (const std::bad_alloc &) {
      return nullptr;
    }
  }

  //! Return independently owned bytes, including for decoded Turbo postings.
  int get_vector(uint64_t key, IndexStorage::MemoryBlock &block) const override
      try {
    block.reset();
    std::lock_guard<std::mutex> lock(*read_mutex_);
    IndexStorage::MemoryBlock data;
    int ret = entity_->get_vector_by_key(key, data);
    if (ret != 0) return ret;
    auto buffer = std::make_shared<ailego::BudgetedStringWorkspace>();
    ret = CopyVector(entity_, data.data(), element_size(), buffer.get());
    if (ret != 0) return ret;
    block =
        IndexStorage::MemoryBlock::MakeSharedView(buffer->value.data(), buffer);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  //! Retrieve the owner class
  const std::string &owner_class() const override {
    return owner_class_;
  }

 private:
  struct ThreadResultBuffer {
    explicit ThreadResultBuffer(const std::shared_ptr<std::mutex> &mutex)
        : owner(mutex) {}
    std::shared_ptr<std::mutex> owner;
    ailego::BudgetedStringWorkspace data;
    bool in_use{false};
  };
  struct ThreadResultRef {
    std::weak_ptr<ThreadResultBuffer> buffer;
    ~ThreadResultRef() {
      if (auto slot = buffer.lock()) {
        std::lock_guard<std::mutex> lock(*slot->owner);
        slot->data = {};
        slot->in_use = false;
      }
    }
  };

  ailego::BudgetedStringWorkspace &thread_result_buffer() const {
    // Only the provider owns the slots. Thread exit makes one reusable under
    // the same lock as get_vector(), even if thread IDs are never reused.
    static thread_local std::list<ThreadResultRef> buffers;
    for (auto it = buffers.begin(); it != buffers.end();) {
      if (auto slot = it->buffer.lock()) {
        if (slot->owner == read_mutex_) return slot->data;
        ++it;
      } else {
        it = buffers.erase(it);
      }
    }
    auto slot = std::find_if(thread_buffers_.begin(), thread_buffers_.end(),
                             [](const auto &s) { return !s->in_use; });
    if (slot == thread_buffers_.end()) {
      slot = thread_buffers_.insert(
          slot, std::make_shared<ThreadResultBuffer>(read_mutex_));
    }
    buffers.emplace_back().buffer = *slot;
    (*slot)->in_use = true;
    return (*slot)->data;
  }

 public:
  // Convert an already fetched row to the provider's output layout.
  // Callers using column-major scratch must hold the read lock until copied.
  static int CopyVector(const IVFEntity::Pointer &entity, const void *data,
                        size_t size,
                        ailego::BudgetedStringWorkspace *workspace) {
    if (!data) return IndexError_ReadData;
    const bool decode = entity->quantizer() && !entity->has_orignal_feature();
    if (entity->uses_buffer_pool()) {
      const size_t decoded =
          decode ? entity->quantizer()->dim() * sizeof(float) : 0;
      workspace->reserve(std::max(size, decoded));
    }
    auto *buffer = &workspace->value;
    if (!decode) {
      buffer->assign(static_cast<const char *>(data), size);
      return 0;
    }
    const auto &meta = entity->meta();
    IndexQueryMeta qmeta(meta.data_type(), meta.dimension());
    qmeta.set_meta(meta.data_type(), meta.dimension(),
                   static_cast<uint32_t>(entity->quantizer()->type()),
                   meta.extra_meta_size());
    int ret = entity->quantizer()->dequantize(data, qmeta, buffer);
    if (ret != 0) return ret;
    const size_t dim = entity->quantizer()->dim();
    if (entity->quantizer()->input_data_type() == turbo::DataType::kFp16 &&
        buffer->size() == dim * sizeof(float)) {
      // Compact the FP32 reconstruction in place, before the next input.
      for (size_t i = 0; i < dim; ++i) {
        float value;
        std::memcpy(&value, buffer->data() + i * sizeof(float), sizeof(value));
        ailego::Float16 encoded(value);
        std::memcpy(buffer->data() + i * sizeof(encoded), &encoded,
                    sizeof(encoded));
      }
      buffer->resize(dim * sizeof(ailego::Float16));
    }
    return 0;
  }

 private:
  class SortedIterator : public IndexProvider::Iterator {
   public:
    SortedIterator(const IVFEntity::Pointer &entity,
                   const std::shared_ptr<std::mutex> &read_mutex,
                   size_t element_size)
        : entity_(entity),
          read_mutex_(read_mutex),
          element_size_(element_size),
          mapping_chunk_(ailego::ConditionalBudgetedAllocator<uint32_t>(
              entity->uses_buffer_pool())),
          fallback_(ailego::ConditionalBudgetedAllocator<size_t>(
              entity->uses_buffer_pool())) {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      count_ = entity_->vector_count();
      use_mapping_ = entity_->has_key_order_mapping();
      if (!use_mapping_) {
        // Fallback: compute sorting if mapping segment is unavailable
        fallback_.resize(count_);
        std::iota(fallback_.begin(), fallback_.end(), size_t(0));
        std::sort(fallback_.begin(), fallback_.end(), [&](size_t a, size_t b) {
          return entity_->get_key(a) < entity_->get_key(b);
        });
      }
    }

    //! Retrieve pointer of data
    // Concurrent reads of the current position are supported. The owned bytes
    // stay immutable until next(); finish using them before
    // advancing/destroying the iterator. Other iterators and provider reads
    // cannot invalidate them.
    const void *data() const override {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      size_t local_id = current_local_id();
      if (local_id >= count_) {
        return nullptr;
      }
      if (!vector_loaded_) {
        try {
          IndexStorage::MemoryBlock data;
          status_ = entity_->get_vector(local_id, data);
          if (status_ == 0) {
            status_ = CopyVector(entity_, data.data(), element_size_, &vector_);
          }
        } catch (const std::bad_alloc &) {
          status_ = IndexError_NoMemory;
        }
        if (status_ != 0) return nullptr;
        vector_loaded_ = true;
      }
      return vector_.value.data();
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      return status_ == 0 && pos_ < count_ &&
             (!use_mapping_ || ensure_mapping_chunk());
    }

    int status() const override {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      return status_;
    }

    //! Retrieve primary key
    uint64_t key() const override {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      size_t local_id = current_local_id();
      if (local_id >= count_) {
        return kInvalidKey;
      }
      const uint64_t result = entity_->get_key(local_id, &status_);
      if (result == kInvalidKey && status_ == 0) {
        status_ = IndexError_ReadData;
      }
      return result;
    }

    //! Next iterator
    void next() override {
      std::lock_guard<std::mutex> lock(*read_mutex_);
      if (status_ == 0 && pos_ < count_) {
        ++pos_;
        vector_loaded_ = false;
        vector_.value.clear();
      }
    }

   private:
    bool ensure_mapping_chunk() const {
      if (status_ != 0 || pos_ >= count_) {
        return false;
      }
      if (pos_ >= mapping_chunk_begin_ &&
          pos_ - mapping_chunk_begin_ < mapping_chunk_.size()) {
        return true;
      }
      mapping_chunk_begin_ = pos_;
      const size_t chunk_count =
          std::min(kMappingChunkEntries, count_ - mapping_chunk_begin_);
      try {
        mapping_chunk_.resize(chunk_count);
      } catch (const std::bad_alloc &) {
        status_ = IndexError_NoMemory;
        return false;
      }
      status_ = entity_->read_key_order_mapping(
          mapping_chunk_begin_, mapping_chunk_.data(), chunk_count);
      if (status_ != 0) {
        mapping_chunk_.clear();
        return false;
      }
      if (std::any_of(mapping_chunk_.begin(), mapping_chunk_.end(),
                      [this](uint32_t id) { return id >= count_; })) {
        mapping_chunk_.clear();
        status_ = IndexError_InvalidFormat;
        return false;
      }
      return true;
    }

    size_t current_local_id() const {
      if (status_ != 0 || pos_ >= count_) {
        return count_;
      }
      if (!use_mapping_) {
        return fallback_[pos_];
      }
      if (!ensure_mapping_chunk()) {
        return count_;
      }
      return static_cast<size_t>(mapping_chunk_[pos_ - mapping_chunk_begin_]);
    }

    //! Members
    static constexpr size_t kMappingChunkEntries = 4096;
    IVFEntity::Pointer entity_;
    std::shared_ptr<std::mutex> read_mutex_;
    size_t element_size_;
    mutable ailego::BudgetedStringWorkspace vector_;
    mutable bool vector_loaded_{false};
    bool use_mapping_{false};
    mutable int status_{0};
    mutable ailego::ConditionalBudgetedVector<uint32_t> mapping_chunk_;
    mutable size_t mapping_chunk_begin_{0};
    ailego::ConditionalBudgetedVector<size_t>
        fallback_;  // used only if mapping_ unavailable
    size_t count_{0};
    size_t pos_{0};
  };

 private:
  //! Members
  mutable std::vector<std::shared_ptr<ThreadResultBuffer>> thread_buffers_;
  IndexMeta meta_;
  IVFEntity::Pointer entity_;
  std::string owner_class_;
  // All iterators share the entity's storage and column-major scratch buffer.
  std::shared_ptr<std::mutex> read_mutex_{std::make_shared<std::mutex>()};
};

}  // namespace core
}  // namespace zvec
