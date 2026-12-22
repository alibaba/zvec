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
#include <array>
#include <cstring>
#include <memory>
#include <zvec/ailego/buffer/budgeted_allocator.h>
#include "utility/budgeted_input_policy.h"
#include "utility/legacy_read_buffer.h"
#include "utility/ordinal_access_holder.h"
#include "flat_distance_matrix.h"
#include "flat_searcher.h"
#include "flat_utility.h"

namespace zvec {
namespace core {

/*! Brute Force Searcher Provider
 */
template <size_t BATCH_SIZE>
class FlatSearcherProvider : public StorageBackedIndexProvider,
                             public SequentialIteratorHolder {
 public:
  //! Constructor
  FlatSearcherProvider(const FlatSearcher<BATCH_SIZE> *owner,
                       IndexStorage::Segment::Pointer features,
                       bool budget_workspace)
      : StorageBackedIndexProvider(budget_workspace),
        owner_(owner),
        features_segment_(std::move(features)),
        feature_size_(owner->meta().element_size()),
        total_vector_count_(features_segment_->data_size() / feature_size_),
        magic_(owner->magic()) {}

  //! Create a new iterator
  IndexProvider::Iterator::Pointer create_iterator() override {
    if (magic_ != owner_->magic()) return nullptr;
    return IndexProvider::Iterator::Pointer(
        new (std::nothrow) Iterator(owner_, features_segment_));
  }

  IndexProvider::Iterator::Pointer create_slot_iterator() override {
    if (magic_ != owner_->magic()) return nullptr;
    return std::make_unique<Iterator>(owner_, features_segment_, true);
  }

  size_t slot_count() const override {
    return owner_->slot_count();
  }

  int create_sequential_iterator(IndexHolder::Iterator::Pointer *iter) override
      try {
    if (!iter) return IndexError_InvalidArgument;
    if (magic_ != owner_->magic()) return IndexError_NoReady;
    *iter = std::make_unique<Iterator>(owner_, features_segment_);
    return 0;
  } catch (const std::bad_alloc &) {
    return IndexError_NoMemory;
  }

  //! Retrieve count of vectors
  size_t count() const override {
    return owner_->stats().loaded_count();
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
    if (magic_ != owner_->magic()) return nullptr;
    IndexStorage::MemoryBlock block;
    return get_vector(key, block) == 0
               ? legacy_buffer_.assign(block, feature_size_)
               : nullptr;
  }

  //! Keep the storage open and the row stable while using a mapped view.
  int get_vector(uint64_t key,
                 IndexStorage::MemoryBlock &block) const override {
    block.reset();
    if (magic_ != owner_->magic()) return IndexError_NoReady;
    node_id_t id = kInvalidNodeId;
    const int ret = owner_->lookup_id(key, &id);
    if (ret != 0) return ret;
    return get_vector_by_index(id, block);
  }

  //! Retrieve the owner class
  const std::string &owner_class() const override {
    return owner_->name();
  }

 protected:
  friend class FlatSearcherContext<BATCH_SIZE>;

  /*! Brute Force Provider Iterator
   */
  class Iterator : public IndexProvider::Iterator {
   public:
    //! Constructor
    Iterator(const FlatSearcher<BATCH_SIZE> *owner,
             IndexStorage::Segment::Pointer features,
             bool include_empty = false)
        : owner_(owner),
          features_segment_(std::move(features)),
          feature_size_(owner->meta().element_size()),
          total_vector_count_(features_segment_->data_size() / feature_size_),
          magic_(owner->magic()),
          block_buffer_(ailego::ConditionalBudgetedAllocator<uint8_t>(
              owner->use_pool_budget())),
          include_empty_(include_empty) {
      next_block();
      skip_empty_features();
    }

    //! Retrieve pointer of data
    //! NOTICE: the vec feature will be changed after iterating to next, so
    //! the caller need to keep a copy of it before iterator to next vector
    const void *data() const override {
      return is_valid() && key() != kInvalidKey ? data_ : nullptr;
    }

    //! Test if the iterator is valid
    bool is_valid() const override {
      return status() == 0 &&
             (include_empty_ ? slot_ < owner_->slot_count()
                             : cursor_index_ < total_vector_count_);
    }

    //! Retrieve primary key
    uint64_t key() const override {
      if (!is_valid() || !has_feature()) return kInvalidKey;
      if (const char *mapped = owner_->mapped_keys_data()) {
        uint64_t key;
        std::memcpy(&key, mapped + cursor_index_ * sizeof(key), sizeof(key));
        return key;
      }
      if (cursor_index_ < key_batch_begin_ || cursor_index_ >= key_batch_end_) {
        const size_t batch =
            std::min(key_batch_.size(), total_vector_count_ - cursor_index_);
        status_ = owner_->read_keys(cursor_index_, key_batch_.data(), batch);
        if (status_ != 0) {
          key_batch_begin_ = 0;
          key_batch_end_ = 0;
          return kInvalidKey;
        }
        key_batch_begin_ = cursor_index_;
        key_batch_end_ = cursor_index_ + batch;
      }
      return key_batch_[cursor_index_ - key_batch_begin_];
    }

    int status() const override {
      return magic_ == owner_->magic() ? status_ : IndexError_NoReady;
    }

    //! Next iterator
    void next() override {
      if (!is_valid()) return;
      if (has_feature()) next_feature();
      ++slot_;
      skip_empty_features();
    }

   protected:
    bool has_feature() const {
      return cursor_index_ < total_vector_count_ &&
             (!include_empty_ || owner_->slot_position(cursor_index_) == slot_);
    }

    void next_feature() {
      ++cursor_index_;
      if (cursor_index_ < total_vector_count_ && cursor_index_ % BATCH_SIZE) {
        data_ += feature_size_;
      } else {
        next_block();
      }
    }

    void skip_empty_features() {
      if (include_empty_ || !owner_->has_empty_features()) return;
      while (is_valid() && key() == kInvalidKey) next_feature();
    }

    //! Read a block of data
    void next_block() try {
      read_block_.reset();
      data_ = nullptr;
      if (cursor_index_ == total_vector_count_) return;

      const size_t count =
          std::min(BATCH_SIZE, total_vector_count_ - cursor_index_);
      const size_t read_size = count * feature_size_;
      const bool transpose =
          owner_->column_major_order() && count == BATCH_SIZE;
      if (transpose) block_buffer_.resize(read_size);
      if (features_segment_->read(offset_, read_block_, read_size) !=
              read_size ||
          !read_block_.data()) {
        LOG_ERROR("Failed to read data (%zu bytes) from features segment",
                  read_size);
        status_ = features_segment_->read_error();
        if (!status_) status_ = IndexError_ReadData;
        read_block_.reset();
        return;
      }
      offset_ += read_size;

      // The order of data may be a column format, convert it to the row format.
      if (transpose) {
        uint32_t align_size =
            IndexMeta::AlignSizeof(owner_->meta().data_type());
        ReverseTranspose<BATCH_SIZE>(align_size, read_block_.data(),
                                     feature_size_ / align_size,
                                     block_buffer_.data());
        data_ = block_buffer_.data();
        read_block_.reset();
      } else {
        data_ = reinterpret_cast<const uint8_t *>(read_block_.data());
      }
    } catch (const std::bad_alloc &) {
      read_block_.reset();
      status_ = IndexError_NoMemory;
    }

   private:
    const FlatSearcher<BATCH_SIZE> *owner_{nullptr};
    IndexStorage::Segment::Pointer features_segment_{};
    IndexStorage::MemoryBlock read_block_;
    size_t feature_size_{0};
    size_t total_vector_count_{0};
    uint32_t magic_{0};
    ailego::ConditionalBudgetedVector<uint8_t> block_buffer_;
    const uint8_t *data_{nullptr};
    size_t offset_{0};
    size_t cursor_index_{0};
    size_t slot_{0};
    bool include_empty_{false};
    mutable std::array<uint64_t, 512> key_batch_{};
    mutable size_t key_batch_begin_{0};
    mutable size_t key_batch_end_{0};
    mutable int status_{0};
  };

  //! Retrieve a vector via local index
  int get_vector_by_index(uint32_t index,
                          IndexStorage::MemoryBlock &block) const try {
    block.reset();
    if (magic_ != owner_->magic()) return IndexError_NoReady;
    if (index >= total_vector_count_) {
      LOG_ERROR("Failed to get vector by Invalid Id.");
      return IndexError_NoExist;
    }

    if (owner_->column_major_order() &&
        index < (total_vector_count_ - (total_vector_count_ % BATCH_SIZE))) {
      const size_t block_size = feature_size_ * BATCH_SIZE;
      const size_t offset = (index - index % BATCH_SIZE) * feature_size_;

      IndexStorage::MemoryBlock owned;
      uint8_t *destination = nullptr;
      if (this->budget_workspace()) {
        owned = IndexStorage::MemoryBlock::AllocateOwned(feature_size_);
        destination = static_cast<uint8_t *>(owned.data_);
      } else {
        void *raw = ailego_malloc(feature_size_);
        if (!raw) throw std::bad_alloc();
        std::shared_ptr<void> holder(raw, [](void *ptr) { ailego_free(ptr); });
        owned = IndexStorage::MemoryBlock::MakeSharedView(raw, holder);
        destination = static_cast<uint8_t *>(raw);
      }
      IndexStorage::MemoryBlock read_block;
      if (features_segment_->read(offset, read_block, block_size) !=
              block_size ||
          !read_block.data()) {
        LOG_ERROR("Failed to read data (%zu bytes) from features segment",
                  block_size);
        const int ret = features_segment_->read_error();
        return ret != 0 ? ret : IndexError_ReadData;
      }

      const size_t align_size =
          IndexMeta::AlignSizeof(owner_->meta().data_type());
      const auto *source = static_cast<const uint8_t *>(read_block.data()) +
                           (index % BATCH_SIZE) * align_size;
      // Extract only this row; retaining a full transposed batch per result
      // would multiply the result memory by BATCH_SIZE.
      for (size_t pos = 0; pos < feature_size_; pos += align_size) {
        std::memcpy(destination + pos, source + pos * BATCH_SIZE, align_size);
      }
      block = std::move(owned);

    } else {
      if (features_segment_->read(static_cast<size_t>(index) * feature_size_,
                                  block, feature_size_) != feature_size_ ||
          !block.data()) {
        LOG_ERROR("Failed to read data (%zu bytes) from features segment",
                  feature_size_);
        const int ret = features_segment_->read_error();
        block.reset();
        return ret != 0 ? ret : IndexError_ReadData;
      }
    }
    return 0;
  } catch (const std::bad_alloc &) {
    block.reset();
    return IndexError_NoMemory;
  }

 private:
  //! Members
  const FlatSearcher<BATCH_SIZE> *owner_{nullptr};
  IndexStorage::Segment::Pointer features_segment_{};
  mutable LegacyReadBuffer legacy_buffer_;
  size_t feature_size_{0};
  size_t total_vector_count_{0};
  uint32_t magic_{0};
};

}  // namespace core
}  // namespace zvec
