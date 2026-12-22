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

#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <zvec/core/framework/index_provider.h>
#include <zvec/core/framework/index_searcher.h>
#include <zvec/core/framework/index_streamer.h>
#include "utility/budgeted_input_policy.h"
#include "diskann_context.h"
#include "diskann_indexer.h"

namespace zvec {
namespace core {

class DiskAnnProviderTestPeer;

//! IndexProvider implementation backed by a DiskAnn indexer.
//!
//! Used by ``MixedStreamerReducer`` during segment merge: the reducer needs
//! to walk every vector held by a source DiskAnn streamer and feed it into
//! the merge target. Vectors are read on demand through the same aligned file
//! reader used by DiskAnn search. The provider owns the indexer, its in-memory
//! entity and independent I/O contexts, so it remains valid after its source
//! streamer is closed.
class DiskAnnIndexProvider : public StorageBackedIndexProvider {
  friend class DiskAnnProviderTestPeer;

 private:
  struct ResultBufferOwner {};

  struct ThreadResultBuffer {
    explicit ThreadResultBuffer(
        const std::shared_ptr<ResultBufferOwner> &buffer_owner)
        : owner(buffer_owner) {}

    std::weak_ptr<ResultBufferOwner> owner;
    std::string data;
  };

 public:
  DiskAnnIndexProvider(const IndexMeta &meta,
                       const IndexMetric::Pointer &measure,
                       const DiskAnnEntity::Pointer &entity,
                       const DiskAnnIndexer::Pointer &indexer,
                       const std::string &owner, bool budget_workspace)
      : StorageBackedIndexProvider(budget_workspace),
        meta_(meta),
        measure_(measure),
        entity_(entity),
        indexer_(indexer),
        owner_class_(owner) {
    try {
      result_buffer_owner_ = std::make_shared<ResultBufferOwner>();
    } catch (const std::bad_alloc &) {
      LOG_ERROR("Failed to allocate DiskAnn provider result-buffer owner");
      throw;
    }
  }

  DiskAnnIndexProvider(const DiskAnnIndexProvider &) = delete;
  DiskAnnIndexProvider &operator=(const DiskAnnIndexProvider &) = delete;

 public:
  IndexProvider::Iterator::Pointer create_iterator() override {
    std::unique_ptr<Iterator> iterator(
        new (std::nothrow) Iterator(meta_, measure_, entity_, indexer_));
    if (!iterator || !iterator->ready()) {
      return nullptr;
    }
    return IndexProvider::Iterator::Pointer(iterator.release());
  }

  IndexProvider::Iterator::Pointer create_slot_iterator() override {
    auto iter =
        std::make_unique<Iterator>(meta_, measure_, entity_, indexer_, true);
    return iter->ready() ? std::move(iter) : nullptr;
  }
  size_t slot_count() const override {
    return entity_->slot_count();
  }

  bool ready() const {
    return measure_ && entity_ && indexer_ && result_buffer_owner_;
  }

  size_t count() const override {
    return entity_->vector_count();
  }

  size_t dimension() const override {
    return meta_.dimension();
  }

  IndexMeta::DataType data_type() const override {
    return meta_.data_type();
  }

  size_t element_size() const override {
    return meta_.element_size();
  }

  const void *get_vector(uint64_t key) const override {
    if (!ready()) {
      return nullptr;
    }

    const diskann_id_t id = indexer_->get_id(static_cast<diskann_key_t>(key));
    if (id == kInvalidId) {
      return nullptr;
    }

    // Serialize the heavyweight I/O context, but keep only the returned bytes
    // in thread-local storage. Buffers are isolated by provider lifetime, so a
    // fetch through another provider or on another thread cannot invalidate
    // this pointer. Expired providers are pruned lazily without retaining any
    // per-thread file/context resources. The returned pointer is valid until
    // this thread's next fetch through this provider, provider destruction, or
    // thread exit.
    try {
      std::string &vector_buffer = thread_result_buffer(result_buffer_owner_);
      std::lock_guard<std::mutex> lock(fetch_mutex_);
      if (!fetch_context_) {
        fetch_context_ =
            DiskAnnContext::create_fetch_context(meta_, measure_, entity_);
      }
      if (!fetch_context_ ||
          indexer_->get_vector(id, fetch_context_, vector_buffer) != 0) {
        return nullptr;
      }
      return vector_buffer.data();
    } catch (const std::bad_alloc &) {
      LOG_ERROR("Failed to allocate DiskAnn provider vector buffer");
      return nullptr;
    }
  }

  const std::string &owner_class() const override {
    return owner_class_;
  }

 private:
  static std::string &thread_result_buffer(
      const std::shared_ptr<ResultBufferOwner> &owner) {
    // A list keeps every live provider's string object stable when another
    // provider first fetches on this thread. Only the vector bytes are kept in
    // TLS; heavyweight DiskAnnContext and file handles remain provider-owned.
    static thread_local std::list<ThreadResultBuffer> buffers;
    for (auto it = buffers.begin(); it != buffers.end();) {
      std::shared_ptr<ResultBufferOwner> entry_owner = it->owner.lock();
      if (!entry_owner) {
        it = buffers.erase(it);
        continue;
      }
      if (entry_owner.get() == owner.get()) {
        return it->data;
      }
      ++it;
    }

    buffers.emplace_back(owner);
    return buffers.back().data;
  }

  class Iterator : public IndexProvider::Iterator {
   public:
    Iterator(const IndexMeta &meta, const IndexMetric::Pointer &measure,
             const DiskAnnEntity::Pointer &entity,
             const DiskAnnIndexer::Pointer &indexer, bool include_empty = false)
        : meta_(meta),
          measure_(measure),
          entity_(entity),
          indexer_(indexer),
          include_empty_(include_empty) {
      advance(0);
    }

    bool ready() const {
      return meta_.element_size() > 0 && measure_ && entity_ && indexer_;
    }

    const void *data() const override {
      if (!is_valid() || !ready() || current_key_ == kInvalidKey)
        return nullptr;
      if (!data_loaded_) {
        // Allocate fetch workspace only when a real vector is requested.
        if (!context_) {
          context_ = DiskAnnContext::create_fetch_context(meta_, measure_,
                                                          entity_, &status_);
          if (!context_) return nullptr;
        }
        status_ = indexer_->get_vector(local_id_, context_, vector_buffer_);
        if (status_ != 0) return nullptr;
        data_loaded_ = true;
      }
      return vector_buffer_.data();
    }

    bool is_valid() const override {
      return status_ == 0 && cur_id_ < (include_empty_ ? entity_->slot_count()
                                                       : entity_->doc_cnt());
    }
    int status() const override {
      return status_;
    }
    uint64_t key() const override {
      return current_key_;
    }

    void next() override {
      if (!is_valid()) return;
      advance(cur_id_ + 1);
      data_loaded_ = false;
      vector_buffer_.clear();
    }

   private:
    friend class DiskAnnProviderTestPeer;

    void advance(diskann_id_t start_id) {
      const size_t total =
          include_empty_ ? entity_->slot_count() : entity_->doc_cnt();
      current_key_ = kInvalidKey;
      for (cur_id_ = start_id; cur_id_ < total; ++cur_id_) {
        local_id_ = cur_id_;
        if (include_empty_) {
          status_ = entity_->read_slot_id(cur_id_, &local_id_, cursor_);
          if (status_ != 0 || local_id_ == kInvalidId) return;
        }
        status_ = entity_->read_key(local_id_, &current_key_);
        if (status_ != 0 || include_empty_ || current_key_ != kInvalidKey)
          return;
      }
    }

    IndexMeta meta_;
    IndexMetric::Pointer measure_;
    DiskAnnEntity::Pointer entity_;
    DiskAnnIndexer::Pointer indexer_;
    mutable IndexContext::Pointer context_;
    mutable std::string vector_buffer_;
    mutable bool data_loaded_{false};
    mutable int status_{0};
    LegacyDocumentSlotCursor cursor_;
    diskann_id_t cur_id_{0};
    diskann_id_t local_id_{kInvalidId};
    diskann_key_t current_key_{kInvalidKey};
    bool include_empty_{false};
  };

  IndexMeta meta_;
  IndexMetric::Pointer measure_;
  DiskAnnEntity::Pointer entity_;
  DiskAnnIndexer::Pointer indexer_;
  std::string owner_class_;
  std::shared_ptr<ResultBufferOwner> result_buffer_owner_;
  mutable std::mutex fetch_mutex_;
  mutable IndexContext::Pointer fetch_context_;
};

}  // namespace core
}  // namespace zvec
