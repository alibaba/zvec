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


#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include "db/common/concurrent_roaring_bitmap.h"
#include "index_filter.h"


namespace zvec {


class DeleteStore : public std::enable_shared_from_this<DeleteStore> {
 public:
  using Ptr = std::shared_ptr<DeleteStore>;

  explicit DeleteStore(std::string collection_name)
      : collection_name_(std::move(collection_name)) {};

  ~DeleteStore() {
    LOG_INFO("Closed delete store");
  }

  static Ptr CreateAndLoad(std::string collection_name,
                           const std::string &file_path) {
    if (file_path.empty()) {
      LOG_ERROR("File path is empty");
      return nullptr;
    }
    DeleteStore::Ptr ptr =
        std::make_shared<DeleteStore>(std::move(collection_name));
    if (ptr->load(file_path).ok()) {
      return ptr;
    } else {
      return nullptr;
    }
  }


  DeleteStore(const DeleteStore &) = delete;
  DeleteStore &operator=(const DeleteStore &) = delete;
  DeleteStore &operator=(DeleteStore &&) = delete;

 private:
 public:
  class Filter : public IndexFilter {
   public:
    explicit Filter(std::shared_ptr<const DeleteStore> delete_store)
        : delete_store_(std::move(delete_store)) {}

    bool is_filtered(uint64_t id) const override {
      return delete_store_->is_deleted(id);
    }

    bool has_fast_batch_filter() const override {
      return true;
    }

    void is_filtered_batch(const uint64_t *ids, size_t count,
                           uint8_t *out_filtered) const override {
      delete_store_->is_deleted_batch(ids, count, out_filtered);
    }

    uint64_t count_filtered(const std::vector<uint64_t> &ids) const override {
      return delete_store_->count_deleted(ids);
    }

   private:
    const std::shared_ptr<const DeleteStore> delete_store_;
  };

  Status load(const std::string &file_path) {
    Status status = bitmap_.deserialize(file_path);
    if (status.ok()) {
      empty_.store(bitmap_.cardinality() == 0, std::memory_order_release);
      LOG_INFO("Opened delete store, count[%lu]", bitmap_.cardinality());
    } else {
      LOG_ERROR("Failed to load delete store from file[%s]", file_path.c_str());
    }
    return status;
  }

  // The first snapshot must not replace a file belonging to another creator.
  Status create_initial_snapshot(const std::string &file_path) {
    return bitmap_.serialize(file_path, false);
  }

  Status flush(const std::string &file_path) {
    Status status = prepare_snapshot(file_path);
    if (status.ok()) {
      LOG_DEBUG("Flushed delete store to file[%s]", file_path.c_str());
      checkpoint_committed();
    } else {
      LOG_ERROR("Failed to flush delete store to file[%s]", file_path.c_str());
    }
    return status;
  }

  // Preparing bytes does not acknowledge a durable version reference. Leave
  // the dirty flag set so a failed checkpoint writes the snapshot on retry.
  Status prepare_snapshot(const std::string &file_path) {
    return bitmap_.serialize(file_path, true);
  }

  void checkpoint_committed() {
    modified_since_last_flush_ = false;
  }

  void mark_deleted(uint64_t doc_id) {
    bitmap_.add(doc_id);
    empty_.store(false, std::memory_order_release);
    modified_since_last_flush_ = true;
  }

  bool is_deleted(uint64_t doc_id) const {
    return bitmap_.contains(doc_id);
  }

  // Checks deletion status for `doc_ids[0..count)` in a single bitmap lock
  // acquisition, writing 1/0 into `out_deleted[0..count)`.
  void is_deleted_batch(const uint64_t *doc_ids, size_t count,
                        uint8_t *out_deleted) const {
    if (count == 0) {
      return;
    }
    if (empty_.load(std::memory_order_acquire)) {
      std::memset(out_deleted, 0, count);
      return;
    }
    bitmap_.contains_batch(doc_ids, count, out_deleted);
  }

  // Count how many of `ids` are already deleted, in a single bitmap lock
  // acquisition. Only ids present in the bitmap are counted; ids that belong to
  // other segments or were physically removed by compaction are ignored.
  size_t count_deleted(const std::vector<uint64_t> &ids) const {
    if (empty_.load(std::memory_order_acquire)) {
      return 0;
    }
    // Fast path: ids form a contiguous ascending range [front, back] (no gaps,
    // no duplicates). This is the common case for a write segment's doc_ids_
    // (and streaming-prefix deletes); a single rank difference replaces the
    // O(N) per-id lookup with an O(N/65536) container walk.
    if (!ids.empty() && ids.back() - ids.front() == ids.size() - 1) {
      return range_count(ids.front(), ids.back());
    }
    return bitmap_.count_present(ids);
  }

  std::shared_ptr<IndexFilter> make_filter() const {
    return empty_.load(std::memory_order_acquire)
               ? nullptr
               : std::make_shared<Filter>(shared_from_this());
  };

  size_t storage_size_in_bytes() const {
    return bitmap_.storage_size_in_bytes();
  }

  size_t count() const {
    return bitmap_.cardinality();
  }

  size_t range_count(uint64_t min_doc_id, uint64_t max_doc_id) const {
    return bitmap_.range_cardinality(min_doc_id, max_doc_id);
  }

  // The bitmap only grows. For a fixed segment, any increase over its
  // checkpointed compaction count may represent a newly deleted row.
  bool range_is_clean(uint64_t min_doc_id, uint64_t max_doc_id,
                      uint64_t compacted_deletes) const {
    return min_doc_id <= max_doc_id &&
           range_count(min_doc_id, max_doc_id) == compacted_deletes;
  }

  const std::string &collection_name() const {
    return collection_name_;
  }

  bool modified_since_last_flush() const {
    return modified_since_last_flush_;
  }

  Ptr clone() const {
    auto ptr = std::make_shared<DeleteStore>(collection_name_);
    ptr->bitmap_ = bitmap_;
    ptr->empty_.store(bitmap_.cardinality() == 0, std::memory_order_release);
    ptr->modified_since_last_flush_ = false;
    return ptr;
  }

  bool empty() const {
    return empty_.load(std::memory_order_acquire);
  }

 private:
  using FILE = ailego::File;

  const std::string collection_name_{};
  ConcurrentRoaringBitmap64 bitmap_{};
  std::atomic<bool> empty_{true};
  bool modified_since_last_flush_{false};
};


}  // namespace zvec
